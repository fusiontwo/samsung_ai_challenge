"""Discrete-step simulator of vLLM-style scheduling on an A100 for the competition workload.

Purpose: compare scheduling policies (stock vLLM v1.0.1 settings vs HERMES SLO controller) on QPS and on the
per-request TTFT/TPOT ratio to a single run, before any A100 access. Everything here is a MODEL:
the step-time constants are analytic estimates for A100-40GB PCIe (labelled below), not measurements.
Use it for relative comparisons and to find failure modes; never quote its numbers as A100 results.

Model of one engine step (one forward pass):
  t = t0 + max(weight_bytes / BW, lin_flops / F_gemm) + attn_prefill + gdn_prefill + decode_kv_read
  lin_flops     = 2 * P_lin * (prefill tokens + decode tokens)      (P_lin = non-embedding decoder params)
  attn_prefill  = sum over prefill tokens of 131072 * position / F_attn * fp8_attn_penalty   (8 full-attn layers)
  gdn_prefill   = prefill tokens * gdn_us_per_token
  decode_kv     = sum over decoding requests of context * kv_bytes_per_token / BW
Client metrics follow bench.py: TTFT = first token - arrival, TPOT = (last - first) / (n - 1).
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import random
import statistics

# ---- A100-40GB PCIe cost constants (ESTIMATES, see docstring) ----
@dataclasses.dataclass
class Cost:
    bw: float = 1.30e12              # achieved HBM bytes/s (peak 1.555e12)
    weight_bytes: float = 15.9e9     # decoder layers 13.84e9 + lm_head 2.03e9 (embedding on host)
    p_lin: float = 6.92e9            # non-embedding decoder params
    f_gemm: float = 0.70 * 312e12    # achieved BF16 GEMM FLOP/s at M >= ~1K
    f_attn: float = 0.50 * 312e12    # achieved attention FLOP/s (FA2 / FlashInfer class)
    fp8_attn_penalty: float = 1.0    # prefill attention slowdown reading FP8 KV on SM80 (unknown; sweep 1.0-1.5)
    gdn_us_per_token: float = 10.0   # chunked GDN prefill, 24 layers (estimate)
    kv_bytes_per_token: float = 16384  # FP8 KV, 8 layers
    t0_decode: float = 0.004         # CPU + launch overhead, decode-only step (CUDA graph)
    t0_prefill: float = 0.008        # overhead of a step that carries prefill

    def step(self, prefill: list[tuple[int, int]], decode_ctx: list[int]) -> float:
        """prefill: list of (start_pos, n_tokens); decode_ctx: context length of each decoding request."""
        n_pf = sum(n for _, n in prefill)
        n_tok = n_pf + len(decode_ctx)
        if n_tok == 0:
            return 0.0
        t = self.t0_prefill if n_pf else self.t0_decode
        t += max(self.weight_bytes / self.bw, 2 * self.p_lin * n_tok / self.f_gemm)
        attn = sum(131072.0 * n * (s + n / 2) for s, n in prefill)
        t += attn / self.f_attn * self.fp8_attn_penalty
        t += n_pf * self.gdn_us_per_token * 1e-6
        t += sum(decode_ctx) * self.kv_bytes_per_token / self.bw
        return t


@dataclasses.dataclass
class Req:
    rid: int
    book: int
    arrival: float
    prompt: int
    shared: int          # tokens shared with an earlier request of the same book
    out: int             # output tokens this request will produce (EOS or max_tokens)
    computed: int = 0    # prompt tokens computed (incl. cache hit)
    hit: int = 0
    admitted: float | None = None
    first: float | None = None
    done: float | None = None
    produced: int = 0
    owner: bool = False

    @property
    def prefilling(self):
        return self.computed < self.prompt


BLOCK = 1088  # FP8 hybrid block size in vLLM 0.34 align mode


def load_workload(path, summary_out=900, short_out=22, rate_scale=1.0, seed=0, jitter=0.0):
    d = json.load(open(path))
    rng = random.Random(seed)
    reqs, seen = [], set()
    for r in d["requests"]:
        out = summary_out if r["kind"] == "en_sum" else short_out
        if jitter:
            out = max(2, int(out * (1 + rng.uniform(-jitter, jitter))))
        out = min(out, r["max_tokens"])
        q = Req(r["seq"], r["ref"], r["offset_s"] / rate_scale, r["input_tokens"], r["shared_prefix_with_earlier"], out)
        q.owner = r["ref"] not in seen
        seen.add(r["ref"])
        reqs.append(q)
    return reqs


class Sim:
    def __init__(self, reqs, cost: Cost, policy: str, budget=8192, kappa=4.0, t_max=1.0, defer=None,
                 pool_tokens=474_000, kappa_max=None, ttft_target=6.0, edf=True, single=None):
        self.reqs = sorted(reqs, key=lambda r: r.arrival)
        self.c, self.policy, self.B = cost, policy, budget
        self.kappa, self.t_max = kappa, t_max
        self.defer = (policy != "stock") if defer is None else defer
        self.t = 0.0
        self.waiting: list[Req] = []
        self.running: list[Req] = []
        self.owner_progress: dict[int, int] = {}   # book -> prompt tokens computed by its owner
        self.owner_done: dict[int, bool] = {}
        self.prefill_tokens = 0
        self.steps = 0
        self.d_ref = cost.step([], [120_000])        # reference decode-only step (≈ single-run TPOT)
        self.kappa_max = kappa_max or kappa
        self.ttft_target, self.edf, self.single = ttft_target, edf, single or {}
        self.kappa_eff = kappa

    # -- prefix cache: hit = block-floored min(shared prefix, what the owner has computed) --
    def cache_hit(self, r: Req) -> int:
        if r.owner:
            return 0
        prog = self.owner_progress.get(r.book, 0)
        return (min(r.shared, prog) // BLOCK) * BLOCK

    def deferred(self, r: Req) -> bool:
        """S3: a follower waits while its book's owner is still prefilling the shared prefix."""
        return self.defer and not r.owner and not self.owner_done.get(r.book, False) and \
            self.owner_progress.get(r.book, 0) < r.shared

    def slack(self, r: Req) -> float:
        """Max extra time this step may take so the request's mean TPOT stays <= tau even if it stops next."""
        tau = self.kappa_eff * self.c.step([], [r.prompt + r.produced])   # kappa x this request's single-run TPOT
        return tau * max(r.produced - 1, 1) - (self.t - r.first)   # EOS-aware, as in slo_controller

    def ttft_pressure(self) -> float:
        """Projected worst TTFT ratio (vs cold single run) of waiting/prefilling requests if served in order now."""
        q = [r for r in self.running if r.prefilling] + [r for r in self.waiting if not self.deferred(r)]
        t, worst = self.t, 0.0
        for r in q:
            left = r.prompt - (r.computed if r.admitted is not None else self.cache_hit(r))
            t += self.c.step([(r.prompt - left, left)], [])
            worst = max(worst, (t - r.arrival) / self.single[r.rid]["ttft_cold"])
        return worst

    def plan(self):
        decodes = [r for r in self.running if not r.prefilling]
        pf_running = [r for r in self.running if r.prefilling]
        dec_ctx = [r.prompt + r.produced for r in decodes]
        if self.policy == "stock":
            # running requests in admission order; a prefill chunk can eat the whole budget (vLLM v1 behaviour)
            budget, plan, dec_sched = self.B, [], []
            for r in self.running:
                if budget <= 0:
                    break
                if r.prefilling:
                    n = min(r.prompt - r.computed, budget)
                    plan.append((r, n)); budget -= n
                else:
                    dec_sched.append(r); budget -= 1
            for r in list(self.waiting):
                if budget <= 0:
                    break
                if self.deferred(r):
                    continue
                self.admit(r)
                n = min(r.prompt - r.computed, budget)
                if n > 0:
                    plan.append((r, n)); budget -= n
            return plan, dec_sched
        # ---- HERMES: decodes first; prefill allowance from per-request mean-TPOT slack and a step-time cap ----
        if self.kappa_max > self.kappa and self.single:
            p = self.ttft_pressure() / self.ttft_target          # >1: TTFT deadlines at risk -> relax TPOT margin
            self.kappa_eff = self.kappa + (self.kappa_max - self.kappa) * min(max(p - 0.5, 0.0) * 2, 1.0)
        if self.edf and self.single:
            self.waiting.sort(key=lambda r: r.arrival + 10 * self.single[r.rid]["ttft_cold"])
        allow = self.t_max
        if decodes:
            allow = min(allow, min(self.slack(r) for r in decodes))
        base = self.c.step([], dec_ctx)
        plan = []
        budget = self.B - len(decodes)

        def fits(extra):
            return self.c.step([(r.computed, n) for r, n in plan] + extra, dec_ctx) <= max(allow, base)

        def take(r):
            nonlocal budget
            left = r.prompt - r.computed
            # largest n (<= left, <= budget) that keeps the step within the allowance (binary search)
            lo, hi = 0, min(left, budget)
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if fits([(r.computed, mid)]):
                    lo = mid
                else:
                    hi = mid - 1
            if lo > 0:
                plan.append((r, lo)); budget -= lo
            return lo
        # 1) cached ("ready") waiting requests first: small remainder after the prefix hit
        for r in list(self.waiting):
            if budget <= 0:
                break
            if self.deferred(r):
                continue
            if r.prompt - self.cache_hit(r) <= 4096:
                self.admit(r)
                take(r)
        # 2) running prefills (oldest first), 3) new cold requests
        for r in sorted(pf_running, key=lambda r: r.prompt - r.computed):   # shortest remaining prefill first
            if budget <= 0:
                break
            if r not in [p for p, _ in plan]:
                take(r)
        for r in list(self.waiting):
            if budget <= 0:
                break
            if self.deferred(r):
                continue
            self.admit(r)
            take(r)
        return plan, decodes

    def admit(self, r: Req):
        self.waiting.remove(r)
        r.hit = self.cache_hit(r)
        r.computed = r.hit
        r.admitted = self.t
        self.running.append(r)

    def run(self):
        pending = list(self.reqs)
        while pending or self.waiting or self.running:
            while pending and pending[0].arrival <= self.t + 1e-12:
                self.waiting.append(pending.pop(0))
            if not self.waiting and not self.running:
                self.t = pending[0].arrival
                continue
            plan, dec = self.plan()
            if not plan and not dec:
                # nothing schedulable (all deferred): jump to next event
                self.t = pending[0].arrival if pending else self.t + 0.01
                continue
            dt = self.c.step([(r.computed, n) for r, n in plan], [r.prompt + r.produced for r in dec])
            self.t += dt
            self.steps += 1
            for r, n in plan:
                r.computed += n
                self.prefill_tokens += n
                if r.owner:
                    self.owner_progress[r.book] = r.computed
                if not r.prefilling:
                    if r.owner:
                        self.owner_done[r.book] = True
                    r.first = self.t; r.produced = 1
            for r in dec:
                r.produced += 1
            for r in list(self.running):
                if not r.prefilling and r.produced >= r.out:
                    r.done = self.t
                    self.running.remove(r)
        return self

    def metrics(self, single):
        start = 0.0
        last = max(r.done for r in self.reqs)
        out = {"qps": len(self.reqs) / (last - start), "makespan_s": last, "prefill_tokens": self.prefill_tokens,
               "steps": self.steps}
        rows = []
        for r in self.reqs:
            ttft = r.first - r.arrival
            tpot = (r.done - r.first) / (r.out - 1) if r.out > 1 else None
            s = single[r.rid]
            rows.append({"rid": r.rid, "book": r.book, "owner": r.owner, "ttft": ttft, "tpot": tpot,
                         "ttft_x_cold": ttft / s["ttft_cold"], "ttft_x_warm": ttft / s["ttft_warm"],
                         "tpot_x": (tpot / s["tpot"]) if tpot else None})
        out["max_ttft_x_cold"] = max(x["ttft_x_cold"] for x in rows)
        out["max_ttft_x_warm"] = max(x["ttft_x_warm"] for x in rows)
        out["max_tpot_x"] = max(x["tpot_x"] for x in rows if x["tpot_x"])
        out["mean_tpot_x"] = statistics.mean(x["tpot_x"] for x in rows if x["tpot_x"])
        out["n_viol_warm"] = sum(1 for x in rows if x["ttft_x_warm"] > 10 or (x["tpot_x"] or 0) > 10)
        out["n_viol_cold"] = sum(1 for x in rows if x["ttft_x_cold"] > 10 or (x["tpot_x"] or 0) > 10)
        return out, rows


def single_runs(reqs, cost: Cost):
    """Interference-free single run per request (official baseline semantics unknown -> two readings):
    cold = fresh server (no prefix cache); warm = earlier requests of the same book already cached."""
    out = {}
    for r in reqs:
        def prefill_time(start):
            t, pos = 0.0, start
            while pos < r.prompt:
                n = min(8192, r.prompt - pos)
                t += cost.step([(pos, n)], [])
                pos += n
            return t
        cold = prefill_time(0)
        warm = prefill_time((r.shared // BLOCK) * BLOCK) if not r.owner else cold
        tpot = cost.step([], [r.prompt + r.out // 2])
        out[r.rid] = {"ttft_cold": cold, "ttft_warm": warm, "tpot": tpot}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="results/workload_analysis/official_sample.json")
    ap.add_argument("--rate-scale", type=float, nargs="+", default=[1.0])
    ap.add_argument("--summary-out", type=int, default=900)
    ap.add_argument("--fp8-penalty", type=float, default=1.0)
    ap.add_argument("--kappa", type=float, nargs="+", default=[4.0])
    ap.add_argument("--t-max", type=float, nargs="+", default=[1.0])
    ap.add_argument("--policies", nargs="+", default=["stock", "hermes"])
    ap.add_argument("--kappa-max", type=float, default=None)
    ap.add_argument("--no-edf", action="store_true")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    cost = Cost(fp8_attn_penalty=a.fp8_penalty)
    results = []
    for rs in a.rate_scale:
        base_reqs = load_workload(a.workload, a.summary_out, rate_scale=rs)
        single = single_runs(base_reqs, cost)
        for pol in a.policies:
            for kappa in (a.kappa if pol != "stock" else [None]):
                for tmax in (a.t_max if pol != "stock" else [None]):
                    reqs = load_workload(a.workload, a.summary_out, rate_scale=rs)
                    s = Sim(reqs, cost, pol, kappa=kappa or 4.0, t_max=tmax or 1.0, kappa_max=a.kappa_max,
                            edf=not a.no_edf, single=single).run()
                    m, rows = s.metrics(single)
                    m.update({"rate_scale": rs, "policy": pol, "kappa": kappa, "t_max": tmax})
                    results.append({"summary": m, "rows": rows})
                    print(f"rate x{rs:<4} {pol:7s} kappa={kappa} tmax={tmax}: QPS {m['qps']:.4f}  makespan {m['makespan_s']:.0f}s  "
                          f"prefill {m['prefill_tokens']/1e6:.2f}M  maxTTFTx warm {m['max_ttft_x_warm']:.1f} cold {m['max_ttft_x_cold']:.2f}  "
                          f"maxTPOTx {m['max_tpot_x']:.1f} meanTPOTx {m['mean_tpot_x']:.2f}  viol(warm) {m['n_viol_warm']}")
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

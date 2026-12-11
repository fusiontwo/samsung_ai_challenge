#!/usr/bin/env python3
"""Step-level schedule model of one GPU serving a workload (MODEL; CPU only).

One engine step at a time (steps never overlap). A step carries every decoding request (one decode pass each, `phi`
tokens per pass on average) and up to `chunk` prompt tokens (budget 8,192 minus the decode rows; production chunks
are 7,616 tokens = 7 KV pages of 1,088 tokens). Prompt work is taken from the started prefills first (start order),
then from the waiting requests in deadline order (arrival + 10 x reference TTFT, EDF as the production controller).
Optional constraints:
  pool    KV pool in tokens (24 GiB plan): a request holds its computed prompt tokens and generated tokens; requests
          of the same group (book) share their common prefix once; a prompt chunk is taken only as far as free pool
          tokens allow (the production "kv-paced" / "kv-admission" waits)
  kappa   TPOT pacing: a prompt chunk is added to a step only if no decoding request's running mean TPOT would
          exceed kappa x its reference TPOT after the step (else the step is decode-only: the production banking)
A request whose prompt prefix is cached (hit > 0) may start only once its group has computed that prefix (prefix
defer). Step times come from a `stepper` (rates.Regime or rates.Current).
"""
from __future__ import annotations

import math


def chunk_pairs(n, ctx):
    return n * ctx + n * (n + 1) // 2


class Stepper:
    """Adapter: step time from the step's parts for a rates.Regime (per-operator roofline) or rates.Current (fit)."""

    def __init__(self, model, mixed_dec_cost=None, dec_pass_cost=1.0, pf_scale=1.0, attn_scale=1.0,
                 tok_saving_s=0.0, dec_only_scale=1.0):
        self.m = model
        self.mixed_dec_cost = mixed_dec_cost
        self.dec_pass_cost = dec_pass_cost      # relative cost of a decode pass that verifies phi > 1 tokens
        self.pf_scale, self.attn_scale, self.tok_saving = pf_scale, attn_scale, tok_saving_s
        self.dec_only_scale = dec_only_scale
        self._dcache = {}
        self.is_fit = hasattr(model, "fit")

    def __call__(self, parts, decs):
        """parts: [(take, ctx, finishes, n)], decs: [ctx of each decoding request]."""
        D = len(decs)
        dctx = sum(decs)
        if not parts:
            key = (D, int(dctx // 2000))
            t = self._dcache.get(key)
            if t is None:
                if self.is_fit:
                    t = self.m.step(0, 0, 0, 0, 0, 0, decode_only=True, D=D, dctx=dctx)
                else:
                    t = self.m.step(D, D, dctx + D, dctx + D, dctx, D, decode_only=True)
                self._dcache[key] = t
            return t * self.dec_pass_cost * self.dec_only_scale
        pf = sum(p[0] for p in parts)
        pp = sum(chunk_pairs(p[0], p[1]) for p in parts)
        if self.is_fit:
            f = self.m.fit
            t = (f["c_tok"] * self.pf_scale - self.tok_saving) * pf + f["c_pair"] * self.attn_scale * pp \
                + (self.mixed_dec_cost if self.mixed_dec_cost is not None else f["c_dec"]) * D * self.dec_pass_cost
            return t
        fin = [p for p in parts if p[2]]
        S = D + len(fin)
        Ps = dctx + D + sum(p[3] for p in fin)
        C = sum(p[1] for p in parts) + dctx
        t = self.m.step(pf + D, S, pp + dctx + D, Ps, C, len(parts) + D, pf_rows=pf)
        return t


def simulate(reqs, stepper, *, pool=None, kappa=None, phi=1.0, chunk=7616, budget=8192, page=1088,
             ttft_factor=10.0, ref_ttft=None, ref_tpot=None, tail_cut=False, max_steps=2_000_000):
    """reqs: dicts with arrival, n, hit, out, group (optional), ref_ttft / ref_tpot (optional).
    Returns makespan (first arrival -> last completion), per-request first / done, time by step class."""
    rs = []
    for i, r in enumerate(sorted(reqs, key=lambda r: r["arrival"])):
        rt = r.get("ref_ttft") or (ref_ttft(r["n"]) if ref_ttft else 0.0)
        rs.append({"i": i, "a": r["arrival"], "n": r["n"], "hit": r.get("hit", 0), "out": max(1, r["out"]),
                   "g": r.get("group", i), "dl": r["arrival"] + ttft_factor * rt, "ref_ttft": rt,
                   "ref_tpot": r.get("ref_tpot_line") or (ref_tpot(r["n"] + r["out"] / 2) if ref_tpot else None),
                   "comp": 0, "gen": 0.0, "first": None, "done": None, "start": None})
    t0 = rs[0]["a"]
    t = t0
    group_max = {}           # group -> longest prompt prefix ever computed (cached prefix exists)
    started, waiting_idx, done_n = [], 0, 0
    cls = {"prefill-carrying": 0.0, "decode-only, kv-wait": 0.0, "decode-only, pacing": 0.0,
           "decode-only, nothing waiting": 0.0, "idle (no arrival yet)": 0.0}
    steps = 0
    n = len(rs)
    pending = list(rs)
    last_first = None
    overflow = 0
    while done_n < n and steps < max_steps:
        steps += 1
        arrived = [r for r in pending if r["a"] <= t + 1e-9 and r["start"] is None]
        prefilling = [r for r in started if r["comp"] < r["n"]]
        decoding = [r for r in started if r["first"] is not None and r["done"] is None]
        if not arrived and not prefilling and not decoding:
            nxt = min(r["a"] for r in pending if r["start"] is None)
            cls["idle (no arrival yet)"] += nxt - t
            t = nxt
            continue
        D = len(decoding)
        decs = [r["n"] + int(r["gen"]) for r in decoding]
        # KV held
        free = math.inf
        if pool is not None:
            held, gmax = 0, {}
            for r in started:
                if r["done"] is not None:
                    continue
                held += max(r["comp"] - r["hit"], 0) + int(r["gen"]) if r["hit"] else int(r["gen"])
                gmax[r["g"]] = max(gmax.get(r["g"], 0), r["comp"] if not r["hit"] else r["hit"])
            held += sum(gmax.values())
            free = pool - held - D * phi
            if free < -page:
                overflow += 1
        cap = min(chunk, budget - D)
        parts, chosen = [], []
        kv_blocked = False
        cands = sorted(prefilling, key=lambda r: r["start"]) + sorted(arrived, key=lambda r: r["dl"])
        for r in cands:
            if cap <= 0:
                break
            if r["start"] is None and r["hit"] and group_max.get(r["g"], 0) < r["hit"]:
                continue                                       # prefix not computed yet: defer
            base = r["comp"] if r["start"] is not None else r["hit"]
            rem = r["n"] - base
            take = min(cap, rem)
            if free < take:
                take = int(max(free, 0) // page * page) if free < rem else int(free)
                kv_blocked = True
                if take <= 0:
                    continue
            parts.append((take, base, take == rem, r["n"]))
            chosen.append((r, take, base))
            cap -= take
            free -= take
        dt_pf = stepper(parts, decs) if parts else None
        paced = False
        if parts and kappa is not None and decoding:
            tend = t + dt_pf
            for r in decoding:
                if r["out"] <= 1 or r["ref_tpot"] is None:
                    continue
                if (tend - r["first"]) / max(r["gen"] + phi - 1, 1e-9) > kappa * r["ref_tpot"]:
                    paced = True
                    break
        if paced or not parts:
            if not decoding:
                # nothing can run (prefix deferred / KV full without decodes): wait for the next arrival
                nxt = [r["a"] for r in pending if r["start"] is None and r["a"] > t]
                if not nxt:
                    raise RuntimeError("schedule stuck: no decodes, no admissible prefill")
                cls["idle (no arrival yet)"] += min(nxt) - t
                t = min(nxt)
                continue
            dt = stepper([], decs)
            key = "decode-only, pacing" if paced else ("decode-only, kv-wait" if (kv_blocked or (arrived or prefilling))
                                                        else "decode-only, nothing waiting")
            cls[key] += dt
            t += dt
        else:
            dt = dt_pf
            cls["prefill-carrying"] += dt
            t += dt
            for r, take, base in chosen:
                if r["start"] is None:
                    r["start"] = t - dt
                    r["comp"] = base
                    started.append(r)
                    pending.remove(r)
                r["comp"] += take
                group_max[r["g"]] = max(group_max.get(r["g"], 0), r["comp"])
                if r["comp"] >= r["n"]:
                    r["first"] = t
                    r["gen"] = 1.0
                    last_first = t
                    if r["out"] <= 1:
                        r["done"] = t
                        done_n += 1
        for r in decoding:
            r["gen"] += phi
            if r["gen"] >= r["out"]:
                r["done"] = t
                done_n += 1
    makespan = t - t0
    tail = makespan - ((last_first or t) - t0)
    res = {"makespan_s": makespan, "qps": n / makespan, "steps": steps, "class_s": cls, "tail_s": tail,
           "kv_overflow_steps": overflow, "requests": []}
    if tail_cut:
        res["makespan_s"] = makespan - tail
        res["qps"] = n / res["makespan_s"]
    worst_ttft = worst_tpot = 0.0
    ok = 0
    for r in rs:
        ttft = r["first"] - r["a"]
        tpot = (r["done"] - r["first"]) / (r["out"] - 1) if r["out"] > 1 else 0.0
        rt = ttft / r["ref_ttft"] if r["ref_ttft"] else None
        rp = tpot / r["ref_tpot"] if (r["ref_tpot"] and r["out"] > 1) else None
        good = (rt is None or rt <= 10.0) and (rp is None or rp <= 10.0)
        ok += good
        worst_ttft = max(worst_ttft, rt or 0)
        worst_tpot = max(worst_tpot, rp or 0)
        res["requests"].append({"i": r["i"], "n": r["n"], "out": r["out"], "arrival": r["a"] - t0, "ttft": ttft,
                                "tpot": tpot, "ttft_ratio": rt, "tpot_ratio": rp, "slo_ok": good})
    res.update({"slo_ok": ok, "slo_all": ok == n, "worst_ttft_ratio": worst_ttft, "worst_tpot_ratio": worst_tpot})
    return res

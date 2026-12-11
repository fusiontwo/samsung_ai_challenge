"""Shared helpers of the failure-regression suite (tests/regression/, CPU only).

Every closed-loop test here drives the REAL controller code (`hermes.scheduler.slo_controller`, `prefix_defer`) through
`benchmarks/sim/ctrl_sim.py` with the options of the config the image runs (`configs/production/submission.yaml`), on
synthetic documents that are generated here: lengths, counts, orders and seeds are drawn from a seeded RNG, the ids are
arbitrary and nothing refers to a document of the public sample. Results of the simulator are a MODEL of the A100, never
a measurement: the tests assert orderings and invariants (who started first, how many tokens were recomputed, whether a
mean stays under a bound), not A100 numbers.
"""
from __future__ import annotations

import pathlib
import random
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "benchmarks/sim"), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ctrl_sim as cs  # noqa: E402

PROD_CONFIG = ROOT / "configs/production/submission.yaml"
# The reference the controller is anchored to (S12): measured cold TPOT line of the uncapped BF16 baseline and a cold
# TTFT 1.08x our own cold prefill (low end of the measured 1.08-1.12).
MEASURED_REF = dict(ref_dec0=0.01186, ref_dec_ctx=0.01986, ref_prefill_ratio=1.08)
SYS = 120                    # tokens around a document (template)


def prod_policy(**overrides) -> dict:
    """Scheduler options of the production config, as the launcher exports them (+ overrides for counterfactuals)."""
    pol = cs.policy_from_config(PROD_CONFIG)
    pol.update(overrides)
    return pol


def sim_cfg(**kw) -> "cs.SimConfig":
    return cs.SimConfig(**{**MEASURED_REF, **kw})


def doc_lengths(rng: random.Random, n: int, lo: int = 45_000, hi: int = 205_000) -> list[int]:
    """n distinct synthetic document lengths (tokens)."""
    out = set()
    while len(out) < n:
        out.add(rng.randrange(lo, hi))
    return sorted(out, key=lambda _: rng.random())


def family(rng: random.Random, book: int, tokens: int, arrival: float = 0.0, n_sum: int = 1, n_next: int = 3,
           n_blank: int = 2, gap: float = 0.0) -> list[tuple]:
    """Rows (arrival, book, kind, prompt, shared, out, max_tokens) of one document's requests, summary first; `gap`
    seconds between consecutive requests of the family."""
    shared = tokens + SYS
    rows = []
    for i, kind in enumerate(["sum"] * n_sum + ["next"] * n_next + ["blank"] * n_blank):
        if kind == "sum":
            prompt, out, mx = shared + rng.randint(20, 60), rng.randint(600, 1200), 1200
        elif kind == "next":
            prompt, out, mx = shared + rng.randint(150, 400), rng.randint(9, 60), 128
        else:
            prompt, out, mx = shared + rng.randint(80, 200), rng.randint(2, 8), 128
        rows.append((arrival + i * gap, book, kind, prompt, shared, out, mx))
    return rows


def specs(rows) -> list:
    """Spec list in the order of `rows` (the order requests reach the frontend) with stable ids '<kind>/<book>/<i>'."""
    seen, out = {}, []
    for a, b, kind, p, s, o, m in rows:
        i = seen[(b, kind)] = seen.get((b, kind), -1) + 1
        out.append(cs.Spec(f"{kind}/{b}/{i}", b, kind, a, p, s, min(o, m), m))
    return out


def burst(seed: int, n_docs: int = 8, lo: int = 45_000, hi: int = 205_000, first: str | None = None, **fam) -> list:
    """All requests of n_docs synthetic documents at t = 0, document-major. first='longest' / 'shortest' puts that
    document at the head of the send order (the one whose requests the frontend finishes first)."""
    rng = random.Random(f"regress:burst:{seed}")
    lens = doc_lengths(rng, n_docs, lo, hi)
    if first == "longest":
        lens.sort(key=lambda t: -t)
        lens[1:] = sorted(lens[1:], key=lambda _: rng.random())
    elif first == "shortest":
        lens.sort()
        lens[1:] = sorted(lens[1:], key=lambda _: rng.random())
    rows = []
    for i, t in enumerate(lens):
        rows += family(rng, 9000 + 7 * i + seed, t, **fam)
    return specs(rows)


def no_reuse(seed: int, n: int, rate: float, lo: int = 45_000, hi: int = 205_000, every_sum: int = 6) -> list:
    """n requests, each on its own document (no prefix reuse), Poisson arrivals at `rate` req/s."""
    rng = random.Random(f"regress:no-reuse:{seed}")
    t, rows = 0.0, []
    for i, tokens in enumerate(doc_lengths(rng, n, lo, hi)):
        t += rng.expovariate(rate)
        kinds = dict(n_sum=1, n_next=0, n_blank=0) if i % every_sum == 0 else \
            dict(n_sum=0, n_next=1, n_blank=0) if i % 2 else dict(n_sum=0, n_next=0, n_blank=1)
        rows += family(rng, 7000 + 3 * i + seed, tokens, arrival=t, **kinds)
    return specs(rows)


def staggered(seed: int, n_docs: int = 6, lo: int = 60_000, hi: int = 200_000) -> list:
    """Families whose follow-ups arrive spread over 0.05-2x their producer's cold prefill (some while the prefix is in
    flight, some after), documents 0.3-1.5 prefills apart: arrivals interleave with prefills and decodes."""
    rng = random.Random(f"regress:stagger:{seed}")
    rows, t = [], 0.0
    for i, tokens in enumerate(doc_lengths(rng, n_docs, lo, hi)):
        pf = cs.alone_prefill(cs.TrueCost(), 0, tokens)
        for j, row in enumerate(family(rng, 3000 + 7 * i + seed, tokens, arrival=t)):
            rows.append((t + (0.0 if j == 0 else rng.uniform(0.05, 2.0) * pf),) + row[1:])
        t += rng.uniform(0.3, 1.5) * pf
    return specs(sorted(rows, key=lambda r: r[0]))


def revisit(seed: int, n_docs: int = 8, rate: float = 0.1, lo: int = 120_000, hi: int = 205_000) -> list:
    """Returning documents: the requests of n_docs long documents interleaved round-robin (document 1, 2, ..., n,
    then 1, 2, ... again), Poisson arrivals at `rate` req/s, so every document comes back after its KV may have been
    evicted to the host tier."""
    rng = random.Random(f"regress:revisit:{seed}")
    fams = [family(rng, 5000 + 11 * i + seed, tokens) for i, tokens in enumerate(doc_lengths(rng, n_docs, lo, hi))]
    t, rows = 0.0, []
    for row in (f[i] for i in range(max(map(len, fams))) for f in fams if i < len(f)):
        t += rng.expovariate(rate)
        rows.append((t,) + row[1:])
    return specs(rows)


def run(spec_list, policy: dict | None = None, seed: int = 0, cfg=None, cost=None, **overrides):
    """One closed-loop run of the real controller -> (result dict, Sim). policy None = production."""
    pol = dict(prod_policy() if policy is None else policy)
    pol.update(overrides)
    sim = cs.Sim(spec_list, pol, cost or cs.TrueCost(), cfg or sim_cfg(), seed, "regress", "prod").run()
    return sim.result(), sim


def first_prefill_book(sim) -> int:
    """Document of the first request the engine committed GPU time to."""
    out = sim.steps[0]
    return out.plan[0][0].book


def start_time(sim, rid: str) -> float:
    """Start of the first executed step that carried request rid."""
    r = next(x for x in sim.reqs if x.request_id == rid)
    return sim.steps[r.first_step].t_start


def by_id(sim) -> dict:
    return {r.request_id: r for r in sim.reqs}


def leaders(sim) -> dict:
    """book -> the request of that document that the engine started first."""
    out = {}
    for r in sorted(sim.reqs, key=lambda r: (r.first_step, r.request_id)):
        out.setdefault(r.book, r)
    return out


def visible_before(sim, t: float) -> list:
    """Requests the scheduler could see at time t (frontend done)."""
    return [r for r in sim.reqs if r.ready_at <= t]


def in_frontend_at(sim, t: float) -> list:
    """Requests that had arrived at time t and were still being tokenized (not yet visible to the engine)."""
    return [r for r in sim.reqs if r.arrival_time <= t < r.ready_at]


# ---------------------------------------------------------------------------------------------------------------
# frontend / GPU variants
# ---------------------------------------------------------------------------------------------------------------
def gap_cfg(gap: float, **kw) -> "cs.SimConfig":
    """One tokenizer worker, fixed cost: request i of the send order becomes visible to the engine (i + 1) x gap s
    after the burst was sent. Isolates the one property S14 depends on: the spacing of the visibility times."""
    return sim_cfg(fe_fixed=gap, fe_tok=0.0, fe_workers=1, **kw)


def slowed(factor: float) -> "cs.TrueCost":
    """The simulated GPU `factor` x slower than the controller's prior in every step-cost term."""
    base = cs.TrueCost()
    return cs.dataclasses.replace(base, **{k: getattr(base, k) * factor
                                           for k in ("dec0", "dec_row", "dec_ctx", "pf_fixed", "pf_ctx", "pf_tok",
                                                     "pf_attn")})


# ---------------------------------------------------------------------------------------------------------------
# what a run did
# ---------------------------------------------------------------------------------------------------------------
def families(sim) -> dict:
    """book -> its requests."""
    out: dict = {}
    for r in sim.reqs:
        out.setdefault(r.book, []).append(r)
    return out


def computed_prefill_tokens(sim) -> int:
    """Prompt tokens the GPU computed (every prefill chunk of every executed step)."""
    return sum(n for s in sim.steps for _, n in s.pieces)


def needed_prefill_tokens(sim) -> int:
    """Prompt tokens a run without any repeated work computes: each document's shared prefix up to its last whole KV
    page once, plus every request's own remainder behind it."""
    tot = 0
    for rs in families(sim).values():
        j = rs[0].spec.shared // cs.BLOCK * cs.BLOCK
        tot += j + sum(r.num_prompt_tokens - j for r in rs)
    return tot


def sampled_steps(sim) -> dict:
    """request id -> indices of the executed steps whose sampled row reached the request (its tokens, in order)."""
    out: dict = {}
    for s in sim.steps:
        for r, epoch in s.sampled:
            if epoch == r.epoch:
                out.setdefault(r.request_id, []).append(s.index)
    return out


def tiny_tails(sim, tiny: int = 8):
    """(request, step indices strictly after its first token up to its last) of every answer of 2..tiny tokens."""
    idx = sampled_steps(sim)
    for r in sim.reqs:
        if 2 <= r.out <= tiny:
            st = idx[r.request_id]
            yield r, range(st[0] + 1, st[-1] + 1)


def worst_stop_tpot(res) -> float:
    """Largest running-mean TPOT over all stopping points beyond the tiny range, in units of the R1 reference TPOT
    of the request (what the mean-TPOT bound kappa_max x reference must hold: the EOS position is the model's)."""
    return res["slo"]["R1"]["worst_stop_tpot"]

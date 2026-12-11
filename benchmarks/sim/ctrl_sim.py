#!/usr/bin/env python3
"""Closed-loop simulator with the REAL SLO controller in the loop (MODEL, not a measurement).

Why: the S7 options of `hermes.scheduler.slo_controller` (kappa law, step cap, sprint guard, ready-first, banking) have
no A100 measurement and GPU time is scarce. `hard_sim.py` / `a100_sim.py` re-implement the policies in a few lines, so
they cannot tell whether the shipped controller code does what its design says. Here every scheduling decision is
taken by the real functions: `slo_controller.install()` and `prefix_defer.install()` wrap a model of the vLLM
scheduler exactly as they wrap the real one (EDF reorder -> plan_step -> sibling_step -> overcommit pacing -> stock
schedule -> pending bookkeeping; update hook -> step-time observation, first-token times), and only the things the
controller cannot own are modelled:

  * StockScheduler   vLLM v0.34 `Scheduler.schedule()` / `update_from_output()` as far as the wrappers touch it:
                     running requests first, block-aligned prefill chunks (7 x 1,088 = 7,616 tokens of the 8,192
                     budget; a chunk ends at the last block boundary, then the tail), long-prefill threshold, per-step
                     gate, whole-prompt admission, head-of-line break, cache-aware reorder, preemption of running[-1],
                     async scheduling with output placeholders (a decode is scheduled again before its token is known).
  * engine pipeline  vLLM's batch queue: step k+1 is scheduled when step k starts on the GPU (depth 2; depth 1 =
                     synchronous). A request that arrives during step k is first scheduled in step k+2. Tokens are
                     delivered when the main thread processes the step output (after the launch of the next step).
                     A zero-token scheduler output (S9 late binding, HERMES_SLO_DEFER_S) executes nothing: it takes a
                     queue slot and resolves at once, the engine blocks on the step in flight and plans again, so step
                     k+1 is planned when step k is done (the arrival waits for the rest of step k only) and the GPU
                     idles for the plan (`TrueCost.plan_s`, assumed) plus the engine's 1 ms sleep after every deferred
                     step. The launch of step k+1 is assumed to cost no GPU time of its own (kernels execute as they
                     are issued); if part of it is CPU-only work, raise --plan-ms to see the price.
  * TrueCost         step time of the simulated GPU, from the A100 80GB PCIe measurements of 2026-12-10, deliberately
                     NOT the controller's StepModel form (the controller has to learn it online, as on the pod).
  * FakeKVM          page pool with prefix families: a book's pages are shared by its requests, idle books count as
                     free and are evicted LRU, host tier restore, junction pins; the real `overcommit_credit`,
                     `pace_prefill`, `sibling_reserve` and `install_overcommit` run against it.
  * references       per request, same cost model: R1 cold single run, R2 warm single run (prefix resident), with
                     reference-speed knobs; client-side TTFT / TPOT definitions of the official client.

Everything printed is a MODEL. Use it to screen policies and find failure modes before GPU time is spent; never quote
it as an A100 result. Fitted constants and simplifications: see `TrueCost`, `SimConfig` and `--calibrate`.

Scenarios: T1..T9 (the validation suite's shapes, synthetic books except T1 / T2 = the public sample), P / PN (Poisson,
sample-like mix / no prefix reuse), SUM / OS / ILV (the loadgen traces of the pod queue q26: the sample's summaries
alone, the sample in its order, round-robin over the books; seed 0 = loadgen's default seed). Policies: v130, v131,
v132 (S8 margin parity), v132d (+ S9 late binding) and the v132 arms; 'NAME+OPTION=VALUE' for anything else.

usage:
  ctrl_sim.py --scenario T1 --policy v131 [--rate R] [--set KAPPA=3.0 ...] [--seeds 3] [--json out.json] [--md]
  ctrl_sim.py --matrix [--scenarios T1 T2 P@0.2 PN@0.4 ...] [--policies v130 v131] [--seeds 3] [--json out.json]
  ctrl_sim.py --matrix --decision  # the pod queue's scenarios x v130 / v131 / v132 and its arms (S8, S9)
  ctrl_sim.py --calibrate          # v130 on the measured W03 / official-sample requests against the A100 runs
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import copy
import csv
import dataclasses
import enum
import heapq
import json
import math
import os
import pathlib
import random
import re
import statistics
import sys
import time as _real_time
import types

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "src"), str(pathlib.Path(__file__).resolve().parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hermes.scheduler import prefix_defer  # noqa: E402
from hermes.scheduler import slo_controller as slo  # noqa: E402

import hard_sim  # noqa: E402

LABEL = "MODEL (ctrl_sim: real controller code, simulated A100 80GB PCIe costs) - not a measurement"
BLOCK = 1088                 # page size in tokens (vLLM 0.34 align mode, int8 KV)
MAX_LEN = 262_144
CHUNK = 8192                 # max_num_batched_tokens; aligned chunks are 7 pages = 7,616 tokens
POOL_TOKENS = 290_799        # KV pool of v1.3.0 under the 24 GiB cap (server.log: "GPU KV cache size: 290,799 tokens")
REQ_EXTRA = 2                # state pages of a running request (what SIB_EXTRA assumes)
BOOK_EXTRA = 3               # checkpoint pages of a cached prefix (A100 log: hit 143,616 tokens = 132 pages, pinned 135)
TINY_TOKENS = 6              # answers whose TPOT is set by SSE chunk bundling, not by speed
REF_MULTS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
EMPTY_STEP_S = 0.001         # vLLM's engine loop sleeps 1 ms after an iteration that executed nothing


# ----------------------------------------------------------------------------------------------------------------
# True GPU cost (the controller never sees these constants, only step times)
# ----------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class TrueCost:
    """Step time on the A100 80GB PCIe pod (2026-12-10, v1.3.0 source build). Every constant is fitted or quoted:

    decode-only   dec0 + dec_row * rows + dec_ctx * C[Mtok]. Logged online fits: w03-exact-r3 (0.01362, 0.00042,
                  0.01009), official-exact (0.01215, 0.00046, 0.01576); measured p50 14.4 ms (sample, 1 row) and
                  15.6-15.8 ms (W03, 1-2 rows). Values here sit between the two fits: 14.3 ms at 71K, 16.1 ms at 208K.
    with prefill  pf_fixed + pf_ctx * (cached context of each prefilling request) + pf_tok * tokens + pf_attn *
                  sum n*(start + n/2) [Gtok^2] + dec_ctx * C. pf_fixed / pf_ctx: 20 ms + 0.25 ms per 1,000 tokens of
                  cached context (I-19 measurement). pf_tok / pf_attn follow from the chunk regression of
                  docs/research/bubble_1210 11.2: a 7,616-token chunk = 0.588 s + 0.516 s per 100K tokens of context.
                  The per-request context term is not a feature of the controller's StepModel: small steps are
                  under-predicted until the fit absorbs it, as on the pod.
    launch_frac   share of a prefill-carrying step spent in the synchronous launch on the engine thread (11.2:
                  10.3-11.8 s moved in 89-95 steps of 154 s). It delays the processing of the previous step's output,
                  not the GPU: the kernels run behind the launch (full-chunk steps are 98% GPU-busy, 11.2 item 4).
    plan_s        ASSUMED, not measured on the A100: engine-thread time between the start of schedule() and the first
                  kernel of the step (plan + input preparation; EXP-066 on the dev GPU: schedule() itself reaches 5 ms
                  in 2 of 495 calls). Hidden while another step runs on the GPU; paid as idle GPU time by every step
                  that is planned with nothing in flight (synchronous engine, S9 late binding, first step after idle).
    noise         relative sd of a step (chunk residual sd 36-50 ms on 0.6-1.6 s; decode p95 / p50 1.04-1.06).
    stall_*       optional: a step takes stall_s longer with probability stall_p (host hiccup, JIT, GC). Off.
    """
    dec0: float = 0.0130
    dec_row: float = 0.00044
    dec_ctx: float = 0.0126
    pf_fixed: float = 0.020
    pf_ctx: float = 0.25e-6
    pf_tok: float = 72.1e-6
    pf_attn: float = 0.645
    launch_frac: float = 0.14
    plan_s: float = 0.003
    noise: float = 0.03
    stall_p: float = 0.0
    stall_s: float = 0.25

    def decode(self, rows: int, c_mtok: float) -> float:
        return self.dec0 + self.dec_row * rows + self.dec_ctx * c_mtok

    def step(self, pieces, rows: int = 0, c_mtok: float = 0.0) -> float:
        """pieces: (start, n) of every prefill chunk in the step; rows / c_mtok: decode rows and their context."""
        if not pieces:
            return self.decode(rows, c_mtok) if rows else 0.0
        t = self.pf_fixed + self.dec_ctx * c_mtok + self.pf_tok * rows
        for start, n in pieces:
            t += self.pf_ctx * start + self.pf_tok * n + self.pf_attn * n * (start + n / 2.0) / 1e9
        return max(t, self.decode(rows, c_mtok))


def aligned_chunk(c: int, n: int, target: int) -> int:
    """vLLM's block-aligned split (hybrid models, cache mode 'align'): a chunk that stays below the last page
    boundary of the sequence is floored to whole pages; one that crosses it stops there (the state is cached), and
    only the tail behind it has a free length."""
    last_cache = target - target % BLOCK
    if c + n < last_cache:
        return n // BLOCK * BLOCK
    if c < last_cache < c + n:
        return last_cache - c
    return n


def alone_prefill(cost: TrueCost, start: int, prompt: int) -> float:
    """Noise-free time to compute prompt tokens [start, prompt) alone with stock chunks (no decode running)."""
    t, c = 0.0, start
    while c < prompt:
        n = aligned_chunk(c, min(prompt - c, CHUNK), prompt)
        t += cost.step([(c, n)])
        c += n
    return t


# ----------------------------------------------------------------------------------------------------------------
# Workloads
# ----------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Spec:
    rid: str
    book: int
    kind: str          # sum | next | blank
    arrival: float
    prompt: int
    shared: int        # tokens shared by the requests of the book (system prompt + book)
    out: int           # output tokens the request produces (EOS position; the controller only knows max_tokens)
    max_tokens: int


SYS = hard_sim.SYS_TOKENS
SUM_OUT, NEXT_OUT, BLANK_OUT = (700, 1200), (11, 60), (4, 6)   # measured v1.3.0 outputs: 689-1200 / 11-59 / 4-7


def _lens():
    return hard_sim.book_lengths()


def _item(rng, kind, shared):
    """(kind, prompt, out, max_tokens) of one request of a book. Suffix lengths as in the official sample (summary
    instruction ~30 tokens, blank ~100-200, next sentence ~200-400)."""
    if kind == "sum":
        return kind, shared + rng.randint(20, 60), rng.randint(*SUM_OUT), 1200
    if kind == "next":
        return kind, shared + rng.randint(150, 400), rng.randint(*NEXT_OUT), 128
    return kind, shared + rng.randint(80, 200), rng.randint(*BLANK_OUT), 128


def _family(rng, tokens, n_sum=1, n_next=3, n_blank=2):
    shared = tokens + SYS
    return shared, [_item(rng, k, shared) for k in ["sum"] * n_sum + ["next"] * n_next + ["blank"] * n_blank]


def _specs(rows):
    """rows: (arrival, book, kind, prompt, shared, out, max_tokens) -> Spec list in arrival order with stable ids."""
    out, seen = [], collections.Counter()
    for a, b, kind, p, s, o, m in sorted(rows, key=lambda x: x[0]):
        out.append(Spec(f"{kind}/{b}/{seen[(b, kind)]}", b, kind, a, p, s, min(o, m), m))
        seen[(b, kind)] += 1
    return out


def _pick(rng, n, lo=0, hi=10**9):
    lens = _lens()
    pool = sorted(b for b, t in lens.items() if lo <= t <= hi)
    if n > len(pool):
        raise ValueError(f"only {len(pool)} books with {lo} <= tokens <= {hi}, {n} requested")
    return [(b, lens[b]) for b in rng.sample(pool, n)]


def _poisson(rng, rows, rate):
    """Assign Poisson arrivals (rate req/s; rate <= 0 = everything at t = 0) to rows in their given order."""
    t, out = 0.0, []
    for b, kind, p, s, o, m in rows:
        if rate > 0:
            t += rng.expovariate(rate)
        out.append((t, b, kind, p, s, o, m))
    return out


_KIND = {"en_sum": "sum", "en_sum_next": "next", "en_sum_blank": "blank"}


def official_requests():
    """The 60 requests of the public sample: prompt lengths, shared prefixes and the seeded Poisson offsets (0.1 rps,
    seed 20261201) from results/workload_analysis/official_sample.json."""
    d = json.loads((ROOT / "results/workload_analysis/official_sample.json").read_text())
    shared = {int(k): v["shared_prefix"] for k, v in d["summary"]["per_book"].items()}
    return [(r["offset_s"], r["ref"], _KIND[r["kind"]], r["input_tokens"], shared[r["ref"]], r["max_tokens"])
            for r in d["requests"]]


def _out(rng, kind):
    return rng.randint(*{"sum": SUM_OUT, "next": NEXT_OUT, "blank": BLANK_OUT}[kind])


def scen_t1(rng, rate=None, **kw):
    """T1 official sample: book-major, 6 per book, official arrival offsets (scaled if a rate is given)."""
    scale = 1.0 if not rate else 0.1 / rate
    return _specs([(a * scale, b, k, p, s, _out(rng, k), m) for a, b, k, p, s, m in official_requests()])


def scen_t2(rng, **kw):
    """T2 = W03: the 60 sample requests in one burst at t = 0."""
    return _specs([(0.0, b, k, p, s, _out(rng, k), m) for a, b, k, p, s, m in official_requests()])


LOADGEN_SEED = 777           # default --seed of benchmarks/stress/loadgen.py


def _loadgen(rng, rate, seed, kinds=None, order="official"):
    """The sample's tasks sent as benchmarks/stress/loadgen.py sends them (`--tasks official-sample --arrival poisson
    --rate R [--kinds K] [--order interleave]`): the same send order and, for seed 0, the same arrival offsets
    (loadgen draws its exponential gaps from Random("<seed>:arrival"), default seed 777; sim seed s uses 777 + s).
    These are the scenarios of the pod queue scripts/runpod/q26_slo_s8.sh."""
    tasks = [t for t in official_requests() if kinds is None or t[2] in kinds]
    if order == "interleave":                              # loadgen.sequence: round-robin across books
        by = collections.defaultdict(list)
        for t in tasks:
            by[t[1]].append(t)
        tasks = [t for grp in zip(*by.values()) for t in grp]
    gaps = random.Random(f"{LOADGEN_SEED + seed}:arrival")
    t, rows = 0.0, []
    for _, b, k, p, s, m in tasks:
        t += gaps.expovariate(rate)
        rows.append((t, b, k, p, s, _out(rng, k), m))
    return _specs(rows)


def scen_sum(rng, rate=None, seed=0, **kw):
    """SUM: the sample's 10 summaries alone (one per book: no prefix reuse, answers up to 1,200 tokens), Poisson at
    `rate` (default 0.05). Pod queue: sum005-*."""
    return _loadgen(rng, rate or 0.05, seed, kinds=("sum",))


def scen_os(rng, rate=None, seed=0, **kw):
    """OS: the 60 sample requests in the sample's (book-major) order, Poisson at `rate` (default 0.2). Pod: p02-*."""
    return _loadgen(rng, rate or 0.2, seed)


def scen_ilv(rng, rate=None, seed=0, **kw):
    """ILV: the 60 sample requests round-robin over the 10 books (request i of every book in turn), Poisson at
    `rate` (default 0.1): every book returns nine requests later. Pod: ilv-* (loadgen t5-interleave)."""
    return _loadgen(rng, rate or 0.1, seed, order="interleave")


def scen_t3(rng, rate=None, n_books=10, fracs=(0.1, 0.5, 0.9, 1.3, 2.5), cost=None, **kw):
    """T3 staggered siblings: the summary of a book arrives first, its 5 follow-ups at fracs x the book's own cold
    prefill time later (three while the prefix is in flight, two after). Books 1.5 prefill times apart, or 6 / rate."""
    cost = cost or TrueCost()
    rows, t = [], 0.0
    for b, tokens in _pick(rng, n_books):
        shared, items = _family(rng, tokens)
        pf = alone_prefill(cost, 0, shared)
        rows.append((t, b, items[0][0], items[0][1], shared, items[0][2], items[0][3]))
        for f, it in zip(fracs, items[1:]):
            rows.append((t + f * pf, b, it[0], it[1], shared, it[2], it[3]))
        t += 6.0 / rate if rate else 1.5 * pf
    return _specs(rows)


def scen_t4(rng, n_books=10, cost=None, **kw):
    """T4 warm suffix during cold prefill: while book k is in its cold prefill, the 5 follow-ups of book k-1 (prefix
    resident) arrive spread over that prefill. Books <= 130K tokens so that two prefixes fit the pool."""
    cost = cost or TrueCost()
    rows, t, prev = [], 0.0, None
    for b, tokens in _pick(rng, n_books, hi=130_000):
        shared, items = _family(rng, tokens)
        pf = alone_prefill(cost, 0, shared)
        rows.append((t, b, items[0][0], items[0][1], shared, items[0][2], items[0][3]))
        if prev is not None:
            pb, ps, pitems = prev
            for i, it in enumerate(pitems):
                rows.append((t + pf * (i + 0.5) / len(pitems), pb, it[0], it[1], ps, it[2], it[3]))
        prev = (b, shared, items[1:])
        t += 1.5 * pf + 3.0
    pb, ps, pitems = prev
    for i, it in enumerate(pitems):                       # the last book's follow-ups: plain warm requests
        rows.append((t + 2.0 * i, pb, it[0], it[1], ps, it[2], it[3]))
    return _specs(rows)


def scen_t5(rng, rate=None, **kw):
    """T5 short / long interference: 3 small books (all fit the pool), 3 summaries each (one at t = 0, two later), and
    51 short answers arriving at `rate` (default 2 / s) while the summaries decode."""
    rate = rate or 2.0
    books = _pick(rng, 3, hi=80_000)
    fam = {b: tokens + SYS for b, tokens in books}
    rows = []
    for b, s in fam.items():
        it = _item(rng, "sum", s)
        rows.append((0.0, b, it[0], it[1], s, it[2], it[3]))
    t, shorts = 8.0, []
    for i in range(51):
        t += rng.expovariate(rate)
        b = books[i % 3][0]
        it = _item(rng, "next" if i % 2 else "blank", fam[b])
        shorts.append((t, b, it[0], it[1], fam[b], it[2], it[3]))
    for b, s in fam.items():
        for _ in range(2):
            it = _item(rng, "sum", s)
            rows.append((rng.uniform(8.0, t), b, it[0], it[1], s, it[2], it[3]))
    return _specs(rows + shorts)


def _sample_like(rng, n_books, **pick):
    rows = []
    for b, tokens in _pick(rng, n_books, **pick):
        shared, items = _family(rng, tokens)
        rows += [(b, it[0], it[1], shared, it[2], it[3]) for it in items]
    return rows


def scen_p(rng, rate=None, n_books=10, **kw):
    """P sample-like mix: n_books random books x 6 requests, book-major, Poisson at `rate` (default 0.1)."""
    return _specs(_poisson(rng, _sample_like(rng, n_books), rate if rate is not None else 0.1))


def scen_t6(rng, rate=None, **kw):
    """T6 mixed arrival: Poisson stream of 7 books x 6 (default 0.1 rps) plus 3 bursts, each one more book's six
    requests at the same instant."""
    rows = _poisson(rng, _sample_like(rng, 10)[:42], rate if rate is not None else 0.1)
    span = rows[-1][0]
    used = {r[1] for r in rows}
    extra = [bt for bt in _pick(rng, 13) if bt[0] not in used][:3]
    for b, tokens in extra:
        shared, items = _family(rng, tokens)
        t = rng.uniform(0.1 * span, 0.9 * span)
        rows += [(t, b, it[0], it[1], shared, it[2], it[3]) for it in items]
    return _specs(rows)


def scen_t7(rng, rate=None, n_books=10, **kw):
    """T7 cache pressure: 10 books >= 120K tokens (the pool holds two), revisit order (request i of every book in
    turn), Poisson at `rate` (default 0.1)."""
    fams = []
    for b, tokens in _pick(rng, n_books, lo=120_000):
        shared, items = _family(rng, tokens)
        fams.append([(b, it[0], it[1], shared, it[2], it[3]) for it in items])
    rows = [f[i] for i in range(6) for f in fams]
    return _specs(_poisson(rng, rows, rate if rate is not None else 0.1))


def scen_pn(rng, rate=None, n=60, kinds="mix", **kw):
    """PN / T8 no prefix reuse: every request a different book; one summary per five short answers (kinds = 'sum':
    summaries only), Poisson at `rate` (default 0.05)."""
    rows = []
    for i, (b, tokens) in enumerate(_pick(rng, n)):
        kind = "sum" if (kinds == "sum" or i % 6 == 0) else ("next" if i % 2 else "blank")
        it = _item(rng, kind, tokens + SYS)
        rows.append((b, it[0], it[1], tokens + SYS, it[2], it[3]))
    return _specs(_poisson(rng, rows, rate if rate is not None else 0.05))


def scen_t9(rng, rate=None, **kw):
    """T9 high reuse: 4 books x (1 summary + 8 next + 8 blank), book-major, Poisson at `rate` (default 0.3)."""
    rows = []
    for b, tokens in _pick(rng, 4):
        shared, items = _family(rng, tokens, 1, 8, 8)
        rows += [(b, it[0], it[1], shared, it[2], it[3]) for it in items]
    return _specs(_poisson(rng, rows, rate if rate is not None else 0.3))


SCENARIOS = {
    "T1": scen_t1, "T2": scen_t2, "T3": scen_t3, "T4": scen_t4, "T5": scen_t5, "T6": scen_t6, "T7": scen_t7,
    "T8": scen_pn, "T8S": lambda rng, **kw: scen_pn(rng, kinds="sum", **kw), "T9": scen_t9, "P": scen_p, "PN": scen_pn,
    "SUM": scen_sum, "OS": scen_os, "ILV": scen_ilv,
}
SWEEP_RATES = (0.025, 0.04, 0.05, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8)


def build_scenario(name: str, seed: int = 0, rate: float | None = None, cost: TrueCost | None = None):
    """name: T1..T9, T8S, P, PN, SUM, OS, ILV, optionally 'NAME@rate' (e.g. 'P@0.2'). Deterministic by (name, seed,
    rate)."""
    base, _, r = name.partition("@")
    if r:
        rate = float(r)
    if base not in SCENARIOS:
        raise KeyError(f"unknown scenario {base!r}; known: {', '.join(SCENARIOS)}")
    return SCENARIOS[base](random.Random(f"{base}:{seed}:workload"), rate=rate, cost=cost, seed=seed)


# ----------------------------------------------------------------------------------------------------------------
# Policies = module attributes of slo_controller (+ three switches of the surrounding features)
# ----------------------------------------------------------------------------------------------------------------
SPECIAL = ("SLO", "PREFIX_DEFER", "PREFIX_PIN")
_V130 = dict(
    SLO=True, PREFIX_DEFER=True, PREFIX_PIN=True,
    KAPPA=9.0, KAPPA_MAX=9.5, SPRINT_N=128, SPRINT_T=2.5, BANK=True, OVERCOMMIT=True, OC_PACE_IDLE=True,
    SIB_RESERVE=True, EDF_FACTOR=10.0, TTFT_TARGET=6.0,
    REF_STEP_RATIO=1.0, READY_FIRST=False, T_MAX_S=0.0, SPRINT_GUARD=False, KAPPA_EMERG=0.0,
    KAPPA_PARITY=False, DEFER_S=0.0)
_V131 = dict(_V130, REF_STEP_RATIO=0.85, KAPPA=3.5, KAPPA_MAX=6.5, READY_FIRST=True, T_MAX_S=1.0, TTFT_TARGET=4.0,
             EDF_FACTOR=7.0, SPRINT_GUARD=True)
_V132_RC4 = dict(_V131, KAPPA=3.0, KAPPA_MAX=6.0, KAPPA_PARITY=True)       # S7 + S8, as baked into hermes:v1.3.2-rc4
# + deadline factor 10 (v1.3.0's), S10 (robust decode reference, sprint guard with the following step), S11 (overload order)
_V132_RC6 = dict(_V132_RC4, EDF_FACTOR=10.0, DEC_REF_Q=0.25, SPRINT_GUARD_NEXT=True, EDF_SHED=True)
# + S12: both limits anchored to the measured cold reference per request (official definition, 2026-12-10 21:30 KST)
_V132_RC8 = dict(_V132_RC6, REF_DEC0=0.01186, REF_DEC_CTX=0.01986, OWN_CAL0=0.01344, OWN_CAL_CTX=0.0126,
                 REF_PF_RATIO=1.08)                                           # as baked into hermes:v1.3.2-rc8
# + S13 (2026-12-11): slack of the overload order, step cap 1.5 s
_V132 = dict(_V132_RC8, T_MAX_S=1.5, SHED_SLACK=0.03)
POLICIES = {
    # configs/production/submission.yaml (= configs/candidates/release_v130.yaml)
    "v130": _V130,
    # configs/candidates/release_v131.yaml: v130 + S7 margin keeping
    "v131": _V131,
    # configs/candidates/release_v132.yaml: v131 + S8 margin parity (kappa = clamp(projected TTFT ratio, 3, 6))
    "v132": _V132,
    # the arms of configs/experiments/a100/exp_v132_*.yaml
    "v132d": dict(_V132, DEFER_S=0.1),                    # exp_v132_defer: + S9 late binding
    "v132-t075": dict(_V132, T_MAX_S=0.75),               # exp_v132_t075
    "v132-t050": dict(_V132, T_MAX_S=0.5),                # exp_v132_t050
    "v132-k55": dict(_V132, KAPPA_MAX=5.5),               # exp_v132_k55
    "v132-nopar": dict(_V132, KAPPA_PARITY=False),        # exp_v132_nopar: S7 pressure law between 3.0 and 6.0
    "v132-k6fix": dict(_V132, KAPPA=6.0, KAPPA_PARITY=False),   # no config file: kappa fixed at 6.0, no parity
    "v132-rc4": _V132_RC4,                                # exp_v132_rc4: the candidate before S10 / S11 / factor 10
    "v132-noshed": dict(_V132, EDF_SHED=False),           # exp_v132_noshed: S11 off
    "v132-edf7": dict(_V132, EDF_FACTOR=7.0),             # exp_v132_edf7
    "v132-s7ref": _V132_RC6,                              # exp_v132_s7ref: S12 off (= hermes:v1.3.2-rc6)
    "v132-pf100": dict(_V132, REF_PF_RATIO=1.0),          # exp_v132_pf100: TTFT deadlines on our own prefill
    "v132-rc8": _V132_RC8,                                # exp_v132_rc8: S13 off (= hermes:v1.3.2-rc8)
    # S14 burst settle (2026-12-11 evening): configs/production/submission.yaml of hermes:v1.3.5-rc7-settle
    "v135-rc7": dict(_V132, SETTLE_QUIET_S=0.3, SETTLE_MAX_S=2.5, SETTLE_MIN_TOKENS=32768),
    "v135-rc8": dict(_V132, SETTLE_QUIET_S=1.0, SETTLE_MAX_S=3.0, SETTLE_MIN_TOKENS=32768),
    # stock vLLM (no HERMES scheduler feature): contrast only
    "stock": dict(SLO=False, PREFIX_DEFER=False, PREFIX_PIN=False),
}
POLICY_CONFIGS = {       # where each preset comes from (tests/unit/test_ctrl_sim.py compares them)
    "v130": "configs/candidates/release_v130.yaml", "v131": "configs/candidates/release_v131.yaml",
    "v132": "configs/candidates/release_v132.yaml", "v132d": "configs/experiments/a100/exp_v132_defer.yaml",
    "v132-t075": "configs/experiments/a100/exp_v132_t075.yaml",
    "v132-t050": "configs/experiments/a100/exp_v132_t050.yaml",
    "v132-k55": "configs/experiments/a100/exp_v132_k55.yaml",
    "v132-nopar": "configs/experiments/a100/exp_v132_nopar.yaml",
    "v132-rc4": "configs/experiments/a100/exp_v132_rc4.yaml",
    "v132-noshed": "configs/experiments/a100/exp_v132_noshed.yaml",
    "v132-edf7": "configs/experiments/a100/exp_v132_edf7.yaml",
    "v132-s7ref": "configs/experiments/a100/exp_v132_s7ref.yaml",
    "v132-pf100": "configs/experiments/a100/exp_v132_pf100.yaml",
    "v132-rc8": "configs/experiments/a100/exp_v132_rc8.yaml",
}


def _scalar_options(mod):
    return {k: v for k, v in vars(mod).items() if k.isupper() and isinstance(v, (bool, int, float, str))}


def _mutable_state(mod):
    return {k: copy.deepcopy(v) for k, v in vars(mod).items()
            if not k.startswith("__") and isinstance(v, (dict, list, set, collections.deque))}


# Import-time values: the option defaults every run starts from, and the pristine controller state. Taken once so
# that no run can leak options, timers or counters into the next one (or into other tests of the process).
_DEFAULTS = _scalar_options(slo)
_PRISTINE = {slo: _mutable_state(slo), prefix_defer: _mutable_state(prefix_defer)}


def _reset_state(mod):
    for name, val in _PRISTINE[mod].items():
        cur = getattr(mod, name, None)
        if type(cur) is not type(val):
            continue
        fresh = copy.deepcopy(val)
        if isinstance(cur, dict):
            cur.clear()
            cur.update(fresh)
        elif isinstance(cur, list):
            cur[:] = fresh
        elif isinstance(cur, set):
            cur.clear()
            cur.update(fresh)
        else:
            cur.clear()
            cur.extend(fresh)
    # known state whose import-time copy may already carry another test's values
    if mod is slo:
        slo.STATS.clear()
        getattr(slo, "_SIB_SEEN", {}).clear()
        if hasattr(slo, "_SIB_STEP"):
            slo._SIB_STEP.update(ids=frozenset(), fails=0, until=0.0)
        if hasattr(slo, "_SIB_CACHE"):
            slo._SIB_CACHE[0], slo._SIB_CACHE[1] = None, (0, {})
    else:
        for k in list(getattr(mod, "STATS", {})):
            mod.STATS[k] = 0
        getattr(mod, "_PINS", {}).clear()
        getattr(mod, "_HELD", {}).clear()


def parse_value(name: str, text: str):
    """--set NAME=VALUE: typed like the option's current value (bool / int / float / str); unknown names by literal."""
    cur = _DEFAULTS.get(name, True if name in SPECIAL else None)
    low = text.strip().lower()
    if isinstance(cur, bool) or (cur is None and low in ("true", "false", "on", "off")):
        if low not in ("1", "0", "true", "false", "on", "off"):
            raise ValueError(f"{name} is a switch, got {text!r}")
        return low in ("1", "true", "on")
    if isinstance(cur, int):
        return int(float(text))
    if isinstance(cur, float):
        return float(text)
    if isinstance(cur, str):
        return text
    try:
        return int(text)
    except ValueError:
        try:
            return float(text)
        except ValueError:
            return text


def env_option_map() -> dict:
    """HERMES_SLO_* env name -> (module attribute, type) read from the controller's own source, so that a config
    file can be turned into a policy without a second list that could drift."""
    out = {}
    pat = re.compile(r'^([A-Z][A-Z0-9_]*) = (.*)os\.environ\.get\("(HERMES_[A-Z0-9_]+)", "[^"]*"\)(.*)$')
    for line in pathlib.Path(slo.__file__).read_text().splitlines():
        m = pat.match(line)
        if m:
            attr, pre, env, post = m.groups()
            out[env] = (attr, bool if '== "1"' in post else int if "int(" in pre else float if "float(" in pre else str)
    return out


def policy_from_config(path) -> dict:
    """Policy of a launcher config (configs/**/*.yaml): the scheduler options its environment sets."""
    from hermes.server import launch
    env = launch.feature_env(launch.load_config(path))
    pol = dict(SLO=env.get("HERMES_SLO") == "1", PREFIX_DEFER=env.get("HERMES_PREFIX_DEFER") == "1",
               PREFIX_PIN=env.get("HERMES_PREFIX_PIN") == "1")
    for name, (attr, typ) in env_option_map().items():
        if name in env:
            pol[attr] = (env[name] == "1") if typ is bool else typ(float(env[name])) if typ is int else typ(env[name])
    return pol


def resolve_policy(name: str, overrides: dict | None = None) -> dict:
    """A preset, a launcher config (yaml path), or either with options appended: 'v132+T_MAX_S=0.5+KAPPA_MAX=5.5'
    (what a matrix needs to carry arms that have no name)."""
    base, *extra = name.split("+")
    pol = dict(POLICIES[base]) if base in POLICIES else policy_from_config(base)
    for item in extra:
        k, _, v = item.partition("=")
        pol[k] = parse_value(k, v)
    pol.update(overrides or {})
    return pol


class Clock:
    """Simulated time for the controller: stands in for the `time` module inside slo_controller / prefix_defer."""

    def __init__(self):
        self.t = 0.0

    def monotonic(self):
        return self.t

    time = perf_counter = monotonic

    def __getattr__(self, name):          # anything else the modules may use from `time`
        return getattr(_real_time, name)


class Status(enum.Enum):
    """Stand-in for vllm.v1.request.RequestStatus (the controller compares members and reads .name)."""
    WAITING = 1
    WAITING_FOR_REMOTE_KVS = 2
    RUNNING = 3
    PREEMPTED = 4
    FINISHED = 5


_STUB_NAMES = ("vllm", "vllm.v1", "vllm.v1.request", "vllm.v1.core", "vllm.v1.core.sched",
               "vllm.v1.core.sched.scheduler")


@contextlib.contextmanager
def controller_env(policy: dict, clock: Clock, log: list):
    """Point the real controller modules at the simulation for one run and put everything back afterwards: options,
    clock, log sink, module state, and stub `vllm` modules (vLLM is not needed and not imported; a real installation
    is hidden for the duration of the run only)."""
    saved_opts = _scalar_options(slo)
    saved = (slo.time, slo._log, prefix_defer.time, prefix_defer._log, prefix_defer.PIN)
    saved_mods = {n: sys.modules.get(n) for n in _STUB_NAMES}
    try:
        for k, v in _DEFAULTS.items():
            setattr(slo, k, v)
        unknown = [k for k in policy if k not in SPECIAL and k not in _DEFAULTS]
        for k, v in policy.items():
            if k not in SPECIAL:
                setattr(slo, k, v)
        if unknown:
            log.append(f"sim: options not defined by slo_controller (set anyway): {unknown}")
        prefix_defer.PIN = bool(policy.get("PREFIX_PIN", False))
        slo.time = prefix_defer.time = clock
        slo._log = prefix_defer._log = log.append
        _reset_state(slo)
        _reset_state(prefix_defer)
        for n in _STUB_NAMES:
            sys.modules[n] = types.ModuleType(n)
        sys.modules["vllm.v1.request"].RequestStatus = Status
        yield sys.modules["vllm.v1.core.sched.scheduler"]
    finally:
        for k in [k for k in _scalar_options(slo) if k not in saved_opts]:
            delattr(slo, k)
        for k, v in saved_opts.items():
            setattr(slo, k, v)
        slo.time, slo._log, prefix_defer.time, prefix_defer._log, prefix_defer.PIN = saved
        _reset_state(slo)
        _reset_state(prefix_defer)
        for n, m in saved_mods.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


# ----------------------------------------------------------------------------------------------------------------
# Fake vLLM objects
# ----------------------------------------------------------------------------------------------------------------
class SimReq:
    """One request: the fields the controller reads from a vLLM Request plus the simulator's bookkeeping."""

    def __init__(self, spec: Spec, uid: int):
        self.spec = spec
        self.request_id = spec.rid
        self.kind, self.book = spec.kind, spec.book
        self.arrival_time = spec.arrival                 # wall clock (the controller's EDF / TTFT pressure use it)
        self.num_prompt_tokens = spec.prompt
        self.out = spec.out
        self.max_tokens = spec.max_tokens
        self.sampling_params = types.SimpleNamespace(max_tokens=spec.max_tokens)
        self.num_computed_tokens = 0
        self.num_output_tokens = 0
        self.placeholders = 0                            # tokens sampled by steps still in flight (async scheduling)
        self.status = Status.WAITING
        self.num_preemptions = 0
        self.epoch = 0                                   # bumped by a preemption: in-flight outputs are dropped
        self.shared_prefix_boundary = 0                  # S3: junction the owner must stop a chunk at
        self.next_decode_eligible_step = 0               # per-step gate (sibling step)
        jb = spec.shared // BLOCK
        # page hashes: the family shares the first jb pages, everything behind them is private
        self.block_hashes = [spec.book * 1000 + i for i in range(jb)] + \
                            [-(uid * 1000 + i) - 1 for i in range(jb, spec.prompt // BLOCK)]
        self.bk = None                                   # _Book
        self.data_blocks = self.shared_blocks = self.extra_blocks = 0
        self.book_ref = False
        self.restore_at = None
        self.lost = 0                                    # tokens computed when it was preempted
        self.ready_at = spec.arrival                     # frontend done: visible to the scheduler
        self.token_times: list[float] = []               # delivery time of every output token
        self.done = None
        self.first_step = None                           # index of the executed step that first carried it

    @property
    def num_tokens(self):
        return self.num_prompt_tokens + self.num_output_tokens


class _Queue(list):
    """vLLM's FCFS waiting queue as far as the controller uses it."""

    def remove_requests(self, reqs):
        ids = {id(r) for r in reqs}
        self[:] = [r for r in self if id(r) not in ids]

    def prepend_request(self, r):
        self.insert(0, r)


class _Blk:
    """A page of a book prefix as the controller inspects it (ref_cnt = running holders + pins)."""
    is_null = False

    def __init__(self, book):
        self.book = book

    @property
    def ref_cnt(self):
        return self.book.refs + self.book.pins


_PRIVATE = types.SimpleNamespace(ref_cnt=1, is_null=False)


class _Book:
    def __init__(self, book: int, shared: int):
        self.book = book
        self.jb = shared // BLOCK            # pages the family shares
        self.j = self.jb * BLOCK             # junction: the prefix hit of a follow-up
        self.blocks = 0                      # shared pages on the GPU (the owner's progress, jb once complete)
        self.extra = 0                       # checkpoint pages
        self.complete = False                # usable as a hit (pages + state at the junction)
        self.ever = False
        self.refs = 0                        # running requests holding the pages
        self.pins = 0                        # I-16 junction pins
        self.owner = None                    # request computing the prefix
        self.loading_until = None            # host-tier restore in flight
        self.last_used = 0.0
        self.blk = _Blk(self)

    @property
    def idle(self):
        return not (self.refs or self.pins)


class FakeKVM:
    """Page pool with prefix families (stands in for vLLM's KVCacheManager + block pool + coordinator).

    Free pages = pool - private pages of running requests - pages of books that are referenced or pinned. As in vLLM
    a cached prefix nobody references counts as free and is evicted lazily (LRU, a whole book at once: a hybrid hit
    needs the GDN state at the junction, a partly evicted prefix is worth nothing). An evicted book comes back from
    the host tier over PCIe (the requester waits in WAITING_FOR_REMOTE_KVS) or is recomputed when the tier is off."""

    def __init__(self, n_blocks: int, clock: Clock, host_tokens: int, restore_s_per_token: float):
        self.n, self.clock = n_blocks, clock
        self.books: dict[int, _Book] = {}
        self.private = 0
        self.host_cap, self.restore_s = host_tokens, restore_s_per_token
        self.host: dict[int, float] = {}            # book -> last use (LRU)
        self.pcie_free = 0.0
        self.sched = None
        self.stats = collections.Counter()
        self.peak_used = 0
        kv = self

        class Pool:
            num_gpu_blocks = n_blocks

            def get_num_free_blocks(self):
                return kv.free()

            def touch(self, blocks):                 # prefix_defer.pin_hit
                for b in {id(x): x for x in blocks}.values():
                    b.book.pins += 1

            def free_blocks(self, blocks):           # prefix_defer.unpin_due
                for b in {id(x): x for x in blocks}.values():
                    b.book.pins -= 1
                    if b.book.idle:
                        b.book.last_used = kv.clock.t

        class Coord:
            def get_num_blocks_to_allocate(self, request_id, num_tokens, **_kw):
                r = kv.sched.requests.get(request_id)
                held, extra = (r.data_blocks, REQ_EXTRA - r.extra_blocks) if r is not None else (0, REQ_EXTRA)
                return max(0, -(-num_tokens // BLOCK) - held) + extra

        class ReqBlocks:
            def get(self, rid, default=()):
                r = kv.sched.requests.get(rid)
                if r is None:
                    return default
                return [_PRIVATE] * (r.data_blocks - r.shared_blocks + r.extra_blocks) + [r.bk.blk] * r.shared_blocks

        self.block_pool = Pool()
        self.coordinator = Coord()
        self.coordinator.single_type_managers = [types.SimpleNamespace(req_to_blocks=ReqBlocks())]
        self.empty_kv_cache_blocks = types.SimpleNamespace(blocks=((),))
        self.watermark_blocks = 0

    # -- accounting
    def book_of(self, r: SimReq) -> _Book:
        bk = self.books.get(r.book)
        if bk is None:
            bk = self.books[r.book] = _Book(r.book, r.spec.shared)
        return bk

    def free(self) -> int:
        return self.n - self.private - sum(b.blocks + b.extra for b in self.books.values() if not b.idle)

    def _empty(self) -> int:
        return self.n - self.private - sum(b.blocks + b.extra for b in self.books.values())

    def _make_room(self, pages: int) -> None:
        while self._empty() < pages:
            idle = [b for b in self.books.values() if b.blocks and b.idle]
            if not idle:
                raise RuntimeError(f"KV accounting: {pages} pages requested, {self._empty()} empty, nothing evictable")
            v = min(idle, key=lambda b: b.last_used)
            v.blocks = v.extra = 0
            v.complete = False
            self.stats["evictions"] += 1

    # -- probes the controller / prefix_defer use
    def get_num_cached_tokens(self, r: SimReq) -> int:
        bk = self.book_of(r)
        return bk.j if (bk.complete and bk.loading_until is None) else 0

    def get_computed_blocks(self, r: SimReq):
        hit = self.get_num_cached_tokens(r)
        return ([[r.bk.blk] * r.bk.jb] if hit else [[]]), hit

    def in_host(self, bk: _Book) -> bool:
        return bk.book in self.host

    # -- allocation
    def allocate_slots(self, request, num_new_tokens, hit_book=None, restore_book=None, full_sequence_must_fit=False):
        """Pages for `request` to advance by num_new_tokens. hit_book: fresh admission on a cached prefix;
        restore_book: fresh admission that fetches the prefix from the host tier. Protocol of install_overcommit:
        with full_sequence_must_fit the FIRST free-page query is the whole-prompt test, the second the chunk."""
        r, pool = request, self.block_pool
        bk = r.bk
        base, start = r.data_blocks, r.num_computed_tokens
        fixed = REQ_EXTRA - r.extra_blocks
        new_owner = False
        if hit_book is not None:
            base, start = hit_book.jb, hit_book.j
            if hit_book.idle:
                fixed += hit_book.blocks + hit_book.extra      # counted as free until this request references them
        elif restore_book is not None:
            base, start = 0, restore_book.j
            fixed += BOOK_EXTRA
        elif r.data_blocks == 0 and not r.book_ref and bk.owner is None and not bk.complete \
                and bk.loading_until is None:
            new_owner = True
            fixed += BOOK_EXTRA
        if full_sequence_must_fit:
            need_all = max(0, -(-min(r.num_tokens, MAX_LEN) // BLOCK) - base) + fixed
            if need_all > pool.get_num_free_blocks():
                return None
        need = max(0, -(-(start + num_new_tokens) // BLOCK) - base) + fixed
        if need > pool.get_num_free_blocks():
            return None
        # commit
        if hit_book is not None:
            hit_book.refs += 1
            r.book_ref = True
            r.data_blocks = r.shared_blocks = hit_book.jb
        elif restore_book is not None:
            restore_book.refs += 1
            r.book_ref = True
            self._make_room(restore_book.jb + BOOK_EXTRA)
            restore_book.blocks, restore_book.extra = restore_book.jb, BOOK_EXTRA
            r.data_blocks = r.shared_blocks = restore_book.jb
        elif new_owner:
            bk.owner = r
            bk.refs += 1
            r.book_ref = True
            self._make_room(BOOK_EXTRA)
            bk.blocks, bk.extra = 0, BOOK_EXTRA
            if bk.ever:
                self.stats["recomputed_prefix_tokens"] += bk.j      # the book was cached once and got lost
        k = max(0, -(-(start + num_new_tokens) // BLOCK) - r.data_blocks)
        own = REQ_EXTRA - r.extra_blocks
        self._make_room(k + own)
        share = min(k, max(0, bk.jb - r.data_blocks)) if bk.owner is r else 0
        bk.blocks += share
        r.shared_blocks += share
        r.data_blocks += k
        r.extra_blocks = REQ_EXTRA
        self.private += k - share + own
        self.peak_used = max(self.peak_used, self.n - self.free())
        return True

    def complete(self, bk: _Book) -> None:
        """The owner passed the junction: the prefix is a hit for the family (and written to the host tier)."""
        bk.complete = bk.ever = True
        bk.owner = None
        if self.host_cap > 0:
            self.host[bk.book] = self.clock.t
            while sum(self.books[b].j for b in self.host) > self.host_cap:
                del self.host[min(self.host, key=self.host.get)]

    def release(self, r: SimReq) -> None:
        self.private -= r.data_blocks - r.shared_blocks + r.extra_blocks
        bk = r.bk
        if r.book_ref:
            bk.refs -= 1
            if bk.owner is r:                        # left in mid-prefill: no state at the junction, pages useless
                bk.owner = None
                bk.blocks = bk.extra = 0
            if bk.idle:
                bk.last_used = self.clock.t
        r.data_blocks = r.shared_blocks = r.extra_blocks = 0
        r.book_ref = False


class StepOut:
    """SchedulerOutput stand-in (the wrapper reads num_scheduled_tokens and keeps the object as a key)."""

    def __init__(self, step):
        self.step = step
        self.num_scheduled_tokens: dict[str, int] = {}
        self.plan: list[tuple[SimReq, int, int]] = []  # (request, start, n) in scheduling order
        self.pieces: list[tuple[int, int]] = []      # prefill chunks (start, n)
        self.rows = 0                                # decode rows
        self.ctx = 0                                 # their context (tokens)
        self.sampled: list[tuple[SimReq, int]] = []  # requests that get a token from this step (+ their epoch)
        self.release: list[SimReq] = []              # finished requests whose pages come back with this step
        self.t_end = 0.0
        self.dur = 0.0
        self.index = None                            # index among executed steps
        self.stalled = False

    @property
    def total_num_scheduled_tokens(self):
        return sum(self.num_scheduled_tokens.values())


class StockScheduler:
    """vLLM v0.34 Scheduler as far as HERMES' wrappers touch it (see the module docstring). slo_controller.install()
    and prefix_defer.install() patch a subclass of this exactly as they patch vllm.v1.core.sched.scheduler.Scheduler."""

    def __init__(self, kvm: FakeKVM, clock: Clock, deferred_free=True, max_running=64):
        self.running: list[SimReq] = []
        self.waiting = _Queue()
        self.skipped_waiting: list[SimReq] = []
        self.requests: dict[str, SimReq] = {}
        self.max_num_scheduled_tokens = CHUNK
        self.max_model_len = MAX_LEN
        self.max_num_running_reqs = max_running
        self.scheduler_config = types.SimpleNamespace(enable_chunked_prefill=True, long_prefill_token_threshold=0)
        self.cache_config = types.SimpleNamespace(block_size=BLOCK)
        self.hash_block_size = BLOCK
        self.current_step = 0
        self.kv_cache_manager = kvm
        kvm.sched = self
        self.clock = clock
        self.deferred_free = deferred_free
        self.inflight: collections.deque[StepOut] = collections.deque()
        self.stats = collections.Counter()

    def add_request(self, r: SimReq) -> None:
        r.bk = self.kv_cache_manager.book_of(r)
        r.status = Status.WAITING
        self.requests[r.request_id] = r
        self.waiting.append(r)

    # -- hooks the HERMES features wrap
    def _handle_blocked_waiting_request(self, request) -> bool:
        """True when the request may be scheduled now. Stock: only a remote KV load blocks (prefix_defer adds S3)."""
        bk, now = request.bk, self.clock.t
        if request.status is Status.WAITING_FOR_REMOTE_KVS:
            if now < request.restore_at:
                return False
            request.status = Status.WAITING
            if bk.loading_until is not None and now >= bk.loading_until:
                bk.loading_until = None
                self.kv_cache_manager.complete(bk)
            return True
        # the pages of a prefix being fetched are not a hit yet: its other requests wait for the load, they do not
        # start a second fetch or a recomputation
        return not (bk.loading_until is not None and now < bk.loading_until)

    def _chunk(self, r: SimReq, c: int, budget: int, thr: int) -> int:
        target = r.num_prompt_tokens + r.num_output_tokens + r.placeholders
        n = target - c
        if n <= 0:
            return 0
        if c >= max(r.num_prompt_tokens, target - 1):                 # decode: one row
            # async scheduling: no further step once the steps in flight reach max_tokens
            return 0 if r.num_output_tokens + r.placeholders >= r.max_tokens else 1
        if 0 < thr < n:
            n = thr
        n = min(n, budget)
        bnd = r.shared_prefix_boundary
        if bnd and c < bnd < c + n:
            n = bnd - c                                                # S3: stop exactly at the junction
        return aligned_chunk(c, n, target)

    def _commit(self, out: StepOut, r: SimReq, c: int, n: int) -> None:
        out.num_scheduled_tokens[r.request_id] = n
        out.plan.append((r, c, n))

    def _update_after_schedule(self, out: StepOut) -> None:
        """vLLM advances num_computed_tokens only after the whole step is planned. It matters: while the waiting
        queue of the same schedule() call is walked, a prefix owner that reaches the junction in this step still
        looks in flight, so its siblings are released (and can hit the prefix) one step later, never in the step
        that computes the junction itself (A100 trace of W03: junction chunk in step k, the five suffixes in k+1)."""
        for r, c, n in out.plan:
            if c < r.num_prompt_tokens:
                out.pieces.append((c, n))
            else:
                out.rows += 1
                out.ctx += c
            target = r.num_prompt_tokens + r.num_output_tokens + r.placeholders
            r.num_computed_tokens = c + n
            if c + n >= target:                                        # the step ends on the last known token
                r.placeholders += 1
                out.sampled.append((r, r.epoch))
            bk = r.bk
            if bk.owner is r and r.num_computed_tokens >= bk.j:
                self.kv_cache_manager.complete(bk)

    def _preempt(self, v: SimReq) -> None:
        self.stats["preemptions"] += 1
        v.status = Status.PREEMPTED
        v.num_preemptions += 1
        v.lost = v.num_computed_tokens
        v.epoch += 1
        v.placeholders = 0
        v.num_computed_tokens = 0
        self.kv_cache_manager.release(v)
        self.waiting.prepend_request(v)

    def _cache_aware_reorder(self) -> None:
        """vLLM's cache-aware admission window: waiting requests with a prefix hit go first, ties by position."""
        head = self.waiting[:64]
        slots = [i for i, r in enumerate(head) if r.status is Status.WAITING and not r.num_computed_tokens]
        if len(slots) < 2:
            return
        probe = self.kv_cache_manager.get_num_cached_tokens
        order = sorted(slots, key=lambda i: (probe(head[i]) == 0, i))
        if order != slots:
            for slot, src in zip(slots, order):
                self.waiting[slot] = head[src]

    def schedule(self):
        self.current_step += 1
        kv = self.kv_cache_manager
        budget = self.max_num_scheduled_tokens
        thr = self.scheduler_config.long_prefill_token_threshold
        out = StepOut(self.current_step)
        running, preempted, i = self.running, False, 0
        while i < len(running) and budget > 0:
            r = running[i]
            if self.current_step < r.next_decode_eligible_step:
                i += 1
                continue
            c = r.num_computed_tokens
            n = self._chunk(r, c, budget, thr)
            if n <= 0:
                i += 1
                continue
            ok = True
            while kv.allocate_slots(r, n) is None:
                victim = running.pop()                   # vLLM: the last running request is the victim
                self._preempt(victim)
                preempted = True
                if victim is r:
                    ok = False
                    break
            if not ok:
                break
            self._commit(out, r, c, n)
            budget -= n
            i += 1
        if not preempted:
            # A request whose prefix has come back from the host tier already owns its pages: it is served first.
            # (It was skipped to the head of the queue while loading; a request preempted in the meantime is put in
            # front of it and, not fitting next to those pages, would block the queue for good. A loaded request
            # that was not admitted at once is WAITING with its prefix counted as computed: same rule.)
            loaded = [r for r in self.waiting
                      if (r.status is Status.WAITING_FOR_REMOTE_KVS and self.clock.t >= r.restore_at)
                      or (r.status is Status.WAITING and r.num_computed_tokens > 0)]
            if loaded and self.waiting[0] is not loaded[0]:
                self.waiting.remove_requests(loaded)
                self.waiting[0:0] = loaded
            self._cache_aware_reorder()
            skipped = []
            waiting = self.waiting
            while waiting and budget > 0:
                if len(running) >= self.max_num_running_reqs:
                    break
                r = waiting[0]
                if not self._handle_blocked_waiting_request(r):
                    skipped.append(waiting.pop(0))
                    continue
                bk, hit_book = r.bk, None
                if r.num_computed_tokens == 0:           # fresh or preempted
                    if bk.complete and bk.loading_until is None:
                        hit_book, c = bk, bk.j
                    elif kv.in_host(bk) and bk.owner is None and bk.loading_until is None and r.data_blocks == 0:
                        # fetch the prefix from the host tier: pages now, the request waits for the copy
                        if kv.allocate_slots(r, 0, restore_book=bk, full_sequence_must_fit=True) is None:
                            break
                        t = max(self.clock.t, kv.pcie_free) + bk.j * kv.restore_s
                        kv.pcie_free = bk.loading_until = r.restore_at = t
                        r.status = Status.WAITING_FOR_REMOTE_KVS
                        r.num_computed_tokens = bk.j
                        kv.stats["restored_tokens"] += bk.j
                        kv.host[bk.book] = self.clock.t
                        skipped.append(waiting.pop(0))
                        continue
                    else:
                        c = 0
                else:                                    # restored: its pages are allocated, the prefix is loaded
                    c = r.num_computed_tokens
                n = self._chunk(r, c, budget, thr)
                if n <= 0:
                    break
                if kv.allocate_slots(r, n, hit_book=hit_book, full_sequence_must_fit=True) is None:
                    break                                # head of line: nothing behind it is admitted
                if r.lost:
                    self.stats["recomputed_tokens"] += max(0, r.lost - c)
                    r.lost = 0
                waiting.pop(0)
                running.append(r)
                r.status = Status.RUNNING
                r.num_computed_tokens = c
                self._commit(out, r, c, n)
                budget -= n
            if skipped:
                waiting[0:0] = skipped
        self._update_after_schedule(out)
        self.inflight.append(out)
        return out

    def update_from_output(self, out: StepOut, model_output=None):
        now = self.clock.t
        self.inflight.remove(out)
        for r, epoch in out.sampled:
            if r.epoch != epoch or r.status is Status.FINISHED:
                self.stats["wasted_rows"] += 1          # EOS / preemption was not known when the row was scheduled
                continue
            r.placeholders -= 1
            r.num_output_tokens += 1
            r.token_times.append(now)
            if r.num_output_tokens >= r.out:
                r.status = Status.FINISHED
                r.done = now
                self.running.remove(r)
                del self.requests[r.request_id]
                later = [o for o in self.inflight if r.request_id in o.num_scheduled_tokens]
                if later and self.deferred_free:
                    later[-1].release.append(r)          # vLLM frees the pages when the last step using them is done
                else:
                    self.kv_cache_manager.release(r)
        for r in out.release:
            self.kv_cache_manager.release(r)
        return None


# ----------------------------------------------------------------------------------------------------------------
# Engine
# ----------------------------------------------------------------------------------------------------------------
@dataclasses.dataclass
class SimConfig:
    depth: int = 2                      # batch-queue depth: 2 = vLLM async scheduling, 1 = synchronous
    pool_tokens: int = POOL_TOKENS
    host_tier_gib: float = 32.0         # 0 = no host tier (an evicted prefix is recomputed)
    kv_bytes_per_token: float = 18.5e3  # int8 KV + state checkpoints per token in the host tier
    restore_gbps: float = 10.0          # PCIe copy rate of a restore
    deferred_free: bool = True          # pages of a finished request come back when the last step using them is done
    # frontend (tokenization, 4 renderer workers): the request reaches the scheduler fe_fixed + fe_tok * prompt after
    # its arrival. fe_tok fitted on the v1.3.0 warm follow-ups of the sample (TTFT 0.18-0.43 s at 71-180K tokens)
    fe_fixed: float = 0.0
    fe_tok: float = 2.0e-6
    fe_workers: int = 4
    # references. ref_decode_ratio = reference TPOT / our batch-1 decode step, ref_prefill_ratio = reference prefill
    # time / ours; ref_fe_tok: the BF16 reference's own frontend (its warm TTFT is 0.33-1.05 s at 71-208K tokens)
    ref_decode_ratio: float = 0.85
    ref_prefill_ratio: float = 1.0
    # measured reference TPOT as a line in the context (uncapped BF16 baseline, per-request cold, A100 80GB PCIe
    # 2026-12-10: 0.01186 + 0.01986 x Mtok), relative to the calibration step 0.01344 + 0.0126 x Mtok of the same pod;
    # 0 = the constant ref_decode_ratio. Scales with the simulated GPU like the constant does.
    ref_dec0: float = 0.0
    ref_dec_ctx: float = 0.0
    ref_fe_tok: float = 4.0e-6
    factor: float = 10.0
    tiny_tokens: int = TINY_TOKENS
    include_tiny: bool = False
    strict: bool = True                 # a controller that disabled itself or logged an error fails the run
    max_sim_s: float = 20_000.0


class ControllerError(RuntimeError):
    pass


class Sim:
    def __init__(self, specs, policy: dict, cost: TrueCost | None = None, cfg: SimConfig | None = None, seed: int = 0,
                 scenario: str = "", policy_name: str = ""):
        self.specs = list(specs)
        self.policy, self.cost, self.cfg = dict(policy), cost or TrueCost(), cfg or SimConfig()
        self.seed, self.scenario, self.policy_name = seed, scenario, policy_name
        self.rng = random.Random(f"{seed}:gpu-noise")
        self.clock = Clock()
        self.log: list[str] = []
        self.reqs = [SimReq(s, i) for i, s in enumerate(self.specs)]
        self.steps: list[StepOut] = []
        self.empty_steps = 0
        self.sched = None
        self.state = None
        self.ctrl_stats: dict = {}
        self.pd_stats: dict = {}
        self._frontend()

    def _frontend(self):
        """Tokenization: fe_workers in parallel, FIFO. The arrival time the controller sees stays the client's."""
        c = self.cfg
        free = [0.0] * max(1, c.fe_workers)
        heapq.heapify(free)
        for r in sorted(self.reqs, key=lambda r: r.arrival_time):
            t = max(r.arrival_time, heapq.heappop(free)) + c.fe_fixed + c.fe_tok * r.num_prompt_tokens
            r.ready_at = t
            heapq.heappush(free, t)

    def _duration(self, out: StepOut) -> float:
        c = self.cost
        d = c.step(out.pieces, out.rows, out.ctx / 1e6)
        if c.noise:
            d *= 1.0 + c.noise * max(-3.0, min(3.0, self.rng.gauss(0.0, 1.0)))
        if c.stall_p and self.rng.random() < c.stall_p:
            d += c.stall_s
            out.stalled = True
        return d

    def run(self) -> "Sim":
        with controller_env(self.policy, self.clock, self.log) as stub:
            cls = type("Scheduler", (StockScheduler,), {})
            stub.Scheduler = cls
            if self.policy.get("PREFIX_DEFER"):
                prefix_defer.install()          # same order as hermes.engine.vllm_plugin
            if self.policy.get("SLO"):
                slo.install()
            cfg = self.cfg
            kvm = FakeKVM(cfg.pool_tokens // BLOCK, self.clock,
                          int(cfg.host_tier_gib * 2**30 / cfg.kv_bytes_per_token),
                          cfg.kv_bytes_per_token / (cfg.restore_gbps * 1e9))
            self.sched = sch = cls(kvm, self.clock, cfg.deferred_free)
            self._loop(sch)
            self.state = getattr(sch, "_hermes_slo_state", None)
            self.ctrl_stats = dict(slo.STATS)
            self.pd_stats = dict(prefix_defer.STATS)
        errors = {k: v for k, v in self.ctrl_stats.items() if k.endswith("_errors") and v}
        if cfg.strict and ((self.state is not None and self.state.failed) or errors):
            tail = "\n  ".join(self.log[-5:])
            raise ControllerError(f"controller failed or logged errors ({errors or 'disabled itself'}):\n  {tail}")
        return self

    def _loop(self, sch: StockScheduler) -> None:
        """vLLM's EngineCore.step_with_batch_queue: schedule + launch the next step while the previous one runs, then
        block for the oldest step in the queue and process its output. One thread: nothing new is scheduled and no
        new request is seen while it blocks."""
        clock, depth = self.clock, self.cfg.depth
        pending = collections.deque(sorted(self.reqs, key=lambda r: r.ready_at))
        q: collections.deque[StepOut] = collections.deque()
        t = gpu_free = progress_t = 0.0
        while True:
            clock.t = t
            while pending and pending[0].ready_at <= t:
                sch.add_request(pending.popleft())
            executed = False
            if (sch.running or sch.waiting) and len(q) < depth:
                out = sch.schedule()
                if out.num_scheduled_tokens:
                    executed = True
                    out.dur = self._duration(out)
                    plan = self.cost.plan_s
                    out.t_start = max(t + plan, gpu_free)       # the GPU idles for the plan only if nothing runs
                    out.t_end = gpu_free = out.t_start + out.dur
                    out.index = len(self.steps)
                    self.steps.append(out)
                    for rid in out.num_scheduled_tokens:
                        r = sch.requests.get(rid)
                        if r is not None and r.first_step is None:
                            r.first_step = out.index
                    # the eager launch of a prefill-carrying step keeps the engine thread busy
                    t_main = t + plan + (self.cost.launch_frac * out.dur if out.pieces else 0.0)
                    progress_t = t
                else:
                    # nothing scheduled (nothing fits, everything held, or S9 defers the plan): as in vLLM the empty
                    # output takes a queue slot and resolves at once, the engine blocks on the step in flight
                    self.empty_steps += 1
                    out.t_end = t_main = t
                q.append(out)
                if executed and len(q) < depth and q[0].t_end > t_main:
                    t = t_main                          # queue not full, oldest step still running: schedule again
                    continue
                t = t_main
            elif not q:
                if not pending:
                    break
                t = max(t, pending[0].ready_at)
                continue
            out = q.popleft()
            t = max(t, out.t_end)
            clock.t = t
            sch.update_from_output(out, None)
            if not executed and (sch.running or sch.waiting):
                t += EMPTY_STEP_S
                if not sch.running and not q:
                    # everything is blocked on a timer (restore) or an arrival: skip the idle spinning
                    nxt = [r.restore_at for r in sch.waiting if r.restore_at is not None and r.restore_at > t]
                    nxt += [pending[0].ready_at] if pending else []
                    if slo.SETTLE_QUIET_S > 0 and sch.waiting:
                        # S14 holds an idle engine on a timer, re-checked by the engine loop (vLLM spins): wake when
                        # the quiet window or the settle limit of the waiting set ends, whichever is first
                        st = getattr(sch, "_hermes_slo_state", None)
                        seen = [st.seen.get(r.request_id) for r in sch.waiting] if st is not None else []
                        seen = [x for x in seen if x is not None]
                        if seen:
                            nxt.append(min(max(seen) + slo.SETTLE_QUIET_S, min(seen) + slo.SETTLE_MAX_S) + 1e-6)
                    if nxt:
                        t = max(t, min(nxt))
            if t - progress_t > 600.0 or t > self.cfg.max_sim_s:
                raise RuntimeError(f"no progress since t={progress_t:.1f}s (now {t:.1f}s): running "
                                   f"{[(r.request_id, r.num_computed_tokens) for r in sch.running][:6]}, waiting "
                                   f"{len(sch.waiting)}, free pages {sch.kv_cache_manager.free()}; "
                                   f"log tail {self.log[-3:]}")
        left = [r.request_id for r in self.reqs if r.done is None]
        if left:
            raise RuntimeError(f"{len(left)} requests did not finish: {left[:5]}")

    # ------------------------------------------------------------------------------------------- references
    def references(self):
        """Simulated single runs of every request on the reference server (noise-free, same cost model).
        R1 cold: alone, nothing cached. R2 warm: alone with its book's prefix resident (sequential run with the
        prefix cache: the first request of each book is cold there as well)."""
        c, cost = self.cfg, self.cost
        first = {}
        for r in sorted(self.reqs, key=lambda r: r.arrival_time):
            first.setdefault(r.book, r)
        refs = {}
        for r in self.reqs:
            fe = c.ref_fe_tok * r.num_prompt_tokens
            cold = fe + c.ref_prefill_ratio * alone_prefill(cost, 0, r.num_prompt_tokens)
            warm = cold if first[r.book] is r else \
                fe + c.ref_prefill_ratio * alone_prefill(cost, r.spec.shared // BLOCK * BLOCK, r.num_prompt_tokens)
            cm = (r.num_prompt_tokens + r.out / 2.0) / 1e6
            ratio = (c.ref_dec0 + c.ref_dec_ctx * cm) / (0.01344 + 0.0126 * cm) if c.ref_dec0 > 0 else c.ref_decode_ratio
            tpot = ratio * cost.decode(1, cm) if r.out > 1 else None
            refs[r.request_id] = {"R1": (cold, tpot), "R2": (warm, tpot), "first_of_book": first[r.book] is r}
        return refs

    def result(self, refs: dict | None = None) -> dict:
        refs = refs or self.references()
        rows = []
        for r in self.reqs:
            first, last = r.token_times[0], r.token_times[-1]
            row = {"id": r.request_id, "kind": r.kind, "book": r.book, "prompt": r.num_prompt_tokens, "out": r.out,
                   "arrival": r.arrival_time, "first": first, "done": r.done, "ttft": first - r.arrival_time,
                   "tpot": (last - first) / (r.out - 1) if r.out > 1 else None,
                   "first_of_book": refs[r.request_id]["first_of_book"],
                   "own_step": self.cost.decode(1, (r.num_prompt_tokens + r.out / 2.0) / 1e6)}
            # had the answer ended after k tokens (the EOS position belongs to the model, not to us): the worst mean
            # TPOT over the stopping points behind the tiny range. This is what the kappa ceiling bounds.
            tt = r.token_times
            row["stop_tpot"] = max(((tt[k - 1] - first) / (k - 1) for k in range(self.cfg.tiny_tokens + 2, len(tt) + 1)),
                                   default=None)
            for k in ("R1", "R2"):
                ttft_ref, tpot_ref = refs[r.request_id][k]
                row[k] = {"ttft_ref": ttft_ref, "tpot_ref": tpot_ref, "ttft_x": row["ttft"] / ttft_ref,
                          "tpot_x": row["tpot"] / tpot_ref if (row["tpot"] is not None and tpot_ref) else None,
                          "stop_tpot_x": row["stop_tpot"] / tpot_ref if (row["stop_tpot"] is not None and tpot_ref)
                          else None}
            rows.append(row)
        last = max(r.done for r in self.reqs)
        durs = sorted(s.dur for s in self.steps)
        cls = {"decode_only": [s.dur for s in self.steps if not s.pieces],
               "mixed": [s.dur for s in self.steps if s.pieces and s.rows],
               "prefill_only": [s.dur for s in self.steps if s.pieces and not s.rows]}
        dec_rows = [s.rows for s in self.steps if s.rows]
        st, sch = self.state, self.sched
        res = {
            "label": LABEL, "scenario": self.scenario, "policy": self.policy_name, "seed": self.seed,
            "options": self.policy,
            "n": len(rows), "qps": len(rows) / last, "makespan": last,
            "steps": {"n": len(durs), "empty": self.empty_steps,
                      "p50": durs[len(durs) // 2], "p95": durs[int(0.95 * (len(durs) - 1))], "max": durs[-1],
                      **{k: {"n": len(v), "s": sum(v)} for k, v in cls.items()},
                      "prefill_carrying_s": sum(cls["mixed"]) + sum(cls["prefill_only"]),
                      "mean_decode_rows": statistics.mean(dec_rows) if dec_rows else 0.0,
                      "wasted_rows": sch.stats["wasted_rows"], "stalls": sum(1 for s in self.steps if s.stalled)},
            "kv": {"preemptions": sch.stats["preemptions"],
                   "recomputed_tokens": sch.stats["recomputed_tokens"]
                   + sch.kv_cache_manager.stats["recomputed_prefix_tokens"],
                   "restored_tokens": sch.kv_cache_manager.stats["restored_tokens"],
                   "evictions": sch.kv_cache_manager.stats["evictions"],
                   "peak_used_pages": sch.kv_cache_manager.peak_used, "pool_pages": sch.kv_cache_manager.n},
            "slo": {k: slo_table(rows, k, self.cfg) for k in ("R1", "R2")},
            "controller": {"stats": self.ctrl_stats, "prefix_defer": {k: v for k, v in self.pd_stats.items() if v},
                           "model": st.model.summary() if st is not None else None,
                           "failed": bool(st.failed) if st is not None else None},
            "requests": rows,
        }
        return res


# ----------------------------------------------------------------------------------------------------------------
# SLO evaluation (client-side definitions of the official client; classes of benchmarks/analysis/slo_forensics.py)
# ----------------------------------------------------------------------------------------------------------------
def _passes(row, ref, cfg: SimConfig, m_ttft=1.0, m_tpot=1.0):
    x = row[ref]
    ttft_ok = x["ttft_x"] <= cfg.factor * m_ttft
    tiny = row["out"] <= cfg.tiny_tokens
    tpot_ok = x["tpot_x"] is None or (tiny and not cfg.include_tiny) or x["tpot_x"] <= cfg.factor * m_tpot
    return ttft_ok, tpot_ok


def classify(rows, ref, cfg: SimConfig) -> dict:
    """Cause of every violation under one reference, with the classes of benchmarks/analysis/slo_forensics.py:
    TTFT  cold_queued       first request of its book (a cold prefill that waited or was slowed down)
          prefix_in_flight  follow-up that arrived before its book's prefix was usable and waited at most 1.25x the
                            book's own cold prefill: no scheduler can serve it sooner than that prefill ends
          prefix_queued     the same, but the wait was longer: the book's prefill itself was queued
          warm_delayed      follow-up that arrived with the prefix usable and was still late
    TPOT  tiny_answer (<= tiny_tokens) / stalled_short (<= 128 tokens) / paced_long."""
    ready, first = {}, {}
    for r in sorted(rows, key=lambda r: r["arrival"]):
        first.setdefault(r["book"], r)
        ready[r["book"]] = min(ready.get(r["book"], math.inf), r["first"])
    out = collections.Counter()
    for r in rows:
        ttft_ok, tpot_ok = _passes(r, ref, cfg)
        if not ttft_ok:
            b = r["book"]
            if first[b] is r:
                out["cold_queued"] += 1
            elif r["arrival"] < ready[b] - 1e-6:
                wait, own = ready[b] - r["arrival"], first[b][ref]["ttft_ref"]
                out["prefix_in_flight" if wait <= 1.25 * own else "prefix_queued"] += 1
            else:
                out["warm_delayed"] += 1
        if not tpot_ok:
            out["tiny_answer" if r["out"] <= cfg.tiny_tokens else
                "stalled_short" if r["out"] <= 128 else "paced_long"] += 1
    return dict(out)


def slo_table(rows, ref, cfg: SimConfig) -> dict:
    n = len(rows)
    ok = [_passes(r, ref, cfg) for r in rows]
    tiny = [r for r in rows if r["out"] <= cfg.tiny_tokens and r[ref]["tpot_x"] is not None]
    counted = [r for r in rows if r[ref]["tpot_x"] is not None and (cfg.include_tiny or r["out"] > cfg.tiny_tokens)]
    worst_t = max(rows, key=lambda r: r[ref]["ttft_x"])
    worst_p = max(counted, key=lambda r: r[ref]["tpot_x"]) if counted else None
    mult = {}
    for m in REF_MULTS:
        j = [_passes(r, ref, cfg, m, m) for r in rows]
        t = [_passes(r, ref, cfg, m, 1.0) for r in rows]
        p = [_passes(r, ref, cfg, 1.0, m) for r in rows]
        mult[f"{m:g}"] = {"joint": sum(a and b for a, b in j), "ttft_only": sum(a and b for a, b in t),
                          "tpot_only": sum(a and b for a, b in p)}
    cls = classify(rows, ref, cfg)
    worst_tpot = worst_p[ref]["tpot_x"] if worst_p else 0.0
    return {
        "n": n, "ttft_pass": sum(a for a, _ in ok), "tpot_pass": sum(b for _, b in ok),
        "joint_pass": sum(a and b for a, b in ok),
        "worst_ttft": worst_t[ref]["ttft_x"], "worst_ttft_id": worst_t["id"],
        "worst_tpot": worst_tpot, "worst_tpot_id": worst_p["id"] if worst_p else None,
        "worst_stop_tpot": max((r[ref]["stop_tpot_x"] for r in rows if r[ref]["stop_tpot_x"] is not None), default=0.0),
        # a reference faster by this factor on both metrics still leaves every request within the bound
        "tolerance": cfg.factor / max(worst_t[ref]["ttft_x"], worst_tpot),
        "tiny": {"n": len(tiny), "over": sum(1 for r in tiny if r[ref]["tpot_x"] > cfg.factor),
                 "worst": max((r[ref]["tpot_x"] for r in tiny), default=0.0), "counted": cfg.include_tiny},
        "mult": mult,
        "violations": {"prefix_in_flight": cls.get("prefix_in_flight", 0), "prefix_queued": cls.get("prefix_queued", 0),
                       "tiny_answer": cls.get("tiny_answer", 0),
                       "other": sum(v for k, v in cls.items()
                                    if k not in ("prefix_in_flight", "prefix_queued", "tiny_answer")),
                       "detail": cls},
    }


# ----------------------------------------------------------------------------------------------------------------
# Runs, aggregation, reports
# ----------------------------------------------------------------------------------------------------------------
def run_one(scenario: str, policy_name: str, seed: int = 0, rate: float | None = None, overrides: dict | None = None,
            cost: TrueCost | None = None, cfg: SimConfig | None = None, specs=None, keep_sim: bool = False):
    cost = cost or TrueCost()
    specs = specs if specs is not None else build_scenario(scenario, seed, rate, cost)
    sim = Sim(specs, resolve_policy(policy_name, overrides), cost, cfg, seed, scenario, policy_name).run()
    res = sim.result()
    return (res, sim) if keep_sim else res


def aggregate(runs: list[dict]) -> dict:
    """Seeds of one (scenario, policy): pass counts are summed, worst ratios are the maximum, the rest is the mean."""
    def mean(f):
        return statistics.mean(f(r) for r in runs)
    agg = {"scenario": runs[0]["scenario"], "policy": runs[0]["policy"], "seeds": [r["seed"] for r in runs],
           "n": sum(r["n"] for r in runs), "qps": mean(lambda r: r["qps"]), "makespan": mean(lambda r: r["makespan"]),
           "mean_decode_rows": mean(lambda r: r["steps"]["mean_decode_rows"]),
           "decode_only_s": mean(lambda r: r["steps"]["decode_only"]["s"]),
           "prefill_carrying_s": mean(lambda r: r["steps"]["prefill_carrying_s"]),
           "step_p50": mean(lambda r: r["steps"]["p50"]), "step_p95": mean(lambda r: r["steps"]["p95"]),
           "step_max": max(r["steps"]["max"] for r in runs),
           "preemptions": sum(r["kv"]["preemptions"] for r in runs),
           "recomputed_tokens": sum(r["kv"]["recomputed_tokens"] for r in runs),
           "restored_tokens": sum(r["kv"]["restored_tokens"] for r in runs)}
    for ref in ("R1", "R2"):
        s = [r["slo"][ref] for r in runs]
        worst_t, worst_p = max(s, key=lambda x: x["worst_ttft"]), max(s, key=lambda x: x["worst_tpot"])
        det = collections.Counter()
        for x in s:
            det.update(x["violations"]["detail"])
        agg[ref] = {"ttft_pass": sum(x["ttft_pass"] for x in s), "tpot_pass": sum(x["tpot_pass"] for x in s),
                    "joint_pass": sum(x["joint_pass"] for x in s),
                    "worst_ttft": worst_t["worst_ttft"], "worst_ttft_id": worst_t["worst_ttft_id"],
                    "worst_tpot": worst_p["worst_tpot"], "worst_tpot_id": worst_p["worst_tpot_id"],
                    "worst_stop_tpot": max(x["worst_stop_tpot"] for x in s),
                    "tolerance": min(x["tolerance"] for x in s),
                    "tiny_over": sum(x["tiny"]["over"] for x in s), "tiny_n": sum(x["tiny"]["n"] for x in s),
                    "mult": {m: {k: sum(x["mult"][m][k] for x in s) for k in ("joint", "ttft_only", "tpot_only")}
                             for m in s[0]["mult"]},
                    "violations": dict(det)}
    return agg


def _notes(a: dict) -> str:
    parts = []
    for ref in ("R1", "R2"):
        v = a[ref]["violations"]
        if v:
            parts.append(f"{ref}: " + ", ".join(f"{k} {n}" for k, n in sorted(v.items(), key=lambda kv: -kv[1])))
    if a["R2"]["tiny_over"]:
        parts.append(f"tiny > 10x (not counted) {a['R2']['tiny_over']}/{a['R2']['tiny_n']}")
    if a["preemptions"]:
        parts.append(f"preemptions {a['preemptions']}, recomputed {a['recomputed_tokens']} tok")
    elif a["recomputed_tokens"]:
        parts.append(f"recomputed {a['recomputed_tokens']} tok")
    if a["restored_tokens"]:
        parts.append(f"restored {a['restored_tokens'] / 1e6:.2f} Mtok")
    return "; ".join(parts) or "-"


def _kind(rid) -> str:
    """Kind of the worst request (sum / next / blank), for the table cells."""
    return f" {rid.split('/')[0]}" if rid else ""


def matrix_md(aggs: list[dict]) -> str:
    lines = [f"{LABEL}",
             "",
             "R1 = simulated cold single run, R2 = simulated warm single run (prefix resident); joint = TTFT and TPOT "
             "within 10x; '@ x0.9 / x0.8 / x0.7' = joint pass count if the reference were that much faster on both "
             "metrics; tolerance = 10 / max(worst TTFT, worst TPOT) against R1; 'TPOT at any stop' = worst mean TPOT "
             f"had an answer ended at any token behind the first {TINY_TOKENS + 1}; pass counts are sums over the "
             "seeds, worst ratios the maximum over the seeds.",
             "",
             "| scenario | policy | QPS | R1 joint | R1 worst TTFT | R1 worst TPOT | R1 TPOT at any stop | R1 tolerance | "
             "R1 joint @ x0.9 / x0.8 / x0.7 | R2 joint | R2 worst TTFT | R2 worst TPOT | R2 joint @ x0.9 / x0.8 / x0.7 | "
             "decode rows | decode-only s | notes |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a in aggs:
        r1, r2, n = a["R1"], a["R2"], a["n"]
        m1, m2 = r1["mult"], r2["mult"]
        lines.append(
            f"| {a['scenario']} | {a['policy']} | {a['qps']:.4f} | {r1['joint_pass']}/{n} | {r1['worst_ttft']:.2f}x"
            f"{_kind(r1['worst_ttft_id'])} | {r1['worst_tpot']:.2f}x{_kind(r1['worst_tpot_id'])} | "
            f"{r1['worst_stop_tpot']:.2f}x | {r1['tolerance']:.3f} | "
            f"{m1['0.9']['joint']} / {m1['0.8']['joint']} / {m1['0.7']['joint']} | "
            f"{r2['joint_pass']}/{n} | {r2['worst_ttft']:.1f}x{_kind(r2['worst_ttft_id'])} | {r2['worst_tpot']:.2f}x"
            f"{_kind(r2['worst_tpot_id'])} | {m2['0.9']['joint']} / {m2['0.8']['joint']} / {m2['0.7']['joint']} | "
            f"{a['mean_decode_rows']:.2f} | {a['decode_only_s']:.1f} | {_notes(a)} |")
    return "\n".join(lines)


def run_md(res: dict) -> str:
    s, n = res["steps"], res["n"]
    out = [f"{LABEL}", "",
           f"scenario {res['scenario']}, policy {res['policy']}, seed {res['seed']}: {n} requests, raw QPS "
           f"{res['qps']:.4f} (makespan {res['makespan']:.1f} s)", "",
           "| reference | TTFT pass | TPOT pass | joint | worst TTFT | worst TPOT | tiny answers > 10x | "
           "prefix_in_flight | prefix_queued | tiny_answer | other |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for ref in ("R1", "R2"):
        x, v = res["slo"][ref], res["slo"][ref]["violations"]
        out.append(f"| {ref} {'cold' if ref == 'R1' else 'warm'} | {x['ttft_pass']}/{n} | {x['tpot_pass']}/{n} | "
                   f"{x['joint_pass']}/{n} | {x['worst_ttft']:.2f}x ({x['worst_ttft_id']}) | {x['worst_tpot']:.2f}x "
                   f"({x['worst_tpot_id']}) | {x['tiny']['over']}/{x['tiny']['n']}"
                   f"{'' if x['tiny']['counted'] else ' (not counted)'} | {v['prefix_in_flight']} | "
                   f"{v['prefix_queued']} | {v['tiny_answer']} | {v['other']} |")
    out += ["", "Joint pass if the reference were faster (limit = 10 x multiplier x reference): both / TTFT only / "
                "TPOT only scaled", "",
            "| reference | " + " | ".join(f"x{m:g}" for m in REF_MULTS) + " |", "|---|" + "---:|" * len(REF_MULTS)]
    for ref in ("R1", "R2"):
        m = res["slo"][ref]["mult"]
        out.append(f"| {ref} | " + " | ".join(
            f"{m[f'{k:g}']['joint']} / {m[f'{k:g}']['ttft_only']} / {m[f'{k:g}']['tpot_only']}" for k in REF_MULTS) + " |")
    out += ["",
            f"steps: {s['n']} executed (+{s['empty']} empty), duration p50 {s['p50'] * 1e3:.1f} ms, p95 "
            f"{s['p95'] * 1e3:.0f} ms, max {s['max']:.2f} s; decode-only {s['decode_only']['n']} / "
            f"{s['decode_only']['s']:.1f} s, mixed {s['mixed']['n']} / {s['mixed']['s']:.1f} s, prefill-only "
            f"{s['prefill_only']['n']} / {s['prefill_only']['s']:.1f} s; mean decode rows {s['mean_decode_rows']:.2f}; "
            f"wasted rows {s['wasted_rows']}",
            f"KV: preemptions {res['kv']['preemptions']}, recomputed {res['kv']['recomputed_tokens']} tokens, restored "
            f"{res['kv']['restored_tokens']} tokens, evictions {res['kv']['evictions']}, peak "
            f"{res['kv']['peak_used_pages']}/{res['kv']['pool_pages']} pages",
            f"controller STATS: {res['controller']['stats']}",
            f"controller step model (learned online): {res['controller']['model']}"]
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------------------
# Calibration against the A100 80GB PCIe runs of the v1.3.0 source (2026-12-10)
# ----------------------------------------------------------------------------------------------------------------
POD = ROOT / "results/a100pod"
MEASURED = {
    # run -> (workload, measured facts quoted from docs/forensics/v130_official_failure and bubble_1210 section 11)
    "w03-exact-r3": "burst", "w03-exact-r2": "burst", "official-exact": "sample",
}


def measured_specs(run: str, burst: bool):
    """The requests of a measured run (prompt and output lengths as measured) + what the client saw."""
    rows = list(csv.DictReader((POD / "20261210" / run / "critical_path/requests.csv").open()))
    off = {(b, k): [] for a, b, k, p, s, m in official_requests()}
    shared = {}
    for a, b, k, p, s, m in official_requests():
        off[(b, k)].append(a)
        shared[b] = s
    specs, seen, meas = [], collections.Counter(), {}
    for r in rows:
        b, kind = int(r["book"]), _KIND[r["kind"]]
        arrival = 0.0 if burst else off[(b, kind)][seen[(b, kind)]]
        seen[(b, kind)] += 1
        rid = f"{kind}/{b}/{seen[(b, kind)] - 1}"
        out = int(r["out"])
        specs.append(Spec(rid, b, kind, arrival, int(r["inp"]), min(shared[b], int(r["inp"]) - 1), out,
                          1200 if kind == "sum" else 128))
        first, done = float(r["first"]), float(r["done"])        # sample: relative to the request's own arrival
        meas[rid] = {"official_id": r["id"], "ttft": first, "out": out,
                     "tpot": (done - first) / (out - 1) if out > 1 else None,
                     "done_abs": done if burst else arrival + done}
    return sorted(specs, key=lambda s: s.arrival), meas


def _ref_run(day: str, name: str) -> dict:
    d = json.loads((POD / day / name / "tasks.json").read_text())
    return {r["id"]: r for r in d["stages"][0]["requests"]}


def calibrate(seeds=(0, 1, 2), cfg: SimConfig | None = None, numbers: dict | None = None,
              cost: TrueCost | None = None) -> str:
    """v130 in the sim on the measured requests of W03 (T2) and of the official sample (T1), against the measured
    runs. Ratios use the MEASURED reference runs for both sides (same-pod BF16 cold single run of 12-10; SXM4 warm
    single run of 12-08 for R2), so the comparison isolates the simulated server. `numbers` (optional) receives
    {run: {quantity: (measured, simulated mean)}} for the unit test that guards the calibration."""
    cold, warm = _ref_run("20261210", "ref-single-cold"), _ref_run("20261208", "ref-single")
    out = [LABEL, "", "| quantity | measured (A100 80GB PCIe, v1.3.0 source) | sim v130 (mean of seeds; min .. max) |",
           "|---|---:|---:|"]

    def stat(vals, fmt="{:.2f}"):
        return f"{fmt.format(statistics.mean(vals))} ({fmt.format(min(vals))} .. {fmt.format(max(vals))})"

    def ratios(rows, meas, ref, key):
        res = []
        for r in rows:
            m = meas[r["id"]]
            x = ref[m["official_id"]]
            if key == "ttft":
                res.append((r["ttft"] / (x["ttft_ms"] / 1e3), m["ttft"] / (x["ttft_ms"] / 1e3), r))
            elif r["tpot"] is not None and x.get("tpot_ms") and r["out"] > TINY_TOKENS:
                res.append((r["tpot"] / (x["tpot_ms"] / 1e3), m["tpot"] / (x["tpot_ms"] / 1e3), r))
        return res

    for run, label in (("w03-exact-r3", "W03 burst (T2)"), ("official-exact", "official sample (T1)")):
        burst = MEASURED[run] == "burst"
        specs, meas = measured_specs(run, burst)
        sims = [run_one(label, "v130", seed=s, specs=specs, cfg=cfg, cost=cost) for s in seeds]
        steps = list(csv.DictReader((POD / "20261210" / run / "critical_path/steps.csv").open()))
        m_dec = sum(float(s["dt"]) for s in steps if int(s["pf_tok"]) == 0 and int(s["dec_req"]) > 0)
        m_pf = sum(float(s["dt"]) for s in steps if int(s["pf_tok"]) > 0)
        m_rows = statistics.mean(int(s["dec_req"]) for s in steps if int(s["dec_req"]) > 0)
        m_last = max(m["done_abs"] for m in meas.values())
        out.append(f"| **{label}**: {run} | | |")
        out.append(f"| QPS (60 / last completion) | {60 / m_last:.4f} | {stat([r['qps'] for r in sims], '{:.4f}')} |")
        out.append(f"| makespan s | {m_last:.1f} | {stat([r['makespan'] for r in sims], '{:.1f}')} |")
        # logged step times book the eager launch of a chunk on the step before it (bubble_1210 11.2), and in the
        # sample run the time of a step that follows an idle period contains the idle wait
        pf_note = "logged 142.1, launch-corrected 153.9" if burst else "logged, contains idle waits: not comparable"
        out.append(f"| prefill-carrying steps s ({pf_note}) | {m_pf:.1f} | "
                   f"{stat([r['steps']['prefill_carrying_s'] for r in sims], '{:.1f}')} |")
        out.append(f"| decode-only steps s{' (logged 98.9, launch-corrected 87.1)' if burst else ''} | {m_dec:.1f} | "
                   f"{stat([r['steps']['decode_only']['s'] for r in sims], '{:.1f}')} |")
        out.append(f"| executed steps | {sum(1 for s in steps if int(s['pf_tok']) or int(s['dec_req']))} | "
                   f"{stat([r['steps']['n'] for r in sims], '{:.0f}')} |")
        out.append(f"| mean decode rows per step | {m_rows:.2f} | "
                   f"{stat([r['steps']['mean_decode_rows'] for r in sims])} |")
        out.append(f"| preemptions / recomputed tokens | 0 / 0 | {max(r['kv']['preemptions'] for r in sims)} / "
                   f"{max(r['kv']['recomputed_tokens'] for r in sims)} |")
        tt = [ratios(r["requests"], meas, cold, "ttft") for r in sims]
        tp = [ratios(r["requests"], meas, cold, "tpot") for r in sims]
        out.append(f"| worst TTFT / measured cold reference | {max(x[1] for x in tt[0]):.2f}x | "
                   f"{stat([max(x[0] for x in t) for t in tt])}x |")
        out.append(f"| mean TTFT / measured cold reference | {statistics.mean(x[1] for x in tt[0]):.2f}x | "
                   f"{stat([statistics.mean(x[0] for x in t) for t in tt])}x |")
        summ = [[x for x in t if x[2]["kind"] == "sum"] for t in tp]
        out.append(f"| summaries: worst TPOT / measured cold reference | {max(x[1] for x in summ[0]):.2f}x | "
                   f"{stat([max(x[0] for x in t) for t in summ])}x |")
        out.append(f"| summaries: mean TPOT / measured cold reference | {statistics.mean(x[1] for x in summ[0]):.2f}x | "
                   f"{stat([statistics.mean(x[0] for x in t) for t in summ])}x |")
        # short answers: the client sees their tokens in bundles (the API server delivers several tokens per SSE
        # chunk while its event loop is busy), the simulator delivers one token per step: an upper bound, not a match
        m_next = [1e3 * meas[r["id"]]["tpot"] for r in sims[0]["requests"] if r["kind"] == "next"]
        s_next = [[1e3 * r["tpot"] for r in s["requests"] if r["kind"] == "next"] for s in sims]
        out.append(f"| next-sentence answers: median client TPOT ms (SSE bundling NOT modelled: sim = step time) | "
                   f"{statistics.median(m_next):.1f} | {stat([statistics.median(x) for x in s_next], '{:.1f}')} |")
        nxt = [[x for x in t if x[2]["kind"] != "sum"] for t in tp]
        out.append(f"| ... answers of {TINY_TOKENS + 1}-128 tokens: worst TPOT / measured cold reference (same caveat) | "
                   f"{max(x[1] for x in nxt[0]):.2f}x | {stat([max(x[0] for x in t) for t in nxt])}x |")
        # warm reference (SXM4, another GPU): TTFT passes and the classes of the violations
        wt = [ratios(r["requests"], meas, warm, "ttft") for r in sims]
        out.append(f"| TTFT pass / measured WARM reference (SXM4) | {sum(1 for x in wt[0] if x[1] <= 10)}/60 | "
                   f"{stat([sum(1 for x in t if x[0] <= 10) for t in wt], '{:.1f}')}/60 |")
        if not burst:
            first, in_flight_m, in_flight_s = {}, 0, []
            for sp in specs:
                first.setdefault(sp.book, sp.rid)
            ready_m = {}
            for sp in specs:
                ready_m[sp.book] = min(ready_m.get(sp.book, math.inf), sp.arrival + meas[sp.rid]["ttft"])
            arr = {sp.rid: sp for sp in specs}
            in_flight_m = sum(1 for x in wt[0] if x[1] > 10 and first[x[2]["book"]] != x[2]["id"]
                              and arr[x[2]["id"]].arrival < ready_m[x[2]["book"]])
            for r, t in zip(sims, wt):
                ready = {}
                for row in r["requests"]:
                    ready[row["book"]] = min(ready.get(row["book"], math.inf), row["first"])
                in_flight_s.append(sum(1 for x in t if x[0] > 10 and first[x[2]["book"]] != x[2]["id"]
                                       and x[2]["arrival"] < ready[x[2]["book"]]))
            out.append(f"| ... of the misses: follow-up arrived while its book's prefix was in flight | {in_flight_m} | "
                       f"{stat(in_flight_s, '{:.1f}')} |")
        if numbers is not None:
            numbers[run] = {
                "qps": (60 / m_last, statistics.mean(r["qps"] for r in sims)),
                "worst_ttft_cold": (max(x[1] for x in tt[0]), statistics.mean(max(x[0] for x in t) for t in tt)),
                "mean_ttft_cold": (statistics.mean(x[1] for x in tt[0]),
                                   statistics.mean(statistics.mean(x[0] for x in t) for t in tt)),
                "summary_tpot_cold": (statistics.mean(x[1] for x in summ[0]),
                                      statistics.mean(statistics.mean(x[0] for x in t) for t in summ)),
                "warm_ttft_pass": (sum(1 for x in wt[0] if x[1] <= 10),
                                   statistics.mean(sum(1 for x in t if x[0] <= 10) for t in wt)),
                "decode_rows": (m_rows, statistics.mean(r["steps"]["mean_decode_rows"] for r in sims)),
            }
        # what the measured BF16 reference corresponds to in the reference knobs of the simulator
        cost, c0 = TrueCost(), cfg or SimConfig()
        pf = [(cold[meas[sp.rid]["official_id"]]["ttft_ms"] / 1e3 - c0.ref_fe_tok * sp.prompt)
              / alone_prefill(cost, 0, sp.prompt) for sp in specs if sp.kind == "sum"]
        dec = [cold[meas[sp.rid]["official_id"]]["tpot_ms"] / 1e3
               / cost.decode(1, (sp.prompt + cold[meas[sp.rid]["official_id"]]["output_tokens"] / 2) / 1e6)
               for sp in specs if sp.kind == "sum"]
        out.append(f"| measured cold reference in simulator units: ref_prefill_ratio / ref_decode_ratio (summaries) | "
                   f"{statistics.median(pf):.2f} ({min(pf):.2f} .. {max(pf):.2f}) / {statistics.median(dec):.2f} "
                   f"({min(dec):.2f} .. {max(dec):.2f}) | defaults {c0.ref_prefill_ratio:g} / {c0.ref_decode_ratio:g} |")
        st = sims[0]["controller"]["stats"]
        keys = ("sprint_steps", "bank_steps", "bank_spend_steps", "decode_only_steps", "oc_admits", "oc_paced",
                "sib_steps", "sib_requests", "edf_reorders", "steps_controlled")
        out.append(f"| controller STATS (seed {seeds[0]}) | see below | "
                   f"{', '.join(f'{k} {st.get(k, 0)}' for k in keys)} |")
        out.append(f"| controller's learned step model (seed {seeds[0]}) | see below | {sims[0]['controller']['model']} |")
    out += ["",
            "Measured controller lines for comparison (server.log, last `slo: kappa=` line):",
            "- w03-exact-r3: sprint_steps 437, bank_steps 485, bank_spend_steps 84, decode_only_steps 542, oc_admits 8, "
            "oc_paced 3485, sib_steps 3, sib_requests 15, edf_reorders 9, steps_controlled 5021; model dec [0.01362, "
            "0.00042, 0.01009], mix [0.02469, 0.0757, 0.74029, 0.0], median abs rel err 0.009",
            "- official-exact: sprint_steps 865, bank_steps 45, bank_spend_steps 79, decode_only_steps 89, oc_paced "
            "893, sib_steps 1, sib_requests 5, edf_reorders 1, steps_controlled 8427; model dec [0.01215, 0.00046, "
            "0.01576], mix [0.04261, 0.07085, 0.63827, 0.0], median abs rel err 0.005"]
    return "\n".join(out)


# ----------------------------------------------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------------------------------------------
DEFAULT_MATRIX = ["T1", "T2", "T3", "T4", "T5", "T8", "P@0.05", "P@0.2", "P@0.4", "PN@0.05", "PN@0.2", "PN@0.4"]
# the scenarios the pod queue q26_slo_s8.sh measures, and the candidate with its arms
DECISION_SCENARIOS = ["T1", "SUM@0.05", "OS@0.2", "ILV@0.1", "T2"]
DECISION_POLICIES = ["v130", "v131", "v132-rc4", "v132", "v132-noshed", "v132-edf7", "v132d", "v132-t075", "v132-t050",
                     "v132-k55", "v132-nopar", "v132-k6fix"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", help=f"{', '.join(SCENARIOS)}; 'NAME@rate' sets the Poisson rate")
    ap.add_argument("--rate", type=float, help="arrival rate in req/s where the scenario has one")
    ap.add_argument("--policy", default="v131",
                    help=f"{', '.join(POLICIES)}, or a launcher config (yaml); options can be appended: v132+T_MAX_S=0.5")
    ap.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                    help="override a module attribute of slo_controller (or SLO / PREFIX_DEFER / PREFIX_PIN)")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--json")
    ap.add_argument("--md", action="store_true", help="markdown report instead of the one-line summary")
    ap.add_argument("--matrix", action="store_true", help="scenarios x policies, one markdown table")
    ap.add_argument("--scenarios", nargs="+")
    ap.add_argument("--policies", nargs="+")
    ap.add_argument("--decision", action="store_true",
                    help=f"with --matrix: scenarios {' '.join(DECISION_SCENARIOS)} x policies "
                         f"{' '.join(DECISION_POLICIES)} (the pod queue's scenarios, the candidate and its arms)")
    ap.add_argument("--sweep", action="store_true", help=f"with --scenario P or PN: rates {SWEEP_RATES}")
    ap.add_argument("--calibrate", action="store_true")
    g = ap.add_argument_group("simulated system")
    g.add_argument("--depth", type=int, default=2, help="engine pipeline depth (1 = synchronous)")
    g.add_argument("--pool-tokens", type=int, default=POOL_TOKENS)
    g.add_argument("--host-tier-gib", type=float, default=32.0, help="0 = evicted prefixes are recomputed")
    g.add_argument("--restore-gbps", type=float, default=10.0)
    g.add_argument("--noise", type=float, default=TrueCost.noise)
    g.add_argument("--stall-p", type=float, default=0.0)
    g.add_argument("--stall-s", type=float, default=TrueCost.stall_s)
    g.add_argument("--launch-frac", type=float, default=TrueCost.launch_frac)
    g.add_argument("--plan-ms", type=float, default=TrueCost.plan_s * 1e3,
                   help="engine-thread time before a step's first kernel (assumed; paid when nothing is in flight)")
    g.add_argument("--cost", action="append", default=[], metavar="NAME=VALUE",
                   help="override a TrueCost constant (sensitivity runs), e.g. --cost dec0=0.0186 --cost pf_attn=0.966")
    g = ap.add_argument_group("references")
    g.add_argument("--ref-decode-ratio", type=float, default=SimConfig.ref_decode_ratio)
    g.add_argument("--ref-prefill-ratio", type=float, default=SimConfig.ref_prefill_ratio)
    g.add_argument("--ref-dec-linear", type=float, nargs=2, metavar=("A", "B"),
                   help="reference TPOT = A + B x Mtok on the calibration pod (measured: 0.01186 0.01986) instead of "
                        "the constant --ref-decode-ratio")
    g.add_argument("--include-tiny", action="store_true", help=f"count answers of <= {TINY_TOKENS} tokens in TPOT")
    g.add_argument("--tiny-tokens", type=int, default=TINY_TOKENS)
    a = ap.parse_args(argv)

    env = sorted(k for k in os.environ if k.startswith(("HERMES_SLO_", "HERMES_PREFIX_")))
    if env:
        print(f"warning: {env} are set in the environment and change the option defaults of this run", file=sys.stderr)
    cost = TrueCost(noise=a.noise, stall_p=a.stall_p, stall_s=a.stall_s, launch_frac=a.launch_frac,
                    plan_s=a.plan_ms / 1e3)
    for item in a.cost:
        name, _, val = item.partition("=")
        if name not in {f.name for f in dataclasses.fields(TrueCost)}:
            ap.error(f"--cost {name}: not a TrueCost constant")
        setattr(cost, name, float(val))
    cfg = SimConfig(depth=a.depth, pool_tokens=a.pool_tokens, host_tier_gib=a.host_tier_gib,
                    restore_gbps=a.restore_gbps, ref_decode_ratio=a.ref_decode_ratio,
                    ref_prefill_ratio=a.ref_prefill_ratio, include_tiny=a.include_tiny, tiny_tokens=a.tiny_tokens)
    if a.ref_dec_linear:
        cfg.ref_dec0, cfg.ref_dec_ctx = a.ref_dec_linear
    overrides = {}
    for item in a.set:
        name, _, val = item.partition("=")
        overrides[name] = parse_value(name, val)
    seeds = range(a.seed0, a.seed0 + a.seeds)

    if a.calibrate:
        print(calibrate(tuple(seeds) if a.seeds > 1 else (0, 1, 2), cfg, cost=cost))
        return 0

    if a.matrix or a.sweep:
        scen = [f"{a.scenario}@{r:g}" for r in SWEEP_RATES] if a.sweep else \
            a.scenarios or (DECISION_SCENARIOS if a.decision else DEFAULT_MATRIX)
        pols = [a.policy] if a.sweep else a.policies or (DECISION_POLICIES if a.decision else ["v130", "v131"])
        aggs, raw = [], []
        for s in scen:
            for p in pols:
                runs = [run_one(s, p, seed, a.rate, overrides, cost, cfg) for seed in seeds]
                raw += runs
                aggs.append(aggregate(runs))
                print(f"  done {s} {p}", file=sys.stderr)
        print(matrix_md(aggs))
        if a.json:
            for r in raw:
                r.pop("requests", None)
            pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.json).write_text(json.dumps({"label": LABEL, "overrides": overrides, "aggregate": aggs,
                                                        "runs": raw}, indent=1))
        return 0

    if not a.scenario:
        ap.error("--scenario, --matrix or --calibrate")
    runs = [run_one(a.scenario, a.policy, seed, a.rate, overrides, cost, cfg) for seed in seeds]
    for r in runs:
        if a.md:
            print(run_md(r), "\n")
        else:
            x1, x2 = r["slo"]["R1"], r["slo"]["R2"]
            print(f"[MODEL] {r['scenario']} {r['policy']} seed {r['seed']}: QPS {r['qps']:.4f} | R1 joint "
                  f"{x1['joint_pass']}/{r['n']} worst TTFT {x1['worst_ttft']:.2f}x TPOT {x1['worst_tpot']:.2f}x | R2 "
                  f"joint {x2['joint_pass']}/{r['n']} worst TTFT {x2['worst_ttft']:.1f}x TPOT {x2['worst_tpot']:.2f}x | "
                  f"decode rows {r['steps']['mean_decode_rows']:.2f}, decode-only {r['steps']['decode_only']['s']:.1f} s")
    if len(runs) > 1:
        print(matrix_md([aggregate(runs)]))
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        pathlib.Path(a.json).write_text(json.dumps({"label": LABEL, "overrides": overrides, "runs": runs}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())

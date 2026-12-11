"""Failure 5: a shared document's first request is late -> every follower is late (MODEL, CPU only; ctrl_sim).

Record: A100 80GB PCIe, T2 book 147 (rc5 / rc6 / rc11-family traces), docs/research/hx_1211/profiling_continuation.md
("147번 문서의 공통 TTFT 지연"), short_response_forensics.md ("T2 TTFT 위험"); evidence
`results/a100pod/20261211-profile-audit/prefix-family-147/`. The producer of book 147 was first scheduled 118 s into the
burst; its 119,680-token prefix became usable at ~137.6 s and the five consumers were scheduled 1.0-2.3 s after the pin.
All six requests got their first text within 0.24 s of each other: under a cold per-request reference each follower's
bound is its own cold prefill, so the family passes or fails together with its producer (rc5 / rc6: all six failures
at 0.8x were book 147).

Protection (golden 35de7ca): S3 prefix defer (`hermes.scheduler.prefix_defer`, `HERMES_PREFIX_DEFER=1`: followers wait
for the producer's junction instead of recomputing the document), I-16 junction pin (`HERMES_PREFIX_PIN=1`), I-17 sibling
reserve + sibling step (`slo_controller.sibling_reserve` / `sibling_step`, `HERMES_SLO_SIB_RESERVE=1`), S7 ready-first
(`HERMES_SLO_READY_FIRST=1`). What is tested: (a) a document's prefix is computed once per family, whatever the order;
(b) a follower that was waiting while its producer computed passes or fails WITH it (TTFT ratio at most +0.5 over the
producer's); (c) a follower gets its first token within the sibling reserve's limit (SIB_MAX_S) + two in-flight steps +
one sibling step of the moment it could be served (the later of its family's first token and its own visibility).

NOT covered here: the producer's own lateness (order / capacity: tests 3, 4, 6, 7).
"""
import functools
import random

import pytest

import regress_lib as rl

POL = rl.prod_policy()
T_MAX, SIB_MAX = POL["T_MAX_S"], rl.cs.slo.SIB_MAX_S
# A follower that can be served waits at most for two steps in flight (async scheduling), the sibling step that serves
# it, and, when its suffix pages are not free, the sibling reserve's own limit (SIB_MAX_S: blocks are kept for a
# waiting follower at most that long).
FOLLOW_BOUND_S = SIB_MAX + 2 * T_MAX + 0.5
# in-flight followers' TTFT ratio may exceed their producer's by at most this (they pass or fail with it)
RATIO_SLACK = 0.5


def _staggered(seed, n_docs=6, lo=60_000, hi=200_000):
    """Families whose follow-ups arrive spread over 0.05-2x their producer's cold prefill (some while the prefix is in
    flight, some after), documents 0.3-1.5 prefills apart."""
    rng = random.Random(f"regress:stagger:{seed}")
    rows, t = [], 0.0
    for i, tokens in enumerate(rl.doc_lengths(rng, n_docs, lo, hi)):
        fam = rl.family(rng, 3000 + 7 * i + seed, tokens, arrival=t)
        pf = rl.cs.alone_prefill(rl.cs.TrueCost(), 0, tokens)
        for j, row in enumerate(fam):
            rows.append((t + (0.0 if j == 0 else rng.uniform(0.05, 2.0) * pf),) + row[1:])
        t += rng.uniform(0.3, 1.5) * pf
    return rl.specs(sorted(rows, key=lambda r: r[0]))


SCENARIOS = {
    "burst8": lambda: rl.burst(41, n_docs=8),
    "burst10": lambda: rl.burst(42, n_docs=10, lo=60_000, hi=200_000),
    "stagger1": lambda: _staggered(43),
    "stagger2": lambda: _staggered(44, n_docs=8, lo=45_000, hi=150_000),
}


@functools.lru_cache(maxsize=None)
def _run(name, **ov):
    res, sim = rl.run(SCENARIOS[name](), **ov)
    return res, sim


def _follower_lag(sim):
    """Worst (follower first token - the moment it could be served = max(first token of its family, its own
    visibility)) over all families."""
    worst = (float("-inf"), "")
    for rs in rl.families(sim).values():
        f0 = min(r.token_times[0] for r in rs)
        for r in rs:
            worst = max(worst, (r.token_times[0] - max(f0, r.ready_at), r.request_id))
    return worst


def _inflight_ratio_excess(res, sim):
    """Worst (TTFT ratio of a follower that was visible before its family's first token - ratio of the family's first
    visible request), against the simulated cold per-request reference."""
    rows = {r["id"]: r for r in res["requests"]}
    worst = (float("-inf"), "")
    for rs in rl.families(sim).values():
        lead = min(rs, key=lambda r: (r.ready_at, r.request_id))
        f0 = min(r.token_times[0] for r in rs)
        for r in rs:
            if r is not lead and r.ready_at <= f0:
                worst = max(worst, (rows[r.request_id]["R1"]["ttft_x"] - rows[lead.request_id]["R1"]["ttft_x"],
                                    r.request_id))
    return worst


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_shared_prefix_is_computed_once_and_followers_ride_their_producer(name):
    res, sim = _run(name)
    assert res["kv"]["preemptions"] == 0
    assert rl.computed_prefill_tokens(sim) == rl.needed_prefill_tokens(sim), "a follower recomputed its document"
    excess, rid = _inflight_ratio_excess(res, sim)
    assert excess <= RATIO_SLACK, (rid, excess)
    lag, rid = _follower_lag(sim)
    assert lag <= FOLLOW_BOUND_S, (rid, lag)


def test_counterfactuals_show_the_pattern_on_the_same_inputs():
    """The inputs exercise the failure: without S3 prefix defer followers recompute their document and fall behind
    their producer (its ratio + 0.87 .. 2.78 in the model); without the sibling reserve / ready-first a cached follower
    waits beyond the reserve's own limit (21.7 s in the model)."""
    off = [_run(n, PREFIX_DEFER=False) for n in sorted(SCENARIOS)]
    assert sum(rl.computed_prefill_tokens(s) - rl.needed_prefill_tokens(s) for _, s in off) > 200_000
    assert max(_inflight_ratio_excess(r, s)[0] for r, s in off) > 2 * RATIO_SLACK
    assert max(_follower_lag(s)[0] for _, s in off) > FOLLOW_BOUND_S
    nosib = [_run(n, SIB_RESERVE=False, READY_FIRST=False) for n in sorted(SCENARIOS)]
    assert max(_follower_lag(s)[0] for _, s in nosib) > FOLLOW_BOUND_S

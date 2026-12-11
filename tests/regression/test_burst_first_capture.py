"""Failure 3: burst first-request capture (MODEL, CPU only; real controller code in benchmarks/sim/ctrl_sim.py).

Record: A100 80GB PCIe, rc6 T2, `results/a100pod/20261211-rc6-final/release-burst`; docs/research/hx_1211/
final_validation_1211.md section 2.1. All 60 requests were sent at t = 0, but the engine sees them in frontend order. The
first visible one (a 144.7K-token document, reference TTFT 21.5 s) found the engine idle and its prefill started at
0.12 s; 2.0 s later 54 requests were waiting. EDF reorders only requests that have not started, so every document with
a nearer bound waited ~20 s behind it: worst TTFT 8.27x (0.8x sensitivity 54/60).

Protection (golden 35de7ca): S14 burst settle, `slo_controller.settle_hold` / `settle_note` / the `schedule` wrapper,
config `HERMES_SLO_SETTLE_QUIET_S=0.3`, `HERMES_SLO_SETTLE_MAX_S=2.5`, `HERMES_SLO_SETTLE_MIN_TOKENS=32768`. An idle
engine does not commit to a long cold prefill while requests are still becoming visible (no new one for 0.3 s, at most
2.5 s), so EDF orders the burst first.

Inputs: synthetic documents (seeded lengths, arbitrary ids), longest document first in the send order, and request
visibility spaced below the quiet window. The invariant is an ordering, not an A100 number: the first document the GPU
works on is the burst's earliest-deadline document. Every test also runs the same input with S14 off and requires the
capture there, so the scenario cannot silently stop exercising the pattern.
"""
import functools

import pytest

import regress_lib as rl

QUIET = rl.prod_policy()["SETTLE_QUIET_S"]
MAX_S = rl.prod_policy()["SETTLE_MAX_S"]

# (seed, documents, requests per document, visibility gap in s). Every case makes the whole burst visible within
# SETTLE_MAX_S - SETTLE_QUIET_S with gaps below the quiet window: the regime S14 is built for.
CASES = [(1, 6, 1, 0.20), (2, 10, 1, 0.12), (3, 8, 6, 0.04), (4, 5, 6, 0.06), (5, 7, 3, 0.09)]


def _burst(seed, n_docs, per_doc):
    fam = dict(n_sum=1, n_next=0, n_blank=0) if per_doc == 1 else \
        dict(n_sum=1, n_next=1, n_blank=1) if per_doc == 3 else {}
    return rl.burst(seed, n_docs=n_docs, first="longest", **fam)


@functools.lru_cache(maxsize=None)
def _run(seed, n_docs, per_doc, gap, quiet):
    sp = _burst(seed, n_docs, per_doc)
    res, sim = rl.run(sp, cfg=rl.gap_cfg(gap), SETTLE_QUIET_S=quiet)
    return sp, res, sim


def _prompt_of_book(sp):
    out = {}
    for s in sp:
        out[s.book] = min(out.get(s.book, s.prompt), s.prompt)
    return out


@pytest.mark.parametrize("seed, n_docs, per_doc, gap", CASES)
def test_idle_engine_waits_for_the_burst_and_starts_the_earliest_deadline_document(seed, n_docs, per_doc, gap):
    sp = _burst(seed, n_docs, per_doc)
    assert len(sp) * gap <= MAX_S - QUIET and gap < QUIET       # inside the regime S14 protects
    lens = _prompt_of_book(sp)
    longest, shortest = max(lens, key=lens.get), min(lens, key=lens.get)
    assert sp[0].book == longest                                # the long document is the first one visible

    # without S14 the long head captures the idle GPU (the rc6 pattern): the scenario still has teeth
    _, res_off, sim_off = _run(seed, n_docs, per_doc, gap, 0.0)
    assert rl.first_prefill_book(sim_off) == longest

    # golden: EDF sees the whole burst; all arrivals are equal, so the earliest deadline is the shortest document
    _, res, sim = _run(seed, n_docs, per_doc, gap, QUIET)
    assert rl.first_prefill_book(sim) == shortest, (rl.first_prefill_book(sim), lens)
    assert res["controller"]["stats"].get("settle_episodes", 0) >= 1
    # the shortest document is served first, not after the long one's ~10-20 s prefill
    first = {r.book: r for r in rl.leaders(sim).values()}
    sh = next(r for r in res["requests"] if r["id"] == first[shortest].request_id)
    sh_off = next(r for r in res_off["requests"] if r["id"] == first[shortest].request_id)
    assert sh["R1"]["ttft_x"] < 0.5 * sh_off["R1"]["ttft_x"], (sh["R1"]["ttft_x"], sh_off["R1"]["ttft_x"])


@pytest.mark.parametrize("seed", [6, 7])
def test_realistic_frontend_burst_of_medium_documents(seed):
    """Default frontend of the simulator (4 tokenizer workers, 2 us per prompt token: waves of 4 requests): with
    documents of 40-110K tokens every wave lands within the quiet window, so the hold lasts until the whole burst is
    visible and the shortest document goes first."""
    sp = rl.burst(seed, n_docs=8, lo=40_000, hi=110_000, first="longest")
    lens = _prompt_of_book(sp)
    res, sim = rl.run(sp)
    assert max(r.ready_at for r in sim.reqs) < MAX_S                # the burst is visible within the settle bound
    assert rl.first_prefill_book(sim) == min(lens, key=lens.get)
    _, sim_off = rl.run(sp, SETTLE_QUIET_S=0.0)
    assert rl.first_prefill_book(sim_off) == max(lens, key=lens.get)


def test_a_lone_long_request_pays_at_most_the_quiet_window():
    """The price of S14 stays bounded: a long document arriving alone starts after one quiet window (not MAX_S), and
    a short or cached head is never held."""
    sp = rl.burst(8, n_docs=1, lo=150_000, hi=200_000, n_sum=1, n_next=0, n_blank=0)
    res, sim = rl.run(sp)
    vis = sim.reqs[0].ready_at
    assert QUIET <= sim.steps[0].t_start - vis <= QUIET + 0.05
    short = rl.burst(9, n_docs=1, lo=8_000, hi=20_000, n_sum=1, n_next=0, n_blank=0)   # below SETTLE_MIN_TOKENS
    res, sim = rl.run(short)
    assert sim.steps[0].t_start - sim.reqs[0].ready_at < 0.05

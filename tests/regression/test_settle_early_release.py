"""Failure 4: S14 releases its hold early on a quiet gap (MODEL, CPU only; real controller in ctrl_sim).

Record: A100 80GB PCIe, rc7 T2 repeat (`results/a100pod/20261211-rc7-val`) and rc9 T2 (`results/a100pod/20261211-rc9-core/
release-burst`), docs/research/hx_1211/final_validation_1211.md sections 4 and 7.4. Server log of rc9:
`slo: settle: held 0.445s steps=234 waiting 1->4 running=0 release=quiet head_tokens=144436`. The frontend needed more
than the 0.3 s quiet window between two visible requests, so S14 released with 4 of 60 requests visible; the longest of
those (144K tokens) went first again: worst TTFT 8.29x (0.8x 54/60), rc7 repeat 8.004x.

Golden (35de7ca) does NOT protect against this: the engine cannot see requests that are still being tokenized in the
API process, so a quiet gap longer than SETTLE_QUIET_S ends the hold although the burst has not finished arriving. The
fix direction (not implemented on 12-11): report the API process's in-flight request count to the engine. The xfail
tests below are strict: they turn into failures the day a build waits for the burst, and then the marker goes.

What golden DOES guarantee and is tested here: the hold is bounded by SETTLE_MAX_S (an idle engine never waits longer
for a burst than 2.5 s after the first request became visible).
"""
import functools

import pytest

import regress_lib as rl

QUIET = rl.prod_policy()["SETTLE_QUIET_S"]
MAX_S = rl.prod_policy()["SETTLE_MAX_S"]

REASON = ("S14 early quiet release (rc9 T2: held 0.445 s, 4 of 60 visible, 144K head first, 8.29x): the engine does "
          "not know how many requests the API process is still tokenizing, so a visibility gap > SETTLE_QUIET_S ends "
          "the hold before the burst is complete. Unprotected on golden 35de7ca.")


def _prompt_of_book(sp):
    out = {}
    for s in sp:
        out[s.book] = min(out.get(s.book, s.prompt), s.prompt)
    return out


@functools.lru_cache(maxsize=None)
def _gap_run(seed, n_docs, gap):
    sp = rl.burst(seed, n_docs=n_docs, first="longest", n_sum=1, n_next=0, n_blank=0)
    res, sim = rl.run(sp, cfg=rl.gap_cfg(gap))
    return sp, res, sim


# visibility gaps above the quiet window, whole burst visible before SETTLE_MAX_S: S14 could have waited for it
GAP_CASES = [(11, 5, 0.35), (12, 4, 0.45), (13, 4, 0.55), (14, 6, 0.38)]


@pytest.mark.xfail(strict=True, reason=REASON)
@pytest.mark.parametrize("seed, n_docs, gap", GAP_CASES)
def test_burst_with_visibility_gaps_above_the_quiet_window_starts_the_earliest_deadline_document(seed, n_docs, gap):
    sp, res, sim = _gap_run(seed, n_docs, gap)
    assert QUIET < gap and len(sp) * gap < MAX_S              # the burst was complete before the settle bound
    lens = _prompt_of_book(sp)
    assert rl.first_prefill_book(sim) == min(lens, key=lens.get), (
        f"first document {rl.first_prefill_book(sim)} ({lens[rl.first_prefill_book(sim)]} tokens) of {lens}; "
        f"settle log: {[l for l in sim.log if 'settle:' in l]}")


@pytest.mark.xfail(strict=True, reason=REASON)
@pytest.mark.parametrize("seed", [21, 22])
def test_realistic_frontend_waves_of_long_documents(seed):
    """4 tokenizer workers at 2 us per token: a wave of 4 requests of a 160-205K-token document takes 0.32-0.41 s, so
    the gap between waves exceeds the quiet window although 3 documents (18 requests) are visible within 2.5 s."""
    sp = rl.burst(seed, n_docs=3, lo=160_000, hi=205_000, first="longest")
    res, sim = rl.run(sp)
    assert max(r.ready_at for r in sim.reqs) < MAX_S
    lens = _prompt_of_book(sp)
    assert rl.first_prefill_book(sim) == min(lens, key=lens.get), [l for l in sim.log if "settle:" in l]


@pytest.mark.parametrize("seed, n_docs, gap", GAP_CASES)
def test_the_early_release_reproduces_in_the_model(seed, n_docs, gap):
    """Guards the xfail above against passing vacuously: golden releases on 'quiet' with part of the burst visible and
    the longest document (first in the send order) goes first."""
    sp, res, sim = _gap_run(seed, n_docs, gap)
    lines = [l for l in sim.log if "settle:" in l]
    assert lines and "release=quiet" in lines[0]
    assert rl.first_prefill_book(sim) == sp[0].book == max(_prompt_of_book(sp).items(), key=lambda kv: kv[1])[0]


@pytest.mark.parametrize("seed, gap", [(31, 0.1), (32, 0.25)])
def test_hold_is_bounded_by_settle_max_while_requests_keep_coming(seed, gap):
    """A stream of visible requests closer together than the quiet window never holds an idle engine beyond
    SETTLE_MAX_S after the first one became visible (the hold must not turn into starvation)."""
    sp = rl.burst(seed, n_docs=10, first="longest")              # 60 requests, visible over 6-15 s
    res, sim = rl.run(sp, cfg=rl.gap_cfg(gap))
    first_visible = min(r.ready_at for r in sim.reqs)
    assert max(r.ready_at for r in sim.reqs) > first_visible + MAX_S    # the stream outlasts the bound
    assert sim.steps[0].t_start - first_visible <= MAX_S + 0.05
    assert any("release=max" in l for l in sim.log)

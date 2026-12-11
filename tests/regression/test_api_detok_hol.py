"""Failure 2: API detokenizer head-of-line blocking of a short answer's tail (CPU: asyncio model of the API process +
MODEL of the engine order).

Record: A100 80GB PCIe, rc6 T2 shuffled (`results/a100pod/20261211-rc6-val/release-burst-shuffled`), official INVALID
58/60: en_sum_blank/147/0 and /1 (5 and 4 tokens) at TPOT 43.67x / 51.0x; tail delay 104.8 / 107.3 ms although the GPU
had produced the tokens. docs/research/hx_1211/final_validation_1211.md section 6: vLLM 0.34 primes each request's
DecodeStream with the prompt, so its FIRST detokenizer step is O(prompt) on the API event loop (46-52 ms on the pod), and
the output handler does not yield while engine outputs are queued: two follow-ups' first steps ran before the already
queued tail was written. Section 6.3 (CPU repro with the image's classes): API-FLUSH fixes the queued-tail order
(9.3-15.9 ms -> 0.05-0.15 ms per token) and does NOT help when another first token arrives while the tail is still
being generated; that order is kept away by the engine's short-answer sprint (MODEL, not measured on the A100).

Protection (golden 35de7ca): `hermes.engine.api_flush` installed on AsyncMPClient.get_output_async (`HERMES_API_FLUSH=1`,
vllm_plugin.register; feature_check MISMATCH if not installed: test_image_config_mismatch.py) + the SLO controller's
sprint (`slo_controller.plan_step`, `HERMES_SLO_SPRINT=128`, `HERMES_SLO_SPRINT_T=2.5`, guard S7/S10).

Open on golden (reported, strict xfail below): the interleaved order in the API process itself. Also open and NOT
testable on CPU: API-FLUSH fired 0 times in the 7 rc9 A100 runs (final_validation 7.3), so its A100 effect is unproven.
"""
import functools

import pytest

import api_harness as ah
import regress_lib as rl
from api_harness import out

F = 0.0135                       # MODEL engine step (s), as in the 6.3 CPU repro
REF_TPOT_MS = 0.6                # rc6 reference TPOT of the two failed tiny answers (0.6 / 0.7 ms per token)


def _scenario(n_b, new, prime_c, gap=0, siblings=1, interleave=None):
    """t = 0: the short answer B, two other requests and `siblings` long answers get their first token; their first
    detokenizer steps keep the API loop busy until the new streams C* have their first token (step n_b + gap, or step
    `interleave` while B's tail is still being generated). Returns (engine outputs, first-step CPU seconds)."""
    c_step = n_b + gap if interleave is None else interleave
    last = max(n_b, c_step + 2)
    busy = (c_step + 0.5) * F
    prime = {"B": 0.4 * busy, "S0": 0.3 * busy, "S1": 0.3 * busy + 1e-3}
    prime.update({f"C{j}": p for j, p in enumerate(prime_c[:new])})
    others = ["S0", "S1"] + [f"L{i}" for i in range(siblings)]
    eng = [(0.0, [out("B")] + [out(r) for r in others])]
    for k in range(1, last + 1):
        o = [out("B", fin=k == n_b - 1)] if k < n_b else []
        o += [out(r, fin=k == last) for r in others]
        o += [out(f"C{j}", fin=k == c_step + 1) for j in range(new) if k in (c_step, c_step + 1)]
        eng.append((k * F, o))
    return eng, prime


@functools.lru_cache(maxsize=None)
def _tail(flush, *args, **kw):
    eng, prime = _scenario(*args, **kw)
    res, st = ah.run(eng, prime, flush)
    b = res["B"]
    return b.done - b.first, ah.official_tpot_ms(b, args[0]), st["flushes"], prime


CASES = [  # (B tokens, new streams, their first-step seconds, gap in steps after B's end, long siblings)
    (2, 1, (0.050,), 0, 0), (4, 2, (0.046, 0.052), 0, 1), (5, 2, (0.046, 0.052), 1, 2), (5, 3, (0.02, 0.03, 0.04), 0, 1),
    (8, 2, (0.03, 0.06), 0, 3), (3, 1, (0.08,), 2, 1)]


@pytest.mark.parametrize("n_b, new, prime_c, gap, siblings", CASES)
def test_a_queued_tail_is_written_before_new_streams_take_the_loop(n_b, new, prime_c, gap, siblings):
    tail, tpot, flushes, prime = _tail(True, n_b, new, prime_c, gap, siblings)
    assert flushes >= 1
    assert tail < 0.25 * min(prime_c), tail
    assert tpot <= 10 * REF_TPOT_MS, tpot
    # the same input without API-FLUSH shows the rc6 pattern: the tail waits for every new stream's first step
    tail0, tpot0, _, _ = _tail(False, n_b, new, prime_c, gap, siblings)
    assert tail0 >= sum(prime_c), (tail0, prime_c)
    assert tpot0 > 10 * REF_TPOT_MS


def test_a_lone_request_never_flushes():
    eng = [(k * F, [out("B", fin=k == 6)]) for k in range(7)]
    res, st = ah.run(eng, {"B": 0.03}, True)
    assert st["flushes"] == 0 and res["B"].done is not None


@pytest.mark.xfail(strict=True, reason=(
    "API-FLUSH only flushes what is already queued: a new stream's first token that arrives while the short answer's "
    "tail is still being generated runs its O(prompt) first step before the rest of the tail (final_validation 6.3: "
    "'no improvement' rows). Golden relies on the engine sprint to keep this order away (MODEL only, A100 NOT "
    "MEASURED); the API process itself is unprotected."))
@pytest.mark.parametrize("n_b, at", [(5, 2), (8, 3), (4, 1)])
def test_a_new_stream_inside_the_tail_does_not_delay_it(n_b, at):
    tail, tpot, _, _ = _tail(True, n_b, 2, (0.046, 0.052), interleave=at)
    assert tail < 0.25 * 0.046 and tpot <= 10 * REF_TPOT_MS, (tail, tpot)


# ---------------------------------------------------------------------------------------------------------------
# engine side: the sprint keeps that order away (MODEL)
# ---------------------------------------------------------------------------------------------------------------
SIMS = {"burst": lambda: rl.burst(81, n_docs=8), "stagger": lambda: rl.staggered(82, n_docs=8),
        "stagger-dense": lambda: rl.staggered(84, n_docs=10, lo=45_000, hi=120_000)}


@functools.lru_cache(maxsize=None)
def _tiny_tail_intrusions(name, **ov):
    res, sim = rl.run(SIMS[name](), **ov)
    first = {rid: st[0] for rid, st in rl.sampled_steps(sim).items()}
    starts = {}
    for rid, i in first.items():
        starts.setdefault(i, set()).add(rid)
    n = bad = 0
    for r, steps in rl.tiny_tails(sim):
        n += 1
        bad += any(sim.steps[i].pieces or starts.get(i, set()) - {r.request_id} for i in steps)
    return n, bad


@pytest.mark.parametrize("name", sorted(SIMS))
def test_no_prefill_and_no_other_first_token_inside_a_tiny_answers_tail(name):
    n, bad = _tiny_tail_intrusions(name)
    assert n >= 10 and bad == 0, (n, bad)


def test_without_the_sprint_tiny_tails_are_intruded():
    assert sum(_tiny_tail_intrusions(name, SPRINT_N=0)[1] for name in SIMS) > 0

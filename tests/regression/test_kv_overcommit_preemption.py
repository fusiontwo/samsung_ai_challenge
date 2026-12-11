"""Failure 6: KV overcommit -> preemption -> recomputation (MODEL, CPU only; real controller + FakeKVM in ctrl_sim).

Record: A100 80GB PCIe, 2026-12-10, v1.2.2 W03 (`w03-v122-l1`): 171,058 recomputed tokens, 160K of them from ONE
self-preemption of a 208,473-token prompt at +235 s; 20-25 s of the burst (docs/research/bubble_1210/README.md row B11,
bubbles_w03-v122-l1.md; AGENTS.md 2026-12-10 "171K recomputed tokens"). Overcommit admission lets a prefill outrun the
free blocks; with no decode running, stock vLLM preempts running[-1], which is the prefill itself.

Protection (golden 35de7ca): I-18 `slo_controller.oc_must_pace` + `pace_prefill` (`HERMES_SLO_OC_PACE_IDLE=1`, with
I-13 `HERMES_SLO_OVERCOMMIT=1`): prefill chunks are limited to the blocks free now, also when nothing decodes; a prefill
that cannot advance waits up to OC_IDLE_WAIT_S, then the step goes back to stock vLLM (deadlock resolution).

Golden is NOT protected for returning documents (strict xfail below): when a document comes back after its pages went to
the host tier, the restored request holds pages while a new long prefill grows; the prefill cannot advance for
OC_IDLE_WAIT_S, the fallback hands the step to stock vLLM, and that preempts the prefill (model: 8 of 20 seed x rate
cases of `regress_lib.revisit`, 127-450K recomputed tokens each; SLO still 48/48 in the model). The forensics README
(H3) lists other orders as NOT MEASURED on the A100; this is the model's answer, not an A100 result.
"""
import functools

import pytest

import regress_lib as rl

SCENARIOS = {
    "burst-a": lambda: rl.burst(51, n_docs=8),
    "burst-b": lambda: rl.burst(53, n_docs=10, lo=60_000, hi=200_000, first="longest"),
    "noreuse-0.10": lambda: rl.no_reuse(52, 30, 0.10),
    "noreuse-0.13": lambda: rl.no_reuse(54, 30, 0.13, lo=120_000),
}


@functools.lru_cache(maxsize=None)
def _run(name, **ov):
    return rl.run(SCENARIOS[name](), **ov)


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_overcommitted_prefill_never_preempts_and_nothing_is_recomputed(name):
    res, sim = _run(name)
    assert res["kv"]["preemptions"] == 0, res["kv"]
    assert res["kv"]["recomputed_tokens"] == 0, res["kv"]
    assert res["controller"]["stats"].get("oc_idle_fallback", 0) == 0
    assert res["controller"]["stats"].get("oc_paced_nodecode", 0) > 0          # I-18 actually bound in this input


def test_without_idle_pacing_the_prefill_preempts_itself():
    """Counterfactual I-18 off (I-13 overcommit still on): the same inputs preempt and recompute >100K tokens."""
    for name in ("burst-a", "noreuse-0.10"):
        res, _ = _run(name, OC_PACE_IDLE=False)
        assert res["kv"]["preemptions"] > 0 and res["kv"]["recomputed_tokens"] > 100_000, (name, res["kv"])


@pytest.mark.xfail(strict=True, reason=(
    "Returning documents: a request restored from the host KV tier holds pages while a long prefill grows; after "
    "OC_IDLE_WAIT_S the I-18 fallback hands the step to stock vLLM, which preempts the prefill (model: 8 of 20 "
    "seed x rate cases preempt, 1-3 times, 127-450K recomputed tokens per run). Unprotected on golden 35de7ca; A100 NOT "
    "MEASURED (forensics H3)."))
@pytest.mark.parametrize("seed, rate", [(1, 0.1), (3, 0.2), (6, 0.1), (8, 0.2)])
def test_returning_documents_never_preempt(seed, rate):
    res, sim = rl.run(rl.revisit(seed, rate=rate))
    assert res["kv"]["preemptions"] == 0 and res["kv"]["recomputed_tokens"] == 0, (
        res["kv"], res["controller"]["stats"].get("oc_idle_fallback"))

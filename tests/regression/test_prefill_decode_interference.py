"""Failure 8: prefill-decode interference -> a decode's TPOT allowance is spent by other work (MODEL, CPU only; ctrl_sim).

Record: docs/forensics/v130_official_failure/README.md D1 (v1.3.0 paced decodes at kappa 9.0-9.5 x its OWN decode step =
10.0-11.7x the BF16 reference TPOT by construction), D4 (a step without decodes was the stock full chunk, ~1.6 s at 200K
context), D6 (the 128-token / 2.5 s short-answer sprint paused every other decode without looking at its allowance);
section 6.2 table: stop-anywhere TPOT v1.3.0 11-28x, rc4 6.0-13.2x (sprint guard), candidate 5.9-6.0x. The official
evaluation of v1.3.0 failed on TTFT or TPOT (12-10); the TPOT share of it is NOT DETERMINED.

Protection (golden 35de7ca), `slo_controller.plan_step` and friends:
  S8 / S12 kappa in [KAPPA, KAPPA_MAX] = [3, 6] x the REFERENCE line (`HERMES_SLO_KAPPA_PARITY=1`, `HERMES_SLO_KAPPA_MAX`,
          `HERMES_SLO_REF_DEC0/REF_DEC_CTX`): a request that is paced for its whole answer ends at <= 6x the reference.
  S7 / S10 sprint guard (`HERMES_SLO_SPRINT_GUARD=1`, `HERMES_SLO_SPRINT_GUARD_NEXT=1`): a sprint step does not pause a
          decode whose allowance would go negative.
  S7 step cap (`HERMES_SLO_TMAX_S=1.5`): no step, with or without decodes, is planned longer than T_MAX_S.
Invariant tested: the TPOT of every request, had it stopped at ANY token (the EOS position is the model's), stays
<= KAPPA_MAX x its reference TPOT (+5% for the step-cost noise of the model); no step is planned beyond T_MAX_S.

Not separately proven here: the S12 anchor (in the calibrated model our decode step and the reference line are within a
few % of each other, so "relative to own step" and "relative to the reference" coincide; D1 needs the A100's 0.81-0.90
ratio). Covered by tests/unit/test_slo_controller.py (S12) and by the v1.3.0 counterfactual below.
"""
import functools

import pytest

import regress_lib as rl

POL = rl.prod_policy()
KAPPA_MAX, T_MAX = POL["KAPPA_MAX"], POL["T_MAX_S"]
BOUND = KAPPA_MAX * 1.05

SCENARIOS = {
    "burst": lambda: rl.burst(81, n_docs=8),
    "stagger": lambda: rl.staggered(82, n_docs=8),
    "stagger-dense": lambda: rl.staggered(84, n_docs=10, lo=45_000, hi=120_000),
    "noreuse": lambda: rl.no_reuse(83, 30, 0.1),
}


@functools.lru_cache(maxsize=None)
def _run(name, slow=1.0, policy=None, **ov):
    return rl.run(SCENARIOS[name](), policy=None if policy is None else rl.cs.POLICIES[policy],
                  cost=rl.slowed(slow) if slow != 1.0 else None, **ov)


@pytest.mark.parametrize("name, slow", [("burst", 1.0), ("stagger", 1.0), ("stagger-dense", 1.0), ("noreuse", 1.0),
                                        ("stagger", 1.15), ("stagger-dense", 1.15)])
def test_stop_anywhere_tpot_stays_within_kappa_max_of_the_reference(name, slow):
    res, sim = _run(name, slow)
    assert rl.worst_stop_tpot(res) <= BOUND, rl.worst_stop_tpot(res)
    assert res["slo"]["R1"]["tpot_pass"] == len(sim.reqs)


@pytest.mark.parametrize("name", ["burst", "stagger", "stagger-dense"])
def test_counterfactual_sprint_without_guard_and_v130_break_the_bound(name):
    """Same inputs: the sprint without its guard (D6) and the v1.3.0 policy (D1 + D6) let a stream that stops right
    after a pause end beyond 10x of its reference TPOT."""
    noguard, _ = _run(name, SPRINT_GUARD=False)
    assert rl.worst_stop_tpot(noguard) > 10.0, rl.worst_stop_tpot(noguard)
    old, _ = _run(name, policy="v130")
    assert rl.worst_stop_tpot(old) > 10.0, rl.worst_stop_tpot(old)


@functools.lru_cache(maxsize=None)
def _long(seed, t_max):
    """Three documents of 225-258K tokens (a full 8,192-token chunk at that context costs ~1.8-1.9 s)."""
    return rl.run(rl.burst(seed, n_docs=3, lo=225_000, hi=258_000), T_MAX_S=t_max)


@pytest.mark.parametrize("seed", [91, 92])
def test_no_step_is_longer_than_the_cap_also_without_decodes(seed):
    res, sim = _long(seed, T_MAX)
    assert max(s.dur for s in sim.steps) <= T_MAX * 1.03, max(s.dur for s in sim.steps)
    # counterfactual (D4): without the cap a prefill-only step at this context runs beyond it
    _, sim0 = _long(seed, 0.0)
    assert max(s.dur for s in sim0.steps) > T_MAX * 1.15

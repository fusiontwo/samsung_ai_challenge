"""Failure 7: sustained no-reuse overload -> the queue grows and EDF lets everything behind the late documents fail
(MODEL, CPU only; real controller in ctrl_sim).

Record: v1.3.0 FAILED the official evaluation on 2026-12-10 (organizer e-mail 12:27 KST: about 57% of the requests within
the SLO, 0.0383 req/s, 0 errors). docs/forensics/v130_official_failure/README.md section 3 H13 (HYPOTHESIS, MODEL only:
documents that are not reused, arrivals above the prefill capacity; the simulator reproduces "0.037 req/s, 58%") and
section 6.2 (S11 matrix: no reuse at 0.10 req/s, v1.3.0 112 / 300, candidate 231 / 300). v1.3.5 passed at 0.045 req/s,
close to T8 (no reuse, above capacity, 0.0499-0.052 on the A100 80GB PCIe): the official workload behaves like this
regime (AGENTS.md 2026-12-12 00:20). The cause of the 57% is NOT DETERMINED; this test guards the modelled mechanism.

Protection (golden 35de7ca): S11 `slo_controller.shed_order` via `edf_reorder` (`HERMES_SLO_EDF_SHED=1`,
`HERMES_SLO_SHED_SLACK=0.03`, SHED_MAX_WAIT_S 900 s): Moore-Hodgson over the waiting cold documents; with every bound
reachable the order is exactly EDF. S8 / S12 keep the decode pace at <= kappa_max x the reference also under overload
(`HERMES_SLO_KAPPA_PARITY=1`, `HERMES_SLO_KAPPA_MAX=6.0`, `HERMES_SLO_REF_DEC0/CTX`).

Inputs: every request on its own synthetic document (45-205K tokens), Poisson arrivals, seeds varied; below capacity
also on a GPU 15% slower than the controller's prior.
"""
import functools

import pytest

import regress_lib as rl

N = 40
KAPPA_MAX = rl.prod_policy()["KAPPA_MAX"]
SHED_MAX_WAIT = rl.cs.slo.SHED_MAX_WAIT_S


@functools.lru_cache(maxsize=None)
def _run(seed, rate, slow=1.0, policy=None, **ov):
    pol = None if policy is None else rl.cs.POLICIES[policy]
    return rl.run(rl.no_reuse(seed, N, rate), policy=pol, cost=rl.slowed(slow) if slow != 1.0 else None, **ov)


def _joint(res):
    return res["slo"]["R1"]["joint_pass"]


@pytest.mark.parametrize("rate, slow", [(0.03, 1.0), (0.04, 1.0), (0.03, 1.15)])
@pytest.mark.parametrize("seed", [61, 62])
def test_below_capacity_every_request_meets_its_slo(seed, rate, slow):
    res, sim = _run(seed, rate, slow)
    assert _joint(res) == N, (res["slo"]["R1"]["worst_ttft"], res["slo"]["R1"]["worst_tpot"])
    assert res["kv"]["preemptions"] == 0


# Poisson realisations whose arrival rate over the run is >= ~1.5x the model's no-reuse capacity (~0.05-0.06 req/s
# for these document sizes): sustained overload, not a lucky quiet stretch.
OVERLOAD = [(0.10, 100), (0.10, 102), (0.10, 104), (0.13, 71), (0.13, 73), (0.13, 75)]


@pytest.mark.parametrize("rate, seed", OVERLOAD)
def test_overload_sheds_late_documents_instead_of_failing_everything_behind_them(rate, seed):
    res, sim = _run(seed, rate)
    assert N / max(r.arrival_time for r in sim.reqs) >= 0.085            # the input is an overload
    off, _ = _run(seed, rate, EDF_SHED=False)
    # S11 must buy requests in every overloaded seed, not on average
    assert _joint(res) >= _joint(off) + 4, (_joint(res), _joint(off))
    # nothing is dropped: every request is answered, and none waits for ever behind the shed ones
    assert all(r.out == len(r.token_times) for r in sim.reqs)
    ttft = max(r.token_times[0] - r.arrival_time for r in sim.reqs)
    assert ttft < SHED_MAX_WAIT + 100, ttft
    # the decode pace stays anchored to the reference under overload (D1: v1.3.0 was 10-12x of the reference here)
    assert rl.worst_stop_tpot(res) <= KAPPA_MAX * 1.05, rl.worst_stop_tpot(res)


def test_v130_policy_loses_the_overload_and_breaks_the_tpot_bound():
    """Counterfactual on the same inputs: the v1.3.0 policy (EDF only, kappa relative to its own step) serves fewer
    requests and its stop-anywhere TPOT crosses 10x of the reference (forensics D1)."""
    tot_prod = tot_old = 0
    worst_old = 0.0
    for rate, seed in OVERLOAD[:3]:
        tot_prod += _joint(_run(seed, rate)[0])
        old, _ = _run(seed, rate, policy="v130")
        tot_old += _joint(old)
        worst_old = max(worst_old, rl.worst_stop_tpot(old))
    assert tot_prod >= tot_old + 15, (tot_prod, tot_old)
    assert worst_old > 10.0, worst_old

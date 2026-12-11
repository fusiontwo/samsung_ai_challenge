"""benchmarks/sim/ctrl_sim.py: closed-loop simulator with the real SLO controller in the loop [MODEL, CPU only].

What these tests pin down: the simulator's own mechanics (engine pipeline, determinism, clean-up of the controller
modules), that the presets are the YAML configs, and the two controller properties the simulator exists to screen:
the mean-TPOT bound at every stopping point (v131) and defect D1 of v1.3.0 (kappa relative to the own decode step)."""
import json
import pathlib
import random
import sys
import time

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/sim"))
import ctrl_sim as cs  # noqa: E402
from hermes.scheduler import prefix_defer, slo_controller as slo  # noqa: E402


def _spans(sim):
    """(request, k, t_k - t_1, true batch-1 decode step at its context) for every stopping point k >= 2."""
    for r in sim.reqs:
        tt = r.token_times
        for k in range(2, len(tt) + 1):
            yield r, k, tt[k - 1] - tt[0], sim.cost.decode(1, (r.num_prompt_tokens + k) / 1e6)


def _worst_mean_tpot(sim):
    """Largest running-mean TPOT of the run in units of the request's own batch-1 decode step."""
    return max((span / (k - 1) / own, r.request_id, k) for r, k, span, own in _spans(sim))


def _final_tpot(sim):
    return max((r.token_times[-1] - r.token_times[0]) / (len(r.token_times) - 1)
               / sim.cost.decode(1, (r.num_prompt_tokens + len(r.token_times)) / 1e6)
               for r in sim.reqs if len(r.token_times) > 1)


def _no_reuse(n=24, rate=0.2):
    """Sustained prefill: every request a different book, arrivals faster than the prefill capacity."""
    return cs.scen_pn(random.Random("test:no-reuse"), rate=rate, n=n)


# ----------------------------------------------------------------------------------------------------------------
# presets, clean-up, determinism
# ----------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("name, path", [("v130", "configs/archive/v1.3.0_submission.yaml"),
                                        ("v135-rc7", "configs/production/submission.yaml"),
                                        *sorted(cs.POLICY_CONFIGS.items())])
def test_presets_are_the_configs(name, path):
    """The named policies must be what the launcher would set from the YAML files (same effective options)."""
    cfg, preset = cs.policy_from_config(ROOT / path), cs.POLICIES[name]
    for k in cs.SPECIAL:
        assert cfg[k] == preset[k], k

    def effective(pol):
        return {**cs._DEFAULTS, **{k: v for k, v in pol.items() if k not in cs.SPECIAL}}
    assert effective(cfg) == effective(preset)


def test_run_leaves_the_controller_modules_untouched():
    """A run points slo_controller / prefix_defer at the simulation (options, clock, log, stub vllm modules) and has
    to put everything back: other tests of the process monkeypatch the same modules."""
    before = cs._scalar_options(slo)
    had = {n: sys.modules.get(n) for n in cs._STUB_NAMES}
    pin = prefix_defer.PIN
    res = cs.run_one("T4", "v131", seed=0)
    assert res["controller"]["stats"]["steps_controlled"] > 0          # the real controller did the planning
    assert res["controller"]["failed"] is False
    assert cs._scalar_options(slo) == before
    assert slo.time is time and prefix_defer.time is time
    assert prefix_defer.PIN == pin and not prefix_defer._PINS and not slo.STATS
    assert {n: sys.modules.get(n) for n in cs._STUB_NAMES} == had


def test_overrides_reach_the_controller_and_do_not_leak():
    res = cs.run_one("T4", "v131", seed=0, overrides={"SPRINT_N": 0, "BANK": False})
    assert "sprint_steps" not in res["controller"]["stats"] and "bank_steps" not in res["controller"]["stats"]
    res = cs.run_one("T4", "v131", seed=0)
    assert res["controller"]["stats"]["sprint_steps"] > 0 and res["controller"]["stats"]["bank_steps"] > 0
    assert cs.parse_value("KAPPA", "3") == 3.0 and cs.parse_value("SPRINT_N", "64") == 64
    assert cs.parse_value("READY_FIRST", "0") is False and cs.parse_value("PREFIX_PIN", "on") is True


def test_policy_with_appended_options():
    pol = cs.resolve_policy("v132+T_MAX_S=0.5+KAPPA_MAX=5.5")
    assert pol["T_MAX_S"] == 0.5 and pol["KAPPA_MAX"] == 5.5 and pol["KAPPA_PARITY"] is True
    assert cs.POLICIES["v132"]["T_MAX_S"] == 1.5                        # the preset itself is not changed


def test_pod_scenarios_are_loadgen_traces():
    """SUM / OS / ILV are the scenarios of the pod queue (loadgen --tasks official-sample ...): same send order and,
    for seed 0, the arrival offsets loadgen draws with its default seed."""
    import argparse
    from benchmarks.stress import loadgen
    assert loadgen.parser().get_default("seed") == cs.LOADGEN_SEED
    tasks = [{"ref": b, "kind": k, "n": i} for i, (_, b, k, *_x) in enumerate(cs.official_requests())]
    for name, rate, kinds, order in (("SUM", 0.05, ("sum",), "official"), ("OS", 0.2, None, "official"),
                                     ("ILV", 0.1, None, "interleave")):
        sel = [t for t in tasks if kinds is None or t["kind"] in kinds]
        a = argparse.Namespace(seed=cs.LOADGEN_SEED, arrival="poisson", rate=rate, order=order)
        seq = loadgen.sequence(sel, a)
        specs = cs.build_scenario(name, 0)
        assert [sp.arrival for sp in specs] == pytest.approx(loadgen.arrival_offsets(seq, a))
        assert [(sp.book, sp.kind) for sp in specs] == [(t["ref"], t["kind"]) for t in seq]
    assert len(cs.build_scenario("SUM", 0)) == 10 and len({sp.book for sp in cs.build_scenario("SUM", 0)}) == 10
    assert [sp.book for sp in cs.build_scenario("ILV", 0)[:10]] == sorted({t["ref"] for t in tasks}, key=[
        t["ref"] for t in tasks].index)                                  # first round: every book once


def test_deterministic_by_seed():
    a, b = cs.run_one("T4", "v131", seed=3), cs.run_one("T4", "v131", seed=3)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    c = cs.run_one("T4", "v131", seed=4)
    assert [r["prompt"] for r in c["requests"]] != [r["prompt"] for r in a["requests"]]
    # same workload, another noise seed: other step times, same requests
    specs = cs.build_scenario("T4", 3)
    d = cs.run_one("T4", "v131", seed=5, specs=specs)
    assert [r["prompt"] for r in d["requests"]] == [r["prompt"] for r in a["requests"]]
    assert d["makespan"] != a["makespan"]


# ----------------------------------------------------------------------------------------------------------------
# engine pipeline
# ----------------------------------------------------------------------------------------------------------------
def _late_arrival(depth=2, policy="stock"):
    """A warm follow-up (book 1 cached, 518 tokens to compute) arrives in the middle of another book's cold prefill.
    Stock scheduling: nothing but the engine pipeline decides when it is first scheduled."""
    shared = 70_120                                        # junction at 64 pages = 69,632 tokens
    specs = [cs.Spec("sum/1/0", 1, "sum", 0.0, shared + 30, shared, 20, 1200),
             cs.Spec("sum/2/0", 2, "sum", 14.0, 200_150, 200_120, 20, 1200),
             cs.Spec("next/1/0", 1, "next", 22.0, shared + 30, shared, 20, 128)]
    res, sim = cs.run_one("late", policy, seed=0, specs=specs, cfg=cs.SimConfig(depth=depth), keep_sim=True)
    late = next(r for r in sim.reqs if r.request_id == "next/1/0")
    k = next(s.index for s in sim.steps if s.t_start <= late.ready_at < s.t_end)     # executing when it arrives
    sim.res = res
    return sim, late, k


def test_late_arrival_waits_between_one_and_two_steps():
    """Async scheduling: step k+1 was planned when step k started, so a request that becomes visible during step k
    is first scheduled in step k+2 and waits the rest of step k plus all of step k+1."""
    sim, late, k = _late_arrival(depth=2)
    assert sim.steps[k].pieces and sim.steps[k + 1].pieces          # the other book's prefill chunks
    assert late.first_step == k + 2
    wait = sim.steps[k + 2].t_start - late.ready_at
    assert sim.steps[k + 1].dur <= wait <= sim.steps[k].dur + sim.steps[k + 1].dur
    assert late.token_times[0] >= sim.steps[k + 2].t_end
    # its 518 tokens run in the same step as the other book's chunk and the first token is delivered with that step
    assert late.token_times[0] - sim.steps[k + 2].t_end < sim.steps[k + 3].dur


def test_synchronous_engine_schedules_the_late_arrival_in_the_next_step():
    sim, late, k = _late_arrival(depth=1)
    assert late.first_step == k + 1
    assert 0 <= sim.steps[k + 1].t_start - late.ready_at <= sim.steps[k].dur


def test_s9_late_binding_plans_the_next_step_when_the_long_step_is_done():
    """v132: the follow-up is first scheduled in step k+2 (the sibling step lets the cold prefill sit out). v132d
    (HERMES_SLO_DEFER_S=0.1): schedule() returns empty steps while the chunk runs, so step k+1 is planned when step k
    has finished and already carries the follow-up. Price: the plan is no longer hidden under the previous step."""
    sim, late, k = _late_arrival(policy="v132")
    assert late.first_step == k + 2 and "defer_steps" not in sim.res["controller"]["stats"]
    assert list(sim.steps[late.first_step].num_scheduled_tokens) == ["next/1/0"]       # sibling step
    ttft_overlapped = late.token_times[0] - late.arrival_time

    sim, late, k = _late_arrival(policy="v132d")
    assert late.first_step == k + 1 and sim.res["controller"]["stats"]["defer_steps"] > 20
    assert list(sim.steps[late.first_step].num_scheduled_tokens) == ["next/1/0"]
    wait = sim.steps[k + 1].t_start - late.ready_at
    assert 0 < wait <= sim.steps[k].dur + cs.EMPTY_STEP_S + sim.cost.plan_s + 1e-9      # the rest of step k only
    assert late.token_times[0] - late.arrival_time < ttft_overlapped - 0.3
    # every long step is followed by an idle GPU for the 1 ms engine sleep + the plan
    gaps = [b.t_start - a.t_end for a, b in zip(sim.steps, sim.steps[1:]) if a.dur > 0.2 and b.t_start - a.t_end < 1]
    assert len(gaps) > 20 and min(gaps) == pytest.approx(cs.EMPTY_STEP_S + sim.cost.plan_s, abs=1e-6)


def test_restored_prefix_is_not_blocked_behind_a_preempted_request():
    """Round-robin trace that once stopped the simulated scheduler: a request holds the pages of its restored prefix,
    a preempted cold request is put in front of it and does not fit next to them. The loaded request goes first."""
    res = cs.run_one("ILV@0.1", "v130", seed=3)
    assert res["kv"]["preemptions"] >= 1 and res["kv"]["restored_tokens"] > 0
    assert res["n"] == 60 and all(r["done"] > r["arrival"] for r in res["requests"])


# ----------------------------------------------------------------------------------------------------------------
# controller properties in closed loop
# ----------------------------------------------------------------------------------------------------------------
V131_BOUND = cs.POLICIES["v131"]["KAPPA_MAX"] * cs.POLICIES["v131"]["REF_STEP_RATIO"]      # 6.5 x 0.85 own steps
TOL = 1.05      # step noise (sd 3%) and the error of the online step model; observed excess 0.2-2.3%
MEASURED_REF = dict(ref_dec0=0.01186, ref_dec_ctx=0.01986)      # the cold reference TPOT S12 is calibrated to


def _own_step_bound(policy):
    """Ceiling of the mean TPOT in units of our own batch-1 decode step. S7: kappa_max x REF_STEP_RATIO. S12: kappa_max
    x reference TPOT / own step, which depends on the context (0.89 at 0 .. 0.99 at 208K tokens): its largest value."""
    pol = cs.POLICIES[policy]
    if pol.get("REF_DEC0", 0) > 0:
        return pol["KAPPA_MAX"] * max((pol["REF_DEC0"] + pol["REF_DEC_CTX"] * c) / (pol["OWN_CAL0"] + pol["OWN_CAL_CTX"] * c)
                                      for c in (0.0, 0.07, 0.21))
    return pol["KAPPA_MAX"] * pol["REF_STEP_RATIO"]


@pytest.mark.parametrize("policy", ["v131", "v132", "v132d"])
def test_mean_tpot_bound_at_every_stopping_point(policy):
    """Sustained prefill, no stalls: wherever a request stops, its mean TPOT so far is at most kappa_max x the
    reference's TPOT (TOL: step noise and the online step model). v131: 6.5 x 0.85 own steps (S7's constant); v132
    (margin parity, ceiling 6.0, S12) and v132d (+ late binding): 6.0 x the measured cold reference TPOT of the
    request, i.e. 6.0 x 0.93-0.99 own steps."""
    s12 = cs.POLICIES[policy].get("REF_DEC0", 0) > 0
    bound = _own_step_bound(policy)
    res, sim = cs.run_one("no-reuse", policy, seed=0, specs=_no_reuse(), keep_sim=True,
                          cfg=cs.SimConfig(**MEASURED_REF) if s12 else None)
    assert res["steps"]["stalls"] == 0 and res["controller"]["stats"]["bank_steps"] > 100
    x, rid, k = _worst_mean_tpot(sim)
    assert x <= TOL * bound, (x, rid, k)
    assert x >= 0.9 * bound, "the scenario no longer makes the allowance bind"
    # the same quantity in the report, in units of the R1 reference TPOT (S7: ref_decode_ratio = REF_STEP_RATIO =
    # 0.85; S12: the measured reference line in both), where the bound is the ceiling itself, and the reference
    # tolerance the matrix prints
    r1 = res["slo"]["R1"]
    assert 0.9 * cs.POLICIES[policy]["KAPPA_MAX"] <= r1["worst_stop_tpot"] <= TOL * cs.POLICIES[policy]["KAPPA_MAX"]
    assert r1["worst_stop_tpot"] >= r1["worst_tpot"]
    assert r1["tolerance"] == pytest.approx(10.0 / max(r1["worst_ttft"], r1["worst_tpot"]))


def test_v131_bound_with_siblings_and_the_sprint():
    """Short answers of the same book next to a summary (T5). Without the sprint the bound holds as above. With the
    sprint, SPRINT_GUARD lets a paused decode run over by less than one decode step: it checks that the sprint step
    fits the allowance, the paused request's own next step comes on top (finding of this simulator, see the report)."""
    res, sim = cs.run_one("T5", "v131", seed=0, overrides={"SPRINT_N": 0}, keep_sim=True)
    x, rid, k = _worst_mean_tpot(sim)
    assert x <= TOL * V131_BOUND, (x, rid, k)

    res, sim = cs.run_one("T5", "v131", seed=0, keep_sim=True)
    assert res["controller"]["stats"]["sprint_shared_steps"] > 0
    one_step = max(s.dur for s in sim.steps if not s.pieces)
    for r, k, span, own in _spans(sim):
        bound = V131_BOUND * own * (k - 1)
        # + 20% of one interval: until the step model has seen decode steps, tau comes from its prior (16.4 ms where
        # the simulated step is 13.4 ms + context)
        assert span <= TOL * bound + one_step + 0.2 * V131_BOUND * own, (r.request_id, k, span, bound)


@pytest.mark.xfail(strict=False, reason="SPRINT_GUARD compares the paused decode's allowance with the sprint step "
                                        "only: its first interval ends up to one decode step late (MODEL finding)")
def test_v131_bound_is_strict_with_the_sprint():
    res, sim = cs.run_one("T5", "v131", seed=0, keep_sim=True)
    x, rid, k = _worst_mean_tpot(sim)
    assert x <= TOL * V131_BOUND, (x, rid, k)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_v132_bound_is_strict_with_the_sprint(seed):
    """S10 (SPRINT_GUARD_NEXT): the guard counts the step that decodes the paused request, so the running-mean TPOT
    stays within the bound at every token, the second one included (the xfail above is the rc4 guard)."""
    _, sim = cs.run_one("T5", "v132", seed=seed, keep_sim=True)
    x, rid, k = _worst_mean_tpot(sim)
    assert x <= TOL * _own_step_bound("v132"), (x, rid, k)


def test_v130_sprint_pauses_the_summary_without_a_guard():
    """Defect D6: in v1.3.0 the sprint of the short answers stops the summary's decode for their whole answer."""
    _, sim = cs.run_one("T5", "v130", seed=0, keep_sim=True)
    x, rid, k = _worst_mean_tpot(sim)
    assert k <= 3 and rid.startswith("sum/") and x > 30, (x, rid, k)        # ~0.5-1 s between tokens 1 and 2


def test_v130_rides_kappa_of_its_own_step_and_v131_keeps_the_margin():
    """Defect D1: with prefill work always queued, v1.3.0 paces a summary at kappa 9-9.5 x its OWN decode step, which
    is more than 10x a reference whose step is 15% shorter; v1.3.1 stays at kappa_max 6.5 x 0.85."""
    specs = _no_reuse()
    r130, s130 = cs.run_one("no-reuse", "v130", seed=0, specs=specs, keep_sim=True)
    r131, s131 = cs.run_one("no-reuse", "v131", seed=0, specs=specs, keep_sim=True)
    assert 9.0 <= _final_tpot(s130) <= 9.5 * 1.03
    assert _final_tpot(s131) <= TOL * V131_BOUND
    # the same against the simulated reference (decode step 0.85 x ours): one fails the 10x limit, the other is at 6.5x
    assert r130["slo"]["R1"]["worst_tpot"] > 10.0 and r130["slo"]["R1"]["tpot_pass"] < r130["n"]
    assert r131["slo"]["R1"]["worst_tpot"] <= 6.5 * 1.03 and r131["slo"]["R1"]["tpot_pass"] == r131["n"]


# ----------------------------------------------------------------------------------------------------------------
# calibration and reports
# ----------------------------------------------------------------------------------------------------------------
def test_calibration_against_the_a100_runs():
    """v130 on the measured requests of W03 and of the official sample stays near the A100 80GB PCIe runs of
    2026-12-10 (v1.3.0 source). Guards the cost model and the scheduler model, not the controller."""
    if not (cs.POD / "20261210/w03-exact-r3/critical_path/requests.csv").exists():
        pytest.skip("measured runs not in this checkout")
    num = {}
    cs.calibrate(seeds=(0,), numbers=num)
    w03, sample = num["w03-exact-r3"], num["official-exact"]
    assert w03["qps"][1] == pytest.approx(w03["qps"][0], rel=0.03)                       # 0.2482 measured
    assert w03["worst_ttft_cold"][1] == pytest.approx(w03["worst_ttft_cold"][0], rel=0.05)   # 8.36x
    assert w03["summary_tpot_cold"][1] == pytest.approx(w03["summary_tpot_cold"][0], rel=0.08)   # 2.47x
    assert w03["decode_rows"][1] == pytest.approx(w03["decode_rows"][0], rel=0.05)       # 1.71
    assert sample["qps"][1] == pytest.approx(sample["qps"][0], rel=0.005)                # arrival-bound
    assert sample["worst_ttft_cold"][1] == pytest.approx(sample["worst_ttft_cold"][0], rel=0.08)
    assert abs(sample["warm_ttft_pass"][1] - sample["warm_ttft_pass"][0]) <= 3           # 50 of 60


def test_cli_labels_everything_as_model(capsys, tmp_path):
    out = tmp_path / "m.json"
    assert cs.main(["--matrix", "--scenarios", "T4", "--policies", "v130", "v131", "--json", str(out)]) == 0
    text = capsys.readouterr().out
    assert text.startswith("MODEL") and "not a measurement" in text
    assert "| T4 | v130 |" in text and "| T4 | v131 |" in text
    data = json.loads(out.read_text())
    assert data["label"].startswith("MODEL") and len(data["aggregate"]) == 2
    assert cs.main(["--scenario", "T4", "--policy", "v131", "--set", "KAPPA=3.0", "--md"]) == 0
    text = capsys.readouterr().out
    assert text.startswith("MODEL") and "R2 warm" in text


# ----------------------------------------------------------------------------------------------------------------
# S11 overload order (MODEL)
# ----------------------------------------------------------------------------------------------------------------
def test_overload_order_keeps_more_requests_within_the_bound_when_cold_documents_queue():
    """No reuse, arrivals above the prefill capacity: EDF serves the documents that have lost their bound first;
    the Moore-Hodgson order keeps the largest set that can still meet it."""
    gain = 0
    for seed in (0, 1):
        on, off = cs.run_one("PN@0.05", "v132", seed=seed), cs.run_one("PN@0.05", "v132-noshed", seed=seed)
        assert on["n"] == off["n"]
        assert on["controller"]["stats"]["shed_reorders"] > 0 and not off["controller"]["stats"].get("shed_reorders")
        assert not on["controller"]["stats"].get("shed_errors")
        gain += on["slo"]["R1"]["joint_pass"] - off["slo"]["R1"]["joint_pass"]
    assert gain >= 5, gain


@pytest.mark.parametrize("scenario", ["T1", "T5", "OS@0.2"])
def test_overload_order_is_the_edf_order_without_overload(scenario):
    on, off = cs.run_one(scenario, "v132", seed=0), cs.run_one(scenario, "v132-noshed", seed=0)
    assert not on["controller"]["stats"].get("shed_reorders")
    assert on["qps"] == off["qps"] and on["slo"] == off["slo"]

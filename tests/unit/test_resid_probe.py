"""benchmarks/sim/resid_probe.py and benchmarks/analysis/step_model_error.py: step-time prediction error of the SLO
controller [MODEL / analysis tools, CPU only].

What these tests pin down: the probe records exactly the (prediction, observation) pairs the controller logs, it does
not disturb the simulator, its injections stay on the truth side (references untouched), the trace parser reads the
controller's own lines, and the property the probe was written to check: the mean-TPOT allowance is closed-loop (it
charges the time that really passed), so a step model that under-predicts the mixed steps by 30% does not move the
worst running-mean TPOT away from the ceiling."""
import csv
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (ROOT / "benchmarks/sim", ROOT / "benchmarks/analysis"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import ctrl_sim as cs  # noqa: E402
import resid_probe as rp  # noqa: E402
import step_model_error as sme  # noqa: E402

KAPPA_MAX = cs.POLICIES["v132"]["KAPPA_MAX"]


def test_probe_without_injection_is_the_plain_simulator():
    res, sim = rp.run_one("T5", "v132", 0, "none")
    plain = cs.run_one("T5", "v132", seed=0, cfg=cs.SimConfig(**rp.REF))
    assert res["qps"] == plain["qps"] and res["slo"] == plain["slo"]
    assert len(sim.pairs) == len(sim.steps) and not any(s.stalled for s in sim.steps)


def test_pairs_are_the_controllers_own_trace_lines(tmp_path):
    """HERMES_SLO_TRACE lines of the same run: `pred=` / `actual=` (3 decimals) are the probe's pairs, and
    step_model_error.py reads them into the same classes."""
    cost = cs.TrueCost()
    sim = rp.ProbeSim(cs.build_scenario("T5", 0, None, cost), cs.resolve_policy("v132+TRACE=1"), cost,
                      cs.SimConfig(**rp.REF), 0, "T5", "v132").run()
    log = tmp_path / "server.log"
    log.write_text("".join(f"[hermes] (pid 1) slo: {line}\n" for line in sim.log))
    by = sme.trace_pairs(log)
    assert sum(len(v) for v in by.values()) == len(sim.pairs) > 1000
    for c in rp.CLASSES:
        mine = [(p, a) for k, p, a in sim.pairs if k == c]
        assert len(by.get(c, [])) == len(mine), c
        for (p0, a0), (p1, a1) in zip(by.get(c, []), mine):
            assert p0 == pytest.approx(p1, abs=6e-4) and a0 == pytest.approx(a1, abs=6e-4)
    stats = sme.error_stats(by["decode-only"])
    assert stats["n"] == len(by["decode-only"]) and abs(stats["p50_rel"]) < 0.15


def test_injection_is_on_the_truth_side_only():
    base, _ = rp.run_one("T5", "v132", 0, "none")
    slow, sim = rp.run_one("T5", "v132", 0, "mix130")
    ref = {q["id"]: (q["R1"]["ttft_ref"], q["R1"]["tpot_ref"]) for q in base["requests"]}
    assert ref == {q["id"]: (q["R1"]["ttft_ref"], q["R1"]["tpot_ref"]) for q in slow["requests"]}
    assert slow["makespan"] > base["makespan"]
    assert slow["steps"]["stalls"] == 0


def test_one_stall_lands_on_one_step():
    base, _ = rp.run_one("T5", "v132", 0, "none")
    for inject in ("stall", "stallany"):
        res, sim = rp.run_one("T5", "v132", 0, inject, 0.4 * base["makespan"])
        stalled = [s for s in sim.steps if s.stalled]
        assert len(stalled) == 1 and stalled[0].dur > rp.STALL_S
        if inject == "stall":
            assert stalled[0].pieces and stalled[0].rows


@pytest.mark.parametrize("inject", ["mix130", "mixrand"])
def test_closed_loop_allowance_absorbs_a_30_percent_underprediction_of_the_mixed_steps(inject):
    """Sustained prefill under long answers (no reuse): every mixed step, or a random 30% of them, takes 1.3x what
    the truth model says. The final TPOT and the running mean at every stopping point stay at the ceiling
    (observed 5.9-6.1x for a ceiling of 6.0; without injection 5.9-6.0x)."""
    for seed in (0, 1):
        res, sim = rp.run_one("PN@0.07", "v132", seed, inject)
        r1 = res["slo"]["R1"]
        assert r1["tpot_pass"] == r1["n"]
        assert 0.9 * KAPPA_MAX <= r1["worst_tpot"] <= 1.05 * KAPPA_MAX, r1["worst_tpot"]
        assert r1["worst_stop_tpot"] <= 1.08 * KAPPA_MAX, r1["worst_stop_tpot"]
        err = rp.error_stats(sim.pairs)
        assert err["mixed-full"]["p95_ms"] > 50          # the under-prediction is really there


def test_over_requests_names_the_step_behind_the_gap():
    # v132-rc8 = the policy of the audit (step cap 1.0 s); the case is a fixed seed that has such an answer
    base, _ = rp.run_one("T2", "v132-rc8", 0, "none")
    res, sim = rp.run_one("T2", "v132-rc8", 0, "stallany", 0.4 * base["makespan"])
    over = rp.over_requests(res, sim)
    assert any(o["tpot_x"] > rp.OVER_X for o in over)
    assert all(o["stop_x"] > rp.OVER_X and o["stop_x"] >= o["tpot_x"] and o["stop_token"] <= o["out"] for o in over)
    assert max(o["stop_x"] for o in over) == pytest.approx(res["slo"]["R1"]["worst_stop_tpot"])
    # the 2 s stall of this run sits on a decode-only step: no prefill allowance was involved
    assert all(o["step_prefill_tokens"] == 0 and o["step_s"] > rp.STALL_S for o in over)
    assert "next/48" in rp.over_table([{"scenario": "T2", "inject": "stallany", "over": over}])


# ----------------------------------------------------------------------------------------------------------------
# step_model_error.py
# ----------------------------------------------------------------------------------------------------------------
def test_trace_lines_and_classes(tmp_path):
    log = tmp_path / "server.log"
    log.write_text(
        "[hermes] (pid 7) slo: plan t=1.000 inflight_end=1.010 allow=0.144 kappa=6.00 n_dec=1 start=0 p_allow=0 bind=None\n"
        "[hermes] (pid 7) slo: step done t=1.015 n_pf=0 attn=0.000 n_dec=1 pred=0.015 actual=0.016\n"
        "[hermes] (pid 7) slo: step done t=1.115 n_pf=0 attn=0.000 n_dec=2 pred=0.015 actual=0.115\n"
        "[hermes] (pid 7) slo: step done t=1.815 n_pf=7616 attn=0.087 n_dec=1 pred=0.650 actual=0.700\n"
        "[hermes] (pid 7) slo: step done t=2.015 n_pf=1088 attn=0.010 n_dec=1 pred=0.100 actual=0.200\n"
        "[hermes] (pid 7) slo: step done t=2.915 n_pf=7616 attn=0.150 n_dec=0 pred=1.000 actual=0.900\n"
        "something else\n")
    by = sme.trace_pairs(log)
    assert {k: len(v) for k, v in by.items()} == {"decode-only": 2, "mixed-full": 1, "mixed-partial": 1,
                                                 "prefill-only": 1}
    s = sme.error_stats(by["decode-only"])
    assert s["max_under_ms"] == pytest.approx(100.0) and s["over_30pct"] == 0.5
    assert sme.error_stats(by["prefill-only"])["bias_ms"] == pytest.approx(-100.0)
    assert sme.error_stats([]) is None
    # a run without trace lines: only the stat line's median is left
    log.write_text("[hermes] (pid 7) slo: kappa=3.00 stats={'updates': 500} model={'dec': [0.012, 0.0, 0.01], "
                   "'median_abs_rel_err': 0.004, 'dec_ref_ms': 14.2}\n"
                   "[hermes] (pid 7) slo: kappa=3.00 stats={'updates': 1000} model={'median_abs_rel_err': 0.02}\n")
    assert sme.trace_pairs(log) == {} and sme.stat_line_medians(log) == [0.004, 0.02]


def test_decode_overruns_split_by_the_launch_of_the_next_chunk(tmp_path):
    rows = [dict(dt=0.015, pf_tok=0, dec_req=1)] * 20
    rows = rows + [dict(dt=0.120, pf_tok=0, dec_req=1), dict(dt=0.600, pf_tok=7616, dec_req=1)]      # launch booked
    rows = rows + [dict(dt=0.015, pf_tok=0, dec_req=1)] * 5 + [dict(dt=0.415, pf_tok=0, dec_req=1)]  # a real stall
    rows = rows + [dict(dt=0.015, pf_tok=0, dec_req=1)] * 5
    with open(tmp_path / "steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["dt", "pf_tok", "dec_req"])
        w.writeheader()
        w.writerows(rows)
    o = sme.decode_overruns(tmp_path)
    assert (o["decode_only"], o["over"], o["launch"]) == (32, 2, 1)
    assert o["pure_ms"] == [pytest.approx(400.0)]
    assert "> 100 ms: 1" in sme.fmt_overruns(o)


def test_client_tpot_against_the_controllers_ceiling(tmp_path):
    """A request at 100K tokens of context: reference TPOT line 13.85 ms, own step line 14.70 ms."""
    p = tmp_path / "requests.jsonl"
    p.write_text('{"id": "a", "input_tokens": 99500, "output_tokens": 1001, "ttft_s": 10.0, "e2e_s": 93.076, "error": null}\n'
                 '{"id": "b", "input_tokens": 99998, "output_tokens": 5, "ttft_s": 1.0, "e2e_s": 1.4, "error": null}\n'
                 '{"id": "c", "input_tokens": 100, "output_tokens": 1, "ttft_s": 1.0, "e2e_s": 1.0, "error": null}\n'
                 '{"id": "d", "input_tokens": 100, "output_tokens": 50, "ttft_s": 1.0, "e2e_s": 9.0, "error": "timeout"}\n')
    rows = sme.client_tpots(p)
    assert [r[0] for r in rows] == ["a", "b"]
    ref = sme.target_ratios(rows, "ref")
    assert ref[0][1] == "b" and ref[1][0] == pytest.approx(6.0, rel=1e-3)        # a: 83.076 ms per token = 6.0x
    assert sme.target_ratios(rows, "own")[1][0] == pytest.approx(0.083076 / 0.0147, rel=1e-3)
    d = tmp_path / "critical_path"
    d.mkdir()
    (d / "requests.csv").write_text("id,kind,book,inp,out,max_tokens,arrive,first,done,err\n"
                                    "a,en_sum,1,99500,1001,1200,0.0,10.0,93.076,\n"
                                    "e,en_sum,1,99500,1001,1200,0.0,,,\n")
    assert sme.target_ratios(sme.client_tpots(d), "ref")[0][0] == pytest.approx(6.0, rel=1e-3)


def test_replay_reconstructs_the_step_shapes(tmp_path):
    """One request: 3 chunks of prefill (the last one finishes the prompt), then 40 decode-only steps of 15 ms."""
    prompt, chunk = 20000, 7616
    steps, t = [], 0.0
    for k, n in enumerate((chunk, chunk, prompt - 2 * chunk)):
        steps.append(dict(k=k, t0=round(t, 4), t1=round(t + 0.6, 4), dt=0.6, cls="prefill-only", pf_tok=n, pf_req=1,
                          dec_tok=0, dec_req=0))
        t += 0.6
    ft = t
    for k in range(40):
        steps.append(dict(k=3 + k, t0=round(t, 4), t1=round(t + 0.015, 4), dt=0.015, cls="decode-only", pf_tok=0,
                          pf_req=0, dec_tok=1, dec_req=1))
        t += 0.015
    with open(tmp_path / "steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(steps[0]))
        w.writeheader()
        w.writerows(steps)
    with open(tmp_path / "engine_requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "prompt", "out", "hit_gpu", "hit_host", "computed", "preempt", "queue_s",
                                          "prefill_s", "decode_s", "arrive_s"])
        w.writeheader()
        w.writerow(dict(id="a", prompt=prompt, out=41, hit_gpu=0, hit_host=0, computed=prompt, preempt=0, queue_s=0.0,
                        prefill_s=ft, decode_s=t - ft, arrive_s=0.0))
    by, cov = sme.replay_pairs(tmp_path)
    assert cov["steps"] == cov["used"] == 43 and cov["ambiguous_prefill"] == cov["ambiguous_decode"] == 0
    assert cov["finished"] == cov["finished_on_time"] == 1
    assert len(by["prefill-only"]) == 3 and len(by["decode-only"]) == 40
    # the online fit has seen 15 ms decode steps: the last predictions are close to them
    assert by["decode-only"][-1][0] == pytest.approx(0.015, rel=0.15)

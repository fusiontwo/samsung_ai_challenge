"""slo_eval.py / slo_forensics.py: attainment against several references, official TPOT rules, violation classes."""
import json

from benchmarks.analysis import slo_forensics as sf
from benchmarks.evaluation import gates, slo_eval


def _run(tmp_path, name, rows, duration=100.0, offsets=None):
    """rows: id -> (ttft_s, tpot_ms or None, output_tokens, score)"""
    d = tmp_path / name
    d.mkdir()
    reqs, tasks = [], []
    for seq, (i, (ttft, tpot, n, score)) in enumerate(rows.items()):
        kind = i.split("/")[0]
        reqs.append({"id": i, "kind": kind, "ref": i.split("/")[1], "score": score, "output_tokens": n, "error": None})
        tasks.append({"seq": seq, "id": i, "kind": kind, "ttft_ms": ttft * 1e3, "tpot_ms": tpot, "output_tokens": n})
    (d / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in reqs))
    (d / "tasks.json").write_text(json.dumps({"seed": 1, "stages": [{"name": "x", "type": "burst", "requests": tasks}]}))
    ov = {"num_requests": len(rows), "num_errors": 0, "duration_s": duration,
          "req_throughput": round(len(rows) / duration, 4)}
    (d / "summary.json").write_text(json.dumps({"overall": ov}))
    if offsets is not None:
        (d / "trace.json").write_text(json.dumps({"requests": [{"id": i, "offset": o} for i, o in offsets.items()]}))
    return d


REF_COLD = {"en_sum/1/0": (10.0, 14.0, 900, 0.40), "en_sum_next/1/0": (10.0, 12.0, 30, 1.0),
            "en_sum_blank/1/0": (10.0, 0.5, 4, 1.0), "en_sum_blank/1/1": (10.0, None, 1, 0.0)}
REF_WARM = {**REF_COLD, "en_sum_next/1/0": (0.5, 12.0, 30, 1.0), "en_sum_blank/1/0": (0.5, 0.5, 4, 1.0),
            "en_sum_blank/1/1": (0.5, None, 1, 0.0)}


def test_attainment_differs_by_reference_and_valid_qps_needs_every_request(tmp_path):
    cand = {"en_sum/1/0": (12.0, 60.0, 900, 0.41),          # TPOT 4.3x
            "en_sum_next/1/0": (11.0, 13.0, 30, 1.0),       # arrived during the book's prefill: 1.1x cold, 22x warm
            "en_sum_blank/1/0": (0.6, 6.0, 4, 1.0),         # tiny answer: 12x the reference's 0.5 ms
            "en_sum_blank/1/1": (0.6, 3.0, 2, 0.0)}         # reference TPOT undefined (1 token): not checkable
    c = gates.load_run(_run(tmp_path, "cand", cand, duration=40.0))
    res = slo_eval.evaluate(c, {"R1": gates.load_run(_run(tmp_path, "r1", REF_COLD)),
                                "R2": gates.load_run(_run(tmp_path, "r2", REF_WARM))},
                            acc_ref=gates.load_run(_run(tmp_path, "acc", REF_COLD)))
    r1, r2 = res["references"]["R1"], res["references"]["R2"]
    assert (r1["ttft_violations"], r1["tpot_violations"], r1["both_violations"]) == (0, 1, 0)
    assert r1["joint_attainment"] == 0.75 and r1["valid_qps"] == 0.0 and r1["goodput_rps"] == round(3 / 40.0, 4)
    assert r1["tpot_unchecked"] == 1 and r1["worst_tpot_id"] == "en_sum_blank/1/0" and r1["worst_tpot_ratio"] == 12.0
    assert (r2["ttft_violations"], r2["tpot_violations"]) == (1, 1) and r2["joint_attainment"] == 0.5
    assert r2["worst_ttft_ratio"] == 22.0
    assert r1["internal"]["pass"] is False and r1["internal"]["factor"] == 7.0
    # accuracy: workload means, a zero baseline cannot be undercut
    assert res["accuracy"]["mean_ratio"] == round((0.41 + 1 + 1 + 0) / (0.40 + 1 + 1 + 0), 4)
    assert res["accuracy"]["min_ratio"] == 1.0 and res["accuracy"]["zero_baseline_requests"] == 1
    # a run that meets everything is valid at its raw QPS
    ok = {k: (v[0], v[1], v[2], v[3]) for k, v in REF_COLD.items()}
    c2 = gates.load_run(_run(tmp_path, "cand2", ok, duration=50.0))
    r = slo_eval.against(c2, gates.load_run(tmp_path / "r1"))
    assert r["joint_attainment"] == 1.0 and r["valid_qps"] == r["raw_qps"] == 0.08 and r["internal"]["pass"]


def test_an_error_counts_against_every_attainment(tmp_path):
    d = _run(tmp_path, "cand", dict(REF_COLD))
    rows = [json.loads(x) for x in (d / "requests.jsonl").read_text().splitlines()]
    rows[1]["error"] = "timeout"
    (d / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    r = slo_eval.against(gates.load_run(d), gates.load_run(_run(tmp_path, "r1", REF_COLD)))
    assert r["num_errors"] == 1 and r["joint_attainment"] == 0.75 and r["valid_qps"] == 0.0
    assert r["ttft_attainment"] == 0.75 and r["tpot_attainment"] == 0.75


def test_violation_classes(tmp_path):
    cand = {"en_sum/1/0": (12.0, 15.0, 900, 0.4),            # first token at t = 12
            "en_sum_next/1/0": (9.0, 13.0, 30, 1.0),         # arrived at 3: waited for the prefix (own prefill 10 s)
            "en_sum_blank/1/0": (8.0, 0.5, 4, 1.0),          # arrived at 20, prefix ready since 12: the server's doing
            "en_sum_blank/1/1": (0.6, None, 1, 0.0),
            "en_sum/2/0": (150.0, 15.0, 900, 0.4),           # cold document queued
            "en_sum_next/2/0": (150.0, 200.0, 30, 1.0),      # prefix queued (150 s > its book's 10 s) + stalled answer
            "en_sum_blank/2/0": (0.7, 9.0, 4, 1.0)}          # tiny answer
    offs = {"en_sum/1/0": 0.0, "en_sum_next/1/0": 3.0, "en_sum_blank/1/0": 20.0, "en_sum_blank/1/1": 21.0,
            "en_sum/2/0": 30.0, "en_sum_next/2/0": 30.0, "en_sum_blank/2/0": 400.0}
    ref = dict(REF_WARM)
    ref.update({k.replace("/1/", "/2/"): v for k, v in REF_WARM.items()})
    c = gates.load_run(_run(tmp_path, "cand", cand, offsets=offs))
    r = gates.load_run(_run(tmp_path, "ref", ref))
    res = sf.classify(c, r, sf.arrivals(tmp_path / "cand", c["reqs"]))
    by = {row["id"]: row["causes"] for row in res["rows"]}
    assert by == {"en_sum_next/1/0": ["prefix_in_flight"], "en_sum_blank/1/0": ["warm_delayed"],
                  "en_sum/2/0": ["cold_queued"], "en_sum_next/2/0": ["prefix_queued", "stalled_short"],
                  "en_sum_blank/2/0": ["tiny_answer"]}
    assert res["unavoidable_under_this_reference"] == 1 and res["violating_requests"] == 5


def test_cold_reference_derived_from_a_sequential_run(tmp_path):
    warm = gates.load_run(_run(tmp_path, "seq", REF_WARM))
    cold = slo_eval.derive_cold(warm)
    assert {i: r["ttft_ms"] for i, r in cold["reqs"].items()} == {i: 10_000.0 for i in REF_WARM}
    assert cold["reqs"]["en_sum_next/1/0"]["tpot_ms"] == 12.0            # TPOT stays the request's own
    assert warm["reqs"]["en_sum_next/1/0"]["ttft_ms"] == 500.0           # the input run is not modified


# ---- reference robustness (2026-12-10): sensitivity, margins, tiny answers, schema rows, session tables ----

FLAT_REF = {i: (10.0, 10.0, 20, 1.0) for i in ("en_sum/1/0", "en_sum_next/1/0", "en_sum_next/1/1",
                                               "en_sum_blank/1/0", "en_sum_blank/1/1")}
# TTFT ratios 2 / 5.5 / 6.5 / 7.5 / 9.5, TPOT ratios 1 / 8.5 / 2 / 3 / 4: everything passes at 10x
SPREAD = {"en_sum/1/0": (20.0, 10.0, 900, 1.0), "en_sum_next/1/0": (55.0, 85.0, 30, 1.0),
          "en_sum_next/1/1": (65.0, 20.0, 30, 1.0), "en_sum_blank/1/0": (75.0, 30.0, 20, 1.0),
          "en_sum_blank/1/1": (95.0, 40.0, 20, 1.0)}


def _spread(tmp_path, **kw):
    return slo_eval.evaluate(gates.load_run(_run(tmp_path, "cand", SPREAD, duration=50.0)),
                             {"R1": gates.load_run(_run(tmp_path, "ref", FLAT_REF))}, **kw)


def test_sensitivity_to_a_faster_reference(tmp_path):
    r = _spread(tmp_path)["references"]["R1"]
    s = r["sensitivity"]
    assert list(s["both"]) == ["1.0", "0.9", "0.8", "0.7", "0.6", "0.5"] == list(s["ttft"]) == list(s["tpot"])
    counts = lambda mode: [(e["ttft_pass"], e["tpot_pass"], e["joint_pass"]) for e in s[mode].values()]   # noqa: E731
    assert counts("both") == [(5, 5, 5), (4, 5, 4), (4, 4, 3), (3, 4, 2), (2, 4, 1), (1, 4, 1)]
    assert counts("ttft") == [(5, 5, 5), (4, 5, 4), (4, 5, 4), (3, 5, 3), (2, 5, 2), (1, 5, 1)]     # TPOT limit stays 10x
    assert counts("tpot") == [(5, 5, 5), (5, 5, 5), (5, 4, 4), (5, 4, 4), (5, 4, 4), (5, 4, 4)]     # TTFT limit stays 10x
    e = s["both"]["0.8"]
    assert (e["joint_pct"], e["ttft_pct"], e["num_requests"], e["pass"]) == (60.0, 80.0, 5, False)
    assert (e["ttft_max"], e["tpot_max"]) == (11.875, 10.625)            # the worst ratios against the scaled reference
    # m = 1.0 is the official-rule result, unchanged
    assert s["both"]["1.0"]["pass"] and r["joint_attainment"] == 1.0 and r["valid_qps"] == r["raw_qps"] == 0.1
    # the smallest multiplier that still passes everything = worst ratio / 10, rounded up to 0.01
    assert r["robust_margin"] == {"ttft": 0.95, "tpot": 0.85, "both": 0.95, "checkable": True}
    # internal verdicts at 7x (the --internal value), 6x and 5x; 7x is the m = 0.7 row
    lv = r["internal_levels"]
    assert list(lv) == ["7", "6", "5"] and [v["pass"] for v in lv.values()] == [False, False, False]
    assert [v["joint_attainment"] for v in lv.values()] == [0.4, 0.2, 0.2]
    assert (lv["7"]["ttft_violations"], lv["7"]["tpot_violations"]) == (2, 1) == (r["internal"]["ttft_violations"],
                                                                                 r["internal"]["tpot_violations"])
    # a custom multiplier list replaces the default one
    (tmp_path / "x").mkdir()
    r2 = _spread(tmp_path / "x", sens=(1.0, 0.95))["references"]["R1"]
    assert list(r2["sensitivity"]["both"]) == ["1.0", "0.95"] and r2["sensitivity"]["both"]["0.95"]["joint_pass"] == 5


def test_robust_margin_rounding_and_runs_that_cannot_pass(tmp_path):
    ref = gates.load_run(_run(tmp_path, "ref", FLAT_REF))
    exact = dict(FLAT_REF, **{"en_sum/1/0": (83.0, 10.0, 20, 1.0)})                 # 8.3x exactly: 0.83, not 0.84
    assert slo_eval.against(gates.load_run(_run(tmp_path, "a", exact)), ref)["robust_margin"]["ttft"] == 0.83
    above = dict(FLAT_REF, **{"en_sum/1/0": (83.1, 10.0, 20, 1.0)})
    assert slo_eval.against(gates.load_run(_run(tmp_path, "b", above)), ref)["robust_margin"]["ttft"] == 0.84
    failing = dict(FLAT_REF, **{"en_sum/1/0": (250.0, 10.0, 20, 1.0)})              # a failing run: m > 1
    assert slo_eval.against(gates.load_run(_run(tmp_path, "c", failing)), ref)["robust_margin"]["both"] == 2.5
    d = _run(tmp_path, "d", dict(FLAT_REF))                                         # an error: no multiplier passes
    rows = [json.loads(x) for x in (d / "requests.jsonl").read_text().splitlines()]
    rows[0]["error"] = "timeout"
    (d / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    r = slo_eval.against(gates.load_run(d), ref)
    assert r["robust_margin"] == {"ttft": None, "tpot": None, "both": None, "checkable": False}
    assert not r["sensitivity"]["both"]["1.0"]["pass"] and r["sensitivity"]["both"]["1.0"]["joint_pass"] == 4


def test_per_kind_breakdown_and_worst_requests(tmp_path):
    r = _spread(tmp_path)["references"]["R1"]
    k = r["by_kind"]
    assert list(k) == ["en_sum", "en_sum_next", "en_sum_blank"]                     # summary / next / blank
    assert k["en_sum"] == {"num_requests": 1, "ttft": {"worst": 2.0, "p95": 2.0, "violations": 0},
                           "tpot": {"worst": 1.0, "p95": 1.0, "violations": 0}}
    assert (k["en_sum_next"]["ttft"]["worst"], k["en_sum_next"]["tpot"]["worst"]) == (6.5, 8.5)
    assert (k["en_sum_blank"]["ttft"]["worst"], k["en_sum_blank"]["ttft"]["p95"]) == (9.5, 9.5)
    w = r["worst_requests"]
    assert [q["id"] for q in w["ttft"]] == ["en_sum_blank/1/1", "en_sum_blank/1/0", "en_sum_next/1/1",
                                            "en_sum_next/1/0", "en_sum/1/0"]
    assert w["ttft"][0] == {"id": "en_sum_blank/1/1", "kind": "en_sum_blank", "input_tokens": None, "output_tokens": 20,
                            "candidate_ms": 95_000.0, "reference_ms": 10_000.0, "ratio": 9.5}
    assert (w["tpot"][0]["id"], w["tpot"][0]["candidate_ms"], w["tpot"][0]["reference_ms"], w["tpot"][0]["ratio"]) == \
        ("en_sum_next/1/0", 85.0, 10.0, 8.5)


def test_tiny_answers_stay_in_the_official_numbers_and_are_also_reported_excluded(tmp_path):
    cand = {"en_sum/1/0": (12.0, 60.0, 900, 0.41),
            "en_sum_next/1/0": (11.0, 13.0, 30, 1.0),
            "en_sum_blank/1/0": (0.6, 6.0, 4, 1.0),          # 4 tokens, 12x the reference's 0.5 ms
            "en_sum_blank/1/1": (0.6, 3.0, 2, 0.0)}          # reference TPOT undefined: not checkable, not "tiny"
    c = gates.load_run(_run(tmp_path, "cand", cand, duration=40.0))
    ref = gates.load_run(_run(tmp_path, "r1", REF_COLD))
    r = slo_eval.against(c, ref)
    # official rule: the violation counts, the run is not valid
    assert (r["tpot_violations"], r["joint_attainment"], r["valid_qps"]) == (1, 0.75, 0.0)
    assert r["sensitivity"]["both"]["1.0"]["joint_pass"] == 3
    # second reading: the TPOT of the tiny answer is not checked (its TTFT still is)
    assert r["joint_excl_tiny_tpot"] == 1.0 and r["sensitivity"]["both"]["1.0"]["joint_pass_excl_tiny_tpot"] == 4
    assert r["tiny_answers"] == {"max_output_tokens": 6, "requests": 1, "tpot_violations": 1,
                                 "tpot_violation_ids": ["en_sum_blank/1/0"], "tpot_pass_excl": 4, "joint_pass_excl": 4,
                                 "worst_tpot_ratio_excl": round(60.0 / 14.0, 3)}
    assert r["safety"][0]["tpot_max"] == 12.0 and r["safety"][0]["tpot_max_excl_tiny"] == round(60.0 / 14.0, 3)
    # a threshold below the answer's length: nothing is tiny, both readings agree
    r3 = slo_eval.against(c, ref, tiny_tokens=3)
    assert r3["joint_excl_tiny_tpot"] == 0.75 and r3["tiny_answers"]["requests"] == 0
    # tiny on the reference side only (candidate 9 tokens, reference 4) counts too: the reference TPOT is the unstable one
    cand2 = dict(cand, **{"en_sum_blank/1/0": (0.6, 6.0, 9, 1.0)})
    r4 = slo_eval.against(gates.load_run(_run(tmp_path, "cand2", cand2)), ref)
    assert r4["tiny_answers"]["tpot_violation_ids"] == ["en_sum_blank/1/0"] and r4["joint_excl_tiny_tpot"] == 1.0
    # a late first token of a tiny answer still fails in both readings
    cand3 = dict(cand, **{"en_sum_blank/1/0": (150.0, 6.0, 4, 1.0)})
    r5 = slo_eval.against(gates.load_run(_run(tmp_path, "cand3", cand3)), ref)
    assert r5["joint_excl_tiny_tpot"] == 0.75
    assert sf.TINY_TOKENS == slo_eval.TINY_TOKENS == 6                               # one rule for both tools


def _trace(d, ids, **extra):
    (d / "trace.json").write_text(json.dumps({"requests": [{"id": i, "offset": 0.0, "prompt_sha256": f"sha-{i}"}
                                                            for i in ids], **extra}))


def test_schema_row_workload_meta_and_request_set(tmp_path):
    d = _run(tmp_path, "t3-g5-run", SPREAD, duration=50.0)
    _trace(d, SPREAD, scenario={"name": "t3-g5", "tier": "T3", "class": "release", "overrides": {}},
           workload_class="release", offered={"label": "family 0.0167 books/s", "nominal_rps": 0.1},
           config={"arrival": "family", "rate": 0.1})
    (d / "provenance.json").write_text(json.dumps({"config_name": "release-v131", "image_repo_digests": ["repo@sha256:abc"],
                                                   "image_id": "sha256:def", "gpu": "NVIDIA A100 80GB PCIe, 81920 MiB, 595",
                                                   "client": "stress:--scenario t3-g5"}))
    (d / "gpu_mem.json").write_text(json.dumps({"peak_used_GiB": 23.1, "peak_device_used_excl_foreign_GiB": 22.7}))
    ref = _run(tmp_path, "ref", FLAT_REF)
    _trace(ref, FLAT_REF)
    res = slo_eval.evaluate(gates.load_run(d), {"R2 warm": gates.load_run(ref)}, acc_ref=gates.load_run(ref),
                            label={"version": "v1.3.1", "workload": "T3 siblings 5 s"})
    assert res["schema_rows"] == [{
        "run": "t3-g5-run", "version": "v1.3.1", "workload_id": "t3-g5", "workload_class": "release",
        "hardware": "NVIDIA A100 80GB PCIe", "candidate_image_digest": "repo@sha256:abc",
        "candidate_config": "release-v131", "reference_id": "R2 warm", "offered_load": "family 0.0167 books/s",
        "ttft_pass_rate": 1.0, "tpot_pass_rate": 1.0, "joint_slo": 1.0, "worst_ttft": 9.5, "worst_tpot": 8.5,
        "mean_accuracy_ratio": 1.0, "worst_accuracy_ratio": 1.0, "gpu_peak_gib": 22.7, "errors": 0,
        "raw_qps": 0.1, "valid_qps": 0.1, "num_requests": 5, "joint_excl_tiny_tpot": 1.0, "request_set": "same",
        "features": None}]
    assert res["references"]["R2 warm"]["request_set"] == {"basis": "prompt_sha256", "compared": 5, "different": 0,
                                                           "status": "same"}
    # same ids, other prompts (another seed or other per-book counts): flagged, never joined silently
    tr = json.loads((ref / "trace.json").read_text())
    tr["requests"][1]["prompt_sha256"] = "other question"
    (ref / "trace.json").write_text(json.dumps(tr))
    rs = slo_eval.against(gates.load_run(d), gates.load_run(ref))["request_set"]
    assert (rs["status"], rs["different"], rs["compared"]) == ("different", 1, 5)
    assert "OTHER prompts for 1 of 5 ids" in slo_eval.report_md(
        slo_eval.evaluate(gates.load_run(d), {"R2 warm": gates.load_run(ref)}))
    # an explicit class wins over the trace; a modified preset is marked; a failing run has valid QPS 0
    tr = json.loads((d / "trace.json").read_text())
    tr["scenario"]["overrides"] = {"rate": [0.1, 0.4]}
    (d / "trace.json").write_text(json.dumps(tr))
    slow = _run(tmp_path, "slowref", {i: (1.0, 10.0, 20, 1.0) for i in FLAT_REF})
    row = slo_eval.evaluate(gates.load_run(d), {"R": gates.load_run(slow)}, workload_class="capacity")["schema_rows"][0]
    assert (row["workload_id"], row["workload_class"], row["valid_qps"], row["joint_slo"], row["raw_qps"]) == \
        ("t3-g5 (modified)", "capacity", 0.0, 0.0, 0.1)
    assert row["request_set"] == "unknown" and row["mean_accuracy_ratio"] is None


def test_workload_meta_of_runs_without_a_scenario(tmp_path):
    # the official client: no trace.json, provenance says so -> T1, release
    d = _run(tmp_path, "official", dict(FLAT_REF))
    (d / "provenance.json").write_text(json.dumps({"client": "official", "config_name": "c", "gpu": None}))
    w = slo_eval.workload_meta(gates.load_run(d), {})
    assert (w["id"], w["class"], w["offered_load"]) == ("t1-official", "release", "poisson 0.1 req/s (official client)")
    # a sequential single run of the official requests is NOT T1 (its client is `single`)
    (d / "provenance.json").write_text(json.dumps({"client": "single"}))
    w = slo_eval.workload_meta(gates.load_run(d), {"workload": "single run"})
    assert (w["id"], w["class"], w["offered_load"]) == ("single run", "unknown", None)
    # a trace written before loadgen recorded scenario / offered load: derived from its config, class unknown
    d2 = _run(tmp_path, "w03", dict(FLAT_REF))
    _trace(d2, FLAT_REF, config={"arrival": "burst", "rate": 0.1, "burst": 60, "concurrency": 4})
    w = slo_eval.workload_meta(gates.load_run(d2), {"workload": "S02 W03 burst", "class": "capacity"})
    assert (w["id"], w["class"], w["offered_load"]) == ("S02 W03 burst", "capacity", "one burst of 5 at t=0")
    _trace(d2, FLAT_REF, config={"arrival": "poisson", "rate": 0.2, "burst": 6})
    assert slo_eval.workload_meta(gates.load_run(d2), {})["offered_load"] == "poisson 0.2 req/s"
    assert slo_eval.workload_meta(gates.load_run(d2), {})["class"] == "unknown"
    assert slo_eval.provenance(gates.load_run(d2), {})["hardware"] == "unknown"


def test_safety_table_and_cli_outputs(tmp_path, monkeypatch, capsys):
    res = _spread(tmp_path)
    rows = slo_eval.safety_md(res["references"], "release")
    assert slo_eval.SAFETY_HEADER.splitlines()[0] == "| Reference | TTFT Max | TPOT Max | Joint Pass | Status |"
    assert rows[0] == "| R1 | 9.50x | 8.50x | 5/5 | PASS |"
    assert rows[2] == "| R1 0.7x | 13.57x | 12.14x | 2/5 | FAIL |" and rows[3] == "| R1 0.6x | 15.83x | 14.17x | 1/5 | FAIL |"
    assert [r.split(" | ")[0] for r in rows] == ["| R1", "| R1 0.8x", "| R1 0.7x", "| R1 0.6x"]
    # a capacity workload below 100% is characterization, not a release failure
    assert slo_eval.safety_md(res["references"], "capacity")[2].endswith("| 2/5 | CAPACITY |")
    assert slo_eval.safety_md(res["references"], "capacity")[0].endswith("| 5/5 | PASS |")
    # command line: --md prints the result rows only (what lib_slo.sh redirects), the rest goes to files
    cand, ref = tmp_path / "cand", tmp_path / "ref"
    monkeypatch.setattr("sys.argv", ["slo_eval.py", str(cand), "--ref", f"R1={ref}", "--md", "--label",
                                     "version=v,hardware=h,workload=w,class=capacity", "--json", str(tmp_path / "o.json"),
                                     "--report", str(tmp_path / "o.md"), "--schema-row", str(tmp_path / "o.jsonl")])
    assert slo_eval.main() == 0
    out = capsys.readouterr().out.splitlines()
    assert out == ["| v | h | w | R1 | 0.1000 | 0.1000 | 5/5 | 5/5 | 100% | 9.50x | 8.50x | NOT MEASURED | NOT MEASURED |"]
    report = (tmp_path / "o.md").read_text()
    assert report.startswith(slo_eval.HEADER) and slo_eval.SAFETY_HEADER in report
    assert "| R1 0.7x | 13.57x | 12.14x | 2/5 | CAPACITY |" in report and "robust margin" in report
    assert "| 0.8 | 4/5 (80%) | 4/5 (80%) | 3/5 (60%) | 4/5 (80%) | 4/5 (80%) | 3/5 (60%) |" in report
    assert "| TTFT | en_sum_blank/1/1 | en_sum_blank | None | 20 | 95.00 s | 10.00 s | 9.50x |" in report
    assert "| en_sum_next | 2 | 6.50x | 6.50x | 0 | 8.50x | 8.50x | 0 |" in report
    line = json.loads((tmp_path / "o.jsonl").read_text())
    assert line == json.loads((tmp_path / "o.json").read_text())["schema_rows"][0]
    assert (line["reference_id"], line["workload_class"], line["joint_slo"], line["valid_qps"]) == ("R1", "capacity", 1.0, 0.1)
    monkeypatch.setattr("sys.argv", ["slo_eval.py", str(cand), "--ref", f"R1={ref}", "--sens", "1.0,0.75", "--schema-row", "-"])
    assert slo_eval.main() == 0
    out = capsys.readouterr().out
    assert "| 0.75 | 4/5 (80%) |" in out and json.loads(out.splitlines()[0])["reference_id"] == "R1"
    assert "| R1 0.8x |" in out                                  # the safety table keeps its own multipliers


def test_session_matrix_tables(tmp_path):
    from benchmarks.analysis import slo_matrix
    session = tmp_path / "session"
    session.mkdir()
    ref = gates.load_run(_run(tmp_path, "ref", FLAT_REF))

    def add(name, rows, label, cls, mtime, **files):
        d = _run(session, name, rows, duration=50.0)
        res = slo_eval.evaluate(gates.load_run(d), {"R1 cold": ref}, acc_ref=ref, label=label, workload_class=cls)
        (d / "slo_eval.json").write_text(json.dumps(res))
        for f, content in files.items():
            (d / f).write_text(json.dumps(content))
        import os
        os.utime(d / "slo_eval.json", (mtime, mtime))
        return d

    add("a-sample", dict(FLAT_REF), {"version": "v1.3.1", "hardware": "A100", "workload": "T1 sample"}, "release", 1)
    add("b-burst", SPREAD | {"en_sum/1/0": (120.0, 10.0, 900, 1.0)},
        {"version": "v1.3.1", "hardware": "A100", "workload": "T2 burst"}, "capacity", 2)
    add("c-mismatch", dict(FLAT_REF), {"version": "v1.3.1", "hardware": "A100", "workload": "T1 sample"}, "release", 3,
        **{"features_active.json": {"not_active": ["HERMES_EMB_SO"]}})
    old = add("d-old", dict(FLAT_REF), {"version": "v1.3.0", "hardware": "A100", "workload": "T1 sample"}, "release", 4)
    j = json.loads((old / "slo_eval.json").read_text())                 # a file written before 2026-12-10
    for k in ("workload", "provenance", "schema_rows"):
        j.pop(k)
    for k in ("safety", "sensitivity", "request_set", "joint_excl_tiny_tpot", "robust_margin"):
        j["references"]["R1 cold"].pop(k)
    (old / "slo_eval.json").write_text(json.dumps(j))
    import os
    os.utime(old / "slo_eval.json", (4, 4))

    rows = slo_matrix.collect(session)
    assert [r["run"] for r in rows] == ["a-sample", "b-burst", "c-mismatch", "d-old"]
    a = slo_matrix.result_md(rows).splitlines()
    assert a[0] == ("| Version | Hardware | Workload | Valid QPS | Raw QPS | TTFT Pass | TPOT Pass | Joint SLO | Peak GiB | "
                    "Accuracy |")
    assert a[2] == ("| v1.3.1 | A100 | T1 sample, ref: R1 cold | 0.1000 | 0.1000 | 5/5 | 5/5 | 100% | NOT MEASURED | "
                    "mean 1.000, min 1.000 PASS |")
    assert a[3] == ("| v1.3.1 | A100 | T2 burst [capacity], ref: R1 cold | 0.0000 | 0.1000 | 4/5 | 5/5 | 80% | "
                    "NOT MEASURED | mean 1.000, min 1.000 PASS |")
    assert "MISMATCH" in a[4] and "0.1000" not in a[4]                   # not a measurement of its config: no numbers
    assert a[5].startswith("| v1.3.0 | A100 | T1 sample, ref: R1 cold | 0.1000 |")
    b = slo_matrix.safety_md(rows)
    assert b.count(slo_eval.SAFETY_HEADER) == 2                          # a-sample and b-burst
    assert "| R1 cold | 1.00x | 1.00x | 5/5 | PASS |" in b and "| R1 cold 0.6x | 1.67x | 1.67x | 5/5 | PASS |" in b
    assert "| R1 cold | 12.00x | 8.50x | 4/5 | CAPACITY |" in b          # below 100% on a capacity workload
    assert "b-burst: v1.3.1, A100, T2 burst (class capacity)" in b
    assert "d-old: v1.3.0, A100, T1 sample (class unknown)\nno safety data" in b
    assert "c-mismatch" in b and b.count("MISMATCH") == 1
    assert "TPOT of tiny answers not checked" in slo_matrix.safety_md(rows, excl_tiny=True)
    wide = slo_matrix.md(rows).splitlines()                              # the earlier table is still there
    assert wide[0].startswith("| Version | Hardware | Workload | Run | Reference | Raw QPS |") and len(wide) == 6


def test_accuracy_with_a_failed_reference_request_never_passes(tmp_path):
    ref = _run(tmp_path, "acc", REF_COLD)
    rows = [json.loads(x) for x in (ref / "requests.jsonl").read_text().splitlines()]
    rows[1].update(error="HTTP 500", score=None)
    (ref / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    cand = gates.load_run(_run(tmp_path, "cand", {**REF_COLD, "en_sum_next/1/0": (10.0, 12.0, 30, 0.0)}))
    a = slo_eval.accuracy(cand, gates.load_run(ref))
    assert a["reference_failures"] == ["en_sum_next/1/0"]
    assert a["official_pass"] is False and a["internal_pass"] is False


def test_reference_tpot_reported_as_zero_is_still_a_limit(tmp_path):
    """The client reports TPOT to 0.1 ms; a 2-token reference answer whose tokens came in one chunk can be reported
    as 0.0 ms. That is a limit of 10 x [0, 0.05) ms, not "no TPOT": the candidate is checked against 0.05 ms, the
    largest raw value that rounds to 0.0 (the lowest possible ratio). Before 2026-12-12 it was not checked at all."""
    ref = gates.load_run(_run(tmp_path, "ref", {**REF_COLD, "en_sum_blank/1/1": (10.0, 0.0, 2, 1.0)}))
    slow = gates.load_run(_run(tmp_path, "slow", {**REF_COLD, "en_sum_blank/1/1": (10.0, 3.0, 2, 1.0)}))
    r = slo_eval.against(slow, ref)
    assert r["tpot_violations"] == 1 and r["violations"]["tpot"] == ["en_sum_blank/1/1"] and r["valid_qps"] == 0.0
    assert r["worst_tpot_ratio"] == 60.0 and r["worst_tpot_id"] == "en_sum_blank/1/1"
    fast = gates.load_run(_run(tmp_path, "fast", {**REF_COLD, "en_sum_blank/1/1": (10.0, 0.4, 2, 1.0)}))
    assert slo_eval.against(fast, ref)["tpot_violations"] == 0                    # 8x of the bound
    zero = gates.load_run(_run(tmp_path, "zero", {**REF_COLD, "en_sum_blank/1/1": (10.0, 0.0, 2, 1.0)}))
    assert slo_eval.against(zero, ref)["valid_qps"] > 0                          # 0.0 <= any limit


def test_a_reference_of_other_prompts_gives_no_valid_qps(tmp_path):
    """request_set `different` = the ratios compare different requests: the run is not valid against that
    reference, whatever the ratios say (was a warning only; the session matrix showed the raw QPS as valid)."""
    d = _run(tmp_path, "cand", SPREAD, duration=50.0)
    ref = _run(tmp_path, "ref", FLAT_REF)
    _trace(d, SPREAD)
    _trace(ref, FLAT_REF)
    same = slo_eval.against(gates.load_run(d), gates.load_run(ref))
    assert same["request_set"]["status"] == "same" and same["valid_qps"] == same["raw_qps"] == 0.1
    tr = json.loads((ref / "trace.json").read_text())
    tr["requests"][2]["prompt_sha256"] = "another question"
    (ref / "trace.json").write_text(json.dumps(tr))
    other = slo_eval.against(gates.load_run(d), gates.load_run(ref))
    assert other["request_set"]["status"] == "different" and other["joint_attainment"] == 1.0
    assert other["valid_qps"] == 0.0 and other["internal"]["pass"] is False

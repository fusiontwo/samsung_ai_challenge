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

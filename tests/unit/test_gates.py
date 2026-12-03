import json

from benchmarks.evaluation.gates import OFFICIAL, evaluate, ratio


def run(tmp, name, scores, errors=(), ttft=None, tpot=None, peak=None):
    d = tmp / name
    d.mkdir()
    reqs, tasks = [], []
    for i, s in enumerate(scores):
        rid = f"k/{i}/0"
        err = "HTTP 500" if i in errors else None
        reqs.append({"id": rid, "score": None if err else s, "error": err})
        tasks.append({"id": rid, "ttft_ms": (ttft or [100] * len(scores))[i], "tpot_ms": (tpot or [10] * len(scores))[i]})
    (d / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in reqs))
    (d / "tasks.json").write_text(json.dumps({"stages": [{"requests": tasks}]}))
    (d / "summary.json").write_text(json.dumps({"overall": {"req_throughput": 1.0, "output_tok_throughput": 1.0}}))
    if peak is not None:
        (d / "gpu_mem.json").write_text(json.dumps({"peak_used_GiB": peak}))
    from benchmarks.evaluation.gates import load_run
    return load_run(d)


def test_ratio_zero_reference():
    assert ratio(0.0, 0.0) == 1.0 and ratio(0.3, 0.0) == 1.0 and ratio(0.25, 0.5) == 0.5


def test_valid_run(tmp_path):
    ref = run(tmp_path, "ref", [0.5, 0.4, 0.0])
    cand = run(tmp_path, "cand", [0.5, 0.39, 0.0], peak=22.0)
    single = run(tmp_path, "single", [0.5, 0.4, 0.0])
    r = evaluate(cand, ref, single, OFFICIAL)
    assert r["verdict"] == "VALID", r


def test_error_counts_and_is_not_dropped(tmp_path):
    ref = run(tmp_path, "ref", [0.5, 0.4])
    cand = run(tmp_path, "cand", [0.5, 0.4], errors={1}, peak=22.0)
    r = evaluate(cand, ref, ref, OFFICIAL)
    assert r["num_errors"] == 1 and r["min_ratio"] == 0.0 and r["verdict"] == "INVALID"


def test_per_request_floor(tmp_path):
    ref = run(tmp_path, "ref", [0.5] * 10)
    cand = run(tmp_path, "cand", [0.5] * 9 + [0.29], peak=20.0)  # mean ok, one request at 58%
    r = evaluate(cand, ref, ref, OFFICIAL)
    assert r["checks"]["mean_accuracy"] and not r["checks"]["min_accuracy"]


def test_slo_and_unknown(tmp_path):
    ref = run(tmp_path, "ref", [0.5, 0.5])
    cand = run(tmp_path, "cand", [0.5, 0.5], ttft=[100, 1001], peak=20.0)
    assert evaluate(cand, ref, ref, OFFICIAL)["slo"]["status"] == "FAIL"
    assert evaluate(cand, ref, None, OFFICIAL)["verdict"] == "INVALID"  # unknown SLO is never PASS


def test_memory_gate(tmp_path):
    ref = run(tmp_path, "ref", [0.5])
    assert evaluate(run(tmp_path, "c1", [0.5], peak=24.5), ref, ref, OFFICIAL)["checks"]["memory"] is False
    assert evaluate(run(tmp_path, "c2", [0.5]), ref, ref, OFFICIAL)["checks"]["memory"] is False  # unmeasured

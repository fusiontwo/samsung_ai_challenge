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


def test_config_fidelity_is_reported_but_not_part_of_the_verdict(tmp_path):
    feats = '[hermes] features {"HERMES_EMB_SO": "1", "HERMES_FE_TOK": "1"}\n[hermes] config=x\n'
    ok = feats + "[hermes] (pid 2) fe_tok: installed (min 65536 chars, 8 pieces)\n" \
        "[hermes] (pid 2) plugin: EMB-SO stream-ordered embedding gather active (8 pool threads)\n"
    bad = feats + "[hermes] (pid 2) fe_tok: installed (min 65536 chars, 8 pieces)\n" \
        "[hermes] (pid 2) plugin: EMB-SO NOT active, synchronous gather kept (CalledProcessError: g++)\n"
    from benchmarks.evaluation.gates import load_run
    ref = run(tmp_path, "ref", [0.5, 0.4])
    assert ref["features"] is None                                    # no server.log: not checked
    res = {}
    for name, text in (("ok", ok), ("bad", bad)):
        run(tmp_path, name, [0.5, 0.4], peak=22.0)
        (tmp_path / name / "server.log").write_text(text)
        res[name] = evaluate(load_run(tmp_path / name), ref, ref, OFFICIAL)
    assert res["ok"]["verdict"] == "VALID" and res["ok"]["measures_its_config"] is True
    assert res["bad"]["verdict"] == "VALID" and res["bad"]["measures_its_config"] is False
    assert res["bad"]["features"] == {"verdict": "MISMATCH", "not_active": ["HERMES_EMB_SO"]}
    assert evaluate(ref, ref, ref, OFFICIAL)["measures_its_config"] is None


def test_candidate_requests_without_reference_are_never_silently_valid(tmp_path):
    """A candidate request the reference did not run has no accuracy or latency baseline, and its error is still an
    error of the run (official rule: zero errors over the whole run). Before 2026-12-12 both were ignored."""
    ref = run(tmp_path, "ref", [0.5, 0.4])
    failed_extra = evaluate(run(tmp_path, "c1", [0.5, 0.4, 0.3], errors={2}, peak=20.0), ref, ref, OFFICIAL)
    assert failed_extra["num_errors"] == 1 and not failed_extra["checks"]["errors"]
    assert failed_extra["verdict"] == "INVALID" and failed_extra["extra_in_candidate"] == ["k/2/0"]
    clean_extra = evaluate(run(tmp_path, "c2", [0.5, 0.4, 0.3], peak=20.0), ref, ref, OFFICIAL)
    assert clean_extra["checks"]["errors"] and not clean_extra["checks"]["request_set"]
    assert {"id": "k/2/0", "metric": "reference"} in clean_extra["slo"]["unchecked"]
    assert clean_extra["slo"]["status"] == "UNKNOWN" and clean_extra["verdict"] == "INVALID"
    assert evaluate(run(tmp_path, "c3", [0.5, 0.4], peak=20.0), ref, ref, OFFICIAL)["verdict"] == "VALID"


def _counted(tmp, name, scores, counts, **kw):
    """run() with input token counts in requests.jsonl (the official writer has them)."""
    from benchmarks.evaluation.gates import load_run
    d = tmp / name
    if not d.exists():
        run(tmp, name, scores, **kw)
    rows = [json.loads(x) for x in (d / "requests.jsonl").read_text().splitlines()]
    for r, n in zip(rows, counts):
        r["input_tokens"] = n
    (d / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    return load_run(d)


def test_same_id_other_prompt_is_not_a_comparison(tmp_path):
    """An id (kind/book/n) names another question under another generation seed or other per-book counts (W03 seed
    777 against the official sample: 47 of 60 ids). Different input token counts prove it; such a pair is never
    joined into a verdict."""
    ref = _counted(tmp_path, "ref", [0.5, 0.4], [1000, 2000])
    single = _counted(tmp_path, "single", [0.5, 0.4], [1000, 2000])
    same = _counted(tmp_path, "c1", [0.5, 0.4], [1000, 2000], peak=20.0)
    assert evaluate(same, ref, single, OFFICIAL)["verdict"] == "VALID"
    other = _counted(tmp_path, "c2", [0.5, 0.4], [1000, 2001], peak=20.0)
    r = evaluate(other, ref, single, OFFICIAL)
    assert r["verdict"] == "INVALID" and not r["checks"]["request_set"] and r["other_prompt_ids"] == ["k/1/0"]
    other_single = _counted(tmp_path, "single", [0.5, 0.4], [999, 2000])
    r = evaluate(same, ref, other_single, OFFICIAL)
    assert not r["checks"]["request_set"] and r["other_prompt_ids"] == ["k/0/0"]
    # no counts on one side (older files): not comparable, not a finding
    assert evaluate(run(tmp_path, "c3", [0.5, 0.4], peak=20.0), ref, single, OFFICIAL)["checks"]["request_set"]


def test_a_failed_reference_request_is_not_a_zero_baseline(tmp_path):
    """A reference request that failed has no baseline score. Counting it as 0 made its candidate ratio 1.0 and
    lowered the mean denominator (a candidate scoring 0 there passed both accuracy rules)."""
    ref = run(tmp_path, "ref", [0.5, 0.4], errors={1})
    single = run(tmp_path, "single", [0.5, 0.4])
    r = evaluate(run(tmp_path, "cand", [0.5, 0.0], peak=20.0), ref, single, OFFICIAL)
    assert r["reference_failures"] == ["k/1/0"] and r["verdict"] == "INVALID"
    assert not r["checks"]["mean_accuracy"] and not r["checks"]["min_accuracy"]
    assert evaluate(run(tmp_path, "ok", [0.5, 0.4], peak=20.0), single, single, OFFICIAL)["reference_failures"] == []


def test_a_candidate_tpot_of_zero_is_checked_and_passes(tmp_path):
    """The client reports 0.0 ms when the end of the body follows the first text within 0.05 ms per token (all
    tokens in one chunk). 0.0 <= 10 x any reference: a pass, not an unchecked SLO (was UNKNOWN -> INVALID). A
    reference of 0.0 stays unchecked (its limit is below the reporting resolution)."""
    ref = run(tmp_path, "ref", [0.5, 0.4])
    r = evaluate(run(tmp_path, "c1", [0.5, 0.4], tpot=[10, 0.0], peak=20.0), ref, ref, OFFICIAL)
    assert r["slo"]["status"] == "PASS" and r["verdict"] == "VALID" and r["worst_tpot_ratio"] == [1.0, "k/0/0"]
    zero_ref = run(tmp_path, "zref", [0.5, 0.4], tpot=[10, 0.0])
    r = evaluate(run(tmp_path, "c2", [0.5, 0.4], peak=20.0), zero_ref, zero_ref, OFFICIAL)
    assert r["slo"]["unchecked"] == [{"id": "k/1/0", "metric": "tpot"}] and r["verdict"] == "INVALID"

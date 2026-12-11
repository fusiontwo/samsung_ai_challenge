"""The ASSUMPTION layer of benchmarks/evaluation/official_like: validity against a reference (validity.py), the
internal reference-sensitivity diagnostics (sensitivity.py), the run-directory checks (rundir.py) and the CLI.

The public client computes none of this (docs/evaluation/official_metric_semantics.md section 12), so these tests pin
OUR reading of the rules text (A1-A12 in validity.py), not a parity with anything official. CPU only, no network.
"""
from __future__ import annotations

import json
import math

import pytest

from benchmarks.evaluation.official_like import __main__ as cli
from benchmarks.evaluation.official_like import client_metrics as cm
from benchmarks.evaluation.official_like import records as rec
from benchmarks.evaluation.official_like import rundir, sensitivity, validity
from benchmarks.evaluation.official_like.validity import Check, Observed, RunView


def obs(rid, ttft=1000.0, tpot=10.0, acc=0.5, tokens=50, error=None, in_tok=1000, kind="en_sum_next"):
    return Observed(id=rid, ttft_ms=ttft, tpot_ms=tpot, output_tokens=tokens, accuracy=acc, error=error, kind=kind,
                    input_tokens=in_tok)


def view(*items, qps=0.1):
    return RunView({o.id: o for o in items}, qps, "test")


REF = view(obs("a/1/0", ttft=2000.0, tpot=20.0, acc=0.40), obs("b/1/0", ttft=500.0, tpot=5.0, acc=1.0),
           obs("c/1/0", ttft=400.0, tpot=None, tokens=1, acc=1.0), obs("d/1/0", ttft=400.0, tpot=0.5, tokens=4, acc=0.0))


def cand_like_ref(**changes):
    rows = {o.id: o for o in REF.requests.values()}
    for rid, kw in changes.items():
        rows[rid.replace("_", "/")] = obs(rid.replace("_", "/"), **{**_fields(rows[rid.replace("_", "/")]), **kw})
    return view(*rows.values(), qps=0.2)


def _fields(o):
    return {"ttft": o.ttft_ms, "tpot": o.tpot_ms, "acc": o.accuracy, "tokens": o.output_tokens, "error": o.error,
            "in_tok": o.input_tokens, "kind": o.kind}


# ---------------------------------------------------------------------------------------------------------------
# validity.py
# ---------------------------------------------------------------------------------------------------------------
def test_identical_run_is_valid_at_its_raw_qps():
    v = validity.evaluate(cand_like_ref(), REF)
    assert v.verdict == "VALID" and v.valid_qps == v.raw_qps == 0.2 and v.num_errors == 0
    assert all(c is Check.PASS for c in v.checks.values())
    assert v.slo.joint_pass == 4 and v.slo.joint_attainment == 1.0
    assert v.requests["c/1/0"].tpot is Check.NOT_APPLICABLE                      # 1 token on both sides (A4)
    assert "ASSUMPTION" in v.label and set(v.assumptions) == {f"A{i}" for i in range(1, 13)}


def test_ten_times_is_inclusive_per_request():
    at = validity.evaluate(cand_like_ref(a_1_0={"ttft": 20000.0, "tpot": 200.0}), REF)
    assert at.verdict == "VALID" and at.slo.worst_ttft_ratio == 10.0 and at.slo.worst_tpot_ratio == 10.0
    over = validity.evaluate(cand_like_ref(b_1_0={"tpot": 50.1}), REF)       # 0.1 ms over 10 x 5.0 ms
    assert over.verdict == "INVALID" and over.checks["slo"] is Check.FAIL and over.valid_qps == 0.0
    assert over.requests["b/1/0"].tpot is Check.FAIL and over.slo.joint_fail == 1 and over.slo.joint_pass == 3


def test_an_error_invalidates_the_run_and_counts_as_score_zero_in_the_mean():
    v = validity.evaluate(cand_like_ref(b_1_0={"error": "ClientPayloadError: x", "acc": None, "tpot": None}), REF)
    assert v.verdict == "INVALID" and v.num_errors == 1 and v.checks["zero_errors"] is Check.FAIL
    r = v.requests["b/1/0"]
    assert (r.ttft, r.tpot, r.accuracy, r.accuracy_ratio) == (Check.FAIL, Check.FAIL, Check.FAIL, 0.0)
    assert v.accuracy.candidate_mean == pytest.approx((0.40 + 0.0 + 1.0 + 0.0) / 4)      # A9


def test_request_set_missing_extra_and_other_prompt():
    missing = view(*[o for o in cand_like_ref().requests.values() if o.id != "d/1/0"], qps=0.2)
    v = validity.evaluate(missing, REF)
    assert v.verdict == "INVALID" and v.missing_in_candidate == ("d/1/0",) and v.num_errors == 1
    extra = view(*cand_like_ref().requests.values(), obs("e/1/0"), qps=0.2)
    v = validity.evaluate(extra, REF)
    assert v.verdict == "UNDETERMINED" and v.without_reference == ("e/1/0",) and v.valid_qps == 0.0
    other = validity.evaluate(cand_like_ref(a_1_0={"in_tok": 1001}), REF)            # A12: same id, other prompt
    assert other.verdict == "UNDETERMINED" and other.prompt_mismatch == ("a/1/0",)
    assert other.checks["request_set"] is Check.UNDETERMINED and other.valid_qps == 0.0
    unknown = validity.evaluate(cand_like_ref(a_1_0={"in_tok": None}), REF)          # not comparable: no finding
    assert unknown.verdict == "VALID" and unknown.prompt_mismatch == ()


def test_tpot_that_one_side_does_not_define():
    # candidate 1 token (no TPOT) against a reference with one: not applicable, passes (A4)
    v = validity.evaluate(cand_like_ref(b_1_0={"tpot": None, "tokens": 1}), REF)
    assert v.requests["b/1/0"].tpot is Check.NOT_APPLICABLE and v.verdict == "VALID"
    # candidate has a TPOT, the reference has none (1 token): no limit exists, UNDETERMINED, never PASS (A5)
    v = validity.evaluate(cand_like_ref(c_1_0={"tpot": 3.0, "tokens": 2}), REF)
    assert v.requests["c/1/0"].tpot is Check.UNDETERMINED and v.verdict == "UNDETERMINED" and v.valid_qps == 0.0
    # reference TPOT reported 0.0 ms: the limit at the reported resolution is 0
    ref0 = view(*[o if o.id != "d/1/0" else obs("d/1/0", ttft=400.0, tpot=0.0, tokens=4, acc=0.0)
                  for o in REF.requests.values()])
    v = validity.evaluate(cand_like_ref(d_1_0={"tpot": 0.1}), ref0)
    assert v.requests["d/1/0"].tpot is Check.FAIL and v.requests["d/1/0"].tpot_ratio is None
    assert validity.evaluate(cand_like_ref(d_1_0={"tpot": 0.0}), ref0).requests["d/1/0"].tpot is Check.PASS


def test_empty_answer_without_error_has_no_ttft():
    v = validity.evaluate(cand_like_ref(b_1_0={"ttft": None, "tpot": None, "tokens": 0, "acc": 0}), REF)
    r = v.requests["b/1/0"]
    assert r.error is None and r.ttft is Check.UNDETERMINED and r.accuracy is Check.FAIL     # 0 < 0.6 x 1.0
    assert v.verdict == "INVALID"


def test_ratio_of_means_decides_and_mean_of_ratios_is_reported():
    """The two quantities disagree in both directions; the verdict follows the ratio of means (A8)."""
    ref = view(obs("x/1/0", acc=1.0), obs("y/1/0", acc=0.1))
    # ratio of means (0.9 + 0.1) / 1.1 = 0.909: FAIL; mean of ratios (0.9 + 1.0) / 2 = 0.95: would pass
    v = validity.evaluate(view(obs("x/1/0", acc=0.9), obs("y/1/0", acc=0.1)), ref)
    a = v.accuracy
    assert a.ratio_of_means == pytest.approx(1.0 / 1.1) and a.mean_check is Check.FAIL
    assert a.mean_of_ratios == pytest.approx(0.95) and a.min_request_ratio == pytest.approx(0.9)
    assert a.request_check is Check.PASS and v.verdict == "INVALID"
    # ratio of means (1.0 + 0.06) / 1.1 = 0.964: PASS; mean of ratios (1.0 + 0.6) / 2 = 0.80: would fail
    v = validity.evaluate(view(obs("x/1/0", acc=1.0), obs("y/1/0", acc=0.06)), ref)
    assert v.accuracy.ratio_of_means == pytest.approx(1.06 / 1.1) and v.accuracy.mean_check is Check.PASS
    assert v.accuracy.mean_of_ratios == pytest.approx(0.8)
    assert v.accuracy.request_check is Check.PASS and v.verdict == "VALID"         # 0.06 >= 0.6 x 0.1
    # 60% floor, inclusive; a reference score of 0 cannot be undercut and has no ratio
    assert validity.evaluate(view(obs("x/1/0", acc=0.6), obs("y/1/0", acc=0.1)), ref).accuracy.request_check \
        is Check.PASS
    v = validity.evaluate(view(obs("x/1/0", acc=0.59), obs("y/1/0", acc=0.1)), ref)
    assert v.requests["x/1/0"].accuracy is Check.FAIL and v.verdict == "INVALID"
    zero = validity.evaluate(cand_like_ref(), REF).accuracy
    assert zero.zero_reference_requests == 1 and zero.mean_of_ratios_requests == 3


def test_reference_problems_are_never_a_pass():
    bad_ref = view(*[o if o.id != "b/1/0" else obs("b/1/0", error="HTTP 500", acc=None, tpot=None)
                     for o in REF.requests.values()])
    v = validity.evaluate(cand_like_ref(), bad_ref)
    assert v.requests["b/1/0"].slo is Check.UNDETERMINED and v.accuracy.mean_check is Check.UNDETERMINED
    assert v.verdict == "UNDETERMINED" and v.valid_qps == 0.0


def test_evaluate_is_deterministic_and_serializable():
    a, b = validity.evaluate(cand_like_ref(), REF).to_dict(), validity.evaluate(cand_like_ref(), REF).to_dict()
    assert a == b and json.loads(json.dumps(a)) == a and a["checks"]["slo"] == "PASS"


# ---------------------------------------------------------------------------------------------------------------
# sensitivity.py
# ---------------------------------------------------------------------------------------------------------------
def test_reference_scaling_flips_at_the_expected_multiplier():
    cand = cand_like_ref(a_1_0={"ttft": 17000.0})                                # 8.5 x the reference TTFT
    s = sensitivity.reference_scaling(cand, REF)
    assert "INTERNAL ONLY" in s["scope"] and s["multipliers"] == [0.9, 0.8, 0.7]
    assert s["as_measured"]["all_pass"] and s["as_measured"]["worst_ttft_ratio"] == pytest.approx(8.5)
    assert s["both"]["0.9"]["all_pass"]                                           # 9.44x
    assert not s["both"]["0.8"]["all_pass"] and s["both"]["0.8"]["failing_ids"] == ("a/1/0",)   # 10.6x
    assert not s["ttft_only"]["0.8"]["all_pass"] and s["tpot_only"]["0.7"]["all_pass"]
    assert s["both"]["0.7"]["worst_ttft_ratio"] == pytest.approx(8.5 / 0.7)


def test_rounding_exposure_of_short_answers():
    # reference 0.5 ms/token (any raw value in [0.45, 0.55)): limit 5.0 reported, 4.5 in the worst case
    exposed = sensitivity.rounding_exposure(cand_like_ref(d_1_0={"tpot": 4.6}), REF)
    assert exposed["exposed_requests"] == 1 and exposed["exposed"][0]["metric"] == "tpot"
    assert exposed["exposed"][0]["worst_case_limit_ms"] == pytest.approx(4.5)
    assert sensitivity.rounding_exposure(cand_like_ref(d_1_0={"tpot": 4.4}), REF)["exposed_requests"] == 0
    assert sensitivity.rounding_exposure(cand_like_ref(d_1_0={"tpot": 5.1}), REF)["exposed_requests"] == 0  # fails


# ---------------------------------------------------------------------------------------------------------------
# run directories in the official format: rundir.py and the CLI
# ---------------------------------------------------------------------------------------------------------------
class SpaceTokenizer:
    def encode(self, text, add_special_tokens=True):
        return text.split()


def write_run(d, rows, start=100.0):
    """rows: (id, sent, first_text, done, output, gold, error) -> the four official files."""
    records = rec.finalize([rec.RequestRecord(id=i, seq=k, sent=s, first_text=f, done=e, output=o, gold=g, error=err,
                                              kind=i.split("/")[0], ref=int(i.split("/")[1]), input_tokens=1000 + k)
                            for k, (i, s, f, e, o, g, err) in enumerate(rows)], SpaceTokenizer())
    d.mkdir(parents=True)
    (d / "summary.json").write_text(cm.render_summary_json(records, start, 1, "http://x"))
    (d / "tasks.json").write_text(cm.render_tasks_json(records, start, 1))
    (d / "requests.jsonl").write_text(cm.render_requests_jsonl(records))
    (d / "tasks.log").write_text(cm.render_tasks_log(records, start))
    return d


REF_ROWS = [("en_sum/1/0", 100.0, 120.0, 130.0, "Emma lives at Hartfield", "Emma lives at Hartfield", None),
            ("en_sum_next/1/0", 101.0, 102.0, 102.5, "B. He walked home", "B. He walked home", None),
            ("en_sum_blank/1/0", 103.0, 103.5, 103.5003, "The answer is Emma", "The answer is Emma", None)]


def test_rundir_check_finds_tampering(tmp_path):
    d = write_run(tmp_path / "ok", REF_ROWS)
    res = rundir.check_run_dir(d, SpaceTokenizer())
    assert res["findings"] == [] and res["checked"] == {"tpot": 3, "score": 3, "output_tokens": 3}
    doc = json.loads((d / "tasks.json").read_text())
    doc["stages"][0]["requests"][0]["tpot_ms"] += 1.0
    (d / "tasks.json").write_text(json.dumps(doc))
    rows = (d / "requests.jsonl").read_text().splitlines()
    first = json.loads(rows[1])
    first["score"], first["output_tokens"] = 0.5, 7
    (d / "requests.jsonl").write_text("\n".join([rows[0], json.dumps(first), rows[2]]) + "\n")
    found = rundir.check_run_dir(d, SpaceTokenizer())["findings"]
    assert len(found) == 3 and any("tpot_ms" in f for f in found) and any("score 0.5" in f for f in found)
    assert any("output_tokens 7" in f for f in found)


def test_cli_evaluate_verdicts_and_json(tmp_path, capsys):
    ref = write_run(tmp_path / "ref", REF_ROWS)
    same = write_run(tmp_path / "same", REF_ROWS)
    assert cli.main(["evaluate", str(same), "--ref", str(ref), "--json", str(tmp_path / "v.json")]) == 0
    out = capsys.readouterr().out
    assert "OUR ASSUMPTION, not the official verdict" in out and "INTERNAL ONLY" in out
    doc = json.loads((tmp_path / "v.json").read_text())
    assert doc["validity_ASSUMPTION"]["verdict"] == "VALID"
    assert doc["official_client_reported"] == json.loads((same / "summary.json").read_text())["overall"]
    assert set(doc["internal_reference_sensitivity"]["scaling"]["both"]) == {"0.9", "0.8", "0.7"}
    # TTFT of the summary 11 x the reference: INVALID, exit status 1
    slow = [(i, s, s + 11 * (f - s) if k == 0 else f, e + 200 if k == 0 else e, o, g, err)
            for k, (i, s, f, e, o, g, err) in enumerate(REF_ROWS)]
    assert cli.main(["evaluate", str(write_run(tmp_path / "slow", slow)), "--ref", str(ref)]) == 1
    assert "verdict INVALID" in capsys.readouterr().out
    assert cli.main(["check", str(ref)]) == 0 and "0 findings" in capsys.readouterr().out


def test_raw_and_reported_views_differ_only_by_rounding(tmp_path):
    records = rec.finalize([rec.RequestRecord(id=i, seq=k, sent=s, first_text=f, done=e, output=o, gold=g, error=err,
                                              kind=i.split("/")[0])
                            for k, (i, s, f, e, o, g, err) in enumerate(REF_ROWS)], SpaceTokenizer())
    rep, raw = validity.view_from_records(records, 100.0), validity.view_from_records(records, 100.0, reported=False)
    for i in rep.requests:
        a, b = rep.requests[i], raw.requests[i]
        assert abs(a.ttft_ms - b.ttft_ms) <= 0.05 + 1e-9 and abs(a.tpot_ms - b.tpot_ms) <= 0.05 + 1e-9
    assert rep.raw_qps == round(raw.raw_qps, 4) and math.isclose(raw.raw_qps, 3 / 30.0)
    with pytest.raises(ValueError):
        validity.view_from_records(records + records[:1])                         # duplicate id

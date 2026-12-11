"""Validity of a run against a reference run: OUR reading of rules the public client does not implement.

The public client (bench.py) measures one run and stops: it never loads a reference, computes no ratio, applies no
10x limit and no 95% / 60% accuracy rule, and prints no verdict. How the organizers do that is unpublished.
Everything in this module is therefore an ASSUMPTION built on the rules text (README "평가 기준") and on the official
Q&A of 2026-12-10 as relayed in docs/competition_rules.md. It must never be reported as the official verdict.

Assumptions (each is repeated in the result under `assumptions`, with what it rests on):

A1  SLO is judged per request: a request meets the SLO when its TTFT and its TPOT are each <= factor x the value
    of the SAME request in the reference run (factor 10). Rules text: "10배", "이하" (inclusive); per request: Q&A.
A2  The values compared are the ones the client reports (tasks.json: ms rounded to 0.1 ms) unless raw values are
    passed in. Whether the organizers compare rounded or raw values is unpublished.
A3  A candidate request with an error fails every check, and one error makes the run invalid (rules: "오류 0건").
A4  A candidate TPOT that the client does not define (0 or 1 output token, no first text) is NOT_APPLICABLE and
    does not fail the request. Unpublished.
A5  A check that needs a value the reference does not have is UNDETERMINED, never PASS: no reference entry, a
    failed reference request, a reference TPOT that is undefined while the candidate's is defined. Unpublished.
A6  A candidate request without error and without first text (empty output) has no TTFT: UNDETERMINED. Unpublished.
A7  Per-request accuracy: score >= 0.60 x the reference score of the same request (so a reference score of 0
    cannot be undercut). Rules text: "각 요청 ... 해당 Query의 실측 Baseline 대비 60% 이상".
A8  Mean accuracy: mean(candidate scores) >= 0.95 x mean(reference scores) over the workload: the RATIO OF MEANS.
    Rules text: "평균 ROUGE-L F1 Score가 해당 워크로드의 실측 Baseline 대비 95% 이상" (the average score against the
    workload's baseline). The MEAN OF RATIOS is a different quantity; it is reported and never used for the verdict.
A9  Failed or missing candidate requests count with score 0 in the candidate mean (the client's own `accuracy`
    leaves them out; with zero errors the two agree).
A10 The workload is the set of reference requests. A reference request the candidate did not run counts as an
    error; a candidate request without reference entry is UNDETERMINED.
A11 Verdict: INVALID if any check fails; else UNDETERMINED if any check is undetermined; else VALID. Valid QPS is
    the client's request throughput (Raw QPS) for a VALID run and 0 otherwise. UNDETERMINED is not a pass.
A12 An id whose input token count differs between the two runs names ANOTHER prompt (other generation seed or other
    per-book counts give other questions under the same kind/book/n id): the run cannot be judged against that
    reference, request_set is UNDETERMINED. Equal counts are evidence, not proof, of the same prompt.

Not judged here: the 24 GiB memory cap and everything else the client cannot see.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from . import client_metrics
from .records import RequestRecord

ASSUMPTIONS: dict[str, str] = {
    "A1": "SLO per request: TTFT and TPOT each <= factor x the same request's reference value, inclusive "
          "(rules text + official Q&A 2026-12-10; not in the public client)",
    "A2": "values compared = the client's reported values (0.1 ms) unless raw values are given (unpublished)",
    "A3": "a candidate error fails every check of that request; one error invalidates the run (rules text)",
    "A4": "candidate TPOT undefined (<= 1 output token or no first text): not applicable, not a failure (unpublished)",
    "A5": "a check without a usable reference value is UNDETERMINED, never PASS (unpublished)",
    "A6": "candidate without error and without first text: TTFT UNDETERMINED (unpublished)",
    "A7": "per-request accuracy: score >= floor x reference score of the same request (rules text)",
    "A8": "mean accuracy: mean(candidate) >= 0.95 x mean(reference), the ratio of means (rules text); the mean of "
          "ratios is reported only",
    "A9": "failed or missing candidate requests count with score 0 in the candidate mean (unpublished)",
    "A10": "workload = the reference's requests; missing in the candidate = error, extra in the candidate = "
           "UNDETERMINED (unpublished)",
    "A11": "INVALID if any check fails, else UNDETERMINED if any is undetermined, else VALID; valid QPS = raw QPS "
           "only when VALID (rules text for the criteria; aggregation unpublished)",
    "A12": "an id with different input token counts in the two runs is another prompt: request_set UNDETERMINED",
}


class Check(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"
    UNDETERMINED = "UNDETERMINED"
    NOT_APPLICABLE = "NOT_APPLICABLE"


@dataclass(frozen=True)
class Thresholds:
    slo_factor: float = 10.0
    mean_accuracy: float = 0.95
    request_accuracy: float = 0.60


RULES_TEXT = Thresholds()


@dataclass(frozen=True)
class Observed:
    """What the client reports for one request: the fields of a tasks.json entry that the rules refer to."""
    id: str
    ttft_ms: Optional[float]
    tpot_ms: Optional[float]
    output_tokens: Optional[int]
    accuracy: Optional[float]
    error: Optional[str]
    kind: str = ""
    input_tokens: Optional[int] = None


@dataclass(frozen=True)
class RunView:
    """One run as the validity rules see it."""
    requests: dict[str, Observed]
    raw_qps: Optional[float] = None           # the client's req_throughput
    source: str = ""


def observed_from_task_record(t: Mapping[str, Any]) -> Observed:
    return Observed(id=t["id"], ttft_ms=t.get("ttft_ms"), tpot_ms=t.get("tpot_ms"),
                    output_tokens=t.get("output_tokens"), accuracy=t.get("accuracy"), error=t.get("error"),
                    kind=t.get("kind", ""), input_tokens=t.get("input_tokens"))


def view_from_records(records: Sequence[RequestRecord], start: Optional[float] = None, *,
                      reported: bool = True, source: str = "") -> RunView:
    """A run view from finalized raw records. reported=True: the client's rounded values (A2); False: raw values."""
    reqs: dict[str, Observed] = {}
    for r in records:
        if reported:
            obs = observed_from_task_record(client_metrics.task_record(r))
        else:
            ttft, tpot = client_metrics.ttft_s(r), client_metrics.tpot_s(r)
            obs = Observed(id=r.id, ttft_ms=None if ttft is None else 1000 * ttft,
                           tpot_ms=None if tpot is None else 1000 * tpot, output_tokens=r.output_tokens,
                           accuracy=r.score, error=r.error, kind=r.kind, input_tokens=r.input_tokens)
        if obs.id in reqs:
            raise ValueError(f"duplicate request id {obs.id}")
        reqs[obs.id] = obs
    qps = None
    if start is not None and records:
        qps = (client_metrics.stage_summary(records, start)["req_throughput"] if reported
               else client_metrics.raw_qps(records, start))
    return RunView(reqs, qps, source)


def load_run_dir(path: str | Path) -> RunView:
    """A run view from a directory in the official output format (tasks.json, and summary.json for the QPS)."""
    d = Path(path)
    doc = json.loads((d / "tasks.json").read_text())
    reqs: dict[str, Observed] = {}
    for stage in doc["stages"]:
        for t in stage["requests"]:
            if t["id"] in reqs:
                raise ValueError(f"{d}: duplicate request id {t['id']}")
            reqs[t["id"]] = observed_from_task_record(t)
    qps = None
    if (d / "summary.json").exists():
        qps = json.loads((d / "summary.json").read_text())["overall"]["req_throughput"]
    return RunView(reqs, qps, str(d))


@dataclass(frozen=True)
class RequestVerdict:
    id: str
    kind: str
    error: Optional[str]
    ttft_ratio: Optional[float]
    tpot_ratio: Optional[float]
    accuracy_ratio: Optional[float]
    ttft: Check
    tpot: Check
    slo: Check
    accuracy: Check
    notes: tuple[str, ...] = ()


def _limit_check(value: float, reference: float, factor: float) -> Check:
    return Check.PASS if value <= factor * reference else Check.FAIL


def _join(checks: Iterable[Check]) -> Check:
    cs = list(checks)
    if Check.FAIL in cs:
        return Check.FAIL
    if Check.UNDETERMINED in cs:
        return Check.UNDETERMINED
    return Check.PASS


def judge_latency(cand: Optional[Observed], ref: Optional[Observed], factor: float,
                  ttft_scale: float = 1.0, tpot_scale: float = 1.0) -> tuple[Check, Check, Optional[float],
                                                                             Optional[float], tuple[str, ...]]:
    """(TTFT check, TPOT check, TTFT ratio, TPOT ratio, notes) of one request. The scales multiply the reference
    values (sensitivity.py); ratios are against the scaled reference."""
    notes: list[str] = []
    if cand is None:
        return Check.FAIL, Check.FAIL, None, None, ("not run by the candidate (A10)",)
    if cand.error is not None:
        return Check.FAIL, Check.FAIL, None, None, ("candidate error (A3)",)
    ref_ok = ref is not None and ref.error is None
    if not ref_ok:
        notes.append("no reference entry (A5)" if ref is None else "reference request failed (A5)")

    ttft, ttft_ratio = Check.UNDETERMINED, None
    if cand.ttft_ms is None:
        notes.append("candidate has no first text: TTFT undefined (A6)")
    elif ref_ok and ref.ttft_ms is None:            # type: ignore[union-attr]
        notes.append("reference has no first text: no TTFT limit (A5)")
    elif ref_ok:
        r = ref.ttft_ms * ttft_scale                # type: ignore[union-attr,operator]
        ttft = _limit_check(cand.ttft_ms, r, factor)
        ttft_ratio = cand.ttft_ms / r if r > 0 else None
        if r <= 0:
            notes.append("reference TTFT is 0 at the reported resolution: limit 0")

    tpot, tpot_ratio = Check.UNDETERMINED, None
    if cand.tpot_ms is None:
        tpot = Check.NOT_APPLICABLE
        notes.append("candidate TPOT undefined (<= 1 output token): not checked (A4)")
    elif ref_ok and ref.tpot_ms is None:            # type: ignore[union-attr]
        notes.append("reference TPOT undefined (<= 1 output token) but the candidate's is defined: no limit (A5)")
    elif ref_ok:
        r = ref.tpot_ms * tpot_scale                # type: ignore[union-attr,operator]
        tpot = _limit_check(cand.tpot_ms, r, factor)
        tpot_ratio = cand.tpot_ms / r if r > 0 else None
        if r <= 0:
            notes.append("reference TPOT is 0 at the reported resolution: limit 0")
    return ttft, tpot, ttft_ratio, tpot_ratio, tuple(notes)


def judge_request(rid: str, cand: Optional[Observed], ref: Optional[Observed], th: Thresholds) -> RequestVerdict:
    ttft, tpot, ttft_ratio, tpot_ratio, lat_notes = judge_latency(cand, ref, th.slo_factor)
    notes = list(lat_notes)
    failed = cand is None or cand.error is not None
    acc, acc_ratio = Check.UNDETERMINED, None
    if failed:
        acc = Check.FAIL
        if ref is not None and ref.error is None and ref.accuracy:
            acc_ratio = 0.0
    elif ref is None or ref.error is not None or ref.accuracy is None:
        if not any("A5" in n for n in notes):
            notes.append("reference has no score (A5)")
    elif cand.accuracy is None:                      # type: ignore[union-attr]
        notes.append("candidate has no score")
    else:
        acc = Check.PASS if cand.accuracy >= th.request_accuracy * ref.accuracy else Check.FAIL  # type: ignore[union-attr]
        if ref.accuracy > 0:
            acc_ratio = cand.accuracy / ref.accuracy  # type: ignore[union-attr]
        else:
            notes.append("reference score 0: cannot be undercut (A7)")
    kind = (cand.kind if cand is not None else "") or (ref.kind if ref is not None else "")
    error = "not run by the candidate" if cand is None else cand.error
    return RequestVerdict(rid, kind, error, ttft_ratio, tpot_ratio, acc_ratio, ttft, tpot,
                          _join((ttft, tpot)), acc, tuple(notes))


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


@dataclass(frozen=True)
class Accuracy:
    """Workload accuracy against the reference.

    ratio_of_means  mean(candidate scores) / mean(reference scores): the quantity the rules text describes (A8) and
                    the one the verdict uses (as the inequality mean_c >= 0.95 x mean_r)
    mean_of_ratios  mean over the requests with a reference score > 0 of score_c / score_r: reported only
    """
    candidate_mean: Optional[float]
    reference_mean: Optional[float]
    ratio_of_means: Optional[float]
    mean_of_ratios: Optional[float]
    mean_of_ratios_requests: int
    zero_reference_requests: int
    min_request_ratio: Optional[float]
    min_request_ratio_id: Optional[str]
    mean_check: Check
    request_check: Check


def judge_accuracy(cand: RunView, ref: RunView, verdicts: Mapping[str, RequestVerdict], th: Thresholds) -> Accuracy:
    ids = list(ref.requests)
    usable = [i for i in ids if ref.requests[i].error is None and ref.requests[i].accuracy is not None]
    request_check = _join(v.accuracy for v in verdicts.values()) if verdicts else Check.UNDETERMINED
    if not ids or len(usable) != len(ids):
        return Accuracy(None, None, None, None, 0, 0, None, None, Check.UNDETERMINED, request_check)

    def cand_score(i: str) -> float:
        c = cand.requests.get(i)
        return 0.0 if (c is None or c.error is not None or c.accuracy is None) else c.accuracy
    c_scores = [cand_score(i) for i in ids]
    r_scores = [ref.requests[i].accuracy for i in ids]                 # type: ignore[misc]
    c_mean, r_mean = _mean(c_scores), _mean(r_scores)                  # type: ignore[arg-type]
    ratios = {i: c / r for i, c, r in zip(ids, c_scores, r_scores) if r > 0}   # type: ignore[operator]
    worst = min(ratios.items(), key=lambda kv: kv[1]) if ratios else (None, None)
    return Accuracy(
        candidate_mean=c_mean, reference_mean=r_mean,
        ratio_of_means=c_mean / r_mean if r_mean > 0 else None,
        mean_of_ratios=_mean(list(ratios.values())) if ratios else None,
        mean_of_ratios_requests=len(ratios), zero_reference_requests=len(ids) - len(ratios),
        min_request_ratio=worst[1], min_request_ratio_id=worst[0],
        mean_check=Check.PASS if c_mean >= th.mean_accuracy * r_mean else Check.FAIL,
        request_check=request_check)


@dataclass(frozen=True)
class Slo:
    """SLO attainment. Denominator: every request of the workload (failed and missing ones included)."""
    num_requests: int
    ttft_pass: int
    tpot_pass: int                    # PASS or NOT_APPLICABLE
    joint_pass: int
    joint_fail: int
    joint_undetermined: int
    joint_attainment: float           # joint_pass / num_requests: undetermined requests do not count as attained
    worst_ttft_ratio: Optional[float]
    worst_ttft_id: Optional[str]
    worst_tpot_ratio: Optional[float]
    worst_tpot_id: Optional[str]
    check: Check


def summarize_slo(verdicts: Mapping[str, RequestVerdict]) -> Slo:
    vs = list(verdicts.values())
    n = len(vs)
    ok_tpot = (Check.PASS, Check.NOT_APPLICABLE)
    joint = [_join((v.ttft, Check.PASS if v.tpot in ok_tpot else v.tpot)) for v in vs]
    wt = max(((v.ttft_ratio, v.id) for v in vs if v.ttft_ratio is not None), default=(None, None))
    wp = max(((v.tpot_ratio, v.id) for v in vs if v.tpot_ratio is not None), default=(None, None))
    return Slo(
        num_requests=n, ttft_pass=sum(v.ttft is Check.PASS for v in vs), tpot_pass=sum(v.tpot in ok_tpot for v in vs),
        joint_pass=joint.count(Check.PASS), joint_fail=joint.count(Check.FAIL),
        joint_undetermined=joint.count(Check.UNDETERMINED),
        joint_attainment=joint.count(Check.PASS) / n if n else 0.0,
        worst_ttft_ratio=wt[0], worst_ttft_id=wt[1], worst_tpot_ratio=wp[0], worst_tpot_id=wp[1],
        check=_join(joint) if n else Check.UNDETERMINED)


@dataclass(frozen=True)
class Validity:
    """Result of evaluate(): an internal reading of unpublished rules, never the official verdict."""
    label: str
    thresholds: Thresholds
    candidate: str
    reference: str
    num_requests: int
    num_errors: int                   # candidate errors + reference requests the candidate did not run
    missing_in_candidate: tuple[str, ...]
    without_reference: tuple[str, ...]
    prompt_mismatch: tuple[str, ...]  # same id, different input token count (A12)
    checks: dict[str, Check]
    slo: Slo
    accuracy: Accuracy
    raw_qps: Optional[float]
    valid_qps: Optional[float]
    verdict: str                      # VALID | INVALID | UNDETERMINED
    requests: dict[str, RequestVerdict] = field(repr=False, default_factory=dict)
    assumptions: dict[str, str] = field(repr=False, default_factory=lambda: dict(ASSUMPTIONS))

    def to_dict(self) -> dict[str, Any]:
        return json.loads(json.dumps(asdict(self), default=lambda o: o.value if isinstance(o, Enum) else str(o)))


LABEL = ("ASSUMPTION: internal reading of the validity rules against our own reference; the public client "
         "computes none of this and the organizers' procedure is unpublished")


def _other_prompt(cand: Observed, ref: Observed) -> bool:
    """A12: both input token counts known and different."""
    return None not in (cand.input_tokens, ref.input_tokens) and cand.input_tokens != ref.input_tokens


def evaluate(candidate: RunView, reference: RunView, thresholds: Thresholds = RULES_TEXT) -> Validity:
    """Judge a candidate run against a reference run of the same requests under assumptions A1-A12."""
    ids = list(reference.requests) + [i for i in candidate.requests if i not in reference.requests]
    verdicts = {i: judge_request(i, candidate.requests.get(i), reference.requests.get(i), thresholds) for i in ids}
    missing = tuple(i for i in reference.requests if i not in candidate.requests)
    extra = tuple(i for i in candidate.requests if i not in reference.requests)
    mismatch = tuple(i for i in reference.requests if i in candidate.requests
                     and _other_prompt(candidate.requests[i], reference.requests[i]))
    errors = sum(1 for c in candidate.requests.values() if c.error is not None) + len(missing)
    slo = summarize_slo(verdicts)
    acc = judge_accuracy(candidate, reference, verdicts, thresholds)
    checks = {
        "zero_errors": Check.PASS if errors == 0 and ids else Check.FAIL,
        "slo": slo.check,
        "accuracy_mean": acc.mean_check,
        "accuracy_per_request": acc.request_check,
        "request_set": Check.FAIL if (missing or not ids) else
        (Check.UNDETERMINED if (extra or mismatch) else Check.PASS),
    }
    verdict = {Check.PASS: "VALID", Check.FAIL: "INVALID", Check.UNDETERMINED: "UNDETERMINED"}[_join(checks.values())]
    raw = candidate.raw_qps
    return Validity(
        label=LABEL, thresholds=thresholds, candidate=candidate.source, reference=reference.source,
        num_requests=len(ids), num_errors=errors, missing_in_candidate=missing, without_reference=extra,
        prompt_mismatch=mismatch, checks=checks, slo=slo, accuracy=acc, raw_qps=raw,
        valid_qps=None if raw is None else (raw if verdict == "VALID" else 0.0),
        verdict=verdict, requests=verdicts)

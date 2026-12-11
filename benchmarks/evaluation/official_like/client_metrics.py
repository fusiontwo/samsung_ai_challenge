"""Every number the official client reports, recomputed from raw records.

Expressions, rounding and output layout follow third_party/official_challenge/2627/client/bench.py (commit ef2c45b)
line by line, so that the same records give the same files byte for byte; the line references are in each
docstring and in docs/evaluation/official_metric_semantics.md. Nothing here knows about a reference run, an SLO or a
validity rule: the public client does not compute any of those (see validity.py).

Per request
    TTFT  = first_text - sent                                   None without a first text
    E2E   = done - sent                                         always (failed requests too)
    TPOT  = (done - first_text) / (output_tokens - 1)           None unless error is None, a first text exists and
                                                                output_tokens > 1
Stage
    duration       = max(done over ALL requests) - start        (start = just before the arrival schedule begins)
    req_throughput = requests without error / duration
    accuracy       = mean score of the requests that have one   (failed requests are left out, not counted as 0)
"""
from __future__ import annotations

import json
from typing import Any, Optional, Sequence

from .records import Number, RequestRecord

STAGE = "sample"
TASK_LOG_COLS = " seq id" + " " * 22 + "  in_tok  out_tok    TTFT s     E2E s  TPOT ms Accuracy"


def _need_final(r: RequestRecord) -> None:
    if r.output_tokens is None or not r.scored:
        raise ValueError(f"request {r.id}: not finalized (records.finalize counts tokens and scores)")


def ttft_s(r: RequestRecord) -> Optional[float]:
    """first_text - sent; None when no non-empty text arrived (bench.py:113, 185)."""
    return None if r.first_text is None else r.first_text - r.sent


def e2e_s(r: RequestRecord) -> float:
    """done - sent (bench.py:114, 186). Defined for failed requests: `done` is stamped after the failure."""
    return r.done - r.sent


def tpot_s(r: RequestRecord) -> Optional[float]:
    """(done - first_text) / (output_tokens - 1) (bench.py:108-109).

    The numerator runs to the END OF THE RESPONSE, not to the last token: whatever the server does between its last
    text and closing the stream is part of it. The denominator is the client's token count of the whole output minus
    one; with 0 or 1 tokens, an error or no first text there is no TPOT."""
    _need_final(r)
    if r.error is None and r.first_text is not None and r.output_tokens > 1:  # type: ignore[operator]
        return (r.done - r.first_text) / (r.output_tokens - 1)                # type: ignore[operator]
    return None


def task_record(r: RequestRecord) -> dict[str, Any]:
    """One entry of tasks.json `requests` (bench.py:105-119): ms rounded to 0.1, accuracy to 4 decimals."""
    _need_final(r)
    tpot = tpot_s(r)
    first = r.first_text
    return {
        "seq": r.seq, "id": r.id, "stage": r.stage, "kind": r.kind, "ref": r.ref,
        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
        "ttft_ms": None if first is None else round(1000 * (first - r.sent), 1),
        "e2e_ms": round(1000 * (r.done - r.sent), 1),
        "tpot_ms": None if tpot is None else round(1000 * tpot, 1),
        "accuracy": None if r.score is None else round(r.score, 4),
        "error": r.error,
    }


def task_records(records: Sequence[RequestRecord]) -> list[dict[str, Any]]:
    """tasks.json `requests`: sorted by seq (stable)."""
    return [task_record(r) for r in sorted(records, key=lambda r: r.seq)]


def request_row(r: RequestRecord) -> dict[str, Any]:
    """One line of requests.jsonl (bench.py:180-187): seconds rounded to 4 decimals, score to 4."""
    _need_final(r)
    return {
        "stage": r.stage, "seq": r.seq, "id": r.id, "kind": r.kind, "ref": r.ref, "gold": r.gold,
        "score": None if r.score is None else round(r.score, 4),
        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
        "ttft_s": None if r.first_text is None else round(r.first_text - r.sent, 4),
        "e2e_s": round(r.done - r.sent, 4), "error": r.error, "output": r.output,
    }


def stage_summary(records: Sequence[RequestRecord], start: float) -> dict[str, Any]:
    """summary.json stage aggregates (bench.py:90-102).

    duration_s             max(done) over ALL requests (failed ones included) minus `start`; `start` is taken before
                           the first arrival offset is waited for, so the wait for the first request is inside
    req_throughput         number of requests with `error is None` / duration        (the client's QPS)
    output_tok_throughput  output tokens of those requests / duration
    accuracy               mean of the scores that are not None, in the given order; None when there is none

    Raises as the official function does: ValueError without requests, ZeroDivisionError for a zero duration."""
    for r in records:
        _need_final(r)
    ok = [r for r in records if r.error is None]
    duration = max(r.done for r in records) - start
    scores = [r.score for r in records if r.score is not None]
    return {
        "num_requests": len(records),
        "num_errors": len(records) - len(ok),
        "duration_s": round(duration, 2),
        "req_throughput": round(len(ok) / duration, 4),
        "output_tok_throughput": round(sum(r.output_tokens for r in ok) / duration, 1),  # type: ignore[misc]
        "accuracy": round(sum(scores) / len(scores), 4) if scores else None,
    }


def raw_qps(records: Sequence[RequestRecord], start: float) -> float:
    """The client's request throughput before rounding: requests without error / (last done - start)."""
    return sum(1 for r in records if r.error is None) / (max(r.done for r in records) - start)


def summary_doc(records: Sequence[RequestRecord], start: float, seed: int, base_url: str,
                stage: str = STAGE) -> dict[str, Any]:
    """summary.json (bench.py:171-173): `overall` is the same aggregate as the single stage."""
    return {"seed": seed, "base_url": base_url, "stages": {stage: stage_summary(records, start)},
            "overall": stage_summary(records, start)}


def tasks_json_doc(records: Sequence[RequestRecord], start: float, seed: int, stage: str = STAGE) -> dict[str, Any]:
    """tasks.json (bench.py:137-148)."""
    summary = stage_summary(records, start)
    return {
        "seed": seed,
        "units": {"ttft_ms": "ms", "e2e_ms": "ms", "tpot_ms": "ms"},
        "stages": [{"name": stage,
                    "type": "poisson",
                    "num_requests": len(records),
                    "num_errors": sum(r.error is not None for r in records),
                    "req_throughput": summary["req_throughput"],
                    "requests": task_records(records)}],
    }


def render_summary_json(records: Sequence[RequestRecord], start: float, seed: int, base_url: str,
                        stage: str = STAGE) -> str:
    """The text of summary.json (no trailing newline, bench.py:177)."""
    return json.dumps(summary_doc(records, start, seed, base_url, stage), indent=2, ensure_ascii=False)


def render_tasks_json(records: Sequence[RequestRecord], start: float, seed: int, stage: str = STAGE) -> str:
    """The text of tasks.json (bench.py:148)."""
    return json.dumps(tasks_json_doc(records, start, seed, stage), indent=2, ensure_ascii=False) + "\n"


def render_requests_jsonl(records: Sequence[RequestRecord]) -> str:
    """The text of requests.jsonl (bench.py:178-187): one line per request in the given order."""
    return "".join(json.dumps(request_row(r), ensure_ascii=False) + "\n" for r in records)


def _dash(value: Optional[Number], spec: str) -> str:
    return "-" if value is None else format(value, spec)


def render_tasks_log(records: Sequence[RequestRecord], start: float, stage: str = STAGE) -> str:
    """The text of tasks.log (bench.py:122-134). The seconds shown are the ROUNDED ms values divided by 1000, the
    accuracy is the 4-decimal value formatted to 3."""
    summary = stage_summary(records, start)
    err = sum(r.error is not None for r in records)
    out = [f"===== stage '{stage}' ({len(records)} requests, {err} errors)  req/s {summary['req_throughput']} =====",
           TASK_LOG_COLS]
    for t in task_records(records):
        ttft = None if t["ttft_ms"] is None else t["ttft_ms"] / 1000
        out.append(
            f"{t['seq']:>4} {t['id']:<24}{t['input_tokens']:>8}{t['output_tokens']:>9}"
            f"{_dash(ttft, '.2f'):>10}"
            f"{t['e2e_ms'] / 1000:>10.2f}"
            f"{_dash(t['tpot_ms'], '.1f'):>9}"
            f"{_dash(t['accuracy'], '.3f'):>9}")
    out.append("")
    return "\n".join(out) + "\n"


def render_stdout_table(records: Sequence[RequestRecord], start: float, stage: str = STAGE) -> str:
    """The table the client prints at the end (bench.py:191-196), without the leading blank line."""
    s = stage_summary(records, start)
    out = [f"{'stage':<12}{'reqs':>6}{'err':>5}{'req/s':>8}{'out tok/s':>11}{'acc':>7}"]
    for name in (stage, "OVERALL"):
        acc = "-" if s["accuracy"] is None else format(s["accuracy"], ".3f")
        out.append(f"{name:<12}{s['num_requests']:>6}{s['num_errors']:>5}{s['req_throughput']:>8.2f}"
                   f"{s['output_tok_throughput']:>11.0f}{acc:>7}")
    return "\n".join(out) + "\n"

"""INTERNAL ONLY: how the SLO reading of validity.py moves when the reference is not the one we measured.

Nothing here is an official quantity or a threshold of the competition. The organizers' reference is measured on
their hardware with their server; ours is a stand-in. Two questions are answered, both for the SLO part only:

reference_scaling   What if the true reference is faster than ours? Every reference TTFT and / or TPOT is
                    multiplied by m (0.9 / 0.8 / 0.7: the true reference is 10 / 20 / 30% faster) and the per-request
                    SLO of validity.py is judged again. The scaled values are not re-rounded.
rounding_exposure   Which verdicts depend on less than the client's reporting resolution? The client reports
                    TTFT and TPOT rounded to 0.1 ms, so a reported value v stands for anything in [v - 0.05,
                    v + 0.05] ms. A request is `exposed` when it passes on the reported values but would fail for
                    some true values in those intervals (candidate up, reference down). This matters for TPOT of
                    short answers only: a reference of 0.3 ms/token gives a limit anywhere in 2.5-3.5 ms.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Optional, Sequence

from .validity import Check, RULES_TEXT, RunView, Thresholds, judge_latency

SCOPE = "INTERNAL ONLY: reference-sensitivity diagnostics; not an official quantity, not a verdict"
MULTIPLIERS: tuple[float, ...] = (0.9, 0.8, 0.7)
HALF_STEP_MS = 0.05                      # half of the client's 0.1 ms reporting step (bench.py:113-115)


@dataclass(frozen=True)
class ScaledSlo:
    """Per-request SLO with the reference multiplied: TTFT by ttft_multiplier, TPOT by tpot_multiplier."""
    ttft_multiplier: float
    tpot_multiplier: float
    num_requests: int
    ttft_pass: int
    tpot_pass: int
    joint_pass: int
    joint_fail: int
    joint_undetermined: int
    joint_attainment: float
    worst_ttft_ratio: Optional[float]
    worst_tpot_ratio: Optional[float]
    all_pass: bool
    failing_ids: tuple[str, ...]


def scaled_slo(candidate: RunView, reference: RunView, ttft_multiplier: float, tpot_multiplier: float,
               thresholds: Thresholds = RULES_TEXT) -> ScaledSlo:
    ids = list(reference.requests) + [i for i in candidate.requests if i not in reference.requests]
    t_ok = p_ok = j_ok = j_fail = j_und = 0
    worst_t: Optional[float] = None
    worst_p: Optional[float] = None
    failing: list[str] = []
    for i in ids:
        ttft, tpot, rt, rp, _ = judge_latency(candidate.requests.get(i), reference.requests.get(i),
                                              thresholds.slo_factor, ttft_multiplier, tpot_multiplier)
        tp_ok = tpot in (Check.PASS, Check.NOT_APPLICABLE)
        t_ok += ttft is Check.PASS
        p_ok += tp_ok
        if ttft is Check.FAIL or tpot is Check.FAIL:
            j_fail += 1
            failing.append(i)
        elif ttft is Check.PASS and tp_ok:
            j_ok += 1
        else:
            j_und += 1
        worst_t = rt if (rt is not None and (worst_t is None or rt > worst_t)) else worst_t
        worst_p = rp if (rp is not None and (worst_p is None or rp > worst_p)) else worst_p
    n = len(ids)
    return ScaledSlo(ttft_multiplier, tpot_multiplier, n, t_ok, p_ok, j_ok, j_fail, j_und, j_ok / n if n else 0.0,
                     worst_t, worst_p, bool(n) and j_ok == n, tuple(failing))


def reference_scaling(candidate: RunView, reference: RunView, multipliers: Sequence[float] = MULTIPLIERS,
                      thresholds: Thresholds = RULES_TEXT) -> dict[str, Any]:
    """The SLO reading with the reference scaled by each multiplier: both metrics, TTFT only, TPOT only."""
    def rows(scale_ttft: bool, scale_tpot: bool) -> dict[str, Any]:
        return {f"{m:g}": asdict(scaled_slo(candidate, reference, m if scale_ttft else 1.0,
                                            m if scale_tpot else 1.0, thresholds)) for m in multipliers}
    return {"scope": SCOPE, "slo_factor": thresholds.slo_factor, "multipliers": list(multipliers),
            "as_measured": asdict(scaled_slo(candidate, reference, 1.0, 1.0, thresholds)),
            "both": rows(True, True), "ttft_only": rows(True, False), "tpot_only": rows(False, True)}


def rounding_exposure(candidate: RunView, reference: RunView, thresholds: Thresholds = RULES_TEXT,
                      half_step_ms: float = HALF_STEP_MS) -> dict[str, Any]:
    """Requests whose SLO pass does not survive the client's 0.1 ms rounding (see the module docstring)."""
    exposed: list[dict[str, Any]] = []
    f = thresholds.slo_factor
    for i, c in candidate.requests.items():
        r = reference.requests.get(i)
        if r is None or c.error is not None or r.error is not None:
            continue
        for metric, cv, rv in (("ttft", c.ttft_ms, r.ttft_ms), ("tpot", c.tpot_ms, r.tpot_ms)):
            if cv is None or rv is None or cv > f * rv:
                continue
            worst_limit = f * max(rv - half_step_ms, 0.0)
            if cv + half_step_ms > worst_limit:
                exposed.append({"id": i, "metric": metric, "candidate_ms": cv, "reference_ms": rv,
                                "limit_ms": f * rv, "worst_case_limit_ms": worst_limit})
    return {"scope": SCOPE, "half_step_ms": half_step_ms, "exposed": exposed,
            "exposed_requests": len({e["id"] for e in exposed})}

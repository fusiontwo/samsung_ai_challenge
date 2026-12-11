#!/usr/bin/env python3
"""SLO evaluation of one run against several single-run latency references (2026-12-10, after v1.3.0 failed the
official evaluation on SLO).

Why a second tool next to gates.py: gates.py answers "VALID or not against ONE reference". The official reference is
not published (cold or warm prefix cache, which server, which GPU), and the organizers report an SLO *attainment*
(share of requests that meet both limits). This tool reports, for every reference given, what the official client's
definitions yield:

  TTFT_i = first non-empty text chunk - request sent          (client wall clock)
  TPOT_i = (stream end - first text) / (output_tokens_i - 1)   (undefined when output_tokens_i <= 1; the client counts
                                                               the tokens itself with the official tokenizer)
  limit  = factor x the reference single-run value of the same request (official factor 10)

Reference kinds (docs/forensics/v130_official_failure/README.md):
  R1 BF16 cold      BF16 weights + BF16 KV, the request's prefix not cached, no other request
  R2 BF16 warm      same server, the exact prefix already cached (sequential single run)
  R3 candidate cold the candidate server itself, cold
  R4 candidate warm the candidate server itself, warm
Which of them the evaluator uses is NOT published: nothing here is an official verdict. "valid_qps" is the raw QPS
when every request meets both limits of that reference, there is no error and the reference did not run other prompts
under the same ids (request_set `different`), else 0. Accuracy is NOT part of it (see `accuracy`). "goodput" (requests that meet
the limits / duration) is an internal diagnostic: a run with a partial attainment is not valid.

A second, HYPOTHETICAL reading is reported as `global_mean`: one limit per metric = factor x the mean of the reference
values over the workload (the rule text says "10x each metric"). Diagnostic only.

`--ref NAME=DIR@cold` derives a cold reference from a sequential (warm) single run: see derive_cold().

Reference robustness (the reference we measure may be slower than the evaluator's):
  sensitivity    attainment when the reference values are multiplied by m (--sens, m < 1 = a faster reference), for
                 both metrics, for TTFT only and for TPOT only.
  robust_margin  the smallest m (to 0.01) at which every request still passes = worst ratio / factor, per metric.
  internal_levels  the verdict at --internal (7x) and at 6x and 5x (same as m = 0.7 / 0.6 / 0.5 for both metrics).
  tiny answers   at most --tiny-tokens (6) output tokens on either side: TPOT is one or two engine steps divided by
                 n - 1 <= 5, and the REFERENCE value depends on how many tokens left in one SSE chunk (up to 27x
                 between identical reference runs). They stay in every official-rule number; `joint_excl_tiny_tpot`
                 is the second reading in which their TPOT is not checked (their TTFT still is).
  request_set    whether the reference ran the same prompts: ids alone do not say (another seed or other per-book
                 counts give other questions under the same ids).

usage: slo_eval.py CAND_DIR --ref NAME=DIR [--ref NAME=DIR ...] [--acc-ref DIR] [--factor 10] [--internal 7]
                   [--label version=..,hardware=..,workload=..] [--json OUT] [--md]
                   [--sens 1.0,0.9,0.8,0.7,0.6,0.5] [--tiny-tokens 6] [--workload-class release|capacity]
                   [--report OUT.md] [--schema-row OUT.jsonl|-]
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

try:
    from benchmarks.evaluation import gates
except ImportError:                      # run as a script: this directory is sys.path[0]
    import gates

OFFICIAL_FACTOR = 10.0
INTERNAL_FACTOR = 7.0                    # directive of 2026-12-10: worst TTFT / TPOT ratio <= 5-7x
INTERNAL_LEVELS = (6.0, 5.0)             # reported next to --internal: the lower end of that directive
SENS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
SAFETY_MULTIPLIERS = (1.0, 0.8, 0.7, 0.6)   # rows of the report's SLO safety table
TINY_TOKENS = 6
REPORTED_HALF_STEP_MS = 0.05             # the client reports TPOT to 0.1 ms: 0.0 stands for any raw value below 0.05
KINDS = ("en_sum", "en_sum_next", "en_sum_blank")
SAFETY_HEADER = "| Reference | TTFT Max | TPOT Max | Joint Pass | Status |\n|---|---:|---:|---:|---|"


def pct(values, p):
    """Nearest-rank percentile (p in 0..100) of a non-empty list."""
    v = sorted(values)
    return v[min(len(v) - 1, max(0, math.ceil(p / 100.0 * len(v)) - 1))]


def _tpot(r):
    t = r.get("tpot_ms")
    return t if (t is not None and t > 0 and (r.get("output_tokens") or 0) > 1) else None


def request_ratios(cand: dict, ref: dict, tiny_tokens: int = TINY_TOKENS) -> dict:
    """Per request: ttft ratio, tpot ratio (None = not checkable) and why a TPOT is not checked."""
    out = {}
    for i, c in cand["reqs"].items():
        r = ref["reqs"].get(i)
        row = {"error": bool(c.get("error")), "ttft": None, "tpot": None, "tpot_note": None,
               "kind": c.get("kind"), "output_tokens": c.get("output_tokens"), "input_tokens": c.get("input_tokens"),
               "tiny": False, "cand_ttft_ms": c.get("ttft_ms"), "cand_tpot_ms": c.get("tpot_ms"),
               "ref_ttft_ms": None, "ref_tpot_ms": None}
        if r is None or r.get("error"):
            row["tpot_note"] = "no reference"
            out[i] = row
            continue
        row["ref_ttft_ms"], row["ref_tpot_ms"] = r.get("ttft_ms"), r.get("tpot_ms")
        if not c.get("error") and c.get("ttft_ms") is not None and r.get("ttft_ms"):
            row["ttft"] = c["ttft_ms"] / r["ttft_ms"]
        ct, rt = _tpot(c), _tpot(r)
        if ct is not None and rt is None and r.get("tpot_ms") == 0 and (r.get("output_tokens") or 0) > 1:
            # a reference TPOT reported as 0.0 ms is a limit of factor x [0, 0.05) ms, not "no TPOT": compare with the
            # largest raw value that rounds to 0.0, i.e. the lowest ratio the candidate can have
            rt = REPORTED_HALF_STEP_MS
            row["tpot_note"] = "reference TPOT reported 0.0 ms: ratio against 0.05 ms (lowest possible ratio)"
        if ct is None:
            row["tpot_note"] = "candidate TPOT undefined (<= 1 output token)"
        elif rt is None:
            row["tpot_note"] = "reference TPOT undefined (<= 1 output token)"
        else:
            row["tpot"] = ct / rt
            # either side: the ratio is unstable as soon as one of the two TPOTs is a few steps over n - 1 <= 5
            row["tiny"] = min(c.get("output_tokens") or 0, r.get("output_tokens") or 0) <= tiny_tokens
        out[i] = row
    return out


def derive_cold(run: dict) -> dict:
    """A cold reference derived from a SEQUENTIAL single run (book-major order, server started empty): the first
    request of a book is cold there, its follow-ups are warm. Cold TTFT of a follow-up := TTFT of its book's first
    request (the prompts differ by the question only, < 1% of the tokens); TPOT is the request's own. Used for R3
    (and R1 when no run with the prefix cache off exists). The book is the second field of the id (kind/book/n)."""
    tasks = json.loads((Path(run["dir"]) / "tasks.json").read_text())["stages"][0]["requests"]
    first = {}
    for t in sorted(tasks, key=lambda t: t["seq"]):
        book = t["id"].split("/")[1] if t["id"].count("/") >= 2 else t["id"]
        first.setdefault(book, t["id"])
    reqs = {}
    for i, r in run["reqs"].items():
        book = i.split("/")[1] if i.count("/") >= 2 else i
        lead = run["reqs"].get(first.get(book), r)
        reqs[i] = {**r, "ttft_ms": max(r.get("ttft_ms") or 0, lead.get("ttft_ms") or 0) or None}
    return {**run, "reqs": reqs, "dir": run["dir"] + " (cold derived from the sequential run)", "src_dir": run["dir"]}


def _dist(vals):
    if not vals:
        return None
    return {"p50": round(pct(vals, 50), 3), "p90": round(pct(vals, 90), 3), "p95": round(pct(vals, 95), 3),
            "p99": round(pct(vals, 99), 3), "max": round(max(vals), 3)}


def attained(rr: dict, f_ttft: float, f_tpot: float, skip_tiny_tpot: bool = False) -> tuple:
    """(TTFT pass, TPOT pass, joint pass) counts under the limits f_ttft x / f_tpot x the reference, with the
    conventions of against(): an error fails everything, a TTFT without reference fails, a TPOT that cannot be
    checked does not fail the request."""
    t_ok = p_ok = j_ok = 0
    for x in rr.values():
        if x["error"]:
            continue
        t = x["ttft"] is not None and x["ttft"] <= f_ttft
        p = x["tpot"] is None or x["tpot"] <= f_tpot or (skip_tiny_tpot and x["tiny"])
        t_ok, p_ok, j_ok = t_ok + t, p_ok + p, j_ok + (t and p)
    return t_ok, p_ok, j_ok


def robustness(rr: dict, factor: float, internal: float, sens=SENS, tiny_tokens: int = TINY_TOKENS) -> dict:
    """How far the verdict of against() is from flipping: see the module docstring."""
    n = len(rr)
    tt = [x["ttft"] for x in rr.values() if x["ttft"] is not None]
    tp = [x["tpot"] for x in rr.values() if x["tpot"] is not None]
    tp_big = [x["tpot"] for x in rr.values() if x["tpot"] is not None and not x["tiny"]]
    share = lambda k: round(100.0 * k / n, 1) if n else 0.0   # noqa: E731
    worst = lambda v, m: None if not v else round(max(v) / m, 3)   # noqa: E731

    def entry(mt, mp):                   # the reference multiplied by mt (TTFT) and mp (TPOT)
        t, p, j = attained(rr, factor * mt, factor * mp)
        jx = attained(rr, factor * mt, factor * mp, skip_tiny_tpot=True)[2]
        return {"ttft_multiplier": mt, "tpot_multiplier": mp, "num_requests": n,
                "ttft_pass": t, "tpot_pass": p, "joint_pass": j,
                "ttft_pct": share(t), "tpot_pct": share(p), "joint_pct": share(j),
                "ttft_max": worst(tt, mt), "tpot_max": worst(tp, mp), "pass": bool(n and j == n),
                "joint_pass_excl_tiny_tpot": jx, "tpot_max_excl_tiny": worst(tp_big, mp),
                "pass_excl_tiny_tpot": bool(n and jx == n)}

    levels = {}
    for lv in dict.fromkeys([internal, *INTERNAL_LEVELS]):
        j = attained(rr, lv, lv)[2]
        levels[f"{lv:g}"] = {"factor": lv, "joint_attainment": round(j / n, 4) if n else 0.0,
                             "ttft_violations": sum(1 for x in rr.values() if not x["error"] and (x["ttft"] or 0) > lv),
                             "tpot_violations": sum(1 for x in rr.values() if not x["error"] and (x["tpot"] or 0) > lv),
                             "pass": bool(n and j == n)}

    # no multiplier passes a run with an error or a request without reference
    checkable = bool(n) and all(not x["error"] and x["ttft"] is not None for x in rr.values())
    margin = lambda v: None if (not checkable or not v) else math.ceil(round(max(v) / factor * 100, 6)) / 100   # noqa: E731
    m_t, m_p = margin(tt), margin(tp)

    def kind_row(rows):
        def one(key):
            v = [x[key] for x in rows if x[key] is not None]
            return None if not v else {"worst": round(max(v), 3), "p95": round(pct(v, 95), 3),
                                       "violations": sum(1 for q in v if q > factor)}
        return {"num_requests": len(rows), "ttft": one("ttft"), "tpot": one("tpot")}

    seen = {x["kind"] for x in rr.values()}
    by_kind = {str(k): kind_row([x for x in rr.values() if x["kind"] == k])
               for k in [k for k in KINDS if k in seen] + sorted((k for k in seen if k not in KINDS), key=str)}

    def worst5(key):
        top = sorted(((x[key], i) for i, x in rr.items() if x[key] is not None), reverse=True)[:5]
        return [{"id": i, "kind": rr[i]["kind"], "input_tokens": rr[i]["input_tokens"],
                 "output_tokens": rr[i]["output_tokens"], "candidate_ms": rr[i][f"cand_{key}_ms"],
                 "reference_ms": rr[i][f"ref_{key}_ms"], "ratio": round(v, 3)} for v, i in top]

    tiny_bad = sorted(i for i, x in rr.items() if x["tiny"] and not x["error"] and x["tpot"] > factor)
    _, px, jx = attained(rr, factor, factor, skip_tiny_tpot=True)
    return {
        "sensitivity": {"both": {str(m): entry(m, m) for m in sens}, "ttft": {str(m): entry(m, 1.0) for m in sens},
                        "tpot": {str(m): entry(1.0, m) for m in sens}},
        "safety": [entry(m, m) for m in SAFETY_MULTIPLIERS],
        "robust_margin": {"ttft": m_t, "tpot": m_p, "both": None if None in (m_t, m_p) else max(m_t, m_p),
                          "checkable": checkable},
        "internal_levels": levels,
        "by_kind": by_kind,
        "worst_requests": {"ttft": worst5("ttft"), "tpot": worst5("tpot")},
        "tiny_answers": {"max_output_tokens": tiny_tokens, "requests": sum(1 for x in rr.values() if x["tiny"]),
                         "tpot_violations": len(tiny_bad), "tpot_violation_ids": tiny_bad,
                         "tpot_pass_excl": px, "joint_pass_excl": jx, "worst_tpot_ratio_excl": worst(tp_big, 1.0)},
        "joint_excl_tiny_tpot": round(jx / n, 4) if n else 0.0,
    }


def against(cand: dict, ref: dict, factor: float = OFFICIAL_FACTOR, internal: float = INTERNAL_FACTOR,
            sens=SENS, tiny_tokens: int = TINY_TOKENS) -> dict:
    rr = request_ratios(cand, ref, tiny_tokens)
    n = len(rr)
    dur = cand["summary"]["overall"]["duration_s"]
    raw_qps = cand["summary"]["overall"]["req_throughput"]
    errors = sum(1 for x in rr.values() if x["error"])
    no_ref = sum(1 for x in rr.values() if x["ttft"] is None and not x["error"])

    def ttft_ok(x, f):
        return x["ttft"] is not None and x["ttft"] <= f

    def tpot_ok(x, f):                    # a TPOT that cannot be checked does not fail the request
        return x["tpot"] is None or x["tpot"] <= f

    def counts(f):
        t_bad = [i for i, x in rr.items() if not x["error"] and x["ttft"] is not None and not ttft_ok(x, f)]
        p_bad = [i for i, x in rr.items() if not x["error"] and not tpot_ok(x, f)]
        both = sorted(set(t_bad) & set(p_bad))
        ok = [i for i, x in rr.items() if not x["error"] and ttft_ok(x, f) and tpot_ok(x, f)]
        return t_bad, p_bad, both, ok

    # a reference that ran other prompts under the same ids compares different requests: never a valid run
    rset = request_set(cand, ref)
    comparable = rset["status"] != "different"
    t_bad, p_bad, both, ok = counts(factor)
    it_bad, ip_bad, _, iok = counts(internal)
    tt = [x["ttft"] for x in rr.values() if x["ttft"] is not None]
    tp = [x["tpot"] for x in rr.values() if x["tpot"] is not None]
    worst_t = max(((x["ttft"], i) for i, x in rr.items() if x["ttft"] is not None), default=(None, None))
    worst_p = max(((x["tpot"], i) for i, x in rr.items() if x["tpot"] is not None), default=(None, None))
    joint = len(ok) / n if n else 0.0
    slack = min([1.0 - x["ttft"] / factor for x in rr.values() if x["ttft"] is not None]
                + [1.0 - x["tpot"] / factor for x in rr.values() if x["tpot"] is not None], default=None)

    # HYPOTHETICAL reading: one limit per metric = factor x mean of the reference values
    g = None
    r_tt = [r["ttft_ms"] for r in ref["reqs"].values() if r.get("ttft_ms")]
    r_tp = [t for t in (_tpot(r) for r in ref["reqs"].values()) if t is not None]
    if r_tt and r_tp:
        lt, lp = factor * statistics.mean(r_tt), factor * statistics.mean(r_tp)
        g_t = sum(1 for c in cand["reqs"].values() if not c.get("error") and (c.get("ttft_ms") or 0) > lt)
        g_p = sum(1 for c in cand["reqs"].values() if not c.get("error") and (_tpot(c) or 0) > lp)
        g_ok = sum(1 for c in cand["reqs"].values()
                   if not c.get("error") and (c.get("ttft_ms") or 0) <= lt and (_tpot(c) or 0) <= lp)
        g = {"ttft_limit_s": round(lt / 1e3, 2), "tpot_limit_ms": round(lp, 1), "ttft_violations": g_t,
             "tpot_violations": g_p, "joint_attainment": round(g_ok / n, 4) if n else 0.0}

    return {
        "ref_dir": ref["dir"], "factor": factor, "num_requests": n, "num_errors": errors,
        "no_reference": no_ref,
        "ttft_attainment": round(1.0 - (len(t_bad) + errors + no_ref) / n, 4) if n else 0.0,
        "tpot_attainment": round(1.0 - (len(p_bad) + errors) / n, 4) if n else 0.0,
        "joint_attainment": round(joint, 4),
        "ttft_violations": len(t_bad), "tpot_violations": len(p_bad), "both_violations": len(both),
        "tpot_unchecked": sum(1 for x in rr.values() if x["tpot"] is None and not x["error"]),
        "worst_ttft_ratio": None if worst_t[0] is None else round(worst_t[0], 3), "worst_ttft_id": worst_t[1],
        "worst_tpot_ratio": None if worst_p[0] is None else round(worst_p[0], 3), "worst_tpot_id": worst_p[1],
        "ttft_ratio": _dist(tt), "tpot_ratio": _dist(tp),
        "min_slack": None if slack is None else round(slack, 4),
        "raw_qps": raw_qps, "duration_s": dur,
        "goodput_rps": round(len(ok) / dur, 4) if dur else 0.0,
        "valid_qps": raw_qps if (n and len(ok) == n and errors == 0 and comparable) else 0.0,
        "internal": {"factor": internal, "joint_attainment": round(len(iok) / n, 4) if n else 0.0,
                     "ttft_violations": len(it_bad), "tpot_violations": len(ip_bad),
                     "pass": bool(n and len(iok) == n and errors == 0 and comparable)},
        "violations": {"ttft": sorted(t_bad), "tpot": sorted(p_bad)},
        "global_mean": g,
        **robustness(rr, factor, internal, sens, tiny_tokens),
        "request_set": rset,
    }


def accuracy(cand: dict, ref: dict) -> dict:
    """Official reading: mean(candidate scores) / mean(baseline scores) >= 0.95 and every request >= 0.60 of its
    baseline score. A baseline score of 0 cannot be undercut (ratio 1); how the evaluator treats it is not published.
    A baseline request that failed has no score: neither pass is possible (`reference_failures`)."""
    ids = list(ref["reqs"])
    c = [0.0 if (i not in cand["reqs"] or cand["reqs"][i].get("error")) else (cand["reqs"][i].get("score") or 0.0)
         for i in ids]
    r = [ref["reqs"][i].get("score") or 0.0 for i in ids]
    mean_ratio = 1.0 if statistics.mean(r) == 0 else statistics.mean(c) / statistics.mean(r)
    per = {i: (0.0 if (i not in cand["reqs"] or cand["reqs"][i].get("error")) else gates.ratio(cs, rs))
           for i, cs, rs in zip(ids, c, r)}
    worst = min(per.items(), key=lambda kv: kv[1])
    # a failed baseline request has no score at all (not a score of 0): no accuracy verdict can pass
    failed = [i for i in ids if ref["reqs"][i].get("error") or ref["reqs"][i].get("score") is None]
    return {"mean_ratio": round(mean_ratio, 4), "min_ratio": round(worst[1], 4), "min_ratio_id": worst[0],
            "official_pass": not failed and mean_ratio >= 0.95 and worst[1] >= 0.60,
            "internal_pass": not failed and mean_ratio >= 0.98 and worst[1] >= 0.80,
            "zero_baseline_requests": sum(1 for x in r if x == 0), "reference_failures": failed}


def peak_memory(run: dict):
    m = run.get("mem") or {}
    return m.get("peak_device_used_excl_foreign_GiB") or m.get("peak_device_used_GiB") or m.get("peak_used_GiB")


def _json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def request_set(cand: dict, ref: dict) -> dict:
    """Did the reference run the same prompts as the candidate? The join is by id, and an id (kind/book/n) names
    another question under another generation seed or other per-book counts. Compared by the prompt hashes of
    loadgen's trace.json where both runs have them, else by the prompt lengths (equal lengths of every request
    are strong evidence, not proof)."""
    def hashes(run):
        t = _json(Path(run.get("src_dir") or run["dir"]) / "trace.json") or {}
        return {r["id"]: r.get("prompt_sha256") for r in t.get("requests", []) if r.get("prompt_sha256")}

    def lengths(run):
        return {i: q["input_tokens"] for i, q in run["reqs"].items() if q.get("input_tokens") is not None}
    for basis, c, r in (("prompt_sha256", hashes(cand), hashes(ref)), ("input_tokens", lengths(cand), lengths(ref))):
        common = [i for i in c if i in r]
        if common:
            diff = sum(1 for i in common if c[i] != r[i])
            return {"basis": basis, "compared": len(common), "different": diff,
                    "status": "different" if diff else ("same" if basis == "prompt_sha256" else "same_length")}
    return {"basis": None, "compared": 0, "different": None, "status": "unknown"}


def workload_meta(cand: dict, label: dict, workload_class: str | None = None) -> dict:
    """What the run is, for the session matrix: loadgen's trace.json says it (scenario preset, class, offered load);
    a run of the official client is T1. Nothing is inferred beyond that: an unknown class stays `unknown`."""
    d = Path(cand["dir"])
    tr, prov = _json(d / "trace.json") or {}, _json(d / "provenance.json") or {}
    sc = tr.get("scenario") or {}
    offered, cls, sid = (tr.get("offered") or {}).get("label"), tr.get("workload_class"), sc.get("name")
    if sid and sc.get("overrides"):
        sid += " (modified)"
    cfg = tr.get("config") or {}
    if offered is None and cfg.get("arrival"):          # traces written before loadgen recorded the offered load
        n, arr = len(tr.get("requests") or cand["reqs"]), cfg["arrival"]
        offered = (f"poisson {cfg['rate']:g} req/s" if arr == "poisson"
                   else f"closed loop, concurrency {cfg.get('concurrency')}" if arr == "closed"
                   else f"one burst of {n} at t=0" if n <= cfg["burst"]
                   else f"bursts of {cfg['burst']} at {cfg['rate']:g} req/s")
    if not tr and prov.get("client") == "official":
        sid, cls, offered = "t1-official", "release", "poisson 0.1 req/s (official client)"
    return {"id": sid or label.get("workload") or d.name, "scenario": sc.get("name"),
            "class": workload_class or label.get("class") or cls or "unknown", "offered_load": offered,
            "nominal_rps": (tr.get("offered") or {}).get("nominal_rps")}


def provenance(cand: dict, label: dict) -> dict:
    d = Path(cand["dir"])
    p, pod = _json(d / "provenance.json") or {}, _json(d / "pod.json") or {}
    digests = p.get("image_repo_digests")
    gpu = p.get("gpu") or pod.get("gpu")
    return {"config_name": p.get("config_name"), "config_hash": p.get("config_hash"), "git_commit": p.get("git_commit"),
            "image_digest": (digests[0] if isinstance(digests, list) and digests else digests) or p.get("image_id"),
            "hardware": label.get("hardware") or (gpu.split(",")[0] if gpu else "unknown")}


def schema_rows(res: dict) -> list:
    """One row per (run, reference) in the schema of the session matrix (benchmarks/analysis/slo_matrix.py)."""
    w, p, acc, f = res["workload"], res["provenance"], res["accuracy"], res["features"]
    return [{"run": Path(res["candidate"]).name, "version": res["label"].get("version"),
             "workload_id": w["id"], "workload_class": w["class"], "hardware": p["hardware"],
             "candidate_image_digest": p["image_digest"], "candidate_config": p["config_name"],
             "reference_id": name, "offered_load": w["offered_load"],
             "ttft_pass_rate": r["ttft_attainment"], "tpot_pass_rate": r["tpot_attainment"],
             "joint_slo": r["joint_attainment"], "worst_ttft": r["worst_ttft_ratio"], "worst_tpot": r["worst_tpot_ratio"],
             "mean_accuracy_ratio": None if acc is None else acc["mean_ratio"],
             "worst_accuracy_ratio": None if acc is None else acc["min_ratio"],
             "gpu_peak_gib": res["peak_memory_GiB"], "errors": r["num_errors"],
             "raw_qps": r["raw_qps"], "valid_qps": r["valid_qps"],
             "num_requests": r["num_requests"], "joint_excl_tiny_tpot": r["joint_excl_tiny_tpot"],
             "request_set": r["request_set"]["status"], "features": None if not f else f["verdict"]}
            for name, r in res["references"].items()]


def evaluate(cand: dict, refs: dict, acc_ref: dict | None = None, factor: float = OFFICIAL_FACTOR,
             internal: float = INTERNAL_FACTOR, label: dict | None = None, sens=SENS,
             tiny_tokens: int = TINY_TOKENS, workload_class: str | None = None) -> dict:
    label = label or {}
    res = {"candidate": cand["dir"], "label": label, "features": cand.get("features"),
           "accuracy": accuracy(cand, acc_ref) if acc_ref else None, "peak_memory_GiB": peak_memory(cand),
           "references": {name: against(cand, ref, factor, internal, sens, tiny_tokens) for name, ref in refs.items()},
           "workload": workload_meta(cand, label, workload_class), "provenance": provenance(cand, label)}
    res["schema_rows"] = schema_rows(res)
    return res


HEADER = ("| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | "
          "Worst TTFT | Worst TPOT | Accuracy | Peak Memory |\n|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|")


def md_rows(res: dict) -> list:
    lab = res["label"]
    acc = res["accuracy"]
    a = "NOT MEASURED" if acc is None else (
        f"mean {acc['mean_ratio']:.3f} min {acc['min_ratio']:.3f} "
        + ("PASS" if acc["official_pass"] else "FAIL"))
    mem = res["peak_memory_GiB"]
    m = "NOT MEASURED" if mem is None else f"{mem:.2f} GiB"
    rows = []
    for name, r in res["references"].items():
        n = r["num_requests"]
        f = lambda x: "-" if x is None else f"{x:.2f}x"   # noqa: E731
        rows.append(f"| {lab.get('version', '?')} | {lab.get('hardware', '?')} | {lab.get('workload', '?')} | {name} | "
                    f"{r['raw_qps']:.4f} | {r['valid_qps']:.4f} | {round(r['ttft_attainment'] * n)}/{n} | "
                    f"{round(r['tpot_attainment'] * n)}/{n} | {100 * r['joint_attainment']:.0f}% | "
                    f"{f(r['worst_ttft_ratio'])} | {f(r['worst_tpot_ratio'])} | {a} | {m} |")
    return rows


def _x(v):
    return "-" if v is None else f"{v:.2f}x"


def status(passed: bool, workload_class: str | None) -> str:
    """PASS / FAIL, or CAPACITY for a capacity-class workload below 100%: saturation characterization, not a
    release failure. Its valid QPS is 0 all the same."""
    return "PASS" if passed else ("CAPACITY" if workload_class == "capacity" else "FAIL")


def safety_md(refs: dict, workload_class: str | None = None, excl_tiny: bool = False) -> list:
    """The SLO safety table of the report: each reference as measured, then as if it were 20 / 30 / 40% faster
    (reference x 0.8 / 0.7 / 0.6, both metrics). excl_tiny: the reading in which a tiny answer's TPOT is not checked."""
    rows = []
    for name, r in refs.items():
        for e in r["safety"]:
            m = e["ttft_multiplier"]
            j, ok, tp = ((e["joint_pass_excl_tiny_tpot"], e["pass_excl_tiny_tpot"], e["tpot_max_excl_tiny"])
                         if excl_tiny else (e["joint_pass"], e["pass"], e["tpot_max"]))
            rows.append(f"| {name}{'' if m == 1.0 else f' {m:g}x'} | {_x(e['ttft_max'])} | {_x(tp)} | "
                        f"{j}/{e['num_requests']} | {status(ok, workload_class)} |")
    return rows


def report_md(res: dict) -> str:
    """Everything beyond the result rows: safety table (both readings), per-reference sensitivity, per kind, the
    worst requests."""
    wclass, refs = res["workload"]["class"], res["references"]
    cnt = lambda k, n: f"{k}/{n} ({100 * k / n:.0f}%)" if n else "0/0"   # noqa: E731
    out = [f"SLO safety (reference multiplied by m = as if it were faster; workload class: {wclass})", SAFETY_HEADER,
           *safety_md(refs, wclass)]
    if any(e["joint_pass"] != e["joint_pass_excl_tiny_tpot"] for r in refs.values() for e in r["safety"]):
        k = next(iter(refs.values()))["tiny_answers"]["max_output_tokens"]
        out += ["", f"Second reading: TPOT of tiny answers (<= {k} output tokens) not checked (the reference TPOT of "
                "such an answer is not reproducible; they stay in the table above)", SAFETY_HEADER,
                *safety_md(refs, wclass, excl_tiny=True)]
    for name, r in refs.items():
        n, s, mg, rs = r["num_requests"], r["sensitivity"], r["robust_margin"], r["request_set"]
        out += ["", f"### {name}", f"reference: {r['ref_dir']}"]
        if rs["status"] == "different":
            out.append(f"WARNING: the reference ran OTHER prompts for {rs['different']} of {rs['compared']} ids "
                       f"(compared by {rs['basis']}): same books, other questions; the ratios of those requests "
                       "compare different requests")
        elif rs["status"] != "same":
            out.append("request set: " + ("prompt lengths equal for all ids (prompt hashes not available)"
                                          if rs["status"] == "same_length" else "not checkable"))
        lv = ", ".join(f"<= {k}x {'PASS' if v['pass'] else 'FAIL'} ({cnt(round(v['joint_attainment'] * n), n)})"
                       for k, v in r["internal_levels"].items())
        mtxt = ("no multiplier passes (errors or requests without reference)" if not mg["checkable"] else
                f"TTFT m >= {mg['ttft']}, TPOT m >= {mg['tpot']}")
        out += [f"robust margin (smallest reference multiplier that still passes 100%): {mtxt} | internal: {lv}",
                f"tiny answers (<= {r['tiny_answers']['max_output_tokens']} output tokens): "
                f"{r['tiny_answers']['requests']} requests, {r['tiny_answers']['tpot_violations']} TPOT violations; "
                f"joint {cnt(round(r['joint_attainment'] * n), n)}, with their TPOT not checked "
                f"{cnt(r['tiny_answers']['joint_pass_excl'], n)}", "",
                "| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | "
                "Joint, tiny TPOT not checked |", "|---:|---:|---:|---:|---:|---:|---:|"]
        for m, b in s["both"].items():
            out.append(f"| {m} | {cnt(b['ttft_pass'], n)} | {cnt(b['tpot_pass'], n)} | {cnt(b['joint_pass'], n)} | "
                       f"{cnt(s['ttft'][m]['joint_pass'], n)} | {cnt(s['tpot'][m]['joint_pass'], n)} | "
                       f"{cnt(b['joint_pass_excl_tiny_tpot'], n)} |")
        out += ["", "| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |",
                "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for kind, k in r["by_kind"].items():
            t, p = k["ttft"] or {}, k["tpot"] or {}
            out.append(f"| {kind} | {k['num_requests']} | {_x(t.get('worst'))} | {_x(t.get('p95'))} | "
                       f"{t.get('violations', '-')} | {_x(p.get('worst'))} | {_x(p.get('p95'))} | "
                       f"{p.get('violations', '-')} |")
        out += ["", "| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |",
                "|---|---|---|---:|---:|---:|---:|---:|"]
        for metric, unit, div in (("ttft", "s", 1e3), ("tpot", "ms", 1.0)):
            for q in r["worst_requests"][metric]:
                out.append(f"| {metric.upper()} | {q['id']} | {q['kind']} | {q['input_tokens']} | {q['output_tokens']} | "
                           f"{q['candidate_ms'] / div:.2f} {unit} | {q['reference_ms'] / div:.2f} {unit} | "
                           f"{q['ratio']:.2f}x |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cand")
    ap.add_argument("--ref", action="append", default=[], metavar="NAME=DIR", required=True)
    ap.add_argument("--acc-ref", default=None, help="BF16 run of the same workload (accuracy baseline)")
    ap.add_argument("--factor", type=float, default=OFFICIAL_FACTOR)
    ap.add_argument("--internal", type=float, default=INTERNAL_FACTOR)
    ap.add_argument("--label", default="", help="version=..,hardware=..,workload=..[,class=release|capacity]")
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", action="store_true", help="print the report table rows only")
    ap.add_argument("--sens", default=",".join(str(m) for m in SENS),
                    help="reference multipliers of the sensitivity tables (default %(default)s)")
    ap.add_argument("--tiny-tokens", type=int, default=TINY_TOKENS)
    ap.add_argument("--workload-class", choices=["release", "capacity"],
                    help="default: label class=.., else loadgen's trace.json, else unknown")
    ap.add_argument("--report", default=None, help="write the header, the rows and report_md() to this file")
    ap.add_argument("--schema-row", default=None, metavar="OUT.jsonl",
                    help="write one JSON line per reference in the session-matrix schema (- = stdout)")
    a = ap.parse_args()
    cand = gates.load_run(a.cand)
    refs = {}
    for spec in a.ref:
        name, _, d = spec.partition("=")
        if d.endswith("@cold"):          # NAME=DIR@cold: the cold reference derived from a sequential run
            refs[name] = derive_cold(gates.load_run(d[:-5]))
        else:
            refs[name] = gates.load_run(d)
    label = dict(kv.split("=", 1) for kv in a.label.split(",") if "=" in kv)
    res = evaluate(cand, refs, gates.load_run(a.acc_ref) if a.acc_ref else None, a.factor, a.internal, label,
                   tuple(float(m) for m in a.sens.split(",")), a.tiny_tokens, a.workload_class)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    if a.report:
        Path(a.report).write_text("\n".join([HEADER, *md_rows(res), "", report_md(res)]) + "\n")
    if a.schema_row:
        lines = "".join(json.dumps(r) + "\n" for r in res["schema_rows"])
        sys.stdout.write(lines) if a.schema_row == "-" else Path(a.schema_row).write_text(lines)
    if a.md:
        print("\n".join(md_rows(res)))
        return 0
    print(HEADER)
    print("\n".join(md_rows(res)))
    for name, r in res["references"].items():
        print(f"\n[{name}] {r['ref_dir']}")
        print(f"  attainment TTFT {r['ttft_attainment']:.3f} TPOT {r['tpot_attainment']:.3f} joint "
              f"{r['joint_attainment']:.3f} | violations TTFT {r['ttft_violations']} TPOT {r['tpot_violations']} "
              f"both {r['both_violations']} | TPOT not checkable {r['tpot_unchecked']} | errors {r['num_errors']}")
        print(f"  worst TTFT {r['worst_ttft_ratio']} ({r['worst_ttft_id']}) worst TPOT {r['worst_tpot_ratio']} "
              f"({r['worst_tpot_id']}) | min slack {r['min_slack']}")
        print(f"  TTFT ratio {r['ttft_ratio']}\n  TPOT ratio {r['tpot_ratio']}")
        print(f"  goodput {r['goodput_rps']} req/s (diagnostic) | internal <= {r['internal']['factor']}x: "
              f"{'PASS' if r['internal']['pass'] else 'FAIL'} (joint {r['internal']['joint_attainment']:.3f})")
        if r["global_mean"]:
            print(f"  HYPOTHETICAL one-limit-per-metric reading: {r['global_mean']}")
    print("\n" + report_md(res))
    f = res["features"]
    if f and f.get("verdict") == "MISMATCH":
        print(f"\nWARNING: requested features not active ({', '.join(f['not_active'])}): this run does not measure "
              "its config", file=sys.stderr)
    for name, r in res["references"].items():
        if r["request_set"]["status"] == "different":
            print(f"WARNING [{name}]: the reference ran other prompts for {r['request_set']['different']} of "
                  f"{r['request_set']['compared']} ids", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

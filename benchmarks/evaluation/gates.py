#!/usr/bin/env python3
"""Validity gates: compare a candidate run against a reference run of the same workload.

Inputs are directories written by the official client (summary.json, requests.jsonl, tasks.json),
optionally with `gpu_mem.json` written by our NVML sampler (benchmarks/evaluation/nvml_sampler.py).

Metric conventions (docs/evaluation_protocol.md):
- accuracy ratio of a request = cand_score / ref_score.
  * ref_score == 0 and cand_score == 0 -> ratio 1.0 (nothing to lose); ref_score == 0 and cand_score > 0 -> 1.0.
  * a failed candidate request (error) -> ratio 0 and an error; failed requests are never dropped from denominators.
- mean ratio = mean(cand scores) / mean(ref scores) (the rule compares workload means), mean(ref)==0 -> 1.0.
  A reference request that failed (error / no score) has no baseline: both accuracy checks fail.
- SLO proxy: per-request TTFT/TPOT thresholds = slo_factor x the *reference single-run* value of that request
  (official rule: 10x single-run). TPOT undefined (<=1 output token) -> not checked for that request.
  If no single-run reference is given, SLO is reported as UNKNOWN, never as PASS.
- request set = the reference's ids. A candidate request without reference entry fails `request_set` (it has no
  baseline) and its error counts in `errors` (official rule: zero errors over the whole run). An id whose input
  token count differs from the reference's or the single run's is another prompt: `request_set` fails as well.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

OFFICIAL = {"mean_ratio": 0.95, "min_ratio": 0.60, "slo_factor": 10.0, "mem_cap_gib": 24.0}
# internal release targets (user directive of 2026-12-10 after the official SLO failure of v1.3.0): worst TTFT / TPOT
# ratio <= 5-7x (was 8x), peak memory <= 23.5 GiB (was 23.0), accuracy unchanged. Checked against EVERY reference
# given (cold and warm): benchmarks/evaluation/slo_eval.py.
INTERNAL = {"mean_ratio": 0.98, "min_ratio": 0.80, "slo_factor": 7.0, "mem_cap_gib": 23.5}


def load_run(d: str | Path) -> dict:
    d = Path(d)
    reqs = {}
    for line in (d / "requests.jsonl").read_text().splitlines():
        r = json.loads(line)
        reqs[r["id"]] = r
    tasks = {t["id"]: t for t in json.loads((d / "tasks.json").read_text())["stages"][0]["requests"]}
    for k, t in tasks.items():
        reqs[k]["tpot_ms"] = t["tpot_ms"]
        reqs[k]["ttft_ms"] = t["ttft_ms"]
    summary = json.loads((d / "summary.json").read_text())
    mem = json.loads((d / "gpu_mem.json").read_text()) if (d / "gpu_mem.json").exists() else None
    return {"dir": str(d), "reqs": reqs, "summary": summary, "mem": mem, "features": load_features(d)}


def load_features(d) -> dict | None:
    """Config fidelity of a run (feature_check.py): did every feature its config requested report itself active in
    the server log? None when the run has no server log (reference runs of other servers)."""
    log = Path(d) / "server.log"
    if not log.exists():
        return None
    try:
        from benchmarks.evaluation import feature_check
    except ImportError:                      # run as a script: this directory is sys.path[0]
        import feature_check
    res = feature_check.check(log.read_text(errors="replace"))
    return {"verdict": feature_check.verdict(res), "not_active": [x["flag"] for x in res["not_active"]]}


def ratio(c, r):
    if r is None or r == 0:
        return 1.0
    return (c or 0.0) / r


def has_latency(value, zero_ok: bool = False) -> bool:
    """A usable reported latency. zero_ok: a candidate value of 0.0 (the client's rounding of a TPOT below 0.05 ms)
    meets any limit; a reference of 0.0 does not give a usable limit at the reported resolution."""
    return isinstance(value, (float, int)) and math.isfinite(value) and (value >= 0 if zero_ok else value > 0)


def other_prompts(cand: dict, base: dict) -> list:
    """Ids of both runs whose input token counts differ: the same id (kind/book/n) names ANOTHER prompt there
    (another generation seed or other per-book counts). Equal counts are evidence, not proof, of the same prompt;
    a side without counts is not compared."""
    return sorted(i for i, c in cand["reqs"].items() if i in base["reqs"]
                  and None not in (c.get("input_tokens"), base["reqs"][i].get("input_tokens"))
                  and c["input_tokens"] != base["reqs"][i]["input_tokens"])


def evaluate(cand: dict, ref: dict, single: dict | None, th: dict) -> dict:
    ids = sorted(ref["reqs"])
    missing = [i for i in ids if i not in cand["reqs"]]
    errors = [i for i in ids if i in cand["reqs"] and cand["reqs"][i]["error"]]
    # requests the candidate ran and the reference did not: no accuracy or latency baseline exists for them, and an
    # error among them is an error of the run all the same (the official rule counts every error)
    extra = sorted(i for i in cand["reqs"] if i not in ref["reqs"])
    extra_errors = [i for i in extra if cand["reqs"][i]["error"]]
    n_errors = len(errors) + len(missing) + len(extra_errors)
    other_prompt = sorted(set(other_prompts(cand, ref)) | set(other_prompts(cand, single) if single else ()))
    # a reference request that failed has NO baseline score; counting it as 0 would make its ratio 1.0 and lower the
    # mean denominator, so both accuracy checks fail instead (the reference must be rerun)
    ref_failed = [i for i in ids if ref["reqs"][i]["error"] or ref["reqs"][i]["score"] is None]
    ratios = {i: (0.0 if (i in missing or i in errors) else ratio(cand["reqs"][i]["score"], ref["reqs"][i]["score"]))
              for i in ids}
    c_scores = [0.0 if (i in missing or i in errors) else (cand["reqs"][i]["score"] or 0.0) for i in ids]
    r_scores = [ref["reqs"][i]["score"] or 0.0 for i in ids]
    mean_ratio = 1.0 if statistics.mean(r_scores) == 0 else statistics.mean(c_scores) / statistics.mean(r_scores)
    worst = min(ratios.items(), key=lambda kv: kv[1])

    slo = {"status": "UNKNOWN", "violations": []}
    worst_ttft = worst_tpot = None
    if single is not None:
        viol = []
        wt, wp = [], []
        unchecked = []
        for i in ids:
            c, s = cand["reqs"].get(i), single["reqs"].get(i)
            if c is None or c["error"]:
                continue
            if s is None or s["error"]:
                unchecked.append({"id": i, "metric": "reference"})
                continue
            for metric, ratios in (("ttft", wt), ("tpot", wp)):
                key = f"{metric}_ms"
                if metric == "tpot" and any(
                    r.get("output_tokens") is not None and r["output_tokens"] <= 1 for r in (c, s)
                ):
                    continue
                if not (has_latency(c.get(key), zero_ok=True) and has_latency(s.get(key))):
                    unchecked.append({"id": i, "metric": metric})
                    continue
                ratios.append((c[key] / s[key], i))
                if c[key] > th["slo_factor"] * s[key]:
                    viol.append({"id": i, "metric": metric, "value": c[key], "limit": th["slo_factor"] * s[key]})
        unchecked += [{"id": i, "metric": "reference"} for i in extra if i not in extra_errors]
        worst_ttft = [round(max(wt)[0], 3), max(wt)[1]] if wt else None
        worst_tpot = [round(max(wp)[0], 3), max(wp)[1]] if wp else None
        slo = {"status": "FAIL" if viol else "UNKNOWN" if unchecked else "PASS",
               "violations": viol, "unchecked": unchecked}

    peak = cand["mem"]["peak_used_GiB"] if cand["mem"] else None
    checks = {
        "errors": n_errors == 0,
        "request_set": not extra and not other_prompt,
        "mean_accuracy": not ref_failed and mean_ratio >= th["mean_ratio"],
        "min_accuracy": not ref_failed and worst[1] >= th["min_ratio"],
        "slo": slo["status"] == "PASS",
        "memory": peak is not None and peak <= th["mem_cap_gib"],
    }
    s = cand["summary"]["overall"]
    return {"candidate": cand["dir"], "reference": ref["dir"], "single_run": single["dir"] if single else None,
            "thresholds": th, "req_throughput": s["req_throughput"], "output_tok_throughput": s["output_tok_throughput"],
            "num_errors": n_errors, "extra_in_candidate": extra, "other_prompt_ids": other_prompt,
            "reference_failures": ref_failed,
            "mean_ratio": round(mean_ratio, 4),
            "min_ratio": round(worst[1], 4), "min_ratio_id": worst[0], "peak_gpu_GiB": peak,
            # informational only (the memory check uses peak_gpu_GiB): device peak outside foreign-memory events
            "peak_gpu_excl_foreign_GiB": (cand["mem"] or {}).get("peak_device_used_excl_foreign_GiB"),
            "foreign_events": len((cand["mem"] or {}).get("foreign_events") or []),
            "slo": slo, "worst_ttft_ratio": worst_ttft, "worst_tpot_ratio": worst_tpot, "checks": checks,
            # NOT part of the verdict (the verdict is about the competition criteria of the server that ran): a run
            # with a requested feature inactive is a valid run of ANOTHER build than its config names. It must not be
            # used as the measurement of that config or of an image built from it (release_check.sh enforces this).
            "features": cand.get("features"),
            "measures_its_config": None if not cand.get("features") or cand["features"]["verdict"] == "UNKNOWN"
            else cand["features"]["verdict"] == "ALL_ACTIVE",
            "verdict": "VALID" if all(checks.values()) else "INVALID"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("candidate")
    ap.add_argument("--ref", required=True, help="BF16/BF16 reference run of the same workload")
    ap.add_argument("--single", help="single-run (no interference) reference for SLO proxy")
    ap.add_argument("--internal", action="store_true", help="use internal safety-margin thresholds")
    ap.add_argument("--out")
    a = ap.parse_args()
    res = evaluate(load_run(a.candidate), load_run(a.ref), load_run(a.single) if a.single else None,
                   INTERNAL if a.internal else OFFICIAL)
    txt = json.dumps(res, indent=1)
    if a.out:
        Path(a.out).write_text(txt)
    print(txt)
    if res["measures_its_config"] is False:
        print(f"WARNING {a.candidate}: requested features NOT active: {', '.join(res['features']['not_active'])}"
              " -> this run does not measure its config", file=sys.stderr)


if __name__ == "__main__":
    main()

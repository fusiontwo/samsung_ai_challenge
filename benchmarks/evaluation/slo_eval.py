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
when every request meets both limits of that reference and there is no error, else 0. "goodput" (requests that meet
the limits / duration) is an internal diagnostic: a run with a partial attainment is not valid.

A second, HYPOTHETICAL reading is reported as `global_mean`: one limit per metric = factor x the mean of the reference
values over the workload (the rule text says "10x each metric"). Diagnostic only.

`--ref NAME=DIR@cold` derives a cold reference from a sequential (warm) single run: see derive_cold().

usage: slo_eval.py CAND_DIR --ref NAME=DIR [--ref NAME=DIR ...] [--acc-ref DIR] [--factor 10] [--internal 7]
                   [--label version=..,hardware=..,workload=..] [--json OUT] [--md]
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


def pct(values, p):
    """Nearest-rank percentile (p in 0..100) of a non-empty list."""
    v = sorted(values)
    return v[min(len(v) - 1, max(0, math.ceil(p / 100.0 * len(v)) - 1))]


def _tpot(r):
    t = r.get("tpot_ms")
    return t if (t is not None and t > 0 and (r.get("output_tokens") or 0) > 1) else None


def request_ratios(cand: dict, ref: dict) -> dict:
    """Per request: ttft ratio, tpot ratio (None = not checkable) and why a TPOT is not checked."""
    out = {}
    for i, c in cand["reqs"].items():
        r = ref["reqs"].get(i)
        row = {"error": bool(c.get("error")), "ttft": None, "tpot": None, "tpot_note": None,
               "kind": c.get("kind"), "output_tokens": c.get("output_tokens")}
        if r is None or r.get("error"):
            row["tpot_note"] = "no reference"
            out[i] = row
            continue
        if not c.get("error") and c.get("ttft_ms") is not None and r.get("ttft_ms"):
            row["ttft"] = c["ttft_ms"] / r["ttft_ms"]
        ct, rt = _tpot(c), _tpot(r)
        if ct is None:
            row["tpot_note"] = "candidate TPOT undefined (<= 1 output token)"
        elif rt is None:
            row["tpot_note"] = "reference TPOT undefined (<= 1 output token)"
        else:
            row["tpot"] = ct / rt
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
    return {**run, "reqs": reqs, "dir": run["dir"] + " (cold derived from the sequential run)"}


def _dist(vals):
    if not vals:
        return None
    return {"p50": round(pct(vals, 50), 3), "p90": round(pct(vals, 90), 3), "p95": round(pct(vals, 95), 3),
            "p99": round(pct(vals, 99), 3), "max": round(max(vals), 3)}


def against(cand: dict, ref: dict, factor: float = OFFICIAL_FACTOR, internal: float = INTERNAL_FACTOR) -> dict:
    rr = request_ratios(cand, ref)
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
        "valid_qps": raw_qps if (n and len(ok) == n and errors == 0) else 0.0,
        "internal": {"factor": internal, "joint_attainment": round(len(iok) / n, 4) if n else 0.0,
                     "ttft_violations": len(it_bad), "tpot_violations": len(ip_bad),
                     "pass": bool(n and len(iok) == n and errors == 0)},
        "violations": {"ttft": sorted(t_bad), "tpot": sorted(p_bad)},
        "global_mean": g,
    }


def accuracy(cand: dict, ref: dict) -> dict:
    """Official reading: mean(candidate scores) / mean(baseline scores) >= 0.95 and every request >= 0.60 of its
    baseline score. A baseline score of 0 cannot be undercut (ratio 1); how the evaluator treats it is not published."""
    ids = list(ref["reqs"])
    c = [0.0 if (i not in cand["reqs"] or cand["reqs"][i].get("error")) else (cand["reqs"][i].get("score") or 0.0)
         for i in ids]
    r = [ref["reqs"][i].get("score") or 0.0 for i in ids]
    mean_ratio = 1.0 if statistics.mean(r) == 0 else statistics.mean(c) / statistics.mean(r)
    per = {i: (0.0 if (i not in cand["reqs"] or cand["reqs"][i].get("error")) else gates.ratio(cs, rs))
           for i, cs, rs in zip(ids, c, r)}
    worst = min(per.items(), key=lambda kv: kv[1])
    return {"mean_ratio": round(mean_ratio, 4), "min_ratio": round(worst[1], 4), "min_ratio_id": worst[0],
            "official_pass": mean_ratio >= 0.95 and worst[1] >= 0.60,
            "internal_pass": mean_ratio >= 0.98 and worst[1] >= 0.80,
            "zero_baseline_requests": sum(1 for x in r if x == 0)}


def peak_memory(run: dict):
    m = run.get("mem") or {}
    return m.get("peak_device_used_excl_foreign_GiB") or m.get("peak_device_used_GiB") or m.get("peak_used_GiB")


def evaluate(cand: dict, refs: dict, acc_ref: dict | None = None, factor: float = OFFICIAL_FACTOR,
             internal: float = INTERNAL_FACTOR, label: dict | None = None) -> dict:
    return {"candidate": cand["dir"], "label": label or {}, "features": cand.get("features"),
            "accuracy": accuracy(cand, acc_ref) if acc_ref else None, "peak_memory_GiB": peak_memory(cand),
            "references": {name: against(cand, ref, factor, internal) for name, ref in refs.items()}}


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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cand")
    ap.add_argument("--ref", action="append", default=[], metavar="NAME=DIR", required=True)
    ap.add_argument("--acc-ref", default=None, help="BF16 run of the same workload (accuracy baseline)")
    ap.add_argument("--factor", type=float, default=OFFICIAL_FACTOR)
    ap.add_argument("--internal", type=float, default=INTERNAL_FACTOR)
    ap.add_argument("--label", default="", help="version=..,hardware=..,workload=..")
    ap.add_argument("--json", default=None)
    ap.add_argument("--md", action="store_true", help="print the report table rows only")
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
    res = evaluate(cand, refs, gates.load_run(a.acc_ref) if a.acc_ref else None, a.factor, a.internal, label)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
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
    f = res["features"]
    if f and f.get("verdict") == "MISMATCH":
        print(f"\nWARNING: requested features not active ({', '.join(f['not_active'])}): this run does not measure "
              "its config", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

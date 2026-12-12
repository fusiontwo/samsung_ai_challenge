#!/usr/bin/env python3
"""Same-pod A/B of engine step costs from step traces (critical_path.py steps.csv): decode-only step time by row count,
full-chunk time with and without riding decode rows, time per class, and the run summary. Thousands of decode steps
give a precise per-step difference where the makespan of one run (output lengths vary run to run) does not.

    ab_steps.py golden=DIR dec=DIR [...] [--md OUT.md]
"""
import argparse
import csv
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(run: Path):
    """Always re-derives the steps with the current critical_path.py (decode rows riding chunks are only recognised
    since 12-12) into run/critical_path_ab, leaving a committed critical_path/ untouched."""
    out = run / "critical_path_ab"
    f = out / "steps.csv"
    if not f.exists():
        subprocess.run([sys.executable, str(HERE / "critical_path.py"), str(run), "--out", str(out)], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = list(csv.DictReader(open(f)))
    for r in rows:
        for k in ("dt", "dt_attr", "pf_tok", "dec_req", "pf_req"):
            r[k] = float(r[k] or 0)
    return rows


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def stats(run: Path):
    rows = load(run)
    out = {"run": str(run)}
    dec = [r for r in rows if r["cls"].startswith("decode-only") and r["dt"] < 0.5]
    for n in (1, 2, 3):
        d = [r["dt"] * 1e3 for r in dec if r["dec_req"] == n]
        out[f"dec{n}"] = {"n": len(d), "p50_ms": round(q(d, .5), 3), "mean_ms": round(st.fmean(d), 3) if d else None,
                          "p10_ms": round(q(d, .1), 3), "p90_ms": round(q(d, .9), 3)}
    full = [r for r in rows if r["pf_tok"] >= 7000 and r["dt"] < 2.0]
    for lab, sel in (("chunk_alone", lambda r: r["dec_req"] == 0), ("chunk_ride", lambda r: r["dec_req"] > 0)):
        d = [r["dt"] * 1e3 for r in full if sel(r)]
        out[lab] = {"n": len(d), "p50_ms": round(q(d, .5), 2), "mean_ms": round(st.fmean(d), 2) if d else None}
    cls = {}
    for r in rows:
        cls[r["cls"]] = cls.get(r["cls"], 0.0) + r["dt_attr"]   # launch-attributed (critical_path.reattribute)
    out["class_s"] = {k: round(v, 2) for k, v in sorted(cls.items(), key=lambda x: -x[1])}
    out["engine_s"] = round(sum(r["dt"] for r in rows), 2)
    out["dec_steps"] = len(dec)
    out["dec_rows_mean"] = round(st.fmean([r["dec_req"] for r in dec]), 3) if dec else None
    try:
        s = json.load(open(run / "summary.json"))["overall"]
        out["summary"] = {k: s.get(k) for k in ("num_requests", "num_errors", "duration_s", "req_throughput", "accuracy")}
    except (OSError, ValueError, KeyError):
        out["summary"] = None
    try:
        out["gen_tokens"] = sum(int(json.loads(l).get("output_tokens") or 0) for l in open(run / "requests.jsonl"))
    except (OSError, ValueError):
        out["gen_tokens"] = None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="LABEL=DIR")
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    res = {}
    for spec in a.runs:
        lab, d = spec.split("=", 1)
        res[lab] = stats(Path(d))
    labs = list(res)
    L = ["| metric | " + " | ".join(labs) + " |", "|---|" + "---:|" * len(labs)]
    def row(name, f):
        L.append(f"| {name} | " + " | ".join(str(f(res[x])) for x in labs) + " |")
    row("requests / errors", lambda r: f"{r['summary']['num_requests']} / {r['summary']['num_errors']}" if r["summary"] else "-")
    row("client duration s / QPS", lambda r: f"{r['summary']['duration_s']} / {r['summary']['req_throughput']}" if r["summary"] else "-")
    row("accuracy (mean)", lambda r: r["summary"]["accuracy"] if r["summary"] else "-")
    row("generated tokens", lambda r: r["gen_tokens"])
    row("engine span s", lambda r: r["engine_s"])
    row("generated tokens / engine s", lambda r: round(r["gen_tokens"] / r["engine_s"], 2) if r["gen_tokens"] else "-")
    for n in (1, 2, 3):
        row(f"decode-only {n} row: n / p50 ms / mean ms", lambda r, n=n: f"{r[f'dec{n}']['n']} / {r[f'dec{n}']['p50_ms']} / {r[f'dec{n}']['mean_ms']}")
    row("decode-only steps / mean rows", lambda r: f"{r['dec_steps']} / {r['dec_rows_mean']}")
    row("full chunk alone: n / p50 ms", lambda r: f"{r['chunk_alone']['n']} / {r['chunk_alone']['p50_ms']}")
    row("full chunk + rides: n / p50 ms", lambda r: f"{r['chunk_ride']['n']} / {r['chunk_ride']['p50_ms']}")
    allc = sorted({c for r in res.values() for c in r["class_s"]})
    for c in allc:
        row(f"time in {c} (s)", lambda r, c=c: r["class_s"].get(c, 0))
    md = "\n".join(L)
    print(md)
    if a.md:
        Path(a.md).write_text(md + "\n")
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

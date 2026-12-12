#!/usr/bin/env python3
"""Per-request TTFT / TPOT ratios of several builds against the same cold reference (added 2026-12-12).

usage: per_request_ttft.py --ref <ref run dir> --run NAME=<run dir> [--run NAME=<run dir> ...] [--image NAME=<id>] [--threshold 7]

Calls final_run_gate.py (--requests-csv) for each run, then prints, for every request that exceeds the threshold
in any build, its TTFT ratio in each build, plus the per-build count above the threshold and the worst ratio.
"""
import argparse, csv, json, subprocess, sys, tempfile
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True)
ap.add_argument("--run", action="append", required=True)
ap.add_argument("--threshold", type=float, default=7.0)
a = ap.parse_args()
rows = {}
for spec in a.run:
    name, d = spec.split("=", 1)
    d = Path(d)
    image = json.loads((d / "provenance.json").read_text()).get("image_id") or json.loads(
        (d / "image_env.json").read_text()).get("image_id", "")
    with tempfile.TemporaryDirectory() as t:
        out = Path(t) / "r.csv"
        subprocess.run([sys.executable, "benchmarks/evaluation/final_run_gate.py", str(d), a.ref, "--image-id", image,
                        "--cold", "--json", str(Path(t) / "g.json"), "--requests-csv", str(out)],
                       capture_output=True, text=True)
        rows[name] = {r["id"]: r for r in csv.DictReader(open(out))}
names = list(rows)
ids = sorted({i for n in names for i, r in rows[n].items() if float(r["ttft_ratio"]) > a.threshold})
print(f"| request | input tokens | " + " | ".join(f"{n} TTFT x" for n in names) + " |")
print("|---|---:|" + "---:|" * len(names))
for i in ids:
    any_row = next(rows[n][i] for n in names if i in rows[n])
    print(f"| {i} | {int(any_row['input_tokens']):,} | " + " | ".join(
        f"{float(rows[n][i]['ttft_ratio']):.2f}" if i in rows[n] else "-" for n in names) + " |")
for n in names:
    tt = [float(r["ttft_ratio"]) for r in rows[n].values()]
    tp = [float(r["tpot_ratio"]) for r in rows[n].values() if r["tpot_ratio"] not in ("", "nan")]
    print(f"{n}: {len(tt)} requests, above {a.threshold:g}x: {sum(x > a.threshold for x in tt)}, "
          f"worst TTFT {max(tt):.2f}x, worst TPOT {max(tp):.2f}x")

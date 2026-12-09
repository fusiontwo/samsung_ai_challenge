#!/usr/bin/env python3
"""Step-class decomposition of a run from its scheduler trace (critical_path/steps.csv).

    step_classes.py <session dir> run [run ...] [--md]

Per run: mixed steps (decode rows + prefill tokens; how many carried < 2,048 prefill tokens; prefill throughput inside
them), prefill-only steps, decode-only steps (count, time, mean step, mean rows per step). The split shows where the
per-step fixed cost of prefill-carrying steps is paid and how many decode-only steps the run needed.
"""
from __future__ import annotations

import argparse
import csv
import pathlib


def decompose(path: pathlib.Path) -> dict:
    rows = list(csv.DictReader(path.open()))
    dt = lambda s: float(s["dt"])  # noqa: E731
    num = lambda s, k: int(s[k])  # noqa: E731
    dec = [s for s in rows if num(s, "dec_req") > 0]
    mixed = [s for s in dec if num(s, "pf_tok") > 0]
    deconly = [s for s in dec if num(s, "pf_tok") == 0]
    pfonly = [s for s in rows if num(s, "dec_req") == 0 and num(s, "pf_tok") > 0]
    tm, tp, td = sum(map(dt, mixed)), sum(map(dt, pfonly)), sum(map(dt, deconly))
    return dict(
        span=sum(map(dt, rows)), mixed_n=len(mixed), mixed_small=sum(1 for s in mixed if num(s, "pf_tok") < 2048),
        mixed_s=tm, mixed_tok_s=(sum(num(s, "pf_tok") for s in mixed) / tm) if tm else 0.0,
        pfonly_n=len(pfonly), pfonly_s=tp, pfonly_tok_s=(sum(num(s, "pf_tok") for s in pfonly) / tp) if tp else 0.0,
        dec_n=len(deconly), dec_s=td, dec_ms=(td / len(deconly) * 1e3) if deconly else 0.0,
        dec_rows=(sum(num(s, "dec_tok") for s in deconly) / len(deconly)) if deconly else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--md", action="store_true")
    a = ap.parse_args()
    out = ["| run | traced span s | mixed steps (of which < 2K prefill tok) | mixed s | prefill tok/s in mixed | prefill-only s "
           "(tok/s) | decode-only steps | decode-only s | ms / decode-only step | rows / decode-only step |",
           "|---|---:|---|---:|---:|---|---:|---:|---:|---:|"]
    for r in a.runs:
        p = pathlib.Path(a.session) / r / "critical_path" / "steps.csv"
        if not p.exists():
            out.append(f"| {r} | no steps.csv | | | | | | | | |")
            continue
        d = decompose(p)
        out.append(f"| {r} | {d['span']:.1f} | {d['mixed_n']} ({d['mixed_small']}) | {d['mixed_s']:.1f} | {d['mixed_tok_s']:.0f} | "
                   f"{d['pfonly_s']:.1f} ({d['pfonly_tok_s']:.0f}) | {d['dec_n']} | {d['dec_s']:.1f} | {d['dec_ms']:.1f} | {d['dec_rows']:.2f} |")
    print("\n".join(out))


if __name__ == "__main__":
    main()

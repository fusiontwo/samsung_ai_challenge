#!/usr/bin/env python3
"""Prefill cost decomposition from cold-book requests (first request of each document, nothing cached):
TTFT = a * L + b * L^2 / 2  (least squares). a = per-token cost (GEMMs, GDN, norms, KV writes, step overhead),
b = causal attention cost. Reported against the exact FLOP model of Qwen3.5-9B (13.84 GFLOP/token linear;
4*256*16*8 FLOP per (query, key) pair over the 8 full-attention layers) and the GPU's BF16 dense peak.
Usage: prefill_fit.py RUN_DIR [RUN_DIR ...] [--peak-tflops 312] [--all]   (--all: every request, for no-cache refs)"""
import argparse
import json
from pathlib import Path

import numpy as np

LIN = 2 * 6.92e9
ATT = 4 * 256 * 16 * 8


def load(d):
    d = Path(d)
    if (d / "tasks.json").exists():
        rs = [r for s in json.load(open(d / "tasks.json"))["stages"] for r in s["requests"]]
        return [(r["id"], r["input_tokens"], (r.get("ttft_ms") or 0) / 1e3) for r in rs if r.get("ttft_ms")]
    rs = [json.loads(l) for l in open(d / "requests.jsonl")]
    return [(r["id"], r["input_tokens"], r.get("ttft_s") or (r.get("ttft_ms") or 0) / 1e3) for r in rs
            if r.get("ttft_s") or r.get("ttft_ms")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--peak-tflops", type=float, default=312)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--at", type=float, default=150e3)
    a = ap.parse_args()
    for d in a.runs:
        pts = [p for p in load(d) if a.all or p[0].startswith("en_sum/")]
        if len(pts) < 3:
            print(f"{d}: NOT MEASURED (only {len(pts)} cold-book requests)")
            continue
        L = np.array([p[1] for p in pts], float)
        t = np.array([p[2] for p in pts])
        A = np.stack([L, L * L / 2], 1)
        (ca, cb), *_ = np.linalg.lstsq(A, t, rcond=None)
        res = t - A @ [ca, cb]
        X = a.at
        lin, att = ca * X, cb * X * X / 2
        ideal = (LIN * X + ATT * X * X / 2) / (a.peak_tflops * 1e12)
        print(f"{d}: n={len(pts)} per-token {ca*1e6:.1f} us ({LIN/ca/1e12:.0f} TF-equiv) | attention {ATT/cb/1e12:.0f} TF "
              f"| rms resid {np.sqrt((res**2).mean()):.2f} s | {X/1e3:.0f}K tokens: {lin+att:.1f} s = {lin:.1f} per-token + "
              f"{att:.1f} attention; exact ideal {ideal:.1f} s ({100*ideal/(lin+att):.0f}% of peak)")


if __name__ == "__main__":
    main()

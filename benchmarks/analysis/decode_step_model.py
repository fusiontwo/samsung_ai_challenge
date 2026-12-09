#!/usr/bin/env python3
"""Decode-only step-time model from a run's own step trace (no profiler): least squares of

    step_ms = fixed + slope * (total context of the decoding requests / 100K tokens) + per_seq * n_decoding

over the decode-only steps whose decoding set is unambiguous (the requests whose first token <= step start and
done >= step end are exactly dec_req of them). Context of a decoding request = prompt + output tokens generated so
far (linear between its first token and its finish). `fixed` is what one decode step costs before attention: weight
GEMVs (15.87 GB of BF16 weights incl. lm_head), GDN state updates, norms/activations, sampling, inter-step gaps;
`slope` gives the effective KV read rate of the split-KV int8 decode kernel (16,640 bytes per token: 8 layers x 4 KV
heads x 520-byte records). Inputs: the steps.csv / requests.csv that critical_path.py writes.
Usage: decode_step_model.py CRITICAL_PATH_DIR [...]  (writes decode_step_model.json next to steps.csv)"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

KV_BYTES_PER_TOKEN = 16640
WEIGHT_BYTES = 15.87e9


def fit(cpdir: Path) -> dict:
    req = list(csv.DictReader(open(cpdir / "requests.csv")))
    steps = [r for r in csv.DictReader(open(cpdir / "steps.csv")) if r["cls"].startswith("decode-only")]
    live_req = [(float(q["first"]), float(q["done"]), int(q["inp"]), int(q["out"] or 0)) for q in req
                if q["first"] not in ("", "None") and q["done"] not in ("", "None")]
    X, y, n_of = [], [], []
    for s in steps:
        t0, t1, dt, n = float(s["t0"]), float(s["t1"]), float(s["dt"]), int(s["dec_req"])
        if dt > 0.06 or n == 0:
            continue
        live = [(a, b, inp, out) for a, b, inp, out in live_req if a <= t0 and b >= t1]
        if len(live) != n:
            continue
        ctx = sum(inp + out * (t0 - a) / max(1e-6, b - a) for a, b, inp, out in live)
        X.append([1.0, ctx / 1e5, n])
        y.append(dt * 1e3)
        n_of.append((n, ctx))
    X, y = np.array(X), np.array(y)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = np.abs(y - X @ coef)
    by_n = {}
    for k in (1, 2, 3, 4):
        sel = [i for i, (nn, _) in enumerate(n_of) if nn == k]
        if sel:
            by_n[k] = {"steps": len(sel), "mean_ctx_k": round(float(np.mean([n_of[i][1] for i in sel])) / 1e3, 1),
                       "mean_ms": round(float(np.mean(y[sel])), 3)}
    return {"dir": str(cpdir), "steps_used": len(y), "decode_only_steps": len(steps),
            "fixed_ms": round(float(coef[0]), 3), "ms_per_100k_ctx": round(float(coef[1]), 4),
            "ms_per_seq": round(float(coef[2]), 3), "resid_ms_p50": round(float(np.median(resid)), 3),
            "resid_ms_p90": round(float(np.percentile(resid, 90)), 3),
            "kv_read_GBps": round(1e5 * KV_BYTES_PER_TOKEN / (coef[1] / 1e3) / 1e9, 1) if coef[1] > 0 else None,
            "weight_floor_ms_at_2039GBps": round(WEIGHT_BYTES / 2.039e12 * 1e3, 2),
            "fixed_minus_floor_ms": round(float(coef[0]) - WEIGHT_BYTES / 2.039e12 * 1e3, 2), "by_n": by_n}


def main():
    for d in sys.argv[1:]:
        r = fit(Path(d))
        json.dump(r, open(Path(d) / "decode_step_model.json", "w"), indent=1)
        print(f"{d}: {r['steps_used']}/{r['decode_only_steps']} steps; step = {r['fixed_ms']} ms + "
              f"{r['ms_per_100k_ctx']} ms/100K ctx + {r['ms_per_seq']} ms/seq (resid p50 {r['resid_ms_p50']} ms); "
              f"KV read {r['kv_read_GBps']} GB/s; fixed - weight floor (2.039 TB/s) = {r['fixed_minus_floor_ms']} ms")


if __name__ == "__main__":
    main()

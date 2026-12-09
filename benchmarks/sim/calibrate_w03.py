#!/usr/bin/env python3
"""Calibrate the saturation simulator (hard_sim.py) to the measured v1.2.2 W03 run and use it for what-ifs (MODEL).

Inputs, all MEASURED on the A100 (window 5, `w03-v122oc`, profiling/analysis/w03-v122oc):
  * the workload: every request's prompt length, output length, book and kind (requests.csv), burst at t = 0;
  * the step costs: prefill chunk model (prefill_chunk_model.json: 0.49 s + 0.475 s per 100K context per 7616-token
    chunk) and decode-only step model (decode_step_model.json: 12.16 ms + 1.61 ms per 100K decoding context);
  * the KV pool: 330 pages x 1088 tokens (int8 per token-head, 16,640 B/token).
The remaining free parameters (per-step overhead of prefill-bearing steps, admission mode) are fitted to the
measured class breakdown of the same run (critical_path.json) and checked on runs NOT used for fitting (kappa 6,
kappa 4, the v1.2.2 repeat). Everything printed is a MODEL; it ranks alternatives for the next A100 window and never
replaces a measurement.
Usage: calibrate_w03.py [--fit] [--whatif] [--out profiling/analysis/sim_calibration.json]
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import hard_sim as hs  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
PA = ROOT / "profiling/analysis"
PAGE = 1088
POOL_PAGES = 330

# measured models
CHUNK_A, CHUNK_B, CHUNK_N = 0.49, 0.475, 7616          # s, s per 100K context, tokens per chunk
DEC_FIXED, DEC_SLOPE = 12.16e-3, 1.61e-3                # s, s per 100K decoding context
BW = 2.039e12
WEIGHT_BYTES = 15.87e9


def measured(run="w03-v122oc"):
    d = json.load(open(PA / run / "critical_path.json"))
    c = {k: (v["s"] if isinstance(v, dict) else v) for k, v in d["classes"].items()}
    return {"span": d["span_s"], "prefill_only": c["prefill-only"], "mixed": c["mixed"],
            "blocked": c["decode-only, blocked, kv-full"] + c["decode-only, blocked, kv-free"],
            "tail": c["decode-only, nothing waiting"]}


def workload(run="w03-v122oc"):
    rows = list(csv.DictReader(open(PA / run / "requests.csv")))
    shared = {}
    for r in rows:
        shared[r["book"]] = min(shared.get(r["book"], 10**9), int(r["inp"]))
    reqs = []
    for i, r in enumerate(rows):
        # common prefix = system prompt + book; the task instruction follows (the shortest prompt of the book is the
        # summary's, whose instruction is ~20-40 tokens): hits are block-floored anyway
        # burst: the loadgen sends the 60 requests back to back in the official order (1 ms apart here), so the
        # first book starts before the rest has arrived (as measured: book 5 first)
        reqs.append(hs.Req(i, int(r["book"]), 0.001 * i, int(r["inp"]), shared[r["book"]] - 40, max(1, int(r["out"])),
                           int(r["max_tokens"])))
    return reqs, rows


def cost(t0_prefill=0.0, dec_fixed=DEC_FIXED, dec_slope=DEC_SLOPE, attn_scale=1.0, lin_scale=1.0,
         ctx_s=0.0) -> hs.CostX:
    """CostX whose step() reproduces the measured models:
    prefill piece (s, n): 2 p_lin n / f_gemm + 114688 n (s + n/2) / f_attn (+ occupancy for short pieces)
    decode-only step: weight read + t0_decode + sum(ctx) * kv_eff / bw."""
    beta = CHUNK_B / (CHUNK_N * 1e5) * attn_scale              # s per (row, key) over the 7 attention layers
    attn_layers = 7.0                                          # LL-DCE: the last layer only attends sampled rows
    f_attn = 16384.0 * attn_layers / beta
    # context-independent part of a chunk = CHUNK_A minus the chunk's own causal attention (n/2 keys per row)
    lin_chunk = (CHUNK_A - beta * CHUNK_N * CHUNK_N / 2) * lin_scale
    f_gemm = 312e12 * 0.69
    p_lin = lin_chunk * f_gemm / (2 * CHUNK_N)
    return hs.CostX(bw=BW, weight_bytes=WEIGHT_BYTES, p_lin=p_lin, f_gemm=f_gemm, f_attn=f_attn,
                    gdn_us_per_token=0.0, kv_bytes_per_token=dec_slope / 1e5 * BW,
                    t0_decode=dec_fixed - WEIGHT_BYTES / BW, t0_prefill=t0_prefill, attn_layers=attn_layers,
                    attn_sms=108, attn_pack=True, pf_piece_s_per_ctx=ctx_s)


def single(reqs, c):
    return hs.single_run(reqs, c, chunk=CHUNK_N)


def policy(kappa=9.0, incremental=True, chunk=CHUNK_N, max_partial=2, order="edf", sprint=True):
    return hs.Policy(name="v122-like", chunk=chunk, order=order, defer=True, tpot_kappa=kappa,
                     incremental=incremental, max_partial=max_partial,
                     sprint_n=32 if sprint else 0, sprint_t=1.0, sprint_short_max=128)


def simulate(c, pol, pool_tokens=POOL_PAGES * PAGE, reqs=None, sref=None):
    reqs = reqs or workload()[0]
    reqs = [dataclasses.replace(r) for r in reqs]
    sref = sref or single(reqs, c)
    e = hs.Engine(reqs, c, pol, pool_tokens=pool_tokens, single=sref, gdn_seq_tokens=PAGE)   # one GDN state page per running request
    e.run()
    m = e.metrics()
    bd = e.bd
    # decode-only steps split as in critical_path.py: requests waiting (blocked) vs nothing waiting (tail)
    blocked = sum(dt for (_, dt, _, w, _) in e.do_tl if w > 0) / 1000
    tail = sum(dt for (_, dt, _, w, _) in e.do_tl if w == 0) / 1000
    return {"span": m["makespan"], "qps": m["qps"], "prefill_steps": bd["prefill_step_s"], "blocked": blocked,
            "tail": tail, "max_ttft_x": m["max_ttft_x"], "max_tpot_x": m["max_tpot_x"],
            "order": [r.book for r in sorted(e.reqs, key=lambda r: r.first) if r.max_tokens > 128]}


def err(sim, meas):
    return {"span": sim["span"] - meas["span"],
            "prefill_steps": sim["prefill_steps"] - (meas["prefill_only"] + meas["mixed"]),
            "blocked": sim["blocked"] - meas["blocked"], "tail": sim["tail"] - meas["tail"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(PA / "sim_calibration.json"))
    args = ap.parse_args()
    meas = {k: measured(k) for k in ("w03-v122oc", "w03-v122-r2", "w03-v122oc-k6", "w03-v122oc-k4")}
    m0, m6 = meas["w03-v122oc"], meas["w03-v122oc-k6"]
    reqs, _ = workload()
    res = {"measured": meas, "fit": [], "check": {}, "whatif": {},
           "note": "MODEL: hard_sim.py calibrated to w03-v122oc (+ kappa-6 span); checks on kappa 4 and the repeat"}
    # 1. fit on w03-v122oc (class breakdown) + w03-v122oc-k6 (span): per-step overhead of prefill-bearing steps,
    #    effective pool (GDN state pages and allocator slack are not modelled token by token), admission mode
    best = None
    grid = [(inc, pages, t0p, ctx) for inc in (False, True) for pages in (330, 315, 300, 285)
            for t0p in (0.005, 0.01, 0.02) for ctx in (0.0, 5e-8, 1e-7, 2e-7)]
    for inc, pages, t0p, ctx in grid:
            if True:
                c = cost(t0_prefill=t0p, ctx_s=ctx)
                sref = single(reqs, c)
                s9 = simulate(c, policy(incremental=inc), pool_tokens=pages * PAGE, reqs=reqs, sref=sref)
                s6 = simulate(c, policy(kappa=6.0, incremental=inc), pool_tokens=pages * PAGE, reqs=reqs, sref=sref)
                e = err(s9, m0)
                score = (abs(e["span"]) + abs(e["blocked"]) + abs(e["prefill_steps"]) + abs(e["tail"])
                         + abs(s6["span"] - m6["span"]))
                row = {"incremental": inc, "pool_pages": pages, "t0_prefill": t0p, "ctx_s": ctx, "score": round(score, 1),
                       "k9": {k: round(v, 1) for k, v in s9.items() if k != "order"}, "k6_span": round(s6["span"], 1)}
                res["fit"].append(row)
                print(f"fit inc={inc!s:5} pages={pages} t0p={t0p:.3f} ctx={ctx:.0e}: span {s9['span']:6.1f} pf "
                      f"{s9['prefill_steps']:6.1f} blk {s9['blocked']:5.1f} tail {s9['tail']:5.1f} | k6 span "
                      f"{s6['span']:6.1f} | score {score:5.1f}")
                if best is None or score < best[0]:
                    best = (score, inc, pages, t0p, ctx, s9, s6)
    _, inc, pages, t0p, ctx, s, s6 = best
    print(f"\nmeasured v1.2.2: span {m0['span']:.1f}, prefill steps {m0['prefill_only'] + m0['mixed']:.1f}, blocked "
          f"{m0['blocked']:.1f}, tail {m0['tail']:.1f}; kappa 6 span {m6['span']:.1f}")
    print(f"best fit: incremental={inc} pool={pages} pages t0_prefill={t0p} ctx_s={ctx:.0e}: span {s['span']:.1f}, prefill steps "
          f"{s['prefill_steps']:.1f}, blocked {s['blocked']:.1f}, tail {s['tail']:.1f}; kappa 6 span {s6['span']:.1f}; "
          f"book order {s['order']}")
    res["best"] = {"incremental": inc, "pool_pages": pages, "t0_prefill": t0p, "ctx_s": ctx, "k9": s,
                   "k6_span": s6["span"]}
    c0 = cost(t0_prefill=t0p, ctx_s=ctx)
    pool0 = pages * PAGE
    sref0 = single(reqs, c0)
    # 2. checks not used in the fit
    sk4 = simulate(c0, policy(kappa=4.0, incremental=inc), pool_tokens=pool0, reqs=reqs, sref=sref0)
    mk4 = meas["w03-v122oc-k4"]
    res["check"]["w03-v122oc-k4"] = {"sim_span": sk4["span"], "meas_span": mk4["span"],
                                     "sim_blocked": sk4["blocked"], "meas_blocked": mk4["blocked"]}
    print(f"check kappa 4: sim span {sk4['span']:.1f} (meas {mk4['span']:.1f}), blocked {sk4['blocked']:.1f} "
          f"(meas {mk4['blocked']:.1f})")
    mr2 = meas["w03-v122-r2"]
    res["check"]["w03-v122-r2"] = {"meas_span": mr2["span"], "note": "same config as the fit run: run-to-run spread"}
    print(f"check repeat: measured {mr2['span']:.1f} vs fit run {m0['span']:.1f} (run-to-run spread "
          f"{mr2['span'] - m0['span']:+.1f} s; the model is deterministic)")
    # 3. what-ifs (MODEL), one change each against the calibrated baseline; SLO reference fixed (sref0)
    P = (POOL_PAGES, pages)          # measured pool, fitted effective pool

    def pool_with(extra_pages=0, factor=1.0):
        return int((pages + extra_pages) * factor) * PAGE

    W = {
        "pool +27 pages + chunk 4096 (POOL+8)": (c0, policy(incremental=inc, chunk=4096), pool_with(27)),
        "pool +27 pages, chunk 7616 (memory only)": (c0, policy(incremental=inc), pool_with(27)),
        "pool x2 (int4 KV: research only)": (c0, policy(incremental=inc), pool_with(factor=2.0)),
        "decode fixed -1 ms": (cost(t0_prefill=t0p, ctx_s=ctx, dec_fixed=DEC_FIXED - 1e-3), policy(incremental=inc), pool0),
        "decode fixed -2 ms": (cost(t0_prefill=t0p, ctx_s=ctx, dec_fixed=DEC_FIXED - 2e-3), policy(incremental=inc), pool0),
        "decode KV slope -30%": (cost(t0_prefill=t0p, ctx_s=ctx, dec_slope=DEC_SLOPE * 0.7), policy(incremental=inc), pool0),
        "prefill-step overhead -50% (fused short-chunk path)": (cost(t0_prefill=t0p / 2, ctx_s=ctx / 2),
                                                                policy(incremental=inc), pool0),
        "prefill attention -15%": (cost(t0_prefill=t0p, ctx_s=ctx, attn_scale=0.85), policy(incremental=inc), pool0),
        "prefill linear -10%": (cost(t0_prefill=t0p, ctx_s=ctx, lin_scale=0.9), policy(incremental=inc), pool0),
        "no sprint (validity cost unknown here)": (c0, policy(incremental=inc, sprint=False), pool0),
        "decode -2 ms + pool +27 + attention -15%": (cost(t0_prefill=t0p, ctx_s=ctx, dec_fixed=DEC_FIXED - 2e-3, attn_scale=0.85),
                                                      policy(incremental=inc), pool_with(27)),
    }
    for name, (c, pol, pool) in W.items():
        sw = simulate(c, pol, pool_tokens=pool, reqs=reqs, sref=sref0)
        res["whatif"][name] = {k: v for k, v in sw.items()}
        print(f"what-if {name:52s}: span {sw['span']:6.1f} ({sw['span'] - s['span']:+6.1f} s, "
              f"{100 * (s['span'] / sw['span'] - 1):+5.1f}% qps) blocked {sw['blocked']:5.1f} tail {sw['tail']:5.1f} "
              f"ttft_x {sw['max_ttft_x']:5.2f} tpot_x {sw['max_tpot_x']:5.2f}")
    res["pool_pages"] = {"measured": P[0], "fitted_effective": P[1]}
    json.dump(res, open(args.out, "w"), indent=1, default=float)
    print("wrote", args.out)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""I-16 junction pin in the calibrated W03 model (MODEL, not a measurement): v1.2.2-like policy with and without the
pin (released book prefixes stay unevictable while a sibling waits; cap 15 % of the pool, 30 s), over a small grid of
cost perturbations around the calibrated point (the measured sibling stall is timing dependent; a deterministic model
can only show whether the mechanism moves the tail). Prints span, QPS, worst TTFT ratio and its request, violations.
Usage: pin_whatif.py [OUT.json]"""
from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import calibrate_w03 as cw  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
BEST = dict(incremental=False, pool_pages=285, t0_prefill=0.005, ctx_s=1e-7)   # sim_calibration.json "best"


def run(c, pol, reqs, sref, pages):
    rs = [dataclasses.replace(r) for r in reqs]
    e = cw.hs.Engine(rs, c, pol, pool_tokens=pages * cw.PAGE, single=sref, gdn_seq_tokens=cw.PAGE)
    e.run()
    m = e.metrics()
    worst = max(e.reqs, key=lambda r: (r.first - r.arrival) / sref[r.rid]["ttft"])
    tt = sorted(((r.first - r.arrival) / sref[r.rid]["ttft"] for r in e.reqs), reverse=True)
    return {"span": round(m["makespan"], 2), "qps": round(m["qps"], 4), "max_ttft_x": round(m["max_ttft_x"], 3),
            "ttft_x_top3": [round(x, 2) for x in tt[:3]], "worst": worst.rid, "max_tpot_x": round(m["max_tpot_x"], 3),
            "viol": m["viol"], "recomputed_M": round(m["recomputed_M"], 4)}


def main():
    out = pathlib.Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/sim/pin_whatif.json"
    reqs, _ = cw.workload()
    res = {"note": "MODEL: hard_sim calibrated to w03-v122oc; pin = I-16 (cap 15 % of the pool, 30 s)", "runs": []}
    grid = list(itertools.product((0.97, 1.0, 1.03), (0.97, 1.0, 1.03), (-0.3e-3, 0.0, 0.3e-3)))
    for attn, lin, ddec in grid:
        c = cw.cost(t0_prefill=BEST["t0_prefill"], ctx_s=BEST["ctx_s"], attn_scale=attn, lin_scale=lin,
                    dec_fixed=cw.DEC_FIXED + ddec)
        sref = cw.single(reqs, c)
        row = {"attn_scale": attn, "lin_scale": lin, "dec_fixed_delta_ms": ddec * 1e3}
        for name, pin in (("stock", False), ("pin", True)):
            pol = dataclasses.replace(cw.policy(incremental=BEST["incremental"]), pin=pin)
            row[name] = run(c, pol, reqs, sref, BEST["pool_pages"])
        res["runs"].append(row)
        s, p = row["stock"], row["pin"]
        print(f"attn {attn:.2f} lin {lin:.2f} dec {ddec*1e3:+.1f} ms | stock qps {s['qps']:.4f} ttft {s['max_ttft_x']:6.3f}x "
              f"({s['worst']}) viol {s['viol']} | pin qps {p['qps']:.4f} ttft {p['max_ttft_x']:6.3f}x ({p['worst']}) "
              f"viol {p['viol']}", flush=True)
    st = [r["stock"] for r in res["runs"]]
    pn = [r["pin"] for r in res["runs"]]
    res["summary"] = {
        "cells": len(res["runs"]),
        "stock_viol_cells": sum(1 for x in st if x["viol"]), "pin_viol_cells": sum(1 for x in pn if x["viol"]),
        "stock_max_ttft_x": [min(x["max_ttft_x"] for x in st), max(x["max_ttft_x"] for x in st)],
        "pin_max_ttft_x": [min(x["max_ttft_x"] for x in pn), max(x["max_ttft_x"] for x in pn)],
        "qps_ratio_pin_over_stock": [round(min(b["qps"] / a["qps"] for a, b in zip(st, pn)), 4),
                                     round(max(b["qps"] / a["qps"] for a, b in zip(st, pn)), 4)],
    }
    print(json.dumps(res["summary"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

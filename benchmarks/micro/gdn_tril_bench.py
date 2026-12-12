#!/usr/bin/env python3
"""GDN-TRIL-ILP micro: stock FLA merge_16x16_to_64x64_inverse vs the interleaved kernel at Qwen3.5-9B GDN shapes
(32 v heads), per launch config and autotuned; bit-identity per config. JSON lines on stdout."""
import argparse
import json
import sys

import torch

sys.path.insert(0, "tests/correctness")
from test_gdn_tril import STOCK, G, make_A, run  # noqa: E402


def t_ms(fn, it=50):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(it):
        fn()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / it


ap = argparse.ArgumentParser()
ap.add_argument("--lens", default="7616;6530")
ap.add_argument("--out")
a = ap.parse_args()
rows = []
for spec in a.lens.split(";"):
    lens = [int(x) for x in spec.split(",")]
    A, cu, ci = make_A(lens)
    best = {}
    for c in G.CONFIGS:
        w, s = c.num_warps, c.num_stages
        ts = t_ms(lambda: run(STOCK, A, cu, ci, w, s))
        ti = t_ms(lambda: run(G._tril64_ilp_kernel, A, cu, ci, w, s))
        eq = torch.equal(run(STOCK, A, cu, ci, w, s).view(torch.int16), run(G._tril64_ilp_kernel, A, cu, ci, w, s).view(torch.int16))
        r = {"lens": lens, "warps": w, "stages": s, "stock_ms": round(ts, 4), "ilp_ms": round(ti, 4),
             "speedup": round(ts / ti, 3), "bit_identical": eq}
        print(json.dumps(r), flush=True)
        rows.append(r)
        best["stock"] = min(best.get("stock", 9e9), ts)
        best["ilp"] = min(best.get("ilp", 9e9), ti)
    r = {"lens": lens, "best_stock_ms": round(best["stock"], 4), "best_ilp_ms": round(best["ilp"], 4),
         "best_speedup": round(best["stock"] / best["ilp"], 3),
         "per_chunk_24_layers_saving_ms": round(24 * (best["stock"] - best["ilp"]), 3), "gpu": torch.cuda.get_device_name()}
    print(json.dumps(r), flush=True)
    rows.append(r)
if a.out:
    json.dump(rows, open(a.out, "w"), indent=1)

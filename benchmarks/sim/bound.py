#!/usr/bin/env python3
"""Work-based throughput bound for a saturated (all-arrived) workload, from MEASURED per-kernel rates on the target
GPU (benchmarks/kernels/bubble_bench.py output) instead of an assumed % of peak. It answers: if every kernel ran at
the rate it reaches in isolation on this GPU, with no bubbles, ideal batching and the prefix reuse the workload allows,
how long would the work take? Anything the real system does above that is overhead (bubbles, small-chunk
inefficiency, recompute, decode-only steps, host stalls) and is listed per component.

Work model (Qwen3.5-9B text, exact shapes):
  linear: 2 x 6.91e9 FLOP per computed token (MLP 32 x 3 x 4096 x 12288; 8 attention layers q(gated)/k/v/o;
          24 GDN layers in/out projections); lm_head only for the tokens that emit (LL-DCE) -> ignored
  attention (8 layers): 4 x 256 x 16 x 8 x sum over computed positions of the position (causal), at the measured
          SEG-FA2 TFLOP/s interpolated in context length
  GDN (24 layers): measured ms per token of the chunked kernel (gdn T=7616 row), FLA or FlashInfer whichever is listed
  prefix reuse: per document the longest common prompt prefix is computed once; every other request computes its own
          suffix plus the hybrid-cache realignment (vLLM mamba 'align': up to one 1088-token block, counted as 544)
  decode: every output token costs its linear FLOPs at the GEMM rate plus its KV read (FP8, 16 KiB per context token
          over 8 layers) at the HBM bandwidth given (spec, not measured) -> lower bound with perfect batching
Usage: bound.py BENCH_JSON RUN_DIR [--hbm-tbs 2.0]"""
import argparse
import collections
import json
from pathlib import Path

LIN = 2 * 6.91e9
ATT = 4 * 256 * 16 * 8
REALIGN = 544


def rates(bench):
    rows = {r["piece"]: r for r in json.load(open(bench))["rows"]}
    gemm = rows[[k for k in rows if k.startswith("gemm-mlp c=") and "decode" not in k and "256" not in k][0]]["tflops"]
    att = sorted((int(k.split("P=")[1]), r["tflops"]) for k, r in rows.items() if k.startswith("attn-dense"))
    gdn_keys = [k for k in rows if k.startswith("gdn") and "T=7616" in k] or [k for k in rows if k.startswith("gdn")]
    gdn = min(rows[k]["wall_ms"] / int(k.split("T=")[1]) for k in gdn_keys)    # ms per token per layer (best kernel)
    return gemm * 1e12, att, gdn * 1e-3, {k: rows[k]["wall_ms"] for k in gdn_keys}


def att_rate(att, p):
    if p <= att[0][0]:
        return att[0][1] * 1e12
    for (p0, r0), (p1, r1) in zip(att, att[1:]):
        if p <= p1:
            return (r0 + (r1 - r0) * (p - p0) / (p1 - p0)) * 1e12
    return att[-1][1] * 1e12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("run")
    ap.add_argument("--hbm-tbs", type=float, default=2.0)
    a = ap.parse_args()
    gemm, att, gdn_s, gdn_rows = rates(a.bench)
    reqs = [json.loads(l) for l in open(Path(a.run, "requests.jsonl"))]
    books = collections.defaultdict(list)
    for r in reqs:
        books[r["id"].split("/")[1]].append(r)
    comp = collections.Counter()
    tok_computed = 0
    for rs in books.values():
        shared = min(r["input_tokens"] for r in rs) - 200          # question/template part differs per request
        spans = [(0, shared)] + [(max(shared - REALIGN, 0), r["input_tokens"]) for r in rs]
        for s, e in spans:
            n = e - s
            tok_computed += n
            comp["linear"] += LIN * n / gemm
            mid = (s + e) / 2
            comp["attention"] += ATT * (e * e - s * s) / 2 / att_rate(att, mid)
            comp["gdn"] += 24 * gdn_s * n
        for r in rs:
            o = r["output_tokens"]
            ctx = r["input_tokens"] + o / 2
            comp["decode_linear"] += LIN * o / gemm
            comp["decode_kv"] += o * ctx * 16384 / (a.hbm_tbs * 1e12)
    total = sum(comp.values())
    s = json.load(open(Path(a.run, "summary.json")))["overall"]
    n = len(reqs)
    print(f"bench {a.bench}: GEMM {gemm/1e12:.1f} TFLOP/s, attention {[(p, round(r, 1)) for p, r in att]} TFLOP/s, "
          f"GDN best {gdn_s*1e6:.3f} us/token/layer {gdn_rows}")
    print(f"workload {a.run}: {n} requests, {len(books)} documents, computed prompt tokens {tok_computed/1e6:.3f} M")
    for k, v in comp.most_common():
        print(f"  {k:14s} {v:8.1f} s  ({100*v/total:4.1f}%)")
    print(f"  bound          {total:8.1f} s  -> QPS <= {n/total:.4f}   measured: {s['duration_s']} s, QPS {s['req_throughput']}"
          f"  (measured / bound time = {s['duration_s']/total:.2f}x)")


if __name__ == "__main__":
    main()

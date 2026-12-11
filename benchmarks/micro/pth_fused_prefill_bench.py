"""Compare exact tile-local INT8 attention with the resident segmented FA2 path."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hermes.kernels.pth_fused_prefill import fused_prefill
from hermes.kernels.seg_fa2 import SegFA2
from pth_prefill_staging_bench import measure


def compare(context, chunk, query_count, repeats):
    page, kv_heads, heads, dim = 1088, 4, 16, 256
    length = context + chunk
    count = (length + page - 1) // page
    kv = torch.randint(-100, 101, (count, kv_heads, page, 2 * dim), device="cuda", dtype=torch.int8)
    k, v = kv.split(dim, dim=-1)
    ks, vs = torch.rand((2, count, page, kv_heads), device="cuda").mul_(0.01).add_(0.005)
    pages = torch.randperm(count, device="cuda", dtype=torch.int32)
    q = torch.randn((query_count, heads, dim), device="cuda", dtype=torch.bfloat16)
    expected = torch.empty_like(q)
    out = torch.empty_like(q)
    seg = SegFA2(kv_heads, dim, max_chunk=chunk)

    def resident():
        seg.run_one(q, k, v, pages, context, chunk, dim ** -0.5, ks, vs, expected)

    resident()
    baseline_ms = measure(resident, repeats, "FULL_ATTN_PREFILL|segmented")
    candidates = []
    for tile_q, tile_k in ((32, 32), (32, 64), (64, 32)):
        def tiled():
            fused_prefill(q, k, v, ks, vs, pages, out, length, tile_q=tile_q, tile_k=tile_k)

        tiled()
        diff = out.float() - expected.float()
        max_error = diff.abs().max().item()
        rms_error = diff.square().mean().sqrt().item()
        passed = bool(torch.allclose(out, expected, atol=0.005, rtol=0.025))
        candidate_ms = measure(tiled, repeats, f"FULL_ATTN_PREFILL|fused_{tile_q}_{tile_k}")
        candidates.append({"tile_q": tile_q, "tile_k": tile_k, "ms": candidate_ms, "max_abs_error": max_error,
                           "rms_error": rms_error, "tolerance_pass": passed})

    # Check a small subset independently in FP32 with logical page order, GQA
    # head expansion and a mask tied to the absolute positions of the last rows.
    steps = torch.arange(length, device="cuda")
    physical = pages[steps // page]
    slots = steps % page
    rows = torch.unique(torch.tensor([0, query_count // 2, query_count - 1], device="cuda"))
    head_map = torch.arange(heads, device="cuda") // (heads // kv_heads)
    k_dense = (k[physical, :, slots].float() * ks[physical, slots, :, None]).bfloat16().float()
    v_dense = (v[physical, :, slots].float() * vs[physical, slots, :, None]).bfloat16().float()
    logits = torch.einsum("rhd,khd->rhk", q[rows].float(), k_dense[:, head_map]) * dim ** -0.5
    logits.masked_fill_(steps > (length - query_count + rows)[:, None, None], -float("inf"))
    oracle = torch.einsum("rhk,khd->rhd", logits.softmax(-1), v_dense[:, head_map])
    fused_prefill(q, k, v, ks, vs, pages, out, length)
    oracle_max_error = (out[rows].float() - oracle).abs().max().item()
    oracle_pass = bool(torch.allclose(out[rows].float(), oracle, atol=0.005, rtol=0.025))
    return {"context": context, "chunk": chunk, "query_rows": query_count, "segmented_ms": baseline_ms,
            "oracle_sample_rows": rows.tolist(), "oracle_max_abs_error": oracle_max_error,
            "oracle_tolerance_pass": oracle_pass, "fused": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", help="cached:chunk:query_rows")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(513)
    torch.backends.cuda.matmul.allow_tf32 = False
    record = {"gpu": torch.cuda.get_device_name(), "scope": "isolated synthetic layer", "shapes": []}
    for shape in args.shape or ("0:137:137", "1091:233:5", "65280:1024:1024", "65280:7616:7616", "195840:7616:7616"):
        row = compare(*map(int, shape.split(":")), args.repeats)
        record["shapes"].append(row)
        print(json.dumps(row), flush=True)
    args.json.write_text(json.dumps(record, indent=2) + "\n")
    return 0 if all(s["oracle_tolerance_pass"] and all(x["tolerance_pass"] for x in s["fused"])
                    for s in record["shapes"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())

"""Distinguish direct FA2 variation from segmented KV staging variation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hermes.kernels.seg_fa2 import SegFA2
from vllm.vllm_flash_attn import flash_attn_varlen_func


def direct_fa2(query_rows):
    q = torch.randn(query_rows, 16, 256, dtype=torch.bfloat16, device="cuda")
    cu_q = torch.tensor([0, query_rows], dtype=torch.int32, device="cuda")
    results = []
    for keys, causal in ((query_rows, True), (32768, False), (32512, False)):
        k = torch.randn(keys, 4, 256, dtype=torch.bfloat16, device="cuda")
        v = torch.randn_like(k)
        cu_k = torch.tensor([0, keys], dtype=torch.int32, device="cuda")
        out = torch.empty_like(q)
        trials = []
        for value in (999, -999):
            out.fill_(value)
            result, lse = flash_attn_varlen_func(
                q, k, v, max_seqlen_q=query_rows, cu_seqlens_q=cu_q, max_seqlen_k=keys, cu_seqlens_k=cu_k,
                causal=causal, out=out, return_softmax_lse=True, fa_version=2)
            trials.append((result.clone(), lse.clone(), (out == value).sum().item()))
        first, second = trials
        results.append({"keys": keys, "causal": causal, "output_differences": (first[0] != second[0]).sum().item(),
                        "lse_differences": (first[1] != second[1]).sum().item(),
                        "unwritten_output_elements": max(first[2], second[2])})
    return results


def resident_repeat(ctx, query_rows, page, trials):
    count = (ctx + query_rows + page - 1) // page
    host_shape = (count, 4, page, 256)
    scale_shape = (count, page, 4)
    q = torch.randn(query_rows, 16, 256, device="cuda", dtype=torch.bfloat16)
    kv = [torch.randint(-100, 101, host_shape, dtype=torch.int8, device="cuda") for _ in range(2)]
    scales = [torch.rand(scale_shape, device="cuda").mul_(0.01).add_(0.005) for _ in range(2)]
    ids = torch.arange(count, dtype=torch.int32, device="cuda")
    seg = SegFA2(4, 256, max_chunk=query_rows)
    out = torch.empty_like(q)
    partial = torch.empty_like(q)
    accum = torch.empty_like(q, dtype=torch.float32)
    lse = torch.empty(16, query_rows, dtype=torch.float32, device="cuda")
    seg.run_one(q, *kv, ids, ctx, query_rows, 0.0625, *scales, out,
                acc=accum, lse_acc=lse, seg_out=partial)
    reference = out.clone()
    differences = []
    for idx in range(trials):
        sentinel = float(999 if idx % 2 else -999)
        partial.fill_(sentinel)
        out.fill_(sentinel)
        seg.run_one(q, *kv, ids, ctx, query_rows, 0.0625, *scales, out,
                    acc=accum, lse_acc=lse, seg_out=partial)
        differences.append({"output_differences": (reference != out).sum().item(),
                            "max_abs_difference": (reference.float() - out.float()).abs().max().item(),
                            "unwritten_output_elements": (out == sentinel).sum().item()})
    return differences


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    torch.manual_seed(77)
    rows = 7616
    verdict = {"device": torch.cuda.get_device_name(), "query_rows": rows,
               "direct_fa2": direct_fa2(rows), "resident_segmented_fa2": resident_repeat(65280, rows, 1088, 5)}
    args.out.write_text(json.dumps(verdict, indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Locate the first differing stage in repeated resident SEG-FA2 calls."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from hermes.kernels.seg_fa2 import SegFA2, gather_dequant, merge_into
from vllm.vllm_flash_attn import flash_attn_varlen_func


def compare():
    torch.manual_seed(77)
    page, chunk, context = 1088, 7616, 65280
    pages = (context + chunk + page - 1) // page
    q = torch.randn(chunk, 16, 256, dtype=torch.bfloat16, device="cuda")
    kv = [torch.randint(-100, 101, (pages, 4, page, 256), dtype=torch.int8, device="cuda") for _ in range(2)]
    scale = [torch.rand(pages, page, 4, device="cuda").mul_(0.01).add_(0.005) for _ in range(2)]
    indices = torch.arange(pages, device="cuda", dtype=torch.int32)
    seg = SegFA2(4, 256, max_chunk=chunk)
    kbuf, vbuf = seg._scratch(seg.S)
    acc = torch.empty_like(q, dtype=torch.float32)
    partial = torch.empty_like(q)
    ls_acc = torch.empty(16, chunk, device="cuda", dtype=torch.float32)
    bounds = ((context, context + chunk, True), (0, seg.S, False), (seg.S, context, False))
    baseline = []
    comparisons = []
    stages = ("gather_k", "gather_v", "attention_output", "attention_lse", "merge_output", "merge_lse")
    for attempt in range(5):
        compared = []
        for i, (start, end, causal) in enumerate(bounds):
            keys = end - start
            k = gather_dequant(kv[0], indices, start, keys, scale[0], kbuf)
            v = gather_dequant(kv[1], indices, start, keys, scale[1], vbuf)
            _, ls = flash_attn_varlen_func(q, k, v, cu_seqlens_q=seg._cu_seqlens(chunk),
                                           cu_seqlens_k=seg._cu_seqlens(keys), max_seqlen_q=chunk,
                                           max_seqlen_k=keys, softmax_scale=0.0625, out=partial,
                                           return_softmax_lse=True, fa_version=2, causal=causal)
            merge_into(acc, ls_acc, partial, ls, i == 0)
            buffers = k, v, partial, ls, acc, ls_acc
            if attempt == 0:
                baseline.append([buf.clone() for buf in buffers])
            else:
                # Keep comparisons on the same stream and read them once the trial is complete.
                compared.append({stage: (buf != old).sum() for stage, buf, old in zip(stages, buffers, baseline[i])})
        if compared:
            comparisons.append([{k: int(n) for k, n in record.items()} for record in compared])
    return {"gpu": torch.cuda.get_device_name(), "bounds": bounds, "context": context, "query_rows": chunk,
            "different_elements_by_trial_and_segment": comparisons}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    args.json.write_text(json.dumps(compare(), indent=2) + "\n")


if __name__ == "__main__":
    main()

"""Measure exact host-backed prefill against the resident I-14 attention path."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

import torch

from hermes.kernels.pth_prefill_staging import PinnedPthPrefill
from hermes.kernels.seg_fa2 import SegFA2, gather_dequant


def measure(call, repeats, annotation):
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        with torch.cuda.nvtx.range(annotation):
            call()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return median(times)


def measure_shape(ctx, chunk, page, segment, repeats):
    heads, dim = 4, 256
    count = (ctx + chunk + page - 1) // page
    values = (count, heads, page, dim)
    scales = (count, page, heads)
    host = (
        torch.randint(-100, 101, values, dtype=torch.int8, pin_memory=True),
        torch.randint(-100, 101, values, dtype=torch.int8, pin_memory=True),
        torch.rand(scales, dtype=torch.float32, pin_memory=True).mul_(0.01).add_(0.005),
        torch.rand(scales, dtype=torch.float32, pin_memory=True).mul_(0.01).add_(0.005),
    )
    device = torch.device("cuda", torch.cuda.current_device())
    q = torch.randn(chunk, 16, dim, device=device, dtype=torch.bfloat16)
    baseline_out = torch.empty_like(q)
    staged_out = torch.empty_like(q)
    state_bytes = torch.cuda.memory_allocated(device)
    resident = tuple(t.to(device) for t in host)
    resident_ids = torch.arange(count, device=device, dtype=torch.int32)
    resident_bytes = torch.cuda.memory_allocated(device) - state_bytes
    seg = SegFA2(heads, dim, seg_tokens=segment, max_chunk=chunk, device=device)
    k, v, ks, vs = resident
    # The first call initializes kernels and scratch before timing begins.
    def baseline():
        seg.run_one(q, k, v, resident_ids, ctx, chunk, dim ** -0.5, ks, vs, baseline_out)

    baseline()
    baseline_ms = measure(baseline, repeats, f"FULL_ATTN_PREFILL|resident|{ctx}|{chunk}")
    del baseline, k, v, ks, vs, resident, resident_ids
    state_bytes = torch.cuda.memory_allocated(device)
    suffix_page = ctx // page
    suffix = tuple(t[suffix_page:].to(device) for t in host)
    source = PinnedPthPrefill(host, max_segment_tokens=max(segment, chunk), device=device,
                             resident_suffix=suffix, suffix_page=suffix_page)
    staged_bytes = torch.cuda.memory_allocated(device) - state_bytes

    def staged():
        seg.run_one(q, None, None, None, ctx, chunk, dim ** -0.5, None, None, staged_out, page_source=source)

    staged()
    torch.cuda.synchronize()
    equal = torch.equal(baseline_out, staged_out)
    diagnostics = {} if equal else inspect_mismatch(
        source, seg, q, host, ctx, chunk, baseline_out, staged_out, device)
    moved_before = source.bytes_transferred
    staged_ms = measure(staged, repeats, f"FULL_ATTN_PREFILL|staged|{ctx}|{chunk}")
    return {
        "context": ctx, "query_rows": chunk, "bitwise_equal": equal,
        "resident_ms": baseline_ms, "staged_ms": staged_ms,
        "extra_ms": staged_ms - baseline_ms,
        "pcie_h2d_bytes": (source.bytes_transferred - moved_before) // repeats,
        "staging_gpu_bytes": source.staging_bytes,
        "resident_full_gpu_bytes": count * source.page_bytes,
        "resident_suffix_gpu_bytes": (count - suffix_page) * source.page_bytes,
        "resident_allocated_kv_bytes": resident_bytes,
        "staged_allocated_kv_bytes": staged_bytes,
        **diagnostics,
    }


def inspect_mismatch(source, seg, q, host, ctx, chunk, baseline_out, staged_out, device):
    """Distinguish DMA corruption, upstream repeatability and changed attention results."""
    k, v, ks, vs = (t.to(device) for t in host)
    ids = torch.arange(k.shape[0], device=device, dtype=torch.int32)
    bounds = [(ctx, ctx + chunk, True)] + [(a, min(a + seg.S, ctx), False) for a in range(0, ctx, seg.S)]
    kbuf, vbuf = seg._scratch(max(seg.S, chunk))
    failures = []
    source.begin(bounds)
    for a, b, _ in bounds:
        expected_k = gather_dequant(k, ids, a, b - a, ks, torch.empty_like(kbuf))
        expected_v = gather_dequant(v, ids, a, b - a, vs, torch.empty_like(vbuf))
        staged_k, staged_v = source.gather(a, b - a, kbuf, vbuf)
        if not (torch.equal(expected_k, staged_k) and torch.equal(expected_v, staged_v)):
            failures.append(a)
    redo = torch.empty_like(q)
    seg.run_one(q, k, v, ids, ctx, chunk, q.shape[-1] ** -0.5, ks, vs, redo)
    difference = (baseline_out.float() - staged_out.float()).abs()
    return {"different_elements": (baseline_out != staged_out).sum().item(),
            "max_absolute_error": difference.max().item(), "nonfinite_elements": (~difference.isfinite()).sum().item(),
            "resident_repeat_equal": torch.equal(baseline_out, redo), "gather_failed_segment_starts": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", action="append", default=[], help="cached tokens:new rows")
    parser.add_argument("--page", type=int, default=1088)
    parser.add_argument("--segment", type=int, default=32768)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    torch.manual_seed(123)
    shapes = args.shape or ["0:64", "1029:65", "65280:7616", "195840:7616", "195840:1024", "195840:256"]
    record = {"gpu": torch.cuda.get_device_name(), "page_tokens": args.page, "segment_tokens": args.segment, "shapes": []}
    for shape in shapes:
        context, chunk = map(int, shape.split(":"))
        row = measure_shape(context, chunk, args.page, args.segment, args.repeats)
        record["shapes"].append(row)
        print(json.dumps(row), flush=True)
    if args.json:
        args.json.write_text(json.dumps(record, indent=2) + "\n")
    if not all(row["bitwise_equal"] for row in record["shapes"]):
        raise SystemExit("at least one shape failed bitwise comparison")


if __name__ == "__main__":
    main()

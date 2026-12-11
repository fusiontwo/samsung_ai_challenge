#!/usr/bin/env python3
"""PCIe / copy microbenchmarks that feed the compute-or-transfer cost model.

Measures (CUDA events, median of repeats), always labelled with the GPU name:
- H2D / D2H bandwidth, pinned vs pageable, for sizes 64KiB..1GiB
- latency of small pinned copies (per-transfer overhead)
- CPU embedding gather + H2D for N tokens (the `embed_on_cpu` feature) vs on-GPU embedding lookup
- KV block restore cost per token (32KiB/token BF16, 16KiB FP8) derived from the bandwidth curve
Output: JSON on stdout.
"""
import json
import statistics
import time

import torch

dev = torch.device("cuda")
props = torch.cuda.get_device_properties(0)


def timed(fn, reps=10, warm=3):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(reps):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ts.append(s.elapsed_time(e) / 1e3)
    return statistics.median(ts)


def bw():
    res = []
    for size in [1 << k for k in range(16, 31, 2)]:
        n = size // 2
        g = torch.empty(n, dtype=torch.bfloat16, device=dev)
        hp = torch.empty(n, dtype=torch.bfloat16, pin_memory=True)
        hq = torch.empty(n, dtype=torch.bfloat16)
        row = {"bytes": size}
        row["h2d_pinned_GBps"] = size / timed(lambda: g.copy_(hp, non_blocking=True)) / 1e9
        row["d2h_pinned_GBps"] = size / timed(lambda: hp.copy_(g, non_blocking=True)) / 1e9
        if size <= 1 << 28:
            row["h2d_pageable_GBps"] = size / timed(lambda: g.copy_(hq), reps=5) / 1e9
        res.append({k: (round(v, 2) if isinstance(v, float) else v) for k, v in row.items()})
        del g, hp, hq
    return res


def small_latency():
    g = torch.empty(1024, dtype=torch.bfloat16, device=dev)
    hp = torch.empty(1024, dtype=torch.bfloat16, pin_memory=True)
    return round(timed(lambda: g.copy_(hp, non_blocking=True), reps=200) * 1e6, 2)


def embed_gather(vocab=248320, hidden=4096):
    """CPU-resident BF16 table: index_select on CPU into a pinned buffer, then one H2D copy."""
    table_cpu = torch.randn(vocab, hidden, dtype=torch.bfloat16)
    table_gpu = table_cpu.to(dev)
    out = []
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for n in [1, 8, 64, 512, 2048, 8192, 32768]:
        ids_cpu = torch.randint(0, vocab, (n,))
        ids_gpu = ids_cpu.to(dev)
        pinned = torch.empty(n, hidden, dtype=torch.bfloat16, pin_memory=True)
        dst = torch.empty(n, hidden, dtype=torch.bfloat16, device=dev)

        def cpu_path():
            torch.index_select(table_cpu, 0, ids_cpu, out=pinned)
            dst.copy_(pinned, non_blocking=True)
        reps = 20
        t0 = time.perf_counter()
        for _ in range(reps):
            cpu_path()
        torch.cuda.synchronize()
        t_cpu = (time.perf_counter() - t0) / reps
        t_gpu = timed(lambda: torch.index_select(table_gpu, 0, ids_gpu))
        out.append({"tokens": n, "cpu_gather_h2d_ms": round(t_cpu * 1e3, 3), "gpu_lookup_ms": round(t_gpu * 1e3, 3)})
    return out


def main():
    b = bw()
    peak_h2d = max(r["h2d_pinned_GBps"] for r in b)
    res = {"gpu": props.name, "cc": f"{props.major}.{props.minor}", "torch": torch.__version__,
           "cpu_threads": torch.get_num_threads(), "bandwidth": b, "small_copy_latency_us": small_latency(),
           "embed_gather": embed_gather(),
           "derived": {"peak_h2d_GBps": peak_h2d,
                       "restore_ms_per_1k_tokens_bf16": round(1000 * 32768 / (peak_h2d * 1e9) * 1e3, 3),
                       "restore_ms_per_1k_tokens_fp8": round(1000 * 16384 / (peak_h2d * 1e9) * 1e3, 3)}}
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

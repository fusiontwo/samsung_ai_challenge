#!/usr/bin/env python3
"""Microbenchmark: one chunked-prefill attention call of Qwen3.5-9B's full-attention layer shape.

Shape: 16 Q heads, 4 KV heads, head_dim 256, causal, a query chunk of C tokens appended after P cached tokens in a
paged KV cache (what vLLM runs for every chunk of a long prompt). Backends:
  fa2-bf16      vllm_flash_attn FA2, BF16 paged KV (vLLM FLASH_ATTN backend)
  fi-bf16       FlashInfer BatchPrefillWithPagedKVCacheWrapper, BF16 KV
  fi-fp8        FlashInfer, FP8 e4m3 KV (our v1.0.2 path on SM80)
Reports ms and achieved TFLOP/s (causal FLOPs = 4 * H * D * C * (P + C/2)). Run inside the vLLM image:
  docker run --rm --gpus all -v $PWD:/w -w /w --entrypoint python3 vllm/vllm-openai:v0.34.0 \
      benchmarks/kernels/attn_prefill_bench.py --json results/<gpu>/attn_bench.json
Label the GPU: numbers from a non-A100 GPU are relative evidence only.
"""
import argparse
import json
import pathlib

import torch

HQ, HKV, D, PAGE = 16, 4, 256, 16


def flops(c, p):
    return 4.0 * HQ * D * c * (p + c / 2)


def timeit(fn, iters):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def make_cache(total, dtype):
    n_pages = (total + PAGE - 1) // PAGE
    k = torch.randn(n_pages, PAGE, HKV, D, device="cuda", dtype=torch.bfloat16)
    v = torch.randn(n_pages, PAGE, HKV, D, device="cuda", dtype=torch.bfloat16)
    if dtype == "fp8":
        k, v = (k * 0.5).to(torch.float8_e4m3fn), (v * 0.5).to(torch.float8_e4m3fn)
    perm = torch.randperm(n_pages, device="cuda", dtype=torch.int32)   # scattered pages, as in a real pool
    return k, v, perm


def bench_fa2(c, p, iters):
    from vllm.vllm_flash_attn import flash_attn_varlen_func
    total = p + c
    k, v, perm = make_cache(total, "bf16")
    q = torch.randn(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    cu_q = torch.tensor([0, c], device="cuda", dtype=torch.int32)
    seqused = torch.tensor([total], device="cuda", dtype=torch.int32)
    bt = perm.view(1, -1)
    out = torch.empty_like(q)

    def fn():
        flash_attn_varlen_func(q, k, v, max_seqlen_q=c, cu_seqlens_q=cu_q, max_seqlen_k=total, seqused_k=seqused,
                               causal=True, block_table=bt, out=out, fa_version=2, softmax_scale=D ** -0.5)
    return timeit(fn, iters)


def bench_fi(c, p, iters, dtype):
    import flashinfer
    total = p + c
    k, v, perm = make_cache(total, dtype)
    q = torch.randn(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    ws = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD")
    n_pages = perm.numel()
    w.plan(torch.tensor([0, c], dtype=torch.int32, device="cuda"),
           torch.tensor([0, n_pages], dtype=torch.int32, device="cuda"), perm,
           torch.tensor([total - (n_pages - 1) * PAGE], dtype=torch.int32, device="cuda"),
           HQ, HKV, D, PAGE, causal=True, q_data_type=torch.bfloat16, kv_data_type=k.dtype,
           o_data_type=torch.bfloat16, sm_scale=D ** -0.5)

    def fn():
        w.run(q, (k, v), k_scale=1.0, v_scale=1.0)
    return timeit(fn, iters)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, nargs="+", default=[2048, 8192, 16384])
    ap.add_argument("--prefix", type=int, nargs="+", default=[0, 32768, 65536, 131072, 196608])
    ap.add_argument("--backends", nargs="+", default=["fa2-bf16", "fi-bf16", "fi-fp8"])
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--json")
    a = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    print(f"GPU: {gpu}  (non-A100 numbers are relative evidence only)")
    rows = []
    for c in a.chunks:
        for p in a.prefix:
            row = {"gpu": gpu, "chunk": c, "prefix": p}
            for b in a.backends:
                try:
                    ms = bench_fa2(c, p, a.iters) if b == "fa2-bf16" else bench_fi(c, p, a.iters, b.split("-")[1])
                    row[b] = {"ms": ms, "tflops": flops(c, p) / ms / 1e9}
                except Exception as ex:  # noqa: BLE001 - report and continue
                    row[b] = {"error": f"{type(ex).__name__}: {str(ex)[:200]}"}
                torch.cuda.empty_cache()
            rows.append(row)
            cells = "  ".join(f"{b} {row[b]['ms']:8.2f} ms {row[b]['tflops']:6.1f} TF" if "ms" in row[b]
                              else f"{b} ERR {row[b]['error'][:60]}" for b in a.backends)
            print(f"C={c:6d} P={p:7d}  {cells}", flush=True)
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Prefill hot-spot kernels of Qwen3.5-9B at the shapes the server runs, timed on the GPU it runs on.

The A100 decides; the dev RTX 5080 only checks that every path runs and agrees with production.

  gemm    dense BF16 projections x[M, K] @ W[N, K]^T: cuBLAS (torch default, = production), cuBLASLt
          (torch.backends.cuda.preferred_blas_library), a Triton SM80 tile set; with PYTORCH_TUNABLEOP_ENABLED=1
          set by the caller the "cublas" rows are TunableOp's pick instead (run the script twice).
  swiglu  gate_up GEMM + SiLU x mul. production = cuBLAS GEMM + vLLM silu_and_mul; fused = one Triton kernel with
          two accumulators per tile (gate rows n, up rows I + n). "fused-exact" rounds both GEMM outputs and the SiLU
          to BF16 exactly where production does, so it can be bit-identical; "fused-fp32" skips those roundings.
  attn    dense attention tile kernel on BF16 K/V at the SEG-FA2 shapes (C query rows x one key segment, GQA 16:4,
          head dim 256): FlashAttention-2 (production), cuDNN SDPA, FlashInfer prefill. Output and LSE are
          compared with FA2 (the LSE feeds SEG-FA2's merge, so a backend without it cannot replace FA2).

Every case reports ms, TFLOP/s, and the mean SM clock and board power over its timed loop (NVML sampler, 20 ms):
the A100 PCIe cards run power-capped, so TFLOP/s without the clock hides whether a kernel is faster or cooler.
Usage: prefill_kernels_bench.py --out FILE [--part gemm swiglu attn] [--quick] [--min-s 1.0]"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
from pathlib import Path

import torch
import triton
import triton.language as tl

HQ, HKV, HEAD = 16, 4, 256
# [N, K] of the merged projections as vLLM runs them, and how many run per forward
GEMM_SHAPES = {
    "mlp.gate_up": (24576, 4096, 32),
    "mlp.down": (4096, 12288, 32),
    "gdn.in_proj_qkvz": (12288, 4096, 24),
    "gdn.out_proj": (4096, 4096, 24),
    "attn.qkv": (10240, 4096, 8),
    "attn.o_proj": (4096, 4096, 8),
}
GEMM_ROWS = [7616, 1088, 2176, 4352, 7620, 15232]
ATTN_SHAPES = [  # (query rows, keys, causal): the segments of one SEG-FA2 layer call
    (7616, 32768, False), (7616, 7616, True), (1088, 32768, False), (1088, 1088, True),
]


# ---------------------------------------------------------------------------------------------------- measurement
class Nvml:
    """Mean SM clock (MHz) and board power (W) between start() and stop(), sampled every 20 ms."""

    def __init__(self):
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            idx = torch.cuda.current_device()
            self.h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            self.ok = True
        except Exception:  # noqa: BLE001 - telemetry is optional, timings are not
            pass

    def start(self):
        self.samples, self.run = [], True
        if self.ok:
            self.t = threading.Thread(target=self._loop, daemon=True)
            self.t.start()

    def _loop(self):
        while self.run:
            try:
                clk = self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM)
                pw = self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0
                self.samples.append((clk, pw))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(0.02)

    def stop(self) -> dict:
        self.run = False
        if self.ok:
            self.t.join()
        if not self.samples:
            return {}
        n = len(self.samples)
        return {"sm_mhz": round(sum(s[0] for s in self.samples) / n), "power_w": round(sum(s[1] for s in self.samples) / n, 1)}


NVML = None


def timed(fn, min_s: float) -> dict:
    """Warm up for ~0.3 s, then repeat fn for at least min_s; CUDA-event time per call."""
    fn()
    torch.cuda.synchronize()
    t0 = time.time()
    while time.time() - t0 < 0.3:
        fn()
        torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    n, total_ms = 0, 0.0
    NVML.start()
    while total_ms < min_s * 1e3:
        e0.record()
        for _ in range(10):
            fn()
        e1.record()
        torch.cuda.synchronize()
        total_ms += e0.elapsed_time(e1)
        n += 10
    tele = NVML.stop()
    return {"ms": round(total_ms / n, 4), "calls": n, **tele}


def record(rows, base: dict, fn, flops: float, min_s: float, check=None):
    r = dict(base)
    try:
        r.update(timed(fn, min_s))
        r["tflops"] = round(flops / (r["ms"] * 1e-3) / 1e12, 1)
        if check is not None:
            r.update(check())
    except Exception as e:  # noqa: BLE001 - one failing backend must not stop the others
        r["error"] = f"{type(e).__name__}: {str(e).splitlines()[0][:300]}" if str(e) else type(e).__name__
        if os.environ.get("BENCH_TRACE"):
            traceback.print_exc()
    rows.append(r)
    print(json.dumps(r), flush=True)
    return r


def diff(a: torch.Tensor, b: torch.Tensor, prefix="") -> dict:
    d = (a.float() - b.float()).abs()
    return {prefix + "max_abs_diff": float(d.max()), prefix + "mismatch": int((a != b).sum()),
            prefix + "rel_l2": float((a.float() - b.float()).norm() / (b.float().norm() + 1e-30))}


# ---------------------------------------------------------------------------------------------------- Triton GEMM
def _gemm_configs():
    cfgs = []
    for bm, bn, bk, st, w in [(128, 256, 32, 3, 8), (256, 128, 32, 3, 8), (128, 256, 64, 3, 8), (256, 128, 64, 3, 8),
                              (128, 128, 32, 4, 4), (128, 128, 64, 3, 4), (128, 128, 64, 4, 8), (64, 256, 32, 4, 4)]:
        cfgs.append(triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP": 8}, num_stages=st, num_warps=w))
    return cfgs


@triton.autotune(configs=_gemm_configs(), key=["M", "N", "K"])
@triton.jit
def _gemm_kernel(a_ptr, w_ptr, c_ptr, M, N, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                 GROUP: tl.constexpr):
    """c[M, N] = a[M, K] @ w[N, K]^T, fp32 accumulation, BF16 out; grouped tile order for L2 reuse."""
    pid = tl.program_id(0)
    n_m, n_n = tl.cdiv(M, BM), tl.cdiv(N, BN)
    group = GROUP * n_n
    first_m = (pid // group) * GROUP
    gsz = min(n_m - first_m, GROUP)
    pm = first_m + (pid % group) % gsz
    pn = (pid % group) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_p = a_ptr + rm[:, None].to(tl.int64) * K + rk[None, :]
    w_p = w_ptr + rn[None, :].to(tl.int64) * K + rk[:, None]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_p, mask=rm[:, None] < M, other=0.0)
        w = tl.load(w_p, mask=rn[None, :] < N, other=0.0)
        acc = tl.dot(a, w, acc)
        a_p += BK
        w_p += BK
    c_p = c_ptr + rm[:, None].to(tl.int64) * N + rn[None, :]
    tl.store(c_p, acc.to(tl.bfloat16), mask=(rm[:, None] < M) & (rn[None, :] < N))


def triton_linear(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    M, K = x.shape
    N = w.shape[0]
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(N, meta["BN"]),)  # noqa: E731
    _gemm_kernel[grid](x, w, out, M, N, K)
    return out


# ------------------------------------------------------------------------------------------------- fused SwiGLU
def _swiglu_configs():
    cfgs = []
    for bm, bn, bk, st, w in [(128, 128, 32, 3, 8), (128, 128, 64, 3, 8), (256, 64, 32, 3, 8), (128, 64, 64, 4, 4),
                              (64, 128, 64, 4, 4), (128, 128, 32, 4, 8)]:
        cfgs.append(triton.Config({"BM": bm, "BN": bn, "BK": bk, "GROUP": 8}, num_stages=st, num_warps=w))
    return cfgs


@triton.autotune(configs=_swiglu_configs(), key=["M", "I", "K", "EXACT"])
@triton.jit
def _swiglu_kernel(a_ptr, w_ptr, o_ptr, M, I, K, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                   GROUP: tl.constexpr, EXACT: tl.constexpr):
    """o[M, I] = silu(a @ Wg^T) * (a @ Wu^T), W = [Wg; Wu] of shape [2I, K] (vLLM's merged gate_up).
    EXACT: round both GEMM outputs to BF16, SiLU computed as float(g) / (1 + expf(-g)) with IEEE division and rounded
    to BF16, product of the two BF16 values rounded to BF16 (vLLM's act_and_mul_kernel for bfloat16)."""
    pid = tl.program_id(0)
    n_m, n_n = tl.cdiv(M, BM), tl.cdiv(I, BN)
    group = GROUP * n_n
    first_m = (pid // group) * GROUP
    gsz = min(n_m - first_m, GROUP)
    pm = first_m + (pid % group) % gsz
    pn = (pid % group) // gsz
    rm = pm * BM + tl.arange(0, BM)
    rn = pn * BN + tl.arange(0, BN)
    rk = tl.arange(0, BK)
    a_p = a_ptr + rm[:, None].to(tl.int64) * K + rk[None, :]
    g_p = w_ptr + rn[None, :].to(tl.int64) * K + rk[:, None]
    u_p = g_p + I.to(tl.int64) * K
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        a = tl.load(a_p, mask=rm[:, None] < M, other=0.0)
        acc_g = tl.dot(a, tl.load(g_p), acc_g)
        acc_u = tl.dot(a, tl.load(u_p), acc_u)
        a_p += BK
        g_p += BK
        u_p += BK
    if EXACT:
        g = acc_g.to(tl.bfloat16).to(tl.float32)
        u = acc_u.to(tl.bfloat16).to(tl.float32)
        s = tl.math.div_rn(g, 1.0 + tl.extra.cuda.libdevice.exp(-g)).to(tl.bfloat16).to(tl.float32)
        o = (s * u).to(tl.bfloat16)
    else:
        o = (acc_g / (1.0 + tl.exp(-acc_g)) * acc_u).to(tl.bfloat16)
    o_p = o_ptr + rm[:, None].to(tl.int64) * I + rn[None, :]
    tl.store(o_p, o, mask=rm[:, None] < M)


def fused_swiglu(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, exact: bool) -> torch.Tensor:
    M, K = x.shape
    I = w.shape[0] // 2
    grid = lambda meta: (triton.cdiv(M, meta["BM"]) * triton.cdiv(I, meta["BN"]),)  # noqa: E731
    _swiglu_kernel[grid](x, w, out, M, I, K, EXACT=exact)
    return out


def vllm_silu_and_mul(y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    import vllm._custom_ops  # noqa: F401 - loads _C_stable_libtorch, which registers torch.ops._C.silu_and_mul
    torch.ops._C.silu_and_mul(out, y)
    return out


# ------------------------------------------------------------------------------------------------------- parts
def part_gemm(rows, rows_m, min_s):
    tunable = os.environ.get("PYTORCH_TUNABLEOP_ENABLED") == "1"
    for m in rows_m:
        for name, (n, k, per_fwd) in GEMM_SHAPES.items():
            x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
            ref = torch.nn.functional.linear(x, w)
            out = torch.empty_like(ref)
            flops = 2.0 * m * n * k
            base = {"part": "gemm", "op": name, "M": m, "N": n, "K": k, "per_forward": per_fwd}
            torch.backends.cuda.preferred_blas_library("cublas")
            record(rows, {**base, "backend": "tunableop" if tunable else "cublas"},
                   lambda: torch.nn.functional.linear(x, w), flops, min_s)
            if not tunable:
                torch.backends.cuda.preferred_blas_library("cublaslt")
                record(rows, {**base, "backend": "cublaslt"}, lambda: torch.nn.functional.linear(x, w), flops, min_s,
                       check=lambda: diff(torch.nn.functional.linear(x, w), ref))
                torch.backends.cuda.preferred_blas_library("cublas")
                r = record(rows, {**base, "backend": "triton"}, lambda: triton_linear(x, w, out), flops, min_s,
                           check=lambda: diff(triton_linear(x, w, out), ref))
                if "error" not in r:
                    r["triton_config"] = str(_gemm_kernel.best_config)
            del x, w, ref, out
            torch.cuda.empty_cache()


def part_swiglu(rows, rows_m, min_s):
    n, k, _ = GEMM_SHAPES["mlp.gate_up"]
    for m in rows_m:
        x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02
        y = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
        ref = torch.empty(m, n // 2, device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(ref)
        flops = 2.0 * m * n * k
        base = {"part": "swiglu", "M": m, "N": n, "K": k}

        def production():
            torch.matmul(x, w.t(), out=y)
            return vllm_silu_and_mul(y, ref)

        production()
        prod_ref = ref.clone()
        record(rows, {**base, "backend": "cublas+silu_and_mul"}, production, flops, min_s)
        record(rows, {**base, "backend": "silu_and_mul-only"}, lambda: vllm_silu_and_mul(y, ref), 0.0, min_s)
        for exact in (True, False):
            r = record(rows, {**base, "backend": "fused-exact" if exact else "fused-fp32"},
                       lambda: fused_swiglu(x, w, out, exact), flops, min_s,
                       check=lambda: diff(fused_swiglu(x, w, out, exact), prod_ref))
            if "error" not in r:
                r["triton_config"] = str(_swiglu_kernel.best_config)
        del x, w, y, ref, out
        torch.cuda.empty_cache()


def _attn_backends():
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    cu = {}

    def cuseq(n):
        if n not in cu:
            cu[n] = torch.tensor([0, n], dtype=torch.int32, device="cuda")
        return cu[n]

    def fa2(q, k, v, causal, scale):
        o, lse = flash_attn_varlen_func(q, k, v, max_seqlen_q=q.shape[0], cu_seqlens_q=cuseq(q.shape[0]),
                                        max_seqlen_k=k.shape[0], cu_seqlens_k=cuseq(k.shape[0]), causal=causal,
                                        softmax_scale=scale, return_softmax_lse=True, fa_version=2)
        return o, lse

    def cudnn(q, k, v, causal, scale):
        # [1, H, L, D] views; GQA through the 4 KV heads directly (no expansion) when cuDNN accepts it
        qq, kk, vv = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        o, lse, *_ = torch.ops.aten._scaled_dot_product_cudnn_attention(qq, kk, vv, None, True, 0.0, causal, False,
                                                                        scale=scale)
        return o[0].transpose(0, 1), lse.reshape(HQ, -1)

    def cudnn_expand(q, k, v, causal, scale):
        g = q.shape[1] // k.shape[1]
        return cudnn(q, k.repeat_interleave(g, dim=1), v.repeat_interleave(g, dim=1), causal, scale)

    def flashinfer(q, k, v, causal, scale):
        import flashinfer
        o, lse = flashinfer.single_prefill_with_kv_cache(q, k, v, causal=causal, sm_scale=scale, kv_layout="NHD",
                                                         return_lse=True)
        return o, lse.transpose(0, 1) * 0.6931471805599453   # FlashInfer's LSE is base 2, [L, H]

    return {"fa2": fa2, "cudnn": cudnn, "cudnn-expand": cudnn_expand, "flashinfer": flashinfer}


def part_attn(rows, shapes, min_s):
    backends = _attn_backends()
    scale = HEAD ** -0.5
    for C, S, causal in shapes:
        g = torch.Generator(device="cuda").manual_seed(0)
        q = torch.randn(C, HQ, HEAD, device="cuda", dtype=torch.bfloat16, generator=g)
        k = torch.randn(S, HKV, HEAD, device="cuda", dtype=torch.bfloat16, generator=g)
        v = torch.randn(S, HKV, HEAD, device="cuda", dtype=torch.bfloat16, generator=g)
        pairs = C * S - (C * (C - 1) / 2 if causal else 0)   # bottom-right causal: row i sees S - C + i + 1 keys
        flops = 4.0 * pairs * HQ * HEAD
        ref_o, ref_lse = backends["fa2"](q, k, v, causal, scale)
        ref_o, ref_lse = ref_o.clone(), ref_lse.clone().float()
        for name, fn in backends.items():
            base = {"part": "attn", "backend": name, "C": C, "S": S, "causal": causal}

            def check(fn=fn):
                o, lse = fn(q, k, v, causal, scale)
                return {**diff(o, ref_o), **diff(lse.float(), ref_lse, "lse_")}

            record(rows, base, lambda fn=fn: fn(q, k, v, causal, scale), flops, min_s, check=check)
        del q, k, v, ref_o, ref_lse
        torch.cuda.empty_cache()


def main():
    global NVML
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--part", nargs="+", default=["gemm", "swiglu", "attn"], choices=["gemm", "swiglu", "attn"])
    ap.add_argument("--quick", action="store_true", help="M = 7616 / 1088 only, first attention shapes only")
    ap.add_argument("--rows", type=int, nargs="+")
    ap.add_argument("--min-s", type=float, default=1.0)
    a = ap.parse_args()
    NVML = Nvml()
    rows_m = a.rows or ([7616, 1088] if a.quick else GEMM_ROWS)
    shapes = ATTN_SHAPES[:2] if a.quick else ATTN_SHAPES
    rows: list = []
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": triton.__version__,
            "cuda": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
            "tunableop": os.environ.get("PYTORCH_TUNABLEOP_ENABLED") == "1", "min_s": a.min_s,
            "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    print(json.dumps(meta), flush=True)
    for part in a.part:
        {"gemm": lambda: part_gemm(rows, rows_m, a.min_s), "swiglu": lambda: part_swiglu(rows, rows_m, a.min_s),
         "attn": lambda: part_attn(rows, shapes, a.min_s)}[part]()
    if a.out:
        Path(a.out).write_text(json.dumps({**meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

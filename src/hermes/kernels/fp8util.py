"""FP8 (e4m3fn) KV-cache reads in Triton on every GPU generation.

Triton only has the e4m3fn type ("fp8e4nv") on SM89+; on the A100 (SM80) a kernel that loads a float8_e4m3fn
tensor does not compile ("type fp8e4nv not supported in this architecture"; found on an A100 pod 2026-12-08: SEG-FA2
disabled itself and every feature built on it was off). So the kernels read FP8 caches as raw bytes (uint8 view)
and decode them here. The decode is exact (every e4m3fn value is representable in fp32), so results are identical
to the native conversion on GPUs that have it.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def e4m3_to_f32(x):
    """uint8 bit patterns of float8_e4m3fn -> float32 (exact; NaN patterns are not expected in a KV cache)."""
    xi = x.to(tl.int32)
    s = (xi >> 7) & 1
    e = (xi >> 3) & 15
    m = xi & 7
    normal = ((s << 31) | ((e + 120) << 23) | (m << 20)).to(tl.float32, bitcast=True)
    sub = m.to(tl.float32) * 0.001953125          # subnormal: m * 2^-9
    sub = tl.where(s == 1, -sub, sub)
    return tl.where(e == 0, sub, normal)


@triton.jit
def _to_f32(x, FP8_BITS: tl.constexpr):
    if FP8_BITS:
        return e4m3_to_f32(x)
    else:
        return x.to(tl.float32)


@triton.jit
def load_f32(ptr, FP8_BITS: tl.constexpr):
    """tl.load(ptr) as float32; FP8_BITS: ptr points at uint8 bit patterns of e4m3fn. (No `mask=None` default:
    Triton on the A100 pod failed to compile that form in SPA's kernels, 2026-12-08.)"""
    return _to_f32(tl.load(ptr), FP8_BITS)


@triton.jit
def load_f32_masked(ptr, mask, FP8_BITS: tl.constexpr):
    """tl.load(ptr, mask, other=0) as float32."""
    return _to_f32(tl.load(ptr, mask=mask, other=0), FP8_BITS)


def as_bits(t: torch.Tensor):
    """(tensor to pass to a kernel, FP8_BITS flag): FP8 e4m3fn caches are passed as their uint8 view."""
    if t.dtype == torch.float8_e4m3fn:
        return t.view(torch.uint8), True
    return t, False

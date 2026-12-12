"""GDN-TRIL-ILP: FLA's 64x64 block-triangular inverse (solve_tril, BT = 64) with the four diagonal 16x16 forward
substitutions interleaved in one loop.

Why: vLLM 0.34's vendored FLA (`third_party/flash_linear_attention/ops/solve_tril.py`,
`merge_16x16_to_64x64_inverse_kernel`) inverts the four diagonal 16x16 blocks of each 64-token chunk by forward
substitution in four *consecutive* loops of 14 dependent steps (load a row of A from global memory, reduce against the
block, write the row back). The four chains are independent, but in four loops the GPU can only overlap one chain's
load / reduction latency with itself. On the A100 the kernel takes ~8 ms of every 6.5K-token prefill chunk (24 GDN
layers; q68 profile), ~5x its HBM time. Here the four chains advance in the same iteration (4x independent work per
step). Every arithmetic operation, its operands and its order are unchanged; rows past the end of a sequence are loaded
as 0 and their update is discarded, so for valid rows the result is bit-identical to the stock kernel at the same launch
configuration (tests/correctness/test_gdn_tril.py checks every config of the autotune space). The merge of the blocks
(tl.dot, DOT_PRECISION) and the stores are copied verbatim (non-TMA path; SM80 has no TMA).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

CONFIGS = [triton.Config({}, num_warps=w, num_stages=s) for w in (2, 4, 8) for s in (2, 3, 4, 5)]  # = stock space


@triton.jit(do_not_specialize=["T"])
def _tril64_ilp_kernel(A, Ai, cu_seqlens, chunk_indices, T, H: tl.constexpr, BT: tl.constexpr,
                       IS_VARLEN: tl.constexpr, DOT_PRECISION: tl.constexpr):
    i_t, i_bh = tl.program_id(0), tl.program_id(1)
    i_b, i_h = i_bh // H, i_bh % H
    if IS_VARLEN:
        i_n, i_t = (tl.load(chunk_indices + i_t * 2).to(tl.int32), tl.load(chunk_indices + i_t * 2 + 1).to(tl.int32))
        bos, eos = (tl.load(cu_seqlens + i_n).to(tl.int32), tl.load(cu_seqlens + i_n + 1).to(tl.int32))
        T = eos - bos
    else:
        bos, eos = i_b * T, i_b * T + T

    o_i = tl.arange(0, 16)
    m_A = o_i[:, None] > o_i[None, :]
    m_I = o_i[:, None] == o_i[None, :]
    A += (bos * H + i_h).to(tl.int64) * BT
    Ai += (bos * H + i_h).to(tl.int64) * BT

    o_t = (i_t * BT + o_i).to(tl.int64)
    p_A_11 = A + o_t[:, None] * (H * BT) + o_i[None, :]
    p_A_22 = A + (o_t[:, None] + 16) * (H * BT) + (o_i[None, :] + 16)
    p_A_33 = A + (o_t[:, None] + 32) * (H * BT) + (o_i[None, :] + 32)
    p_A_44 = A + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 48)
    b_Ai_11 = tl.load(p_A_11, mask=(o_t[:, None] < T), other=0.0).to(tl.float32)
    b_Ai_22 = tl.load(p_A_22, mask=(o_t[:, None] + 16 < T), other=0.0).to(tl.float32)
    b_Ai_33 = tl.load(p_A_33, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
    b_Ai_44 = tl.load(p_A_44, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)

    b_Ai_11 = -tl.where(m_A, b_Ai_11, 0)
    b_Ai_22 = -tl.where(m_A, b_Ai_22, 0)
    b_Ai_33 = -tl.where(m_A, b_Ai_33, 0)
    b_Ai_44 = -tl.where(m_A, b_Ai_44, 0)

    lim = T - i_t * BT                      # rows of this chunk inside the sequence (stock loop bounds use the same)
    for j in range(2, 16):
        ok1 = j < lim
        ok2 = j + 16 < lim
        ok3 = j + 32 < lim
        ok4 = j + 48 < lim
        r = (i_t * BT + j).to(tl.int64) * H * BT
        b_a_11 = -tl.load(A + r + o_i, mask=(o_i < 16) & ok1, other=0.0)
        b_a_22 = -tl.load(A + r + 16 * H * BT + o_i + 16, mask=(o_i < 16) & ok2, other=0.0)
        b_a_33 = -tl.load(A + r + 32 * H * BT + o_i + 32, mask=(o_i < 16) & ok3, other=0.0)
        b_a_44 = -tl.load(A + r + 48 * H * BT + o_i + 48, mask=(o_i < 16) & ok4, other=0.0)
        b_a_11 += tl.sum(b_a_11[:, None] * b_Ai_11, 0)
        b_a_22 += tl.sum(b_a_22[:, None] * b_Ai_22, 0)
        b_a_33 += tl.sum(b_a_33[:, None] * b_Ai_33, 0)
        b_a_44 += tl.sum(b_a_44[:, None] * b_Ai_44, 0)
        b_Ai_11 = tl.where(((o_i == j) & ok1)[:, None], b_a_11, b_Ai_11)
        b_Ai_22 = tl.where(((o_i == j) & ok2)[:, None], b_a_22, b_Ai_22)
        b_Ai_33 = tl.where(((o_i == j) & ok3)[:, None], b_a_33, b_Ai_33)
        b_Ai_44 = tl.where(((o_i == j) & ok4)[:, None], b_a_44, b_Ai_44)
    b_Ai_11 += m_I
    b_Ai_22 += m_I
    b_Ai_33 += m_I
    b_Ai_44 += m_I

    p_A_21 = A + (o_t[:, None] + 16) * (H * BT) + o_i[None, :]
    p_A_31 = A + (o_t[:, None] + 32) * (H * BT) + o_i[None, :]
    p_A_32 = A + (o_t[:, None] + 32) * (H * BT) + (o_i[None, :] + 16)
    p_A_41 = A + (o_t[:, None] + 48) * (H * BT) + o_i[None, :]
    p_A_42 = A + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 16)
    p_A_43 = A + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 32)
    b_A_21 = tl.load(p_A_21, mask=(o_t[:, None] + 16 < T), other=0.0).to(tl.float32)
    b_A_31 = tl.load(p_A_31, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
    b_A_32 = tl.load(p_A_32, mask=(o_t[:, None] + 32 < T), other=0.0).to(tl.float32)
    b_A_41 = tl.load(p_A_41, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)
    b_A_42 = tl.load(p_A_42, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)
    b_A_43 = tl.load(p_A_43, mask=(o_t[:, None] + 48 < T), other=0.0).to(tl.float32)

    b_Ai_21 = -tl.dot(tl.dot(b_Ai_22, b_A_21, input_precision=DOT_PRECISION), b_Ai_11, input_precision=DOT_PRECISION)
    b_Ai_32 = -tl.dot(tl.dot(b_Ai_33, b_A_32, input_precision=DOT_PRECISION), b_Ai_22, input_precision=DOT_PRECISION)
    b_Ai_43 = -tl.dot(tl.dot(b_Ai_44, b_A_43, input_precision=DOT_PRECISION), b_Ai_33, input_precision=DOT_PRECISION)

    b_Ai_31 = -tl.dot(b_Ai_33,
                      tl.dot(b_A_31, b_Ai_11, input_precision=DOT_PRECISION)
                      + tl.dot(b_A_32, b_Ai_21, input_precision=DOT_PRECISION),
                      input_precision=DOT_PRECISION)
    b_Ai_42 = -tl.dot(b_Ai_44,
                      tl.dot(b_A_42, b_Ai_22, input_precision=DOT_PRECISION)
                      + tl.dot(b_A_43, b_Ai_32, input_precision=DOT_PRECISION),
                      input_precision=DOT_PRECISION)
    b_Ai_41 = -tl.dot(b_Ai_44,
                      tl.dot(b_A_41, b_Ai_11, input_precision=DOT_PRECISION)
                      + tl.dot(b_A_42, b_Ai_21, input_precision=DOT_PRECISION)
                      + tl.dot(b_A_43, b_Ai_31, input_precision=DOT_PRECISION),
                      input_precision=DOT_PRECISION)

    p_Ai_11 = Ai + o_t[:, None] * (H * BT) + o_i[None, :]
    p_Ai_22 = Ai + (o_t[:, None] + 16) * (H * BT) + (o_i[None, :] + 16)
    p_Ai_33 = Ai + (o_t[:, None] + 32) * (H * BT) + (o_i[None, :] + 32)
    p_Ai_44 = Ai + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 48)
    p_Ai_21 = Ai + (o_t[:, None] + 16) * (H * BT) + o_i[None, :]
    p_Ai_31 = Ai + (o_t[:, None] + 32) * (H * BT) + o_i[None, :]
    p_Ai_32 = Ai + (o_t[:, None] + 32) * (H * BT) + (o_i[None, :] + 16)
    p_Ai_41 = Ai + (o_t[:, None] + 48) * (H * BT) + o_i[None, :]
    p_Ai_42 = Ai + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 16)
    p_Ai_43 = Ai + (o_t[:, None] + 48) * (H * BT) + (o_i[None, :] + 32)
    tl.store(p_Ai_11, b_Ai_11.to(p_Ai_11.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] < T))
    tl.store(p_Ai_22, b_Ai_22.to(p_Ai_22.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 16 < T))
    tl.store(p_Ai_33, b_Ai_33.to(p_Ai_33.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 32 < T))
    tl.store(p_Ai_44, b_Ai_44.to(p_Ai_44.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 48 < T))
    tl.store(p_Ai_21, b_Ai_21.to(p_Ai_21.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 16 < T))
    tl.store(p_Ai_31, b_Ai_31.to(p_Ai_31.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 32 < T))
    tl.store(p_Ai_32, b_Ai_32.to(p_Ai_32.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 32 < T))
    tl.store(p_Ai_41, b_Ai_41.to(p_Ai_41.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 48 < T))
    tl.store(p_Ai_42, b_Ai_42.to(p_Ai_42.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 48 < T))
    tl.store(p_Ai_43, b_Ai_43.to(p_Ai_43.dtype.element_ty, fp_downcast_rounding="rtne"), mask=(o_t[:, None] + 48 < T))


tril64_ilp = triton.heuristics({"IS_VARLEN": lambda args: args["cu_seqlens"] is not None})(
    triton.autotune(configs=CONFIGS, key=["H", "BT", "IS_VARLEN"])(_tril64_ilp_kernel))


def make_solve_tril(stock_solve_tril, prepare_chunk_indices, precision: str):
    """A solve_tril with stock semantics that runs the interleaved kernel for BT = 64 (the GDN chunk size) on the
    non-TMA path, and the stock function for everything else."""
    def solve_tril(A: torch.Tensor, cu_seqlens: torch.Tensor | None = None, chunk_indices: torch.Tensor | None = None,
                   output_dtype: torch.dtype = torch.float) -> torch.Tensor:
        if A.shape[-1] != 64:
            return stock_solve_tril(A=A, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, output_dtype=output_dtype)
        output_dtype = A.dtype if output_dtype is None else output_dtype
        B, T, H, BT = A.shape
        if chunk_indices is None and cu_seqlens is not None:
            chunk_indices = prepare_chunk_indices(cu_seqlens, BT)
        NT = len(chunk_indices) if cu_seqlens is not None else triton.cdiv(T, BT)
        Ai = torch.zeros_like(A, dtype=output_dtype)
        tril64_ilp[NT, B * H](A=A, Ai=Ai, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices, T=T, H=H, BT=BT,
                              DOT_PRECISION=precision)
        return Ai
    solve_tril._hermes_tril_ilp = True
    return solve_tril

"""SEG-FA2: FP8 KV storage, BF16 attention compute for chunked prefill (exact attention).

Why: on SM80 vLLM routes FP8-KV prefill through FlashInfer, which converts FP8->BF16 inside the attention kernel
(software conversion on A100, extra shared-memory traffic). FA2 cannot read FP8 K/V at all. Dequantizing the cached
context once per layer and segment into a small BF16 scratch buffer and running FA2's *non-paged* kernel (the tuned
hdim-256 128x64 tile) keeps the FP8 capacity and removes the in-kernel conversion cost.
Design and estimates: docs/research/qps_deepdive/B_dense_attention_sm80.md section 7.

Math (per prefill request, per layer): keys [0, L) with L = context P + chunk C.
  * context keys [0, P) in segments of S tokens -> FA2 non-causal over the segment, returns (out_s, lse_s);
  * chunk keys [P, L) -> FA2 causal (bottom-right aligned == absolute causal mask, since the segment ends at L);
  * merge all partials exactly with log-sum-exp rescaling into an fp32 accumulator, cast once at the end.
Every K/V value is the same FP8 value FlashInfer would read, dequantized with the same scale; only the summation
order differs (as with any split-KV kernel).
"""
from __future__ import annotations

import os

import math

import torch
import triton
import triton.language as tl

from hermes.kernels.fp8util import as_bits, load_f32, load_f32_masked  # noqa: F401


@triton.jit(do_not_specialize=["tok0", "n_tok"])
def _gather_dequant_kernel(cache_ptr, pages_ptr, out_ptr, scale, tok0, n_tok,
                           s_page, s_head, s_slot,                       # cache strides (elements), last dim = 1
                           sc_ptr, ss_page, ss_slot, ss_head,            # per-token-head scales (PTH only)
                           PAGE: tl.constexpr, H: tl.constexpr, D: tl.constexpr, BLOCK_T: tl.constexpr,
                           FP8_BITS: tl.constexpr, PTH: tl.constexpr, ALIGN: tl.constexpr = 16):
    """out[t, h, :] = cache[pages[(tok0 + t) // PAGE], h, (tok0 + t) % PAGE, :] * scale   for t < n_tok.
    PTH: scale = sc[page, slot, h] (fp32, one per token and KV head: vLLM int8/fp8_per_token_head caches)."""
    pid_t = tl.program_id(0)
    h = tl.program_id(1)
    t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    mask_t = t < n_tok
    tok = tok0 + t
    page = tl.load(pages_ptr + tok // PAGE, mask=mask_t, other=0).to(tl.int64)
    slot = (tok % PAGE).to(tl.int64)
    d = tl.arange(0, D)
    src = cache_ptr + page[:, None] * s_page + h * s_head + slot[:, None] * s_slot + d[None, :]
    if PTH:
        # per-token-head records are 520 bytes (int8): rows 8 / 4 byte aligned; without the hint: byte loads
        src = tl.multiple_of(src, [ALIGN, 1])
    x = load_f32_masked(src, mask_t[:, None], FP8_BITS)
    if PTH:
        sc = tl.load(sc_ptr + page * ss_page + slot * ss_slot + h * ss_head, mask=mask_t, other=0.0)
        x = x * sc[:, None]
    else:
        x = x * scale
    dst = out_ptr + (t.to(tl.int64)[:, None] * H + h) * D + d[None, :]
    tl.store(dst, x.to(out_ptr.dtype.element_ty), mask=mask_t[:, None])


def _row_align(t: torch.Tensor, cap: int = 16) -> int:
    g = t.data_ptr()
    for i in range(t.dim() - 1):
        g = math.gcd(g, t.stride(i) * t.element_size())
    a = 1
    while a < cap and g % (a * 2) == 0:
        a *= 2
    return a


def gather_dequant(cache: torch.Tensor, pages: torch.Tensor, tok0: int, n_tok: int, scale,
                   out: torch.Tensor) -> torch.Tensor:
    """cache: [num_pages, H, PAGE, D] (any strides, last dim contiguous), FP8, INT8 or BF16. Returns out[:n_tok] as
    [n, H, D]. scale: python float (per-tensor) or an fp32 tensor [num_pages, PAGE, H] (per token and head, any
    strides)."""
    num_pages, H, PAGE, D = cache.shape
    assert cache.stride(-1) == 1
    o = out[:n_tok]
    BLOCK_T = 32
    grid = (triton.cdiv(n_tok, BLOCK_T), H)
    src, bits = as_bits(cache)
    if isinstance(scale, torch.Tensor):
        # the scale view may cover more blocks than the cache view (vLLM's extensible KV cache backs a prefix)
        assert scale.shape[1:] == (PAGE, H) and scale.dtype == torch.float32, (scale.shape, cache.shape, scale.dtype)
        _gather_dequant_kernel[grid](src, pages, o, 1.0, tok0, n_tok,
                                     cache.stride(0), cache.stride(1), cache.stride(2),
                                     scale, scale.stride(0), scale.stride(1), scale.stride(2),
                                     PAGE=PAGE, H=H, D=D, BLOCK_T=BLOCK_T, FP8_BITS=bits, PTH=True,
                                     ALIGN=_row_align(src), num_warps=4)
    else:
        _gather_dequant_kernel[grid](src, pages, o, float(scale), tok0, n_tok,
                                     cache.stride(0), cache.stride(1), cache.stride(2),
                                     src, 0, 0, 0,
                                     PAGE=PAGE, H=H, D=D, BLOCK_T=BLOCK_T, FP8_BITS=bits, PTH=False, num_warps=4)
    return o


@triton.jit(do_not_specialize=["n_tok", "s_lse_h", "s_slse_h"])
def _merge_kernel(acc_ptr, lse_acc_ptr, seg_ptr, lse_seg_ptr, n_tok, s_lse_h, s_slse_h,
                  H: tl.constexpr, D: tl.constexpr, FIRST: tl.constexpr):
    """acc[t,h,:] (fp32), lse_acc[h,t] (fp32) <- merge with seg[t,h,:] (bf16), lse_seg[h,t]."""
    t = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    off = (t.to(tl.int64) * H + h) * D + d
    seg = tl.load(seg_ptr + off).to(tl.float32)
    ls = tl.load(lse_seg_ptr + h * s_slse_h + t)
    if FIRST:
        tl.store(acc_ptr + off, seg)
        tl.store(lse_acc_ptr + h * s_lse_h + t, ls)
    else:
        la = tl.load(lse_acc_ptr + h * s_lse_h + t)
        m = tl.maximum(la, ls)
        wa = tl.exp(la - m)
        ws = tl.exp(ls - m)
        acc = tl.load(acc_ptr + off)
        tl.store(acc_ptr + off, (acc * wa + seg * ws) / (wa + ws))
        # Different warps of this CTA use the same LSE entry. Complete their
        # reads before the warp responsible for the scalar store overwrites it.
        tl.debug_barrier()
        tl.store(lse_acc_ptr + h * s_lse_h + t, m + tl.log(wa + ws))


def merge_into(acc, lse_acc, seg, lse_seg, first: bool):
    n, H, D = seg.shape
    _merge_kernel[(n, H)](acc, lse_acc, seg, lse_seg, n, lse_acc.stride(0), lse_seg.stride(0),
                          H=H, D=D, FIRST=first, num_warps=2)


def warmup(seg: "SegFA2", cache_dtype, page: int, device) -> None:
    """JIT-compile the Triton kernels (gather for the cache dtype, merge first/next) and touch FA2 on tiny inputs,
    so the first real prefill does not pay ~10 s of compilation. Called once, before the server reports ready."""
    H, D = seg.H, seg.D
    npg = 4
    kv = torch.zeros(npg, H, page, 2 * D, device=device, dtype=torch.bfloat16).to(cache_dtype)
    k, v = kv.split(D, dim=-1)
    pages = torch.arange(npg, device=device, dtype=torch.int32)
    hq = 4 * H
    for P, C in ((0, 37), (page + 5, 70)):
        q = torch.zeros(C, hq, D, device=device, dtype=torch.bfloat16)
        out = torch.empty_like(q)
        seg.run_one(q, k, v, pages, P, C, D ** -0.5, 1.0, 1.0, out)
    torch.cuda.synchronize(device)


class SegFA2:
    """Holds scratch buffers (sized once) and runs the segmented prefill for one request at a time."""

    def __init__(self, num_kv_heads: int, head_dim: int, seg_tokens: int = 32768, max_chunk: int = 8192,
                 device="cuda", q_chunk: int = 0, attention=None):
        self.H, self.D, self.S = num_kv_heads, head_dim, seg_tokens
        self.QC = q_chunk or max_chunk      # queries processed per pass (bounds the fp32 accumulator)
        self.device = device
        self._k = self._v = None
        self.max_chunk = max_chunk
        self.attention = attention
        self._cu = {}
        # KV packing for few query rows (short suffix prefills on a long cached context): FA2 parallelises over
        # (64-row query blocks x heads) only, so C = 256 rows give 64 CTAs (60% of an A100's SMs) per segment call.
        # With packing, one call covers PACK sub-segments of the gathered keys, each a varlen "sequence" with a copy
        # of the queries: PACK x more CTAs, PACK x fewer launches, exact (LSE merge of the sub-segment partials).
        self.pack_rows = int(os.environ.get("HERMES_SEG_FA2_PACK_ROWS", "2048"))   # 0 = off; bound on PACK * C
        try:
            self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        except Exception:  # noqa: BLE001
            self.sms = 108
        self._qrep = self._orep = None
        self._cu_rep = {}
        # HERMES_SEG_TRANSIENT=1 (rc11-workspace): the K/V staging and the packing buffers are taken from the caching
        # allocator per call and returned at its end instead of staying resident. They are dead outside the attention
        # call, so the allocator serves them from the same blocks the MLP / GDN intermediates use between attention
        # layers; the resident bytes they held go to the KV pool. Same kernels, same arguments: bit-identical output.
        self.transient = False

    def _pack_factor(self, C, n_keys):
        """Sub-segments per FA2 call: the p in [1, pmax] with the best wave efficiency (CTAs / (waves x SMs), one
        CTA per SM at head_dim 256), ties -> smaller p; rows bounded (p * C <= pack_rows), sub-segments >= 2048 keys."""
        if self.pack_rows <= 0 or C <= 0:
            return 1
        ctas = -(-C // 64) * 16
        pmax = max(1, min(8, self.pack_rows // C, n_keys // 2048))
        best, best_eff = 1, 0.0
        for p in range(1, pmax + 1):
            n = ctas * p
            eff = n / (-(-n // self.sms) * self.sms)
            if eff > best_eff + 0.02:
                best, best_eff = p, eff
        return best

    def _cu_pack(self, C, n, p):
        """(cu_q, cu_k, max_k) for p sub-segments of n gathered keys, each with the C queries."""
        key = (C, n, p)
        t = self._cu_rep.get(key)
        if t is None:
            if len(self._cu_rep) > 4096:
                self._cu_rep.clear()
            step = -(-n // p)
            ks = [min(i * step, n) for i in range(p + 1)]
            t = self._cu_rep[key] = (torch.tensor([i * C for i in range(p + 1)], dtype=torch.int32).to(self.device),
                                     torch.tensor(ks, dtype=torch.int32).to(self.device), step)
        return t

    def _cu_seqlens(self, n):
        """Cached device tensor [0, n] (avoids a synchronous host->device copy per call)."""
        t = self._cu.get(n)
        if t is None:
            if len(self._cu) > 4096:
                self._cu.clear()
            t = self._cu[n] = torch.tensor([0, n], dtype=torch.int32).to(self.device)
        return t

    def _scratch(self, n):
        if self._k is None or self._k.shape[0] < n:
            self._k = torch.empty(n, self.H, self.D, device=self.device, dtype=torch.bfloat16)
            self._v = torch.empty_like(self._k)
        return self._k, self._v

    def run_one(self, q, k_cache, v_cache, pages, ctx_len: int, chunk_len: int, sm_scale: float,
                k_scale: float, v_scale: float, out: torch.Tensor, acc=None, lse_acc=None, seg_out=None):
        """q: [C, HQ, D] bf16; caches [num_pages, H, PAGE, D]; pages: int32 page ids of this request (>= L tokens).
        Writes out[:C] (bf16). C < chunk_len means q holds only the LAST C query rows of the chunk (LL-DCE): the key
        segmentation is unchanged and FA2's bottom-right causal mask aligns the rows to the end of the chunk, so each
        computed row gets exactly the same keys, segments and merge order as in the full call."""
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        attention = self.attention or flash_attn_varlen_func
        C, HQ, D = q.shape
        L = ctx_len + chunk_len
        assert C <= chunk_len
        if C < chunk_len and chunk_len > self.QC:
            # keep the full call's query sub-chunk boundaries: rows in [chunk_len - C, chunk_len)
            t0 = chunk_len - C
            for a in range(0, chunk_len, self.QC):
                b = min(a + self.QC, chunk_len)
                if b <= t0:
                    continue
                s = max(a, t0)
                self.run_one(q[s - t0:b - t0], k_cache, v_cache, pages, ctx_len + a, b - a, sm_scale, k_scale,
                             v_scale, out[s - t0:b - t0], acc=None if acc is None else acc[:b - s],
                             lse_acc=None if lse_acc is None else lse_acc[:, :b - s],
                             seg_out=None if seg_out is None else seg_out[:b - s])
            return out
        if C > self.QC:
            # query sub-chunks: sub-chunk [a, b) sees keys [0, ctx_len + b) = context [0, ctx_len + a) + itself causal
            for a in range(0, C, self.QC):
                b = min(a + self.QC, C)
                self.run_one(q[a:b], k_cache, v_cache, pages, ctx_len + a, b - a, sm_scale, k_scale, v_scale,
                             out[a:b], acc=None if acc is None else acc[:b - a],
                             lse_acc=None if lse_acc is None else lse_acc[:, :b - a],
                             seg_out=None if seg_out is None else seg_out[:b - a])
            return out
        dev = q.device
        if self.transient:
            # the largest key range one call stages: the chunk itself, or one context segment
            n_max = max(chunk_len, min(self.S, ctx_len))
            k_buf = torch.empty(n_max, self.H, self.D, device=dev, dtype=torch.bfloat16)
            v_buf = torch.empty_like(k_buf)
        else:
            k_buf, v_buf = self._scratch(max(self.S, chunk_len))
        cu_q = self._cu_seqlens(C)
        if ctx_len == 0:
            # no context: one causal call straight into the output (single segment, no merge)
            kk = gather_dequant(k_cache, pages, 0, chunk_len, k_scale, k_buf)
            vv = gather_dequant(v_cache, pages, 0, chunk_len, v_scale, v_buf)
            attention(q, kk, vv, max_seqlen_q=C, cu_seqlens_q=cu_q, max_seqlen_k=chunk_len,
                                   cu_seqlens_k=self._cu_seqlens(chunk_len), causal=True, softmax_scale=sm_scale,
                                   out=out[:C], fa_version=2)
            return out
        if acc is None:
            acc = torch.empty(C, HQ, D, device=dev, dtype=torch.float32)
            lse_acc = torch.empty(HQ, C, device=dev, dtype=torch.float32)
        if seg_out is None:
            seg_out = torch.empty(C, HQ, D, device=dev, dtype=torch.bfloat16)
        first = True
        # chunk part (causal, bottom-right aligned: keys [ctx_len, L))
        bounds = [(ctx_len, L, True)]
        for a in range(0, ctx_len, self.S):
            bounds.append((a, min(a + self.S, ctx_len), False))
        qrep = orep = None
        for a, b, causal in bounds:
            n = b - a
            kk = gather_dequant(k_cache, pages, a, n, k_scale, k_buf)
            vv = gather_dequant(v_cache, pages, a, n, v_scale, v_buf)
            # no packing for LL-DCE row subsets (C < chunk_len): they must keep the full call's merge order
            # (bit-identical rows); packing is for genuine short chunks
            p = 1 if causal or C < chunk_len else self._pack_factor(C, n)
            if p > 1:
                if qrep is None:
                    if self.transient:
                        rows = 8 * C if 8 * C <= self.pack_rows else self.pack_rows
                        qrep = torch.empty(rows, HQ, D, device=dev, dtype=torch.bfloat16)
                        orep = torch.empty_like(qrep)
                    else:
                        if self._qrep is None or self._qrep.shape[0] < self.pack_rows:
                            self._qrep = torch.empty(self.pack_rows, HQ, D, device=dev, dtype=torch.bfloat16)
                            self._orep = torch.empty_like(self._qrep)
                        qrep = self._qrep[:8 * C] if 8 * C <= self.pack_rows else self._qrep
                        orep = self._orep
                    for j in range(min(8, self.pack_rows // C)):
                        qrep[j * C:(j + 1) * C].copy_(q)
                cu_qp, cu_kp, mk = self._cu_pack(C, n, p)
                _, lse = attention(qrep[:p * C], kk, vv, max_seqlen_q=C, cu_seqlens_q=cu_qp,
                                                max_seqlen_k=mk, cu_seqlens_k=cu_kp, causal=False,
                                                softmax_scale=sm_scale, out=orep[:p * C],
                                                return_softmax_lse=True, fa_version=2)
                for j in range(p):
                    merge_into(acc, lse_acc, orep[j * C:(j + 1) * C], lse[:, j * C:(j + 1) * C], first)
                    first = False
                continue
            cu_k = self._cu_seqlens(n)
            _, lse = attention(q, kk, vv, max_seqlen_q=C, cu_seqlens_q=cu_q, max_seqlen_k=n,
                                            cu_seqlens_k=cu_k, causal=causal, softmax_scale=sm_scale,
                                            out=seg_out, return_softmax_lse=True, fa_version=2)
            merge_into(acc, lse_acc, seg_out, lse, first)
            first = False
        out[:C].copy_(acc)
        return out

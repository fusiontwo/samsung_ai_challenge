"""Split-KV decode attention over vLLM's per-token-head quantized KV cache (int8 / fp8 values + one fp32 scale per
token and KV head), for the GQA shape of Qwen3.5-9B's full-attention layers (16 query heads, 4 KV heads, head 256).

Why: vLLM's Triton unified kernel decodes with 16-token KV tiles and 16-row query blocks of which 4 rows are used
(GQA group 4): at 100K+ cached tokens the decode-only step of the int8 build costs 24 ms vs 16 ms for FlashInfer FP8
(A100, W03). This kernel is FlashDecoding: grid (sequence, KV head, split); each program streams its key range in
64-token tiles, dequantizes int8 x scale in registers, keeps an online softmax for the 4 query heads of its group,
and writes a partial (output, max, sum); a second kernel merges the splits exactly (LSE). No host reads: the
number of splits is a launch constant and the per-sequence ranges come from device seq_lens -> CUDA-graph safe.
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

from hermes.kernels.fp8util import as_bits, e4m3_to_f32


# CONV=1 (flag HERMES_PTH_DEC_CONV=1): int8 -> bf16 without the SM80 integer-to-float unit. `kx.to(tl.bfloat16)`
# compiles to I2F (+ F2F) per element, which on SM80 issues at 16 results / clock / SM: a decode row at 125K cached
# tokens converts 125K x 4 KV heads x 512 values x 8 layers = 2.05e9 elements, ~1.3 ms at 1.2 GHz -- as long as
# reading the 2.08 GB of KV itself (1.17 ms at 1.78 TB/s), and the two do not overlap fully (decode step model of
# 2026-12-09: 1.74-2.22 ms per 100K cached tokens against a 0.93 ms read floor). Here 4 packed int8 become 4 bf16
# with byte permutes and one packed FMA per pair: for b = x & 0x7F, bf16 bits 0x4300 | b = 128 + b exactly; the sign
# byte selects the offset 0xC300 (-128) or 0xC380 (-256); fma.rn.bf16x2 (SM80) adds it. Every result is an integer in
# [-128, 127] (exact in bf16, the FMA does not round), identical bit for bit to `kx.to(tl.bfloat16)`, so the rest of
# the kernel -- and the attention output -- is unchanged (tests/correctness/test_pth_decode_conv.py).
@triton.jit
def _i8_to_bf16_exact(x):
    return tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 t, s, o0, o1, one, h43, hc3;
        and.b32 t, $2, 0x7F7F7F7F;
        and.b32 s, $2, 0x80808080;
        mov.b32 one, 0x3F803F80;
        mov.b32 h43, 0x43434343;
        mov.b32 hc3, 0xC3C3C3C3;
        prmt.b32 $0, t, h43, 0x5140;
        prmt.b32 $1, t, h43, 0x5342;
        prmt.b32 o0, s, hc3, 0x5140;
        prmt.b32 o1, s, hc3, 0x5342;
        fma.rn.bf16x2 $0, $0, one, o0;
        fma.rn.bf16x2 $1, $1, one, o1;
        }
        """,
        constraints="=r,=r,r", args=[x], dtype=tl.bfloat16, is_pure=True, pack=4)


@triton.jit
def _pth_decode_split(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, bt_ptr, seqlen_ptr, po_ptr, pm_ptr, pl_ptr, sm_scale,
                      s_q_t, s_q_h,
                      s_k_b, s_k_n, s_k_h, s_v_b, s_v_n, s_v_h,
                      s_s_b, s_s_n, s_s_h,
                      s_bt,
                      PAGE: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                      SPLITS: tl.constexpr, TILE: tl.constexpr, FP8_BITS: tl.constexpr,
                      K_ALIGN: tl.constexpr, V_ALIGN: tl.constexpr,
                      PAGE_SCALAR: tl.constexpr = False, EARLY_V: tl.constexpr = False,
                      SHARED_ROWS: tl.constexpr = 0, CHECK_PAGES: tl.constexpr = 16, CONV: tl.constexpr = 0):
    seq = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)
    L = tl.load(seqlen_ptr + seq)
    per = tl.cdiv(tl.cdiv(L, SPLITS), TILE) * TILE
    start = sp * per
    end = tl.minimum(start + per, L)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    if SHARED_ROWS:
        # Share only complete splits with identical physical page IDs. Identical split widths preserve the
        # baseline split boundaries for every row. Private/padded/partial splits stay on the original path.
        # Every CTA makes the same decision from graph inputs; no host metadata or tensor readback is needed.
        rows = tl.arange(0, GP // G)
        lengths = tl.load(seqlen_ptr + rows, rows < SHARED_ROWS, other=0)
        widths = tl.cdiv(tl.cdiv(lengths, SPLITS), TILE) * TILE
        leader_width = tl.cdiv(tl.cdiv(tl.load(seqlen_ptr), SPLITS), TILE) * TILE
        leader_start = sp * leader_width
        leader_end = leader_start + leader_width
        first_page = leader_start // PAGE
        pages = first_page + tl.arange(0, CHECK_PAGES)
        page_count = tl.cdiv(leader_end, PAGE) - first_page
        full = (widths == leader_width) & (lengths >= leader_end) & (rows < SHARED_ROWS)
        full = full & (leader_width > 0) & (page_count <= CHECK_PAGES) & (tl.load(seqlen_ptr) >= leader_end)
        mask = (pages < first_page + page_count)
        leader = tl.load(bt_ptr + pages, mask & (tl.sum(full.to(tl.int32), 0) > 0), other=-1)
        blocks = tl.load(bt_ptr + rows[:, None] * s_bt + pages[None, :],
                         full[:, None] & mask[None, :], other=-2)
        shared = full & (tl.sum((mask[None, :] & (blocks != leader[None, :])).to(tl.int32), 1) == 0)
        peer_shares = tl.sum((shared & (rows == seq)).to(tl.int32), 0) != 0
        active = (seq == 0) | ~peer_shares
        # Rows that have delegated this split do no I/O. The leader writes their distinct partials.
        end = tl.where(active, end, start)
        slot_row = g // G
        owned = tl.sum(((slot_row[:, None] == rows[None, :]) & shared[None, :]).to(tl.int32), 1) != 0
        gmask = active & ((g < G) | ((seq == 0) & owned))
        out_seq = tl.where(seq == 0, slot_row, seq)
        qh = kvh * G + g % G
    else:
        gmask = g < G
        out_seq = seq + tl.zeros([GP], tl.int32)
        qh = kvh * G + g
    q = tl.load(q_ptr + out_seq[:, None] * s_q_t + qh[:, None] * s_q_h + d[None, :],
                mask=gmask[:, None], other=0.0)
    q = (q.to(tl.float32) * sm_scale).to(tl.bfloat16)
    m = tl.full([GP], float("-inf"), tl.float32)
    lsum = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    t = tl.arange(0, TILE)
    for a in range(start, end, TILE):
        tok = a + t
        tm = tok < end
        if PAGE_SCALAR:
            # PAGE % TILE == 0 and every split starts on a TILE boundary: a tile never crosses a page -> one
            # block-table read per tile, rows are consecutive slots of that page
            page = tl.load(bt_ptr + seq * s_bt + a // PAGE).to(tl.int64)
            slot = (a % PAGE + t).to(tl.int64)
            kp = tl.multiple_of(k_ptr + page * s_k_b + slot[:, None] * s_k_n + kvh * s_k_h + d[None, :],
                                [K_ALIGN, 1])
            vp = tl.multiple_of(v_ptr + page * s_v_b + slot[:, None] * s_v_n + kvh * s_v_h + d[None, :],
                                [V_ALIGN, 1])
            ksc = tl.load(ks_ptr + page * s_s_b + slot * s_s_n + kvh * s_s_h, mask=tm, other=0.0)
            vsc = tl.load(vs_ptr + page * s_s_b + slot * s_s_n + kvh * s_s_h, mask=tm, other=0.0)
        else:
            page = tl.load(bt_ptr + seq * s_bt + tok // PAGE, mask=tm, other=0).to(tl.int64)
            slot = (tok % PAGE).to(tl.int64)
            ksc = tl.load(ks_ptr + page * s_s_b + slot * s_s_n + kvh * s_s_h, mask=tm, other=0.0)
            vsc = tl.load(vs_ptr + page * s_s_b + slot * s_s_n + kvh * s_s_h, mask=tm, other=0.0)
            # the per-token scales are folded into the score columns (K) and the probabilities (V): the [TILE, D]
            # tiles are only converted (int8 -> bf16 is exact), never multiplied
            # row starts are only 8 (K) / 4 (V) byte aligned (520-byte (head, slot) records): without the hint
            # Triton loads int8 rows byte by byte
            kp = tl.multiple_of(k_ptr + page[:, None] * s_k_b + slot[:, None] * s_k_n + kvh * s_k_h + d[None, :],
                                [K_ALIGN, 1])
            vp = tl.multiple_of(v_ptr + page[:, None] * s_v_b + slot[:, None] * s_v_n + kvh * s_v_h + d[None, :],
                                [V_ALIGN, 1])
        kx = tl.load(kp, mask=tm[:, None], other=0)
        if EARLY_V:
            vx = tl.load(vp, mask=tm[:, None], other=0)              # both tiles in flight before any math
        if FP8_BITS:
            kb = e4m3_to_f32(kx).to(tl.bfloat16)
        elif CONV == 1:
            kb = _i8_to_bf16_exact(kx)
        else:
            kb = kx.to(tl.bfloat16)
        s = tl.dot(q, tl.trans(kb)) * ksc[None, :]                     # [GP, TILE] fp32
        s = tl.where(tm[None, :], s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        alpha = tl.exp(m - m_new)
        p = tl.exp(s - m_new[:, None])
        lsum = lsum * alpha + tl.sum(p, 1)
        if not EARLY_V:
            vx = tl.load(vp, mask=tm[:, None], other=0)
        if FP8_BITS:
            vb = e4m3_to_f32(vx).to(tl.bfloat16)
        elif CONV == 1:
            vb = _i8_to_bf16_exact(vx)
        else:
            vb = vx.to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot((p * vsc[None, :]).to(tl.bfloat16), vb)
        m = m_new
    # partials: [seq, qhead, split, D], [seq, qhead, split]
    base = (out_seq * (G * 4) + qh) * SPLITS + sp      # 4 KV heads x G = 16 query heads
    tl.store(po_ptr + base[:, None] * D + d[None, :], acc, mask=gmask[:, None])
    tl.store(pm_ptr + base, m, mask=gmask)
    tl.store(pl_ptr + base, lsum, mask=gmask)


@triton.jit
def _pth_decode_split_mq(q_ptr, k_ptr, v_ptr, ks_ptr, vs_ptr, bt_ptr, seqlen_ptr, po_ptr, pm_ptr, pl_ptr, sm_scale,
                         s_q_t, s_q_h,
                         s_k_b, s_k_n, s_k_h, s_v_b, s_v_n, s_v_h,
                         s_s_b, s_s_n, s_s_h,
                         s_bt,
                         PAGE: tl.constexpr, G: tl.constexpr, GP: tl.constexpr, D: tl.constexpr,
                         SPLITS: tl.constexpr, TILE: tl.constexpr, FP8_BITS: tl.constexpr,
                         K_ALIGN: tl.constexpr, V_ALIGN: tl.constexpr, QT: tl.constexpr,
                         PAGE_SCALAR: tl.constexpr = False, EARLY_V: tl.constexpr = False,
                         CONV: tl.constexpr = 0):
    """Rows of QT query tokens (speculative decoding: the last sampled token + QT-1 draft tokens of one request).

    The single-token kernel above multiplies a [GP=16, D] query block of which only G=4 rows are used. Here the same
    block carries G x QT rows (QT <= GP / G = 4): every KV tile of the row is read ONCE for all its query tokens,
    so verifying QT tokens costs the HBM traffic of one decode row instead of QT of them. Row r = j * G + gg is
    query token j (0 = oldest) and query head kvh * G + gg; token j sits at position L - QT + j and sees the first
    L - (QT - 1 - j) keys (itself included; the K/V of all QT tokens are in the cache before attention). L is the
    device-side length of the row including its QT tokens. Partials are filed under the pseudo-sequence
    seq * QT + j, so the merge kernel above is used unchanged on a (nseq * QT, HQ) grid."""
    seq = tl.program_id(0)
    kvh = tl.program_id(1)
    sp = tl.program_id(2)
    L = tl.load(seqlen_ptr + seq)
    per = tl.cdiv(tl.cdiv(L, SPLITS), TILE) * TILE
    start = sp * per
    end = tl.minimum(start + per, L)
    g = tl.arange(0, GP)
    d = tl.arange(0, D)
    gmask = g < G * QT
    j = g // G
    gg = g % G
    q = tl.load(q_ptr + (seq * QT + j)[:, None] * s_q_t + (kvh * G + gg)[:, None] * s_q_h + d[None, :],
                mask=gmask[:, None], other=0.0)
    q = (q.to(tl.float32) * sm_scale).to(tl.bfloat16)
    lim = L - (QT - 1 - j)                                   # keys visible to row r: tok < lim
    m = tl.full([GP], float("-inf"), tl.float32)
    lsum = tl.zeros([GP], tl.float32)
    acc = tl.zeros([GP, D], tl.float32)
    t = tl.arange(0, TILE)
    for a in range(start, end, TILE):
        tok = a + t
        tm = tok < end
        if PAGE_SCALAR:
            page = tl.load(bt_ptr + seq * s_bt + a // PAGE).to(tl.int64)
            slot = (a % PAGE + t).to(tl.int64)
            kp = tl.multiple_of(k_ptr + page * s_k_b + slot[:, None] * s_k_n + kvh * s_k_h + d[None, :],
                                [K_ALIGN, 1])
            vp = tl.multiple_of(v_ptr + page * s_v_b + slot[:, None] * s_v_n + kvh * s_v_h + d[None, :],
                                [V_ALIGN, 1])
            ksc = tl.load(ks_ptr + page * s_s_b + slot * s_s_n + kvh * s_s_h, mask=tm, other=0.0)
            vsc = tl.load(vs_ptr + page * s_s_b + slot * s_s_n + kvh * s_s_h, mask=tm, other=0.0)
        else:
            page = tl.load(bt_ptr + seq * s_bt + tok // PAGE, mask=tm, other=0).to(tl.int64)
            slot = (tok % PAGE).to(tl.int64)
            ksc = tl.load(ks_ptr + page * s_s_b + slot * s_s_n + kvh * s_s_h, mask=tm, other=0.0)
            vsc = tl.load(vs_ptr + page * s_s_b + slot * s_s_n + kvh * s_s_h, mask=tm, other=0.0)
            kp = tl.multiple_of(k_ptr + page[:, None] * s_k_b + slot[:, None] * s_k_n + kvh * s_k_h + d[None, :],
                                [K_ALIGN, 1])
            vp = tl.multiple_of(v_ptr + page[:, None] * s_v_b + slot[:, None] * s_v_n + kvh * s_v_h + d[None, :],
                                [V_ALIGN, 1])
        kx = tl.load(kp, mask=tm[:, None], other=0)
        if EARLY_V:
            vx = tl.load(vp, mask=tm[:, None], other=0)
        if FP8_BITS:
            kb = e4m3_to_f32(kx).to(tl.bfloat16)
        elif CONV == 1:
            kb = _i8_to_bf16_exact(kx)
        else:
            kb = kx.to(tl.bfloat16)
        s = tl.dot(q, tl.trans(kb)) * ksc[None, :]                     # [GP, TILE] fp32
        ok = tm[None, :] & (tok[None, :] < lim[:, None])
        s = tl.where(ok, s, float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        # a row whose keys are all behind its limit in this split so far has m = m_new = -inf: no NaN from inf - inf
        live = m_new > float("-inf")
        alpha = tl.where(live, tl.exp(m - m_new), 1.0)
        p = tl.where(ok & live[:, None], tl.exp(s - m_new[:, None]), 0.0)
        lsum = lsum * alpha + tl.sum(p, 1)
        if not EARLY_V:
            vx = tl.load(vp, mask=tm[:, None], other=0)
        if FP8_BITS:
            vb = e4m3_to_f32(vx).to(tl.bfloat16)
        elif CONV == 1:
            vb = _i8_to_bf16_exact(vx)
        else:
            vb = vx.to(tl.bfloat16)
        acc = acc * alpha[:, None] + tl.dot((p * vsc[None, :]).to(tl.bfloat16), vb)
        m = m_new
    qh = kvh * G + gg
    base = ((seq * QT + j) * (G * 4) + qh) * SPLITS + sp
    tl.store(po_ptr + base[:, None] * D + d[None, :], acc, mask=gmask[:, None])
    tl.store(pm_ptr + base, m, mask=gmask)
    tl.store(pl_ptr + base, lsum, mask=gmask)


@triton.jit
def _pth_decode_merge(po_ptr, pm_ptr, pl_ptr, out_ptr, s_o_t, s_o_h,
                      HQ: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr):
    seq = tl.program_id(0)
    h = tl.program_id(1)
    sp = tl.arange(0, SPLITS)
    d = tl.arange(0, D)
    base = (seq * HQ + h) * SPLITS + sp
    m = tl.load(pm_ptr + base)
    lsum = tl.load(pl_ptr + base)
    mx = tl.max(m, 0)
    w = tl.where(m > float("-inf"), tl.exp(m - mx), 0.0)
    den = tl.sum(lsum * w, 0)
    o = tl.load(po_ptr + base[:, None] * D + d[None, :])
    # a padded CUDA-graph row (seq_len 0) has no keys: write zeros, not 0/0
    o = tl.sum(o * w[:, None], 0) / tl.where(den > 0, den, 1.0)
    tl.store(out_ptr + seq * s_o_t + h * s_o_h + d, o.to(out_ptr.dtype.element_ty))


@triton.jit
def _pth_decode_merge_dt(po_ptr, pm_ptr, pl_ptr, out_ptr, s_o_t, s_o_h,
                         HQ: tl.constexpr, D: tl.constexpr, SPLITS: tl.constexpr, DB: tl.constexpr):
    """Same merge, tiled over the head dimension: (rows, HQ, D // DB) programs, each [SPLITS, DB]. The stock kernel
    runs rows x HQ programs that each hold a [SPLITS, D] fp32 tile (256 x 256 = 256 KB at one decode row: register
    spill, 32 CTAs on 108 SMs). Same arithmetic, different fp32 summation tree over the splits: not bit-identical."""
    seq = tl.program_id(0)
    h = tl.program_id(1)
    db = tl.program_id(2)
    sp = tl.arange(0, SPLITS)
    d = db * DB + tl.arange(0, DB)
    base = (seq * HQ + h) * SPLITS + sp
    m = tl.load(pm_ptr + base)
    lsum = tl.load(pl_ptr + base)
    mx = tl.max(m, 0)
    w = tl.where(m > float("-inf"), tl.exp(m - mx), 0.0)
    den = tl.sum(lsum * w, 0)
    o = tl.load(po_ptr + base[:, None] * D + d[None, :])
    o = tl.sum(o * w[:, None], 0) / tl.where(den > 0, den, 1.0)
    tl.store(out_ptr + seq * s_o_t + h * s_o_h + d, o.to(out_ptr.dtype.element_ty))


def row_align(t: torch.Tensor, dims=(0, 1, 2), cap: int = 16) -> int:
    """Largest power of two <= cap dividing the byte address of every row start of `t` (1-byte elements)."""
    g = t.data_ptr()
    for i in dims:
        g = math.gcd(g, t.stride(i) * t.element_size())
    a = 1
    while a < cap and g % (a * 2) == 0:
        a *= 2
    return a


class PthDecode:
    """Partial buffers sized once for max_seqs; call() is graph-capturable (fixed launch shapes per batch size)."""

    def __init__(self, max_seqs: int, hq: int = 16, hkv: int = 4, d: int = 256, max_splits: int = 256,
                 device="cuda", tile: int = 64, warps: int = 2, stages: int = 1, waves: int = 8,
                 page_scalar: bool = False, early_v: bool = False, max_qt: int = 1,
                 share_prefix: bool = False, conv: int = 0, merge_db: int = 0):
        self.HQ, self.HKV, self.D, self.max_splits, self.waves = hq, hkv, d, max_splits, waves
        self.page_scalar, self.early_v = page_scalar, early_v
        self.share_prefix = share_prefix
        self.conv = int(conv)
        self.merge_db = int(merge_db)        # 0 = stock merge; 32 / 64 / 128 = merge tiled over the head dimension
        self.tile, self.warps, self.stages = tile, warps, stages
        try:
            self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        except Exception:  # noqa: BLE001
            self.sms = 108
        # max_qt > 1: rows of up to max_qt query tokens (mq): max_qt pseudo-sequences per sequence in the partials
        assert 1 <= max_qt and max_qt * (hq // hkv) <= 16, max_qt
        self.max_qt = max_qt
        rows = max(n * self.splits(n) for n in range(1, max_seqs + 1)) * max_qt
        self.max_seqs = max_seqs
        self.po = torch.empty(rows * hq * d, device=device, dtype=torch.float32)
        self.pm = torch.empty(rows * hq, device=device, dtype=torch.float32)
        self.pl = torch.empty_like(self.pm)

    def splits(self, nseq: int) -> int:
        """Enough CTAs for `waves` waves, a power of two in [8, max_splits] (a single long decode on the A100 at the
        stock 64 segments x 4 KV heads leaves the SMs latency-bound)."""
        want = max(1, (self.waves * self.sms) // max(1, nseq * self.HKV))
        s = 8
        while s < want and s < self.max_splits:
            s *= 2
        return s

    def __call__(self, q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens, out, sm_scale, nseq: int):
        """q, out: [nseq, HQ, D] (any token/head strides, last dim contiguous); caches [B, N, H, >=D] (int8 or fp8,
        last dim contiguous), scales [B', N, H] fp32; block_table [>=nseq, pages] int32; seq_lens [>=nseq] int32."""
        HQ, HKV, D = self.HQ, self.HKV, self.D
        G = HQ // HKV
        assert nseq <= self.max_seqs, (nseq, self.max_seqs)
        S = self.splits(nseq)
        kb, bits = as_bits(k_cache)
        vb, _ = as_bits(v_cache)
        PAGE = k_cache.shape[1]
        _pth_decode_split[(nseq, HKV, S)](
            q, kb, vb, k_scale, v_scale, block_table, seq_lens, self.po, self.pm, self.pl, float(sm_scale),
            q.stride(0), q.stride(1),
            kb.stride(0), kb.stride(1), kb.stride(2), vb.stride(0), vb.stride(1), vb.stride(2),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
            block_table.stride(0),
            PAGE=PAGE, G=G, GP=16, D=D, SPLITS=S, TILE=self.tile, FP8_BITS=bits,
            K_ALIGN=row_align(kb), V_ALIGN=row_align(vb),
            PAGE_SCALAR=bool(self.page_scalar and PAGE % self.tile == 0), EARLY_V=bool(self.early_v),
            SHARED_ROWS=nseq if self.share_prefix and 1 < nseq <= 16 // G else 0,
            CONV=self.conv if not bits else 0,
            num_warps=self.warps, num_stages=self.stages)
        self._merge(nseq, out, S)
        return out

    def _merge(self, rows: int, out, S: int):
        HQ, D = self.HQ, self.D
        if self.merge_db and D % self.merge_db == 0:
            _pth_decode_merge_dt[(rows, HQ, D // self.merge_db)](self.po, self.pm, self.pl, out, out.stride(0),
                                                                 out.stride(1), HQ=HQ, D=D, SPLITS=S,
                                                                 DB=self.merge_db, num_warps=4)
        else:
            _pth_decode_merge[(rows, HQ)](self.po, self.pm, self.pl, out, out.stride(0), out.stride(1),
                                          HQ=HQ, D=D, SPLITS=S, num_warps=4)

    def mq(self, q, k_cache, v_cache, k_scale, v_scale, block_table, seq_lens, out, sm_scale, nseq: int, qt: int):
        """Rows of exactly `qt` query tokens each (speculative decoding). q, out: [nseq * qt, HQ, D], token-major
        (row r's tokens are r*qt .. r*qt + qt - 1); seq_lens [>= nseq]: device-side length of each row INCLUDING its
        qt tokens. Same launch shapes for a given (nseq, qt): graph-capturable."""
        HQ, HKV, D = self.HQ, self.HKV, self.D
        G = HQ // HKV
        assert nseq <= self.max_seqs and 1 <= qt <= self.max_qt, (nseq, self.max_seqs, qt, self.max_qt)
        S = self.splits(nseq)
        kb, bits = as_bits(k_cache)
        vb, _ = as_bits(v_cache)
        PAGE = k_cache.shape[1]
        _pth_decode_split_mq[(nseq, HKV, S)](
            q, kb, vb, k_scale, v_scale, block_table, seq_lens, self.po, self.pm, self.pl, float(sm_scale),
            q.stride(0), q.stride(1),
            kb.stride(0), kb.stride(1), kb.stride(2), vb.stride(0), vb.stride(1), vb.stride(2),
            k_scale.stride(0), k_scale.stride(1), k_scale.stride(2),
            block_table.stride(0),
            PAGE=PAGE, G=G, GP=16, D=D, SPLITS=S, TILE=self.tile, FP8_BITS=bits,
            K_ALIGN=row_align(kb), V_ALIGN=row_align(vb), QT=qt,
            PAGE_SCALAR=bool(self.page_scalar and PAGE % self.tile == 0), EARLY_V=bool(self.early_v),
            CONV=self.conv if not bits else 0,
            num_warps=self.warps, num_stages=self.stages)
        self._merge(nseq * qt, out, S)
        return out

"""SPA: sparse prefill attention for deep prefill chunks (GRAY: compliance matrix row 13b).

What it changes: for a prefill chunk whose cached context is long (P >= MIN_CTX), most query rows attend only a
subset of the context's key blocks; the selection is made per chunk, per KV head, from the chunk's own queries.
What it does not change: weights, the stored KV (every key is written exactly as before), the prompt, sampling,
decode attention (dense), the last TAIL rows of every chunk (dense: the instruction/question at the end of a prompt
and the rows the sampler reads always see the full context), short contexts (dense).

Per (request chunk, attention layer), rows [0, c) of the chunk at context P:
  1. sample R query rows (strided, first and last included); for every full 64-token block of the context [0, P)
     compute each sampled row's block log-sum-exp of the exact scaled
     logits (Triton kernel, reads K once, QK only);
  2. block mass p[h, r, b] = exp(blse - rowlse), normalized over all full context blocks [0, P) (the chunk itself
     is not in the denominator: conservative); per q head the mean over sampled rows; block importance per KV head =
     max over its G query heads; sink blocks [0, SINK) and the local window [P_loc, P) are always attended;
  3. keep the smallest number of middle blocks (shared by the KV heads, so one FA2 call serves all heads) such that,
     for EVERY query head, sink + window + kept blocks carry >= TAU of that head's sampled context mass; clipped to
     [RHO_MIN, RHO_MAX] of the middle blocks (one host sync per call: the count sizes the gather);
  4. exact attention over (selected blocks) + (local window [P_loc, P), dense) + (the chunk itself, causal): gather
     the selected FP8 blocks per KV head into the BF16 scratch (each head its own blocks, same count), FA2 non-paged
     kernel per part, LSE merge in fp32 (same executor as SEG-FA2).
Positions need no care: vLLM caches post-RoPE keys, and all selected blocks lie strictly before the chunk.
"""
from __future__ import annotations

import collections
import math
import os

import torch
import triton
import triton.language as tl

from hermes.kernels.seg_fa2 import gather_dequant, merge_into

BLK = 64                                                            # selection granularity (tokens)
MIN_CTX = int(os.environ.get("HERMES_SPA_MIN_CTX", "32768"))        # sparse only for chunks deeper than this
SINK = int(os.environ.get("HERMES_SPA_SINK", "1024"))               # always kept (multiple of BLK)
WINDOW = int(os.environ.get("HERMES_SPA_WINDOW", "4096"))           # local window before the chunk, always dense
TAIL = int(os.environ.get("HERMES_SPA_TAIL", "1024"))               # last rows of a prompt's final chunk: dense
TAIL_MID = int(os.environ.get("HERMES_SPA_TAIL_MID", str(TAIL)))     # ... of earlier chunks (default: same)
TAU = float(os.environ.get("HERMES_SPA_TAU", "0.95"))               # sampled-mass coverage per query head
RHO_MIN = float(os.environ.get("HERMES_SPA_RHO_MIN", "0.02"))
RHO_MAX = float(os.environ.get("HERMES_SPA_RHO_MAX", "0.5"))
SAMPLE = int(os.environ.get("HERMES_SPA_SAMPLE", "64"))             # sampled query rows per chunk
MAX_CTX = 262144

STATS = collections.Counter()


def scratch_bytes(shadow: bool = False) -> int:
    from hermes.kernels.spa_budget import spa_scratch_bytes
    return spa_scratch_bytes(shadow)


@triton.jit(do_not_specialize=["n_blk"])
def _score_kernel(q_ptr, k_ptr, pages_ptr, out_ptr, scale, n_blk, s_page, s_head, s_slot,
                  PAGE: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, R: tl.constexpr, G: tl.constexpr,
                  HQ: tl.constexpr):
    """out[h, r, b] = logsumexp_{t in block b} (q[r, h] . k[t, h // G]) * scale, for the R sampled rows."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    t = (b * BN + tl.arange(0, BN)).to(tl.int64)
    page = tl.load(pages_ptr + t // PAGE).to(tl.int64)
    slot = t % PAGE
    d = tl.arange(0, D)
    k = tl.load(k_ptr + page[:, None] * s_page + g * s_head + slot[:, None] * s_slot + d[None, :])
    k = k.to(tl.float32).to(tl.bfloat16)
    r = tl.arange(0, R)
    for j in tl.static_range(G):
        h = g * G + j
        q = tl.load(q_ptr + (r[:, None] * HQ + h) * D + d[None, :])
        s = tl.dot(q, tl.trans(k)) * scale
        m = tl.max(s, 1)
        lse = m + tl.log(tl.sum(tl.exp(s - m[:, None]), 1))
        tl.store(out_ptr + (h * R + r).to(tl.int64) * n_blk + b, lse)


@triton.jit(do_not_specialize=["j0", "k_tot"])
def _gather_sel_kernel(cache_ptr, pages_ptr, sel_ptr, out_ptr, scale, j0, k_tot, s_page, s_head, s_slot,
                       PAGE: tl.constexpr, BN: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    """out[j*BN + i, h, :] = cache[block sel[h, j0 + j], token i] * scale (head h's own selected blocks)."""
    j = tl.program_id(0)
    h = tl.program_id(1)
    blk = tl.load(sel_ptr + h * k_tot + j0 + j).to(tl.int64)
    t = blk * BN + tl.arange(0, BN)
    page = tl.load(pages_ptr + t // PAGE).to(tl.int64)
    slot = t % PAGE
    d = tl.arange(0, D)
    x = tl.load(cache_ptr + page[:, None] * s_page + h * s_head + slot[:, None] * s_slot + d[None, :])
    x = x.to(tl.float32) * scale
    o = (j * BN + tl.arange(0, BN)).to(tl.int64)
    tl.store(out_ptr + (o[:, None] * H + h) * D + d[None, :], x.to(out_ptr.dtype.element_ty))


def gather_selected(cache, pages, sel, j0, n_blk, scale, out):
    """cache [num_pages, H, PAGE, D]; sel [H, k] int32 block ids; blocks [j0, j0 + n_blk) of every head -> out."""
    _, H, PAGE, D = cache.shape
    o = out[:n_blk * BLK]
    _gather_sel_kernel[(n_blk, H)](cache, pages, sel, o, float(scale), j0, sel.shape[1],
                                   cache.stride(0), cache.stride(1), cache.stride(2),
                                   PAGE=PAGE, BN=BLK, H=H, D=D, num_warps=4)
    return o


def block_lse(qs, k_cache, pages, n_blk, scale, out):
    """qs [R, HQ, D] bf16 (contiguous); returns out viewed as [HQ, R, n_blk] fp32."""
    R, HQ, D = qs.shape
    _, H, PAGE, _ = k_cache.shape
    o = out[:HQ * R * n_blk].view(HQ, R, n_blk)
    _score_kernel[(n_blk, H)](qs, k_cache, pages, o, float(scale), n_blk,
                              k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                              PAGE=PAGE, BN=BLK, D=D, R=R, G=HQ // H, HQ=HQ, num_warps=4)
    return o


def select_blocks(blse, n_sink, n_loc, H, tau=TAU, rho_min=RHO_MIN, rho_max=RHO_MAX):
    """blse [HQ, R, nb] over ALL full context blocks (consumed in place); blocks [0, n_sink) and [nb - n_loc, nb) are
    always attended (sink, local window). Returns (sel [H, k] int32: the selected MIDDLE blocks, sorted; k; worst
    query-head coverage of the context mass at k)."""
    HQ, R, nb = blse.shape
    G = HQ // H
    blse.sub_(torch.logsumexp(blse, -1, keepdim=True)).exp_()           # block mass per sampled row (sums to 1)
    mh = blse.mean(1)                                                    # [HQ, nb]
    imp = mh.view(H, G, nb).amax(1)                                      # [H, nb]
    imp[:, :n_sink] = 2.0                                                # forced blocks first (mass <= 1 elsewhere)
    imp[:, nb - n_loc:] = 2.0
    order = torch.argsort(imp, dim=-1, descending=True)
    cov = mh.view(H, G, nb).gather(2, order.unsqueeze(1).expand(H, G, nb)).cumsum_(-1)
    forced = n_sink + n_loc
    free = nb - forced
    kmin = min(nb, forced + math.ceil(rho_min * free))
    kmax = min(nb, max(kmin, forced + math.ceil(rho_max * free)))
    need = (cov < tau).sum(-1).amax() + 1
    k_dev = need.clamp(kmin, kmax)
    cov_k = cov.gather(2, (k_dev - 1).view(1, 1, 1).expand(H, G, 1)).amin()
    k, c = torch.stack([k_dev.float(), cov_k]).tolist()                 # the one host sync
    k = int(k)
    # ascending block ids: the n_loc local blocks (highest ids) come last and are attended densely by the caller
    sel = order[:, :k].sort(-1).values[:, :k - n_loc].to(torch.int32).contiguous()
    return sel, k - n_loc, c


def row_oracle(blse, taus):
    """Diagnostics: blse [HQ, R, nb] block LSE (consumed). For each tau, the mean over (query head, sampled row) of the
    fraction of blocks a row would need on its own (its own top blocks) to reach tau of its context mass, and the
    same for groups of 8 consecutive sampled rows sharing one selection (union within the group)."""
    HQ, R, nb = blse.shape
    blse.sub_(torch.logsumexp(blse, -1, keepdim=True)).exp_()
    srt = blse.sort(-1, descending=True).values.cumsum_(-1)               # [HQ, R, nb]
    g = blse.view(HQ, R // 8, 8, nb).mean(2)                               # groups of 8 neighbouring sampled rows
    gs = g.sort(-1, descending=True).values.cumsum_(-1)
    out = []
    for t in taus:
        out.append(((srt < t).sum(-1).float().mean() + 1) / nb)
        out.append(((gs < t).sum(-1).float().mean() + 1) / nb)
    return torch.stack(out).tolist()


class SPA:
    """Selection buffers (fixed) + the sparse executor; one request chunk at a time, on SegFA2's scratch."""

    def __init__(self, hq, hkv, d, device, sample=SAMPLE, max_ctx=MAX_CTX):
        self.HQ, self.H, self.D, self.R = hq, hkv, d, sample
        self.blse = torch.empty(hq * sample * (max_ctx // BLK), device=device, dtype=torch.float32)
        self.qs = torch.empty(sample, hq, d, device=device, dtype=torch.bfloat16)
        self._rows = {}
        self.device = device

    def eligible(self, ctx_len, rows) -> bool:
        return ctx_len >= MIN_CTX and rows >= max(self.R, 1) and ctx_len - WINDOW >= SINK + 4 * BLK

    def _row_index(self, c):
        t = self._rows.get(c)
        if t is None:
            if len(self._rows) > 4096:
                self._rows.clear()
            t = self._rows[c] = torch.linspace(0, c - 1, self.R).round().long().to(self.device)
        return t

    def select(self, q, k_cache, pages, ctx_len, sm_scale, k_scale, tau=None):
        """Block selection for the chunk rows q [c, HQ, D] at context ctx_len -> (sel [H, k] int32, k, p_loc, cov)."""
        c = q.shape[0]
        H = k_cache.shape[1]
        p_loc = (ctx_len - WINDOW) // BLK * BLK
        nb = p_loc // BLK
        nb_all = ctx_len // BLK                  # every full block; [p_loc, ctx_len) is the dense local window
        torch.index_select(q, 0, self._row_index(c), out=self.qs)
        blse = block_lse(self.qs, k_cache, pages, nb_all, sm_scale * k_scale, self.blse)
        sel, k, cov = select_blocks(blse, SINK // BLK, nb_all - nb, H, tau=TAU if tau is None else tau)
        STATS["calls"] += 1
        STATS["blocks_total"] += nb
        STATS["blocks_kept"] += k
        STATS["keys_dense"] += c * ctx_len
        STATS["keys_kept"] += c * (k * BLK + ctx_len - p_loc)
        if cov < (TAU if tau is None else tau):
            STATS["capped"] += 1
        STATS["cov_min_x1e4"] = min(STATS.get("cov_min_x1e4", 10**4), int(cov * 1e4))
        return sel, k, p_loc, cov

    def oracle(self, q, k_cache, pages, ctx_len, sm_scale, k_scale, taus):
        c = q.shape[0]
        torch.index_select(q, 0, self._row_index(c), out=self.qs)
        nb_all = ctx_len // BLK
        return row_oracle(block_lse(self.qs, k_cache, pages, nb_all, sm_scale * k_scale, self.blse), taus)

    def attend(self, seg, q, k_cache, v_cache, pages, ctx_len, sel, k, p_loc, sm_scale, k_scale, v_scale, out, acc,
               lse_acc, seg_out):
        """Exact attention of rows q [c, HQ, D] (first rows of a chunk at ctx_len) over: blocks sel[h, :k] of each
        KV head h, the dense window [p_loc, ctx_len), and the chunk itself (causal). Writes out[:c]."""
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        c = q.shape[0]
        P = ctx_len
        k_buf, v_buf = seg._scratch(max(seg.S, c))
        cu_q = seg._cu_seqlens(c)
        segb = max(1, seg.S // BLK)
        parts = [("chunk", P, P + c), ("local", p_loc, P)]
        parts += [("sel", j0, min(k, j0 + segb)) for j0 in range(0, k, segb)]
        first = True
        for kind, a, b in parts:
            if kind == "sel":
                kk = gather_selected(k_cache, pages, sel, a, b - a, k_scale, k_buf)
                vv = gather_selected(v_cache, pages, sel, a, b - a, v_scale, v_buf)
                n = (b - a) * BLK
            else:
                n = b - a
                if n <= 0:
                    continue
                kk = gather_dequant(k_cache, pages, a, n, k_scale, k_buf)
                vv = gather_dequant(v_cache, pages, a, n, v_scale, v_buf)
            _, lse = flash_attn_varlen_func(q, kk, vv, max_seqlen_q=c, cu_seqlens_q=cu_q, max_seqlen_k=n,
                                            cu_seqlens_k=seg._cu_seqlens(n), causal=(kind == "chunk"),
                                            softmax_scale=sm_scale, out=seg_out, return_softmax_lse=True,
                                            fa_version=2)
            merge_into(acc, lse_acc, seg_out, lse, first)
            first = False
        out[:c].copy_(acc)
        return out

    def run_rows(self, seg, q, k_cache, v_cache, pages, ctx_len, sm_scale, k_scale, v_scale, out, acc, lse_acc,
                 seg_out):
        """q [c, HQ, D]: the FIRST c rows of a chunk that starts at ctx_len (keys [0, ctx_len + c) causal).
        acc/lse_acc/seg_out: fp32 [c, HQ, D], fp32 [HQ, c] (may be a column slice), bf16 [c, HQ, D]."""
        sel, k, p_loc, cov = self.select(q, k_cache, pages, ctx_len, sm_scale, k_scale)
        self.attend(seg, q, k_cache, v_cache, pages, ctx_len, sel, k, p_loc, sm_scale, k_scale, v_scale, out, acc,
                    lse_acc, seg_out)
        return k, p_loc // BLK, cov


def summary() -> str:
    s = STATS
    if not s.get("calls"):
        return "spa: no sparse calls yet"
    return ("spa: %d sparse chunk-layer calls, kept %.1f%% of context blocks, %.1f%% of dense attention keys, "
            "worst head coverage %.3f, %d capped at RHO_MAX" % (
                s["calls"], 100.0 * s["blocks_kept"] / max(1, s["blocks_total"]),
                100.0 * s["keys_kept"] / max(1, s["keys_dense"]), s.get("cov_min_x1e4", 10**4) / 1e4,
                s.get("capped", 0)))

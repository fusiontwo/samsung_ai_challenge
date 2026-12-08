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

from hermes.kernels.fp8util import as_bits, load_f32, load_f32_masked  # noqa: F401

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
GROUPS = int(os.environ.get("HERMES_SPA_GROUPS", "1"))              # row groups per chunk, each its own selection
DELTA = os.environ.get("HERMES_SPA_DELTA", "0").lower() in ("1", "on", "true", "mean")  # Delta (2505.11254)
# Delta mode: "row" = each row gets its nearest sampled row's Delta (paper); "mean" = each row gets the mean Delta of
# its row group's sampled rows (only the shared shift of the output distribution is corrected)
DELTA_MODE = "mean" if os.environ.get("HERMES_SPA_DELTA", "0").lower() == "mean" else \
    os.environ.get("HERMES_SPA_DELTA_MODE", "row")
SPLITS = 32                                                         # KV splits of the far-dense kernel
MAX_CTX = 262144

STATS = collections.Counter()


def scratch_bytes(shadow: bool = False) -> int:
    from hermes.kernels.spa_budget import spa_scratch_bytes
    return spa_scratch_bytes(shadow)


@triton.jit(do_not_specialize=["n_blk"])
def _score_kernel(q_ptr, k_ptr, pages_ptr, out_ptr, scale, n_blk, s_page, s_head, s_slot,
                  PAGE: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, R: tl.constexpr, G: tl.constexpr,
                  HQ: tl.constexpr, FP8_BITS: tl.constexpr):
    """out[h, r, b] = logsumexp_{t in block b} (q[r, h] . k[t, h // G]) * scale, for the R sampled rows."""
    b = tl.program_id(0)
    g = tl.program_id(1)
    t = (b * BN + tl.arange(0, BN)).to(tl.int64)
    page = tl.load(pages_ptr + t // PAGE).to(tl.int64)
    slot = t % PAGE
    d = tl.arange(0, D)
    k = load_f32(k_ptr + page[:, None] * s_page + g * s_head + slot[:, None] * s_slot + d[None, :], FP8_BITS)
    k = k.to(tl.bfloat16)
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
                       PAGE: tl.constexpr, BN: tl.constexpr, H: tl.constexpr, D: tl.constexpr,
                       FP8_BITS: tl.constexpr):
    """out[j*BN + i, h, :] = cache[block sel[h, j0 + j], token i] * scale (head h's own selected blocks)."""
    j = tl.program_id(0)
    h = tl.program_id(1)
    blk = tl.load(sel_ptr + h * k_tot + j0 + j).to(tl.int64)
    t = blk * BN + tl.arange(0, BN)
    page = tl.load(pages_ptr + t // PAGE).to(tl.int64)
    slot = t % PAGE
    d = tl.arange(0, D)
    x = load_f32(cache_ptr + page[:, None] * s_page + h * s_head + slot[:, None] * s_slot + d[None, :], FP8_BITS)
    x = x * scale
    o = (j * BN + tl.arange(0, BN)).to(tl.int64)
    tl.store(out_ptr + (o[:, None] * H + h) * D + d[None, :], x.to(out_ptr.dtype.element_ty))


@triton.jit(do_not_specialize=["n_blk", "n_far", "bps"])
def _far_dense_kernel(q_ptr, k_ptr, v_ptr, pages_ptr, blse_ptr, o_ptr, l_ptr, scale, n_blk, n_far, bps,
                      s_page, s_head, s_slot, PAGE: tl.constexpr, BN: tl.constexpr, D: tl.constexpr, R: tl.constexpr,
                      G: tl.constexpr, HQ: tl.constexpr, FP8_BITS: tl.constexpr):
    """One pass over the context for the R sampled rows of query head h, KV split sp (blocks [sp*bps, (sp+1)*bps)):
    blse[h, r, b] = block log-sum-exp of the scaled logits (selection scores, every block < n_blk) and the exact
    attention of the rows over the FAR context (blocks < n_far), split-KV partial: o[sp, h, r, :] (normalized, V
    unscaled), l[sp, h, r] (LSE; -inf if the split has no far block)."""
    sp = tl.program_id(0)
    h = tl.program_id(1)
    g = h // G
    r = tl.arange(0, R)
    d = tl.arange(0, D)
    q = tl.load(q_ptr + (r[:, None] * HQ + h) * D + d[None, :])
    m = tl.full((R,), float("-inf"), tl.float32)
    lsum = tl.zeros((R,), tl.float32)
    acc = tl.zeros((R, D), tl.float32)
    b0 = sp * bps
    b1 = tl.minimum(b0 + bps, n_blk)
    for b in range(b0, b1):
        t = (b * BN + tl.arange(0, BN)).to(tl.int64)
        page = tl.load(pages_ptr + t // PAGE).to(tl.int64)
        off = page[:, None] * s_page + g * s_head + (t % PAGE)[:, None] * s_slot + d[None, :]
        k = load_f32(k_ptr + off, FP8_BITS).to(tl.bfloat16)
        s = tl.dot(q, tl.trans(k)) * scale
        mb = tl.max(s, 1)
        tl.store(blse_ptr + (h * R + r).to(tl.int64) * n_blk + b, mb + tl.log(tl.sum(tl.exp(s - mb[:, None]), 1)))
        if b < n_far:
            v = load_f32(v_ptr + off, FP8_BITS).to(tl.bfloat16)
            mn = tl.maximum(m, mb)
            alpha = tl.exp(m - mn)
            p = tl.exp(s - mn[:, None])
            lsum = lsum * alpha + tl.sum(p, 1)
            acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
            m = mn
    ls = tl.maximum(lsum, 1e-30)
    base = (sp * HQ + h) * R + r
    tl.store(o_ptr + base.to(tl.int64)[:, None] * D + d[None, :], acc / ls[:, None])
    tl.store(l_ptr + base, m + tl.log(ls))


def far_dense(qs, k_cache, v_cache, pages, n_blk, n_far, scale, blse_out, o_part, l_part):
    """qs [R, HQ, D] bf16 contiguous. Returns (blse [HQ, R, n_blk], o_far [R, HQ, D] fp32 (V unscaled), l_far [HQ, R]):
    the selection scores of every context block and the exact attention of the R rows over blocks [0, n_far)."""
    R, HQ, D = qs.shape
    _, H, PAGE, _ = k_cache.shape
    assert k_cache.stride() == v_cache.stride()
    bps = max(1, -(-n_blk // SPLITS))
    ns = -(-n_blk // bps)
    blse = blse_out[:HQ * R * n_blk].view(HQ, R, n_blk)
    o = o_part[:ns * HQ * R * D].view(ns, HQ, R, D)
    lp = l_part[:ns * HQ * R].view(ns, HQ, R)
    kb, bits = as_bits(k_cache)
    vb, _ = as_bits(v_cache)
    _far_dense_kernel[(ns, HQ)](qs, kb, vb, pages, blse, o, lp, float(scale), n_blk, n_far, bps,
                                k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                                PAGE=PAGE, BN=BLK, D=D, R=R, G=HQ // H, HQ=HQ, FP8_BITS=bits, num_warps=8)
    o_far = torch.empty(R, HQ, D, device=qs.device)
    l_far = torch.empty(HQ, R, device=qs.device)
    _reduce_splits_kernel[(HQ, R)](o, lp, o_far, l_far, ns, R=R, HQ=HQ, D=D, num_warps=4)
    return blse, o_far, l_far


@triton.jit(do_not_specialize=["ns"])
def _reduce_splits_kernel(o_ptr, l_ptr, out_ptr, lout_ptr, ns, R: tl.constexpr, HQ: tl.constexpr, D: tl.constexpr):
    """Split-KV merge: out[r, h, :] = sum_s exp(l[s,h,r] - L) o[s,h,r,:], lout[h, r] = L = logsumexp_s l[s,h,r]."""
    h = tl.program_id(0)
    r = tl.program_id(1)
    d = tl.arange(0, D)
    m = float("-inf")
    for sp in range(ns):
        m = tl.maximum(m, tl.load(l_ptr + (sp * HQ + h) * R + r))
    m_safe = tl.where(m == float("-inf"), 0.0, m)
    tot = 0.0
    acc = tl.zeros((D,), tl.float32)
    for sp in range(ns):
        w = tl.exp(tl.load(l_ptr + (sp * HQ + h) * R + r) - m_safe)
        tot += w
        acc += w * tl.load(o_ptr + ((sp * HQ + h) * R + r).to(tl.int64) * D + d)
    tl.store(out_ptr + (r * HQ + h).to(tl.int64) * D + d, acc / tl.maximum(tot, 1e-30))
    tl.store(lout_ptr + h * R + r, m_safe + tl.log(tl.maximum(tot, 1e-30)))


@triton.jit
def _add_rows_kernel(acc_ptr, delta_ptr, assign_ptr, N: tl.constexpr):
    """acc[t, :] += delta[assign[t], :] (rows of N = HQ * D fp32)."""
    t = tl.program_id(0)
    j = tl.load(assign_ptr + t).to(tl.int64)
    i = tl.arange(0, N)
    a = tl.load(acc_ptr + t.to(tl.int64) * N + i)
    tl.store(acc_ptr + t.to(tl.int64) * N + i, a + tl.load(delta_ptr + j * N + i))


def gather_selected(cache, pages, sel, j0, n_blk, scale, out):
    """cache [num_pages, H, PAGE, D]; sel [H, k] int32 block ids; blocks [j0, j0 + n_blk) of every head -> out."""
    _, H, PAGE, D = cache.shape
    o = out[:n_blk * BLK]
    cb, bits = as_bits(cache)
    _gather_sel_kernel[(n_blk, H)](cb, pages, sel, o, float(scale), j0, sel.shape[1],
                                   cache.stride(0), cache.stride(1), cache.stride(2),
                                   PAGE=PAGE, BN=BLK, H=H, D=D, FP8_BITS=bits, num_warps=4)
    return o


def block_lse(qs, k_cache, pages, n_blk, scale, out):
    """qs [R, HQ, D] bf16 (contiguous); returns out viewed as [HQ, R, n_blk] fp32."""
    R, HQ, D = qs.shape
    _, H, PAGE, _ = k_cache.shape
    o = out[:HQ * R * n_blk].view(HQ, R, n_blk)
    kb, bits = as_bits(k_cache)
    _score_kernel[(n_blk, H)](qs, kb, pages, o, float(scale), n_blk,
                              k_cache.stride(0), k_cache.stride(1), k_cache.stride(2),
                              PAGE=PAGE, BN=BLK, D=D, R=R, G=HQ // H, HQ=HQ, FP8_BITS=bits, num_warps=4)
    return o


def select_blocks(blse, n_sink, n_loc, H, tau=TAU, rho_min=RHO_MIN, rho_max=RHO_MAX, ng=1):
    """blse [HQ, R, nb] over ALL full context blocks (consumed in place); the R sampled rows are ng consecutive groups
    of R // ng rows (group g = rows of the g-th row range of the chunk). Blocks [0, n_sink) and [nb - n_loc, nb) are
    always attended (sink, local window). Returns (sel [ng, H, k] int32: per row group and KV head the selected
    MIDDLE blocks, sorted; k (same for all groups and heads); worst (group, query head) coverage of the context mass)."""
    HQ, R, nb = blse.shape
    G = HQ // H
    blse.sub_(torch.logsumexp(blse, -1, keepdim=True)).exp_()           # block mass per sampled row (sums to 1)
    mh = blse.view(HQ, ng, R // ng, nb).mean(2)                         # [HQ, ng, nb]
    imp = mh.view(H, G, ng, nb).amax(1)                                  # [H, ng, nb]
    imp[..., :n_sink] = 2.0                                              # forced blocks first (mass <= 1 elsewhere)
    imp[..., nb - n_loc:] = 2.0
    forced = n_sink + n_loc
    free = nb - forced
    kmin = min(nb, forced + math.ceil(rho_min * free))
    kmax = min(nb, max(kmin, forced + math.ceil(rho_max * free)))
    if tau > 1.0 or kmin == kmax:
        # fixed keep fraction: k is known on the host -> no device->host sync (no pipeline bubble), top-k instead of a
        # full sort; coverage is not computed (nan)
        k = kmax
        top = torch.topk(imp, k, dim=-1, sorted=False).indices.sort(-1).values
        sel = top[..., :k - n_loc].to(torch.int32).permute(1, 0, 2).contiguous()
        return sel, k - n_loc, float("nan")
    order = torch.argsort(imp, dim=-1, descending=True)
    cov = mh.view(H, G, ng, nb).gather(3, order.unsqueeze(1).expand(H, G, ng, nb)).cumsum_(-1)
    need = (cov < tau).sum(-1).amax() + 1
    k_dev = need.clamp(kmin, kmax)
    cov_k = cov.gather(3, (k_dev - 1).view(1, 1, 1, 1).expand(H, G, ng, 1)).amin()
    k, c = torch.stack([k_dev.float(), cov_k]).tolist()                 # the one host sync
    k = int(k)
    # ascending block ids: the n_loc local blocks (highest ids) come last and are attended densely by the caller
    sel = order[..., :k].sort(-1).values[..., :k - n_loc].to(torch.int32).permute(1, 0, 2).contiguous()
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

    def __init__(self, hq, hkv, d, device, sample=SAMPLE, max_ctx=MAX_CTX, groups=GROUPS):
        if groups < 1 or sample % groups:
            raise ValueError("HERMES_SPA_SAMPLE (%d) must be a multiple of HERMES_SPA_GROUPS (%d)" % (sample, groups))
        self.HQ, self.H, self.D, self.R, self.NG = hq, hkv, d, sample, groups
        self.blse = torch.empty(hq * sample * (max_ctx // BLK), device=device, dtype=torch.float32)
        self.qs = torch.empty(sample, hq, d, device=device, dtype=torch.bfloat16)
        self._rows = {}
        self._assign = {}
        self.o_part = self.l_part = None             # Delta buffers (lazy: only when Delta is used)
        self.far = None
        self.delta_mode = None                       # per-call override of DELTA_MODE (shadow grid)
        self.device = device

    def eligible(self, ctx_len, rows) -> bool:
        return ctx_len >= MIN_CTX and rows >= max(self.R, 1) and ctx_len - WINDOW >= SINK + 4 * BLK

    @staticmethod
    def bounds(c, ng):
        """Row ranges of the ng groups of a c-row chunk."""
        e = [round(g * c / ng) for g in range(ng + 1)]
        return list(zip(e[:-1], e[1:]))

    def _row_index(self, c, ng=1):
        """R sampled rows: R // ng evenly spaced rows inside each group's range (first and last included)."""
        t = self._rows.get((c, ng))
        if t is None:
            if len(self._rows) > 4096:
                self._rows.clear()
            r = self.R // ng
            t = self._rows[(c, ng)] = torch.cat([torch.linspace(a, b - 1, r).round().long()
                                                 for a, b in self.bounds(c, ng)]).to(self.device)
        return t

    def select(self, q, k_cache, pages, ctx_len, sm_scale, k_scale, tau=None, rho=None, ng=None, v_cache=None):
        """Block selection for the chunk rows q [c, HQ, D] at context ctx_len -> (sel [ng, H, k] int32, k, p_loc, cov).
        rho: a fixed keep fraction (overrides TAU / RHO_MIN / RHO_MAX); ng: row groups (default GROUPS).
        v_cache given (Delta): the same pass also computes the sampled rows' exact far-context attention
        (self.far = (o [R, HQ, D] fp32 with V unscaled, lse [HQ, R]))."""
        c = q.shape[0]
        H = k_cache.shape[1]
        ng = self.NG if ng is None else ng
        p_loc = (ctx_len - WINDOW) // BLK * BLK
        nb = p_loc // BLK
        nb_all = ctx_len // BLK                  # every full block; [p_loc, ctx_len) is the dense local window
        torch.index_select(q, 0, self._row_index(c, ng), out=self.qs)
        if v_cache is not None:
            if self.o_part is None:
                self.o_part = torch.empty(SPLITS * self.HQ * self.R * self.D, device=self.device)
                self.l_part = torch.empty(SPLITS * self.HQ * self.R, device=self.device)
            blse, o_far, l_far = far_dense(self.qs, k_cache, v_cache, pages, nb_all, nb, sm_scale * k_scale,
                                           self.blse, self.o_part, self.l_part)
            self.far = (o_far, l_far)
        else:
            blse = block_lse(self.qs, k_cache, pages, nb_all, sm_scale * k_scale, self.blse)
            self.far = None
        if rho is None:
            sel, k, cov = select_blocks(blse, SINK // BLK, nb_all - nb, H, tau=TAU if tau is None else tau, ng=ng)
        else:
            sel, k, cov = select_blocks(blse, SINK // BLK, nb_all - nb, H, tau=1.1, rho_min=rho, rho_max=rho, ng=ng)
            tau = 0.0
        STATS["calls"] += 1
        STATS["blocks_total"] += nb
        STATS["blocks_kept"] += k
        STATS["keys_dense"] += c * ctx_len
        STATS["keys_kept"] += c * (k * BLK + ctx_len - p_loc)
        if cov == cov:                           # adaptive mode only (fixed keep: nan, no host sync)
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
        """Exact attention of rows q [c, HQ, D] (first rows of a chunk at ctx_len): row group g (rows bounds(c, ng)[g])
        over blocks sel[g, h, :k] of each KV head h, the dense window [p_loc, ctx_len), and the chunk itself (causal).
        Writes out[:c]."""
        c = q.shape[0]
        ng = sel.shape[0]
        far = getattr(self, "far", None)
        if far is not None:
            rows = self._row_index(c, ng)
            r = self.R // ng
            o_fs = torch.zeros(self.R, self.HQ, self.D, device=q.device)
            l_fs = torch.full((self.HQ, self.R), float("-inf"), device=q.device)
        for g, (g0, g1) in enumerate(self.bounds(c, ng)):
            snap = None if far is None else (rows[g * r:(g + 1) * r] - g0, o_fs[g * r:(g + 1) * r],
                                             l_fs[:, g * r:(g + 1) * r])
            self._attend_rows(seg, q[g0:g1], g1, k_cache, v_cache, pages, ctx_len, sel[g], k, p_loc, sm_scale,
                              k_scale, v_scale, out[g0:g1], acc[g0:g1], lse_acc[:, g0:g1], seg_out[g0:g1], snap)
        if far is not None:
            self._delta(acc[:c], lse_acc, rows, o_fs, l_fs, far[0], far[1], v_scale, c, ng)
            self.far = None
        out[:c].copy_(acc[:c])
        return out

    def _delta(self, acc, lse_acc, rows, o_fs, l_fs, o_fd, l_fd, v_scale, c, ng):
        """Delta correction: at the sampled rows, dense = sparse - (sparse far part) + (dense far part) (LSE algebra;
        the chunk + local window parts are identical in both); Delta = dense - sparse is added to every row of the
        chunk from its nearest sampled row (same row group by construction), so the sampled rows become exact."""
        o_s = acc.index_select(0, rows)                                  # [R, HQ, D]
        l_s = lse_acc.index_select(1, rows)                              # [HQ, R]
        l_fd = l_fd + 0.0
        m = torch.maximum(l_s, l_fd)
        a = torch.exp(l_s - m).t().unsqueeze(-1)                         # [R, HQ, 1]
        b = torch.exp(l_fs - m).t().unsqueeze(-1)
        d = torch.exp(l_fd - m).t().unsqueeze(-1)
        o_d = (a * o_s - b * o_fs + d * (o_fd * v_scale)) / (a - b + d)
        delta = (o_d - o_s).contiguous()
        if (self.delta_mode or DELTA_MODE) == "mean":
            delta = delta.view(ng, self.R // ng, self.HQ, self.D).mean(1).contiguous()
            assign = self._group_index(c, ng)
        else:
            assign = self._assign_index(c, ng)
        _add_rows_kernel[(c,)](acc, delta, assign, N=self.HQ * self.D, num_warps=4)
        STATS["delta_calls"] += 1

    def _group_index(self, c, ng):
        t = self._assign.get(("g", c, ng))
        if t is None:
            t = torch.empty(c, dtype=torch.int32)
            for g, (a, b) in enumerate(self.bounds(c, ng)):
                t[a:b] = g
            t = self._assign[("g", c, ng)] = t.to(self.device)
        return t

    def _assign_index(self, c, ng):
        t = self._assign.get((c, ng))
        if t is None:
            if len(self._assign) > 4096:
                self._assign.clear()
            rows = self._row_index(c, ng).float()
            mids = (rows[1:] + rows[:-1]) / 2
            t = self._assign[(c, ng)] = torch.searchsorted(mids, torch.arange(c, device=rows.device).float(),
                                                           right=False).to(torch.int32)
        return t

    def _attend_rows(self, seg, q, c_end, k_cache, v_cache, pages, ctx_len, sel, k, p_loc, sm_scale, k_scale, v_scale,
                     out, acc, lse_acc, seg_out, snap=None):
        """Rows q [n, HQ, D] are rows [c_end - n, c_end) of the chunk; sel [H, k]. The selected parts run first;
        snap = (row idx, o dst, lse dst): copy those rows' (output, LSE) over the selected blocks alone (Delta)."""
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        c = q.shape[0]
        P = ctx_len
        k_buf, v_buf = seg._scratch(max(seg.S, c_end))
        cu_q = seg._cu_seqlens(c)
        segb = max(1, seg.S // BLK)
        # selected blocks first (snapshot for Delta), then the dense window and the chunk itself (causal, bottom-right
        # aligned: row i sees chunk keys [0, c_end - c + i])
        parts = [("sel", j0, min(k, j0 + segb)) for j0 in range(0, k, segb)]
        parts += [("snap", 0, 0), ("local", p_loc, P), ("chunk", P, P + c_end)]
        first = True
        for kind, a, b in parts:
            if kind == "snap":
                if snap is not None and not first:
                    idx, o_dst, l_dst = snap
                    o_dst.copy_(acc.index_select(0, idx))
                    l_dst.copy_(lse_acc.index_select(1, idx))
                continue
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

    def run_rows(self, seg, q, k_cache, v_cache, pages, ctx_len, sm_scale, k_scale, v_scale, out, acc, lse_acc,
                 seg_out, tau=None, rho=None, ng=None, delta=None):
        """q [c, HQ, D]: the FIRST c rows of a chunk that starts at ctx_len (keys [0, ctx_len + c) causal).
        acc/lse_acc/seg_out: fp32 [c, HQ, D], fp32 [HQ, c] (may be a column slice), bf16 [c, HQ, D]."""
        use_delta = DELTA if delta is None else bool(delta)
        self.delta_mode = delta if isinstance(delta, str) else None
        sel, k, p_loc, cov = self.select(q, k_cache, pages, ctx_len, sm_scale, k_scale, tau=tau, rho=rho, ng=ng,
                                         v_cache=v_cache if use_delta else None)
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

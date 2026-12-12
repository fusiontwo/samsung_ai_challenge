"""Start-up coverage of the kernels vLLM's own warm-up misses (flag HERMES_KERNEL_WARM=1, default off).

Why (MEASURED, A100 80GB PCIe, 2026-12-11): every server compiled kernels inside requests: `_merge_kernel` and
`kernel_unified_attention` in the first long chunks (the first two chunks of a server took 0.99 s instead of 0.55 s),
`_fused_gdn_gated_rms_norm_kernel` in a later mixed step (token counts of 217-432 use a variant of their own on 108 SMs),
and with native MTP `reduce_segments` while two short answers were decoding: one 0.95 s stall, two requests over the
TPOT limit (w03s-mtp2full16). Triton compiles per argument class, so one call per class at start is enough.

All inputs are synthetic and temporary; nothing is written to the KV pool. The agreement check of the segmented prefill
attention against the stock kernel (two serving calls until now) runs here too, on the same GPU and kernels."""
from __future__ import annotations

import copy
import time


def _gdn_norm(device, log) -> int:
    import torch
    from vllm.models.qwen3_5.nvidia.ops import fused_gdn_gated_norm as g
    HV, V = 32, 128             # Qwen3.5-9B linear-attention heads
    n, seen = 0, set()
    w = torch.ones(V, device=device, dtype=torch.bfloat16)
    for m in (1, 200, 300, 400, 1000, 4096):
        r = g.calc_rows_per_block(m, device)
        if r in seen:
            continue
        seen.add(r)
        x = torch.zeros(m, HV * V, device=device, dtype=torch.bfloat16)
        z = torch.zeros(m, 2 * HV * V, device=device, dtype=torch.bfloat16)[:, HV * V:]
        g.fused_gdn_gated_rms_norm(x, z, w, x, 1e-6, HV, V, True, "silu")
        n += 1
    return n


def _kv(im, page: int, length: int, device):
    """A synthetic int8 per-token-head KV of `length` tokens in shuffled blocks, on a copy of a real attention impl."""
    import torch
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash_per_token_head_quant
    im = copy.copy(im)
    im._k_scale_cache = im._v_scale_cache = None
    H, D = im.num_kv_heads, im.head_size
    npg = -(-length // page) + 1
    kv = torch.zeros(npg, H, page, 2 * (D + 4), device=device, dtype=torch.int8)
    kc, vc = im._pth_key_value_caches(kv)
    g = torch.Generator(device=device).manual_seed(0)
    bt = torch.randperm(npg, device=device, generator=g).to(torch.int32)[None]
    for a in range(0, length, 4096):
        pos = torch.arange(a, min(a + 4096, length), device=device)
        slots = bt[0, pos // page].long() * page + pos % page
        k, v = (torch.randn(len(pos), H, D, device=device, dtype=torch.bfloat16, generator=g) for _ in range(2))
        triton_reshape_and_cache_flash_per_token_head_quant(k * 2, v, kc, vc, im._k_scale_cache, im._v_scale_cache,
                                                            slots, kv_quant_mode=im._kv_quant_mode)
    return im, kc, vc, bt, g


def _attention(shared, im, page: int, hq: int, d: int, max_rel: float, device, log) -> float:
    import torch
    from vllm.v1.attention.backends import triton_attn as ta
    seg, dec = shared["seg"], shared.get("dec")
    ctx = -(-(seg.S + 1) // page) * page        # two context segments: the merge kernel's first and later variants
    chunk = min(seg.max_chunk, 7 * page)
    im, kc, vc, bt, g = _kv(im, page, ctx + chunk, device)
    ksc, vsc = im._k_scale_cache, im._v_scale_cache
    kcp, vcp = kc.permute(0, 2, 1, 3)[..., :d], vc.permute(0, 2, 1, 3)[..., :d]
    worst = 0.0
    for c in (chunk, 1001, 70, 2):              # full chunk, odd suffixes (packed and not), the LL-DCE row count
        q = torch.randn(c, hq, d, device=device, dtype=torch.bfloat16, generator=g)
        out, ref = torch.empty_like(q), torch.empty_like(q)
        m = min(c, seg.QC)
        acc, lse, so = shared["acc"], shared["lse"], shared["seg_out"]      # None: transient scratch (rc11-workspace)
        seg.run_one(q, kcp, vcp, bt[0], ctx, c, im.scale, ksc, vsc, out, acc=None if acc is None else acc[:m],
                    lse_acc=None if lse is None else lse[:, :m], seg_out=None if so is None else so[:m])
        sl = torch.tensor([ctx + c], device=device, dtype=torch.int32)
        ta.unified_attention(q=q, k=kc, v=vc, out=ref, cu_seqlens_q=torch.tensor([0, c], device=device, dtype=torch.int32),
                             max_seqlen_q=c, seqused_k=sl, max_seqlen_k=ctx + c, softmax_scale=im.scale, causal=True,
                             alibi_slopes=None, window_size=(-1, -1), block_table=bt, softcap=0, q_descale=None,
                             k_descale=None, v_descale=None, kv_quant_mode=im._kv_quant_mode, k_scale_cache=ksc,
                             v_scale_cache=vsc)
        # relative L2 in fp32 over row blocks: no full-size fp32 copies (this peak counts in the KV pool's reserve)
        num = den = 0.0
        for r0 in range(0, c, 1024):
            o_, r_ = out[r0:r0 + 1024].float(), ref[r0:r0 + 1024].float()
            num += float((o_ - r_).pow(2).sum())
            den += float(r_.pow(2).sum())
        rel = (num ** 0.5) / max(den ** 0.5, 1e-6)
        worst = max(worst, rel)
        if not rel < max_rel:
            return worst
    if dec is not None:
        seen, dq = set(), 1 + shared.get("spec_k", 0)
        for n in range(1, dec.max_seqs + 1):
            share_rows = n if dec.share_prefix and 1 < n <= 16 // (dec.HQ // dec.HKV) else 0
            shape = (dec.splits(n), share_rows)
            if shape in seen:
                continue
            seen.add(shape)
            sl = torch.full((n,), min(ctx, 5 * page), device=device, dtype=torch.int32)
            q = torch.randn(n * dq, hq, d, device=device, dtype=torch.bfloat16, generator=g)
            # block-table widths: Triton compiles a stride that is a multiple of 16 apart from any other (pool / draft ring)
            for width in (16, 5):
                b = bt[:, torch.arange(width, device=device) % bt.shape[1]].expand(n, -1).contiguous()
                dec(q[:n], kc, vc, ksc, vsc, b, sl, torch.empty_like(q[:n]), im.scale, n)
                for qt in range(2, min(dq, dec.max_qt) + 1):
                    dec.mq(q[:n * qt], kc, vc, ksc, vsc, b, sl, torch.empty_like(q[:n * qt]), im.scale, n, qt)
    return worst


def run(shared, impl, page: int, hq: int, d: int, max_rel: float, device, log) -> bool:
    """True: every kernel warmed and the segmented attention agrees with the stock kernel on this GPU."""
    import torch
    t0 = time.perf_counter()
    with torch.inference_mode():
        n = _gdn_norm(device, log)
        rel = _attention(shared, impl, page, hq, d, max_rel, device, log)
        torch.cuda.synchronize(device)
    torch.cuda.empty_cache()
    ok = rel < max_rel
    log("kernel_warm: %s in %.1f s (%d norm variants, segmented vs stock attention rel_l2 %.2e)"
        % ("done" if ok else "FAILED", time.perf_counter() - t0, n, rel))
    return ok

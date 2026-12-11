"""Experimental full causal attention directly over per-token-head INT8 pages."""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["query_count", "key_count"])
def _fused_prefill(
    query, key, value, key_scale, value_scale, pages, output, query_count, key_count,
    q_stride, q_head_stride, k_stride, k_head_stride, k_slot_stride,
    v_stride, v_head_stride, v_slot_stride, ks_stride, ks_slot_stride, ks_head_stride,
    vs_stride, vs_slot_stride, vs_head_stride, o_stride, o_head_stride,
    scale_log2: tl.constexpr, page_size: tl.constexpr, grouped_heads: tl.constexpr,
    dim: tl.constexpr, tile_q: tl.constexpr, tile_k: tl.constexpr,
):
    query_head = tl.program_id(1)
    kv_head = query_head // grouped_heads
    query_block = tl.program_id(0)
    query_rows = query_block * tile_q + tl.arange(0, tile_q)
    positions = key_count - query_count + query_rows
    features = tl.arange(0, dim)
    q_offset = query_rows[:, None] * q_stride + query_head * q_head_stride + features[None, :]
    q = tl.load(query + q_offset, query_rows[:, None] < query_count, 0)
    mx = tl.full((tile_q,), -float("inf"), tl.float32)
    mass = tl.full((tile_q,), 0.0, tl.float32)
    accumulator = tl.full((tile_q, dim), 0.0, tl.float32)
    visible = tl.minimum(key_count, key_count - query_count + (query_block + 1) * tile_q)
    for start in range(0, visible, tile_k):
        tokens = start + tl.arange(0, tile_k)
        live = tokens < visible
        page = tl.load(pages + tokens // page_size, live, 0).to(tl.int64)
        slot = tokens % page_size
        ko = page * k_stride + kv_head * k_head_stride + slot * k_slot_stride
        vo = page * v_stride + kv_head * v_head_stride + slot * v_slot_stride
        ks = tl.load(key_scale + page * ks_stride + slot * ks_slot_stride + kv_head * ks_head_stride, live, 0)
        vs = tl.load(value_scale + page * vs_stride + slot * vs_slot_stride + kv_head * vs_head_stride, live, 0)
        k = tl.load(key + ko[:, None] + features[None, :], live[:, None], 0)
        v = tl.load(value + vo[:, None] + features[None, :], live[:, None], 0)
        # Match the existing INT8 scale application and BF16 materialization.
        k = (k.to(tl.float32) * ks[:, None]).to(tl.bfloat16)
        v = (v.to(tl.float32) * vs[:, None]).to(tl.bfloat16)
        score = tl.dot(q, tl.trans(k)) * scale_log2
        score = tl.where(live[None, :] & (tokens[None, :] <= positions[:, None]), score, -float("inf"))
        max_new = tl.maximum(mx, tl.max(score, axis=1))
        decay = tl.exp2(mx - max_new)
        p = tl.exp2(score - max_new[:, None])
        mass = mass * decay + tl.sum(p, axis=1)
        accumulator = tl.dot(p.to(tl.bfloat16), v, accumulator * decay[:, None])
        mx = max_new
    o_offset = query_rows[:, None] * o_stride + query_head * o_head_stride + features[None, :]
    tl.store(output + o_offset, accumulator / mass[:, None], query_rows[:, None] < query_count)


def fused_prefill(query, key, value, key_scale, value_scale, pages, out, key_count, *,
                  tile_q=32, tile_k=64, warps=4):
    """Compute the bottom-right causal rows, including a final-layer row subset.

    The computation uses every visible key. Its online reduction and BF16
    probabilities can round differently from the independently merged FA2 segments.
    Inputs use the resident I-14 page and scale layouts.
    """
    query_count, heads, dim = query.shape
    _, kv_heads, page_size, _ = key.shape
    _fused_prefill[(triton.cdiv(query_count, tile_q), heads)](
        query, key, value, key_scale, value_scale, pages, out, query_count, key_count,
        *query.stride()[:2], *key.stride()[:3], *value.stride()[:3],
        *key_scale.stride(), *value_scale.stride(), *out.stride()[:2],
        dim ** -0.5 * 1.4426950408889634, page_size, heads // kv_heads, dim, tile_q, tile_k,
        num_warps=warps, num_stages=1,
    )
    return out

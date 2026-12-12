"""HX-PV2 hd256 attention: bit identity against unmodified FA2 2.7.4 with the same tile, and accuracy against fp32.

Needs a CUDA GPU and the FA2 / CUTLASS headers (HX_FA2_SRC / HX_CUTLASS_INC, see hermes.kernels.hx_attn). The tile is
HX_TEST_TILE ("small" fits every GPU with >= 70 KB smem per block; "a100" needs 145 KB, i.e. SM80 / SM90).
HX_ATTN_SO: test a prebuilt extension instead of building one.
"""
from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from hermes.kernels import hx_attn  # noqa: E402

TILE = os.environ.get("HX_TEST_TILE", "small")


@pytest.fixture(scope="module")
def mod():
    so = os.environ.get("HX_ATTN_SO")
    if not so and os.environ.get("HX_TEST_BUILD") != "1":
        pytest.skip("set HX_ATTN_SO (prebuilt extension) or HX_TEST_BUILD=1 (nvcc build)")
    try:
        return hx_attn.load_so(so) if so else hx_attn.build(TILE)
    except FileNotFoundError as e:
        pytest.skip(str(e))


def _case(seqs, h=16, hk=4, seed=0):
    """seqs: list of (q_len, k_len); queries are the last q_len positions of each sequence (chunked prefill)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    tq, tk = sum(q for q, _ in seqs), sum(k for _, k in seqs)
    q = torch.randn(tq, h, 256, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.randn(tk, hk, 256, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(tk, hk, 256, device="cuda", dtype=torch.bfloat16, generator=g)
    cu_q = torch.tensor([0] + list(torch.tensor([s[0] for s in seqs]).cumsum(0)), dtype=torch.int32, device="cuda")
    cu_k = torch.tensor([0] + list(torch.tensor([s[1] for s in seqs]).cumsum(0)), dtype=torch.int32, device="cuda")
    return q, k, v, cu_q, cu_k, max(s[0] for s in seqs), max(s[1] for s in seqs)


def _ref_fp32(q, k, v, seqs, scale, causal):
    outs, lses = [], []
    oq = ok = 0
    h, hk = q.shape[1], k.shape[1]
    for lq, lk in seqs:
        qi = q[oq:oq + lq].float().transpose(0, 1)                       # h, lq, d
        ki = k[ok:ok + lk].float().repeat_interleave(h // hk, 1).transpose(0, 1)
        vi = v[ok:ok + lk].float().repeat_interleave(h // hk, 1).transpose(0, 1)
        s = (qi @ ki.transpose(1, 2)) * scale
        if causal:
            pos_q = torch.arange(lk - lq, lk, device=q.device)[:, None]
            s = s.masked_fill(torch.arange(lk, device=q.device)[None, :] > pos_q, float("-inf"))
        lses.append(torch.logsumexp(s, -1))
        outs.append((torch.softmax(s, -1) @ vi).transpose(0, 1))
        oq += lq
        ok += lk
    return torch.cat(outs), torch.cat(lses, 1)


SHAPES = {
    "single_even": [(256, 256)],
    "single_ragged": [(197, 1013)],
    "chunk_with_prefix": [(300, 2100)],
    "varlen_mix": [(64, 64), (1, 777), (130, 130), (95, 4000), (17, 33)],
    "q_longer_tail": [(513, 513), (31, 4097)],
}


@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("name", list(SHAPES))
def test_bit_identical_to_fa2_same_tile(mod, name, causal):
    seqs = SHAPES[name]
    q, k, v, cu_q, cu_k, mq, mk = _case(seqs, seed=hash(name) % 1000)
    scale = 256 ** -0.5
    o_hx, l_hx = hx_attn.attention(mod, q, k, v, cu_q, cu_k, mq, mk, scale, causal, reference=False)
    o_fa, l_fa = hx_attn.attention(mod, q, k, v, cu_q, cu_k, mq, mk, scale, causal, reference=True)
    torch.cuda.synchronize()
    assert torch.equal(o_hx.view(torch.int16), o_fa.view(torch.int16)), \
        f"out differs: max |d| {(o_hx.float() - o_fa.float()).abs().max().item()}"
    assert torch.equal(l_hx.view(torch.int32), l_fa.view(torch.int32)), \
        f"lse differs: max |d| {(l_hx - l_fa).abs().max().item()}"


@pytest.mark.parametrize("causal", [False, True])
def test_matches_fp32_reference(mod, causal):
    seqs = SHAPES["varlen_mix"]
    q, k, v, cu_q, cu_k, mq, mk = _case(seqs, seed=7)
    scale = 256 ** -0.5
    o_hx, l_hx = hx_attn.attention(mod, q, k, v, cu_q, cu_k, mq, mk, scale, causal)
    o_ref, l_ref = _ref_fp32(q, k, v, seqs, scale, causal)
    assert (o_hx.float() - o_ref).abs().max().item() < 2e-2
    assert (l_hx - l_ref).abs().max().item() < 1e-3


def test_repeatable(mod):
    q, k, v, cu_q, cu_k, mq, mk = _case(SHAPES["chunk_with_prefix"], seed=3)
    a = hx_attn.attention(mod, q, k, v, cu_q, cu_k, mq, mk, 0.0625, True)[0]
    b = hx_attn.attention(mod, q, k, v, cu_q, cu_k, mq, mk, 0.0625, True)[0]
    assert torch.equal(a, b)

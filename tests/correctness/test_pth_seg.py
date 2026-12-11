"""I-14 on the GPU: SEG-FA2 over a vLLM int8_per_token_head cache == vLLM's Triton unified kernel (same int8 values
and per-token-head scales). Runs inside the vLLM image with a GPU (a few hundred MiB)."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from vllm.v1.attention.backends.triton_attn import TritonAttentionImpl  # noqa: E402
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (  # noqa: E402
    triton_reshape_and_cache_flash_per_token_head_quant)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention  # noqa: E402
from vllm.v1.kv_cache_interface import KVQuantMode  # noqa: E402

from hermes.kernels.seg_fa2 import SegFA2, gather_dequant, merge_into  # noqa: E402

HQ, H, D, PAGE = 16, 4, 256, 32


def _impl():
    im = object.__new__(TritonAttentionImpl)
    im._k_scale_cache = im._v_scale_cache = None
    im._set_kv_ptr_range = False
    im._kv_quant_mode = KVQuantMode.INT8_PER_TOKEN_HEAD
    im.fp8_dtype = torch.float8_e4m3fn
    return im


@pytest.mark.parametrize("ctx,chunk", [(0, 300), (700, 257), (3000, 64)])
def test_seg_fa2_on_int8_per_token_head_matches_unified(ctx, chunk):
    torch.manual_seed(0)
    dev = torch.device("cuda")
    L = ctx + chunk
    npg = (L + PAGE - 1) // PAGE + 3
    kv = torch.zeros(npg, H, PAGE, 2 * (D + 4), device=dev, dtype=torch.int8)     # [K|ks|V|vs] per (head, slot)
    im = _impl()
    kc, vc = im._pth_key_value_caches(kv)                                        # [B, N, H, D+4]
    ksc, vsc = im._k_scale_cache, im._v_scale_cache
    perm = torch.randperm(npg, device=dev)[: (L + PAGE - 1) // PAGE].to(torch.int32)
    slots = (perm[torch.arange(L, device=dev) // PAGE].long() * PAGE + torch.arange(L, device=dev) % PAGE)
    k = torch.randn(L, H, D, device=dev, dtype=torch.bfloat16) * torch.rand(L, H, 1, device=dev, dtype=torch.bfloat16) * 4
    v = torch.randn(L, H, D, device=dev, dtype=torch.bfloat16)
    triton_reshape_and_cache_flash_per_token_head_quant(k, v, kc, vc, ksc, vsc, slots, kv_quant_mode=im._kv_quant_mode)

    # gather == int8 * scale
    buf = torch.empty(L, H, D, device=dev, dtype=torch.bfloat16)
    g = gather_dequant(kc.permute(0, 2, 1, 3)[..., :D], perm, 0, L, ksc, buf)
    ref = (kc.reshape(-1, H, D + 4)[slots][..., :D].float() * ksc.reshape(-1, H)[slots][..., None]).to(torch.bfloat16)
    assert torch.equal(g, ref)
    assert (g.float() - k.float()).abs().max() < 0.05 * k.float().abs().max()

    q = torch.randn(chunk, HQ, D, device=dev, dtype=torch.bfloat16)
    scale = D ** -0.5
    out_ref = torch.empty_like(q)
    nseg = 16
    unified_attention(q=q, k=kc, v=vc, out=out_ref, cu_seqlens_q=torch.tensor([0, chunk], device=dev, dtype=torch.int32),
                      max_seqlen_q=chunk, seqused_k=torch.tensor([L], device=dev, dtype=torch.int32), max_seqlen_k=L,
                      softmax_scale=scale, causal=True, alibi_slopes=None, window_size=(-1, -1),
                      block_table=perm[None, :], softcap=0, q_descale=None, k_descale=None, v_descale=None,
                      seq_threshold_3D=0, num_par_softmax_segments=nseg,
                      softmax_segm_output=torch.empty(chunk, HQ, nseg, D, device=dev, dtype=torch.float32),
                      softmax_segm_max=torch.empty(chunk, HQ, nseg, device=dev, dtype=torch.float32),
                      softmax_segm_expsum=torch.empty(chunk, HQ, nseg, device=dev, dtype=torch.float32),
                      kv_quant_mode=im._kv_quant_mode, k_scale_cache=ksc, v_scale_cache=vsc)
    seg = SegFA2(H, D, seg_tokens=512, max_chunk=1024, device=dev, q_chunk=1024)
    out = torch.empty_like(q)
    seg.run_one(q, kc.permute(0, 2, 1, 3)[..., :D], vc.permute(0, 2, 1, 3)[..., :D], perm, ctx, chunk, scale, ksc,
                vsc, out)
    rel = ((out.float() - out_ref.float()).norm() / out_ref.float().norm()).item()
    assert rel < 0.01, rel
    # LL-DCE (last layer): only the last 2 rows computed -> bit-identical to the same rows of the full call
    out2 = torch.zeros(2, HQ, D, device=dev, dtype=torch.bfloat16)
    seg.run_one(q[-2:], kc.permute(0, 2, 1, 3)[..., :D], vc.permute(0, 2, 1, 3)[..., :D], perm, ctx, chunk, scale, ksc,
                vsc, out2)
    assert torch.equal(out2, out[-2:])


def test_merge_reads_old_lse_across_all_warps():
    rows = 2048
    shape = (rows, HQ, D)
    acc = torch.empty(shape, device="cuda", dtype=torch.float32)
    segment = torch.full(shape, 3, device="cuda", dtype=torch.bfloat16)
    current_lse = torch.empty(HQ, rows, device="cuda", dtype=torch.float32)
    segment_lse = torch.zeros_like(current_lse)
    expected_lse = torch.log(torch.full_like(current_lse, 2))
    for _ in range(4):
        acc.fill_(1)
        current_lse.zero_()
        merge_into(acc, current_lse, segment, segment_lse, False)
        assert torch.all(acc == 2)
        torch.testing.assert_close(current_lse, expected_lse)

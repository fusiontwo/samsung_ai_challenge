"""Split-KV int8 per-token-head decode (hermes.kernels.pth_decode) == vLLM's Triton unified kernel (GPU)."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (  # noqa: E402
    triton_reshape_and_cache_flash_per_token_head_quant)
from vllm.v1.attention.ops.triton_unified_attention import unified_attention  # noqa: E402

from hermes.kernels.pth_decode import PthDecode  # noqa: E402
from test_pth_seg import HQ, H, D, _impl  # noqa: E402


def _setup(lens, page=64, seed=0):
    torch.manual_seed(seed)
    dev = torch.device("cuda")
    npp = [(L + page - 1) // page for L in lens]
    npg = sum(npp) + 2
    kv = torch.zeros(npg, H, page, 2 * (D + 4), device=dev, dtype=torch.int8)
    im = _impl()
    kc, vc = im._pth_key_value_caches(kv)
    perm = torch.randperm(npg, device=dev).to(torch.int32)
    bt = torch.zeros(len(lens), max(npp), device=dev, dtype=torch.int32)
    o = 0
    for i, n in enumerate(npp):
        bt[i, :n] = perm[o:o + n]
        o += n
    for i, L in enumerate(lens):
        pos = torch.arange(L, device=dev)
        slots = bt[i, pos // page].long() * page + pos % page
        k = torch.randn(L, H, D, device=dev, dtype=torch.bfloat16) * 2
        v = torch.randn(L, H, D, device=dev, dtype=torch.bfloat16)
        triton_reshape_and_cache_flash_per_token_head_quant(k, v, kc, vc, im._k_scale_cache, im._v_scale_cache,
                                                            slots, kv_quant_mode=im._kv_quant_mode)
    q = torch.randn(len(lens), HQ, D, device=dev, dtype=torch.bfloat16)
    sl = torch.tensor(lens, device=dev, dtype=torch.int32)
    return im, kc, vc, bt, sl, q


def _ref(im, kc, vc, bt, sl, q):
    n = q.shape[0]
    out = torch.empty_like(q)
    nseg = 16
    unified_attention(q=q, k=kc, v=vc, out=out, cu_seqlens_q=torch.arange(n + 1, device=q.device, dtype=torch.int32),
                      max_seqlen_q=1, seqused_k=sl, max_seqlen_k=int(sl.max()), softmax_scale=D ** -0.5, causal=True,
                      alibi_slopes=None, window_size=(-1, -1), block_table=bt, softcap=0, q_descale=None,
                      k_descale=None, v_descale=None, seq_threshold_3D=32, num_par_softmax_segments=nseg,
                      softmax_segm_output=torch.empty(max(n, 8), HQ, nseg, D, device=q.device, dtype=torch.float32),
                      softmax_segm_max=torch.empty(max(n, 8), HQ, nseg, device=q.device, dtype=torch.float32),
                      softmax_segm_expsum=torch.empty(max(n, 8), HQ, nseg, device=q.device, dtype=torch.float32),
                      kv_quant_mode=im._kv_quant_mode, k_scale_cache=im._k_scale_cache, v_scale_cache=im._v_scale_cache)
    return out


@pytest.mark.parametrize("lens", [[1], [37, 5000], [3000, 64, 129, 70000]])
def test_pth_decode_matches_unified(lens):
    im, kc, vc, bt, sl, q = _setup(lens)
    ref = _ref(im, kc, vc, bt, sl, q)
    dec = PthDecode(max_seqs=8, device=q.device)
    out = torch.empty_like(q)
    dec(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, len(lens))
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 0.01, rel


def test_pth_decode_cuda_graph_replay_with_padding():
    """Captured once, replayed after the sequence lengths change; padded rows (seq_len 0) stay finite."""
    lens = [5000, 900, 3000]
    im, kc, vc, bt, sl, q = _setup(lens)
    n = 4                                                       # graph batch size: one padded row
    q4 = torch.cat([q, torch.randn(1, HQ, D, device=q.device, dtype=q.dtype)])
    bt4 = torch.cat([bt, torch.zeros_like(bt[:1])])
    sl4 = torch.zeros(n, device=q.device, dtype=torch.int32)
    out = torch.empty_like(q4)
    dec = PthDecode(max_seqs=8, device=q.device)
    sl4[:3] = sl
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        dec(q4, kc, vc, im._k_scale_cache, im._v_scale_cache, bt4, sl4, out, D ** -0.5, n)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dec(q4, kc, vc, im._k_scale_cache, im._v_scale_cache, bt4, sl4, out, D ** -0.5, n)
    for new in ([5000, 900, 3000], [4000, 17, 2999]):
        sl4[:3] = torch.tensor(new, device=q.device, dtype=torch.int32)
        g.replay()
        torch.cuda.synchronize()
        ref = _ref(im, kc, vc, bt, sl4[:3].clone(), q)
        rel = ((out[:3].float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel < 0.01, (new, rel)
        assert torch.isfinite(out[3].float()).all() and out[3].abs().max().item() == 0


@pytest.mark.parametrize("page", [64, 1088])
@pytest.mark.parametrize("variant", [(True, False), (False, True), (True, True)])
def test_pth_decode_variants_match_unified(page, variant):
    """Structural variants (one block-table read per tile; K and V loads issued together) and more splits."""
    lens = [3000, 64, 129, 70000]
    im, kc, vc, bt, sl, q = _setup(lens, page=page)
    ref = _ref(im, kc, vc, bt, sl, q)
    for tile, warps, stages, waves, ms in ((64, 4, 2, 32, 512), (32, 4, 3, 16, 256)):
        dec = PthDecode(max_seqs=8, device=q.device, tile=tile, warps=warps, stages=stages, waves=waves,
                        max_splits=ms, page_scalar=variant[0], early_v=variant[1])
        out = torch.empty_like(q)
        dec(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, len(lens))
        rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel < 0.01, (tile, warps, stages, waves, ms, rel)

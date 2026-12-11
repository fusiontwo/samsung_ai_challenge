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
def test_pth_decode_shared_prefix_replay_rechecks_physical_pages(page):
    lens = [9216, 9237, 9120, 0]
    im, kc, vc, private, sl, q = _setup(lens, page=page)
    bt = private.clone()
    baseline = PthDecode(max_seqs=4, device=q.device, page_scalar=True)
    shared = PthDecode(max_seqs=4, device=q.device, page_scalar=True, share_prefix=True)
    ref, out = torch.empty_like(q), torch.empty_like(q)

    def run(impl, dest):
        return impl(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, dest, D ** -0.5, len(lens))

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run(shared, out)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(shared, out)

    prefix_pages = 4096 // page
    for participants in ((), (1, 2), (2,), (1,)):
        bt.copy_(private)
        for i in participants:
            bt[i, :prefix_pages] = private[0, :prefix_pages]
        run(baseline, ref)
        graph.replay()
        torch.testing.assert_close(out, ref, rtol=0, atol=0)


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


def _ref_mq(im, kc, vc, bt, sl, q, qt):
    """vLLM's unified kernel on rows of qt query tokens (causal): the path speculative rows take without the flag."""
    n = sl.shape[0]
    out = torch.empty_like(q)
    nseg = 16
    unified_attention(q=q, k=kc, v=vc, out=out,
                      cu_seqlens_q=torch.arange(0, (n + 1) * qt, qt, device=q.device, dtype=torch.int32),
                      max_seqlen_q=qt, seqused_k=sl, max_seqlen_k=int(sl.max()), softmax_scale=D ** -0.5, causal=True,
                      alibi_slopes=None, window_size=(-1, -1), block_table=bt, softcap=0, q_descale=None,
                      k_descale=None, v_descale=None, seq_threshold_3D=32, num_par_softmax_segments=nseg,
                      softmax_segm_output=torch.empty(max(n, 8), HQ, nseg, D, device=q.device, dtype=torch.float32),
                      softmax_segm_max=torch.empty(max(n, 8), HQ, nseg, device=q.device, dtype=torch.float32),
                      softmax_segm_expsum=torch.empty(max(n, 8), HQ, nseg, device=q.device, dtype=torch.float32),
                      kv_quant_mode=im._kv_quant_mode, k_scale_cache=im._k_scale_cache, v_scale_cache=im._v_scale_cache)
    return out


def _pseudo(dec, im, kc, vc, bt, sl, q, qt):
    """The single-token kernel on qt pseudo-rows per row (HERMES_PTH_DEC_SPEC=1)."""
    from hermes.engine.pth_seg_patch import spec_pseudo_rows
    n = sl.shape[0]
    row = torch.arange(n, device=q.device).repeat_interleave(qt)
    off = torch.arange(qt - 1, -1, -1, device=q.device, dtype=sl.dtype).repeat(n)
    pbt, plen = spec_pseudo_rows(sl, bt, row, off, n, qt)
    out = torch.empty_like(q)
    dec(q, kc, vc, im._k_scale_cache, im._v_scale_cache, pbt, plen, out, D ** -0.5, n * qt)
    return out


@pytest.mark.parametrize("qt", [2, 3, 4])
@pytest.mark.parametrize("lens", [[4], [37, 5000], [3000, 64, 129, 70000], [65, 128, 4160]])
def test_pth_decode_mq_matches_unified_and_pseudo_rows(lens, qt):
    """Rows of qt query tokens (speculative decoding): the multi-query kernel == vLLM's unified kernel on the same
    rows == the single-token kernel on pseudo-rows. Lengths include rows whose last tile holds fewer tokens than qt
    (65, 129: the older tokens of the row see nothing of that tile) and a row as short as its query tokens."""
    im, kc, vc, bt, sl, _ = _setup(lens)
    n = len(lens)
    torch.manual_seed(7)
    q = torch.randn(n * qt, HQ, D, device=sl.device, dtype=torch.bfloat16)
    ref = _ref_mq(im, kc, vc, bt, sl, q, qt)
    dec = PthDecode(max_seqs=16, device=q.device, max_qt=4)
    out = torch.empty_like(q)
    dec.mq(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, n, qt)
    assert torch.isfinite(out.float()).all()
    rel = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 0.01, ("mq vs unified", rel)
    ps = _pseudo(dec, im, kc, vc, bt, sl, q, qt)
    rel = ((ps.float() - ref.float()).norm() / ref.float().norm()).item()
    assert rel < 0.01, ("pseudo-rows vs unified", rel)
    # per token, not only in aggregate (a wrong visible length of one token would hide in a norm over long rows)
    per = ((out.float() - ref.float()).flatten(1).norm(dim=1) / ref.float().flatten(1).norm(dim=1)).max().item()
    assert per < 0.02, ("mq vs unified, worst token", per)


def test_pth_decode_mq_cuda_graph_replay():
    """Captured once, replayed with other lengths and a padded row (seq_len 0): finite, zero for the padded row."""
    qt, lens = 3, [5000, 900, 3000]
    im, kc, vc, bt, sl, _ = _setup(lens)
    n = 4
    torch.manual_seed(9)
    q = torch.randn(n * qt, HQ, D, device=sl.device, dtype=torch.bfloat16)
    bt4 = torch.cat([bt, torch.zeros_like(bt[:1])])
    sl4 = torch.zeros(n, device=q.device, dtype=torch.int32)
    sl4[:3] = sl
    out = torch.empty_like(q)
    dec = PthDecode(max_seqs=8, device=q.device, max_qt=4)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        dec.mq(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt4, sl4, out, D ** -0.5, n, qt)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        dec.mq(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt4, sl4, out, D ** -0.5, n, qt)
    for new in ([5000, 900, 3000], [4000, 17, 2999]):
        sl4[:3] = torch.tensor(new, device=q.device, dtype=torch.int32)
        g.replay()
        torch.cuda.synchronize()
        ref = _ref_mq(im, kc, vc, bt, sl4[:3].clone(), q[: 3 * qt], qt)
        rel = ((out[: 3 * qt].float() - ref.float()).norm() / ref.float().norm()).item()
        assert rel < 0.01, (new, rel)
        pad = out[3 * qt:].float()
        assert torch.isfinite(pad).all() and pad.abs().max().item() == 0

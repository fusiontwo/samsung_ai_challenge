"""pth_decode CONV=1 (int8 -> bf16 by byte permutes + packed FMA) is bit-identical to CONV=0 (GPU).

The conversion itself is checked on all 256 int8 values; the kernels (single-token and multi-query rows) are checked
output for output (torch.equal, not a tolerance) on paged int8 caches written by vLLM's own quantizing cache writer.
"""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

import triton  # noqa: E402
import triton.language as tl  # noqa: E402

from hermes.kernels import pth_decode as P  # noqa: E402
from test_pth_decode import D, HQ, _setup  # noqa: E402


@triton.jit
def _conv_kernel(x_ptr, y_ptr, N: tl.constexpr):
    i = tl.arange(0, N)
    tl.store(y_ptr + i, P._i8_to_bf16_exact(tl.load(x_ptr + i)))


def test_conversion_all_int8_values():
    x = torch.arange(-128, 128, device="cuda", dtype=torch.int8).repeat(4)       # every value, several lanes
    x = x[torch.randperm(x.numel(), device="cuda")].contiguous()
    y = torch.empty(x.numel(), device="cuda", dtype=torch.bfloat16)
    _conv_kernel[(1,)](x, y, N=x.numel())
    ref = x.to(torch.bfloat16)
    assert torch.equal(y.view(torch.int16), ref.view(torch.int16))


def _run(lens, conv, qt=1, page=1088, **kw):
    im, kc, vc, bt, sl, q = _setup(lens, page=page)
    n = len(lens)
    if qt > 1:
        q = q.repeat_interleave(qt, 0).contiguous()
        q = q + 0.01 * torch.randn_like(q)
    out = torch.empty_like(q)
    dec = P.PthDecode(max_seqs=n, device=q.device, tile=64, warps=4, stages=2, waves=8, max_qt=qt, conv=conv, **kw)
    if qt > 1:
        dec.mq(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, n, qt)
    else:
        dec(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, n)
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("lens", [[5000], [70001, 3333], [1, 64, 1087, 1089]])
def test_single_token_rows_bit_identical(lens):
    assert torch.equal(_run(lens, 0), _run(lens, 1))


@pytest.mark.parametrize("lens,qt", [([40000], 2), ([9000, 77], 2), ([12345, 2000], 3)])
def test_multi_query_rows_bit_identical(lens, qt):
    assert torch.equal(_run(lens, 0, qt=qt), _run(lens, 1, qt=qt))


@pytest.mark.parametrize("variant", [dict(page_scalar=True), dict(early_v=True)])
def test_variants_bit_identical(variant):
    lens = [33000, 4100]
    assert torch.equal(_run(lens, 0, **variant), _run(lens, 1, **variant))


@pytest.mark.parametrize("db", [32, 64, 128])
@pytest.mark.parametrize("lens,qt", [([70000], 2), ([125000], 1), ([90000, 3000], 2)])
def test_merge_tiled_matches_stock(db, lens, qt):
    """The head-dimension-tiled merge computes the same weighted sum with another fp32 summation tree: equal to the
    stock merge within bf16 rounding (not required to be bit-identical)."""
    im, kc, vc, bt, sl, q1 = _setup(lens, page=1088)
    n = len(lens)
    q = q1.repeat_interleave(qt, 0).contiguous() if qt > 1 else q1
    outs = []
    for m in (0, db):
        out = torch.empty_like(q)
        dec = P.PthDecode(max_seqs=n, device=q.device, tile=64, warps=4, stages=2, waves=8, max_qt=qt, merge_db=m)
        if qt > 1:
            dec.mq(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, n, qt)
        else:
            dec(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, n)
        torch.cuda.synchronize()
        outs.append(out.float())
    ref = outs[0]
    assert torch.isfinite(outs[1]).all()
    # one bf16 ulp of the largest output magnitude, everywhere
    tol = ref.abs().max().item() * 2 ** -7
    assert (outs[1] - ref).abs().max().item() <= tol

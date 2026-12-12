"""HERMES_SEG_TRANSIENT (rc11-workspace): SegFA2.run_one with per-call scratch is bit-identical to the resident
scratch path, on the real FA2 / gather / merge kernels (GPU). Covers: several context segments, query sub-chunks
(C > QC), KV packing (short suffix on a long context), no context, and LL-DCE row subsets (C < chunk_len)."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("vllm.vllm_flash_attn")

from hermes.kernels.seg_fa2 import SegFA2  # noqa: E402

H, HQ, D, PAGE = 4, 16, 256, 64


def _cache(n_tok, g):
    npg = -(-n_tok // PAGE) + 1
    k = torch.randn(npg, H, PAGE, D, device="cuda", dtype=torch.bfloat16, generator=g)
    v = torch.randn(npg, H, PAGE, D, device="cuda", dtype=torch.bfloat16, generator=g)
    pages = torch.randperm(npg, device="cuda", generator=g).to(torch.int32)
    return k, v, pages


def _run(transient, q, k, v, pages, ctx, chunk, qc, rows=None):
    seg = SegFA2(H, D, seg_tokens=512, max_chunk=2048, device="cuda", q_chunk=qc)
    seg.pack_rows = 2048
    seg.transient = transient
    C = q.shape[0]
    out = torch.full_like(q, float("nan"))
    if transient:
        acc = lse = so = None
    else:
        seg._scratch(max(seg.S, qc))
        m = min(C, qc)
        acc = torch.empty(qc, HQ, D, device="cuda", dtype=torch.float32)[:m]
        lse = torch.empty(HQ, qc, device="cuda", dtype=torch.float32)[:, :m]
        so = torch.empty(qc, HQ, D, device="cuda", dtype=torch.bfloat16)[:m]
    seg.run_one(q, k, v, pages, ctx, chunk, D ** -0.5, 1.0, 1.0, out, acc=acc, lse_acc=lse, seg_out=so)
    torch.cuda.synchronize()
    return out


@pytest.mark.parametrize("ctx,chunk,c,qc", [
    (1500, 300, 300, 512),      # three context segments + causal chunk
    (2000, 40, 40, 512),        # short suffix: KV packing
    (1200, 700, 700, 512),      # query sub-chunks (C > QC)
    (0, 400, 400, 512),         # no context: one causal call
    (1700, 600, 2, 512),        # LL-DCE: last 2 rows of the chunk
    (1700, 900, 3, 512),        # LL-DCE with sub-chunk boundaries kept
])
def test_transient_bit_identical(ctx, chunk, c, qc):
    g = torch.Generator(device="cuda").manual_seed(ctx * 7 + chunk + c)
    k, v, pages = _cache(ctx + chunk, g)
    q = torch.randn(c, HQ, D, device="cuda", dtype=torch.bfloat16, generator=g)
    a = _run(False, q, k, v, pages, ctx, chunk, qc)
    b = _run(True, q, k, v, pages, ctx, chunk, qc)
    assert not torch.isnan(a).any()
    assert torch.equal(a, b)


def test_transient_keeps_nothing_resident():
    g = torch.Generator(device="cuda").manual_seed(1)
    k, v, pages = _cache(2100, g)
    q = torch.randn(40, HQ, D, device="cuda", dtype=torch.bfloat16, generator=g)
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    seg = SegFA2(H, D, seg_tokens=512, max_chunk=2048, device="cuda", q_chunk=512)
    seg.transient = True
    out = torch.empty_like(q)
    seg.run_one(q, k, v, pages, 2000, 40, D ** -0.5, 1.0, 1.0, out)
    torch.cuda.synchronize()
    assert seg._k is None and seg._qrep is None
    assert torch.cuda.memory_allocated() - before <= out.numel() * out.element_size() + (1 << 20)

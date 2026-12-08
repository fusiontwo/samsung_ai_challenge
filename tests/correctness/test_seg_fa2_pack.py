"""SEG-FA2 KV packing for few query rows (HERMES_SEG_FA2_PACK_ROWS): exact vs the unpacked path (only the merge order
of the LSE partials differs). Needs a GPU + the vLLM image (see test_spa.py)."""
import importlib

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("vllm")

HQ, HKV, D, PAGE = 16, 4, 256, 64


def _run(monkeypatch, pack_rows, C, P, chunk_len=None, seed=0):
    monkeypatch.setenv("HERMES_SEG_FA2_PACK_ROWS", str(pack_rows))
    import hermes.kernels.seg_fa2 as m
    m = importlib.reload(m)
    seg = m.SegFA2(HKV, D, seg_tokens=16384, max_chunk=8192, device=torch.device("cuda"), q_chunk=8192)
    g = torch.Generator(device="cuda").manual_seed(seed)
    L = P + (chunk_len or C)
    npg = L // PAGE + 3
    kv = (torch.randn(npg, HKV, PAGE, 2 * D, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    k, v = kv.split(D, dim=-1)
    pages = torch.randperm(npg, device="cuda", generator=g).to(torch.int32)
    q = torch.randn(C, HQ, D, device="cuda", generator=g).to(torch.bfloat16)
    out = torch.empty_like(q)
    seg.run_one(q, k, v, pages, P, chunk_len or C, D ** -0.5, 0.9, 1.1, out)
    return out, seg


@pytest.mark.parametrize("C,P", [(64, 40_000), (256, 70_000), (1000, 50_000), (300, 5_000)])
def test_pack_equals_unpacked(monkeypatch, C, P):
    a, seg = _run(monkeypatch, 2048, C, P)
    b, _ = _run(monkeypatch, 0, C, P)
    rel = ((a.float() - b.float()).norm() / b.float().norm()).item()
    assert rel < 5e-3, rel
    if P >= 40_000 and C <= 256:          # few rows: packing must engage (C = 1000 already fills the GPU)
        assert seg._pack_factor(C, 16384) > 1


def test_pack_lldce_rows(monkeypatch):
    """C < chunk_len (LL-DCE: only the last rows of the chunk): packing stays off, bit-identical to unpacked."""
    a, _ = _run(monkeypatch, 2048, 8, 60_000, chunk_len=3000)
    b, _ = _run(monkeypatch, 0, 8, 60_000, chunk_len=3000)
    assert torch.equal(a, b)


def test_pack_then_unpacked_segment(monkeypatch):
    """Packed full segments followed by a short unpacked last segment (regression: cu_seqlens reuse)."""
    a, _ = _run(monkeypatch, 2048, 256, 70_000)
    b, _ = _run(monkeypatch, 0, 256, 70_000)
    assert ((a.float() - b.float()).norm() / b.float().norm()).item() < 5e-3

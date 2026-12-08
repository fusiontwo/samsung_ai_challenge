"""FP8 e4m3fn decode used by the Triton kernels (A100/SM80 has no native e4m3 in Triton): all 256 bit patterns."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_e4m3_decode_all_patterns():
    import triton
    import triton.language as tl
    from hermes.kernels.fp8util import load_f32

    @triton.jit
    def k(x_ptr, o_ptr, FP8_BITS: tl.constexpr):
        i = tl.arange(0, 256)
        tl.store(o_ptr + i, load_f32(x_ptr + i, FP8_BITS))

    bits = torch.arange(256, dtype=torch.int32, device="cuda").to(torch.uint8)
    out = torch.empty(256, device="cuda")
    k[(1,)](bits, out, FP8_BITS=True)
    ref = bits.view(torch.float8_e4m3fn).float()
    ok = ~torch.isnan(ref)                      # 0x7F / 0xFF are NaN in e4m3fn; never stored in a KV cache
    assert torch.equal(out[ok], ref[ok])


def test_gather_dequant_fp8_matches_torch():
    from hermes.kernels.seg_fa2 import gather_dequant
    H, PAGE, D, npg = 4, 16, 256, 6
    cache = (torch.randn(npg, H, PAGE, D, device="cuda") * 3).to(torch.float8_e4m3fn)
    pages = torch.randperm(npg, device="cuda").to(torch.int32)
    out = torch.empty(npg * PAGE, H, D, device="cuda", dtype=torch.bfloat16)
    o = gather_dequant(cache, pages, 5, 70, 0.5, out)
    tok = torch.arange(5, 75, device="cuda")
    ref = (cache[pages[tok // PAGE].long(), :, tok % PAGE].float() * 0.5).to(torch.bfloat16)
    assert torch.equal(o, ref)

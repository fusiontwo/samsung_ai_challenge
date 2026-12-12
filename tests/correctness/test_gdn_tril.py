"""GDN-TRIL-ILP: the interleaved 64x64 triangular inverse equals vLLM 0.34's stock FLA kernel bit for bit at every
launch configuration of the autotune space, on A matrices produced by FLA's own kkt kernel (GPU; needs the image's
vLLM). Shapes: Qwen3.5-9B GDN (16 k heads, 32 v heads, head dim 128), one 7,616-token chunk, a 6,530-token chunk
(partial last 64-block), and a varlen batch with short and partial sequences."""
import pytest
import torch

pytest.importorskip("vllm.third_party.flash_linear_attention.ops.solve_tril")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from vllm.third_party.flash_linear_attention.ops import solve_tril as ST                       # noqa: E402
from vllm.third_party.flash_linear_attention.ops.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd  # noqa: E402
from vllm.third_party.flash_linear_attention.ops.cumsum import chunk_local_cumsum                 # noqa: E402

from hermes.kernels import gdn_tril as G                                                          # noqa: E402


def make_A(lens, Hk=16, Hv=32, K=128, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    T = sum(lens)
    k = torch.nn.functional.normalize(torch.randn(1, T, Hk, K, device="cuda", generator=g), dim=-1).to(torch.bfloat16)
    beta = torch.rand(1, T, Hv, device="cuda", generator=g).to(torch.bfloat16)
    gate = -torch.rand(1, T, Hv, device="cuda", generator=g) * 0.2            # log decay, fp32
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    ci = ST.prepare_chunk_indices(cu, 64)
    gc = chunk_local_cumsum(gate, chunk_size=64, cu_seqlens=cu, chunk_indices=ci)
    A = chunk_scaled_dot_kkt_fwd(k=k, beta=beta, g=gc, cu_seqlens=cu, chunk_indices=ci, output_dtype=torch.float32)
    return A, cu, ci


def run(kern, A, cu, ci, w, s):
    B, T, H, BT = A.shape
    Ai = torch.zeros_like(A, dtype=torch.bfloat16)
    kern[(len(ci), B * H)](A, Ai, cu, ci, T, H=H, BT=BT, IS_VARLEN=True, DOT_PRECISION=ST.FLA_TRIL_PRECISION,
                           num_warps=w, num_stages=s) if kern is G._tril64_ilp_kernel else \
        kern[(len(ci), B * H)](A, Ai, cu, ci, T, H=H, BT=BT, USE_TMA=False, IS_VARLEN=True,
                               DOT_PRECISION=ST.FLA_TRIL_PRECISION, num_warps=w, num_stages=s)
    return Ai


STOCK = ST.merge_16x16_to_64x64_inverse_kernel.fn.fn       # heuristics -> autotune -> jit


@pytest.mark.parametrize("lens", [[7616], [6530], [3000, 70, 1, 4545]])
@pytest.mark.parametrize("w,s", [(c.num_warps, c.num_stages) for c in G.CONFIGS])
def test_bit_identical_per_config(lens, w, s):
    A, cu, ci = make_A(lens)
    ref = run(STOCK, A, cu, ci, w, s)
    out = run(G._tril64_ilp_kernel, A, cu, ci, w, s)
    assert torch.equal(ref.view(torch.int16), out.view(torch.int16))


def test_solve_tril_wrapper_matches_inverse():
    A, cu, ci = make_A([6530])
    fn = G.make_solve_tril(ST.solve_tril, ST.prepare_chunk_indices, ST.FLA_TRIL_PRECISION)
    Ai = fn(A=A, cu_seqlens=cu, chunk_indices=ci, output_dtype=torch.bfloat16)
    # (I + A_blk) @ Ai_blk = I for each 64-block of head 0 (bf16 output: loose tolerance)
    for b in (0, 50, 101):
        a = A[0, b * 64:(b + 1) * 64, 0, :].float()
        m = torch.eye(a.shape[0], 64, device="cuda")[:, :64]
        n = a.shape[0]
        blk = torch.eye(n, device="cuda") + a[:, :n].tril(-1)
        inv = Ai[0, b * 64:b * 64 + n, 0, :n].float()
        assert (blk @ inv - torch.eye(n, device="cuda")).abs().max().item() < 5e-2, b

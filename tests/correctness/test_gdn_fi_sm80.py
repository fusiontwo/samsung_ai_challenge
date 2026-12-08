"""FlashInfer GDN prefill (SM80 fused kernel on an A100) vs vLLM's FLA Triton chain, through vLLM's own dispatch
wrappers (same argument conventions: g in log space). Skipped where FlashInfer has no GDN kernel for the GPU."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@pytest.mark.parametrize("lens", [[7616], [3000, 1500, 64]])
def test_flashinfer_gdn_matches_fla(lens):
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as m
    if torch.cuda.get_device_capability()[0] not in (8, 9, 10, 12):
        pytest.skip("no FlashInfer GDN kernel for this GPU")
    torch.manual_seed(0)
    T, HK, HV, D = sum(lens), 16, 32, 128
    dev = "cuda"
    q = torch.randn(1, T, HK, D, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, T, HK, D, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, T, HV, D, device=dev, dtype=torch.bfloat16)
    g = -torch.rand(1, T, HV, device=dev, dtype=torch.float32) * 0.1        # log-space decay
    beta = torch.rand(1, T, HV, device=dev, dtype=torch.bfloat16)
    h0 = torch.randn(len(lens), HV, D, D, device=dev, dtype=torch.float32) * 0.1
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=dev, dtype=torch.int32)
    o_ref, s_ref = m.fla_chunk_gated_delta_rule(q=q, k=k, v=v, g=g, beta=beta, initial_state=h0.clone(),
                                                output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
    o, s = m.fi_chunk_gated_delta_rule(q=q, k=k, v=v, g=torch.exp(g), beta=beta, initial_state=h0.clone(),
                                       output_final_state=True, cu_seqlens=cu, use_qk_l2norm_in_kernel=True)
    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()  # noqa: E731
    assert rel(o.reshape(o_ref.shape), o_ref) < 2e-2
    assert rel(s.reshape(s_ref.shape), s_ref) < 2e-2

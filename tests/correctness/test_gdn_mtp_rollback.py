"""The target GDN convolution and recurrent kernels resume from the last accepted token."""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)

from vllm import _custom_ops as ops  # noqa: E402
from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update  # noqa: E402


@pytest.mark.parametrize("kept", [1, 2, 3])
def test_rejected_draft_tokens_do_not_enter_target_state(kept):
    if not hasattr(torch.ops._C, "fused_gdn_decode_post_conv_mtp"):
        pytest.skip("CUDA GDN verification kernel is unavailable")
    dev, dtype = "cuda", torch.bfloat16
    gen = torch.Generator(device=dev).manual_seed(37)

    def rand(*shape):
        return torch.randn(shape, device=dev, dtype=dtype, generator=gen)

    def int32(values):
        return torch.tensor(values, device=dev, dtype=torch.int32)

    heads, value_heads, depth, width = 16, 32, 128, 4
    features = (2 * heads + value_heads) * depth
    conv_weights = rand(features, width) * 0.1
    a_log, dt_bias = rand(value_heads).float() * 0.1, rand(value_heads).float() * 0.1
    norm = torch.ones(depth, device=dev, dtype=dtype)
    slots = int32([[1, 2, 3]])
    state = torch.zeros((4, value_heads, depth, depth), device=dev)
    state[1] = rand(value_heads, depth, depth).float() * 0.03
    ref_state = state.clone()
    conv = torch.zeros((2, features, width + 1), device=dev, dtype=dtype)
    conv[1, :, :width - 1] = rand(features, width - 1) * 0.1
    ref_conv = conv[..., :width - 1].contiguous()
    x, next_x = rand(3, features) * 0.2, rand(3, features) * 0.2
    a, b, g = rand(6, value_heads), rand(6, value_heads), rand(6, value_heads, depth)

    def verify(seq, offset, accept):
        cu = int32([0, len(seq)])
        convolved = causal_conv1d_update(seq.clone(), conv, conv_weights, activation="silu",
                                         conv_state_indices=slots[:, 0].contiguous(), num_accepted_tokens=int32([accept]),
                                         query_start_loc=cu, max_query_len=3, validate_data=False)
        return ops.fused_gdn_decode_post_conv_mtp(convolved, a[offset:offset + len(seq)], b[offset:offset + len(seq)],
                                                 a_log, dt_bias, slots, cu, int32([accept]), state,
                                                 g[offset:offset + len(seq)], norm)

    def sequential(seq, offset):
        outputs = []
        for i, row in enumerate(seq, offset):
            convolved = causal_conv1d_update(row[None].clone(), ref_conv, conv_weights, activation="silu",
                                             conv_state_indices=slots[:, 0].contiguous())
            outputs.append(ops.fused_gdn_decode_post_conv_mtp(
                convolved, a[i:i + 1], b[i:i + 1], a_log, dt_bias, slots[:, :1].contiguous(),
                int32([0, 1]), int32([1]), ref_state, g[i:i + 1], norm))
        return torch.cat(outputs)

    speculative = x.clone()
    speculative[kept:] *= -9  # make rejected state visibly different from the clean sequential continuation
    torch.testing.assert_close(verify(speculative, 0, 1)[:kept], sequential(x[:kept], 0), rtol=0.02, atol=0.002)
    torch.testing.assert_close(state[kept], ref_state[1], rtol=0.005, atol=1e-5)
    torch.testing.assert_close(verify(next_x, 3, kept), sequential(next_x, 3), rtol=0.02, atol=0.002)
    torch.testing.assert_close(state[3], ref_state[1], rtol=0.005, atol=1e-5)

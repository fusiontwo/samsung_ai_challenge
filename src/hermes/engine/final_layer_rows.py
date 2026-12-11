"""Compact the final Qwen3.5 layer's O projection and FFN to rows consumed by the sampler."""
from __future__ import annotations


def install(log=print) -> None:
    import torch
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.models.qwen3_5.nvidia.model import Qwen3_5DecoderLayer

    from hermes.engine import last_layer_dce

    original_init = Qwen3_5DecoderLayer.__init__

    def init(self, vllm_config, layer_type, prefix=""):
        original_init(self, vllm_config, layer_type, prefix)
        model = vllm_config.model_config.hf_text_config
        parallel = vllm_config.parallel_config
        if (self.layer_idx != model.num_hidden_layers - 1 or layer_type != "full_attention"
                or model.model_type != "qwen3_5_text" or vllm_config.quant_config is not None
                or vllm_config.speculative_config is not None or parallel.pipeline_parallel_size != 1
                or parallel.tensor_parallel_size != 1):
            return

        name = self.self_attn.attn.layer_name
        first_compact = True

        def live_rows(x):
            nonlocal first_compact
            # vLLM uses breakable graphs for decode. Keep the full row set for all capture-size inputs and
            # for prompt-logprob requests, which read the hidden state at every prompt position.
            if (x.ndim != 2 or x.shape[0] < 1024 or not last_layer_dce.STATE["enabled"]
                    or last_layer_dce.PLP_REQS or not is_forward_context_available()):
                return None
            if torch.cuda.is_current_stream_capturing():
                return None
            metadata = get_forward_context().attn_metadata
            md = metadata.get(name) if isinstance(metadata, dict) else None
            starts = getattr(md, "hermes_qsl", None)
            if starts is None or md.max_query_len == 1 or int(starts[md.hermes_num_reqs]) != x.shape[0]:
                return None
            indices = getattr(md, "_hermes_final_layer_rows", None)
            if indices is None:
                # The non-speculative sampler consumes the last row of each request. Preserve the full
                # output shape for the runner. Build indices from the runner's device-side offsets:
                # copying indices from the host here would synchronize every preceding layer.
                starts_gpu = md.query_start_loc
                if starts_gpu.device != x.device:
                    return None
                indices = starts_gpu[1:md.hermes_num_reqs + 1].to(dtype=torch.long) - 1
                md._hermes_final_layer_rows = indices
            if first_compact:
                log("final_layer_rows: compacted O projection and FFN (%d -> %d rows)", x.shape[0], indices.numel())
                first_compact = False
            return indices

        proj_forward = self.self_attn.o_proj.forward
        mlp_forward = self.mlp.forward

        def proj(x):
            rows = live_rows(x)
            if rows is None:
                return proj_forward(x)
            live, bias = proj_forward(x.index_select(0, rows))
            output = live.new_zeros((x.shape[0], live.shape[1]))
            return output.index_copy_(0, rows, live), bias

        def mlp(x, *args, **kwargs):
            rows = live_rows(x)
            if rows is None:
                return mlp_forward(x, *args, **kwargs)
            live = mlp_forward(x.index_select(0, rows), *args, **kwargs)
            return live.new_zeros((x.shape[0], live.shape[1])).index_copy_(0, rows, live)

        self.self_attn.o_proj.forward = proj
        self.mlp.forward = mlp
        log("final_layer_rows: installed for %s", name)

    Qwen3_5DecoderLayer.__init__ = init

"""GDN (Gated DeltaNet) prefill research patches, off in release configs: autotune at the real chunk length
(HERMES_GDN_TUNE_T) and FlashInfer's fused SM80 kernel (HERMES_GDN_FI_SM80). GDN-BV8 is src/hermes/engine/
gdn_bv8.py."""
from __future__ import annotations

from hermes.engine.plugin_log import _log


def _patch_gdn_tune_t(T: int) -> None:
    """Autotune vLLM's GDN prefill Triton kernels (FLA chunk_gated_delta_rule chain) at the real prefill chunk length.
    vLLM v0.34 warms them up once with T = 64 (one chunk) and the autotune keys are (H, K, V, BT) without T, so the
    configs picked for a single chunk are reused for 7616-token chunks; chunk_fwd_h runs sequentially over T/64 chunks
    with only H x V/BV CTAs, where a different BV / num_warps can win (vLLM #66223/#62909, AMD evidence;
    docs/research/qps_deepdive4/per_token_prefill.md #1). Implementation: the warmup method's source with
    `T = FLA_CHUNK_SIZE` replaced by T. Same kernels and math; only launch configs (and so summation order for split
    reductions) can change. Fails safe: any mismatch leaves vLLM's warmup untouched."""
    try:
        import inspect
        import textwrap
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as m
        cls = next(c for c in vars(m).values() if isinstance(c, type) and "_warmup_prefill_kernels" in vars(c))
        src = textwrap.dedent(inspect.getsource(cls._warmup_prefill_kernels))
        if src.count("T = FLA_CHUNK_SIZE") != 1:
            _log("plugin: gdn tune-T not applied (warmup source changed)")
            return
        src = src.replace("T = FLA_CHUNK_SIZE", "T = %d" % int(T))
        ns = {}
        exec(compile(src, "<hermes gdn warmup T=%d>" % T, "exec"), m.__dict__, ns)
        cls._warmup_prefill_kernels = ns["_warmup_prefill_kernels"]
        _log("plugin: GDN prefill kernels autotuned at T=%d (%s)", T, cls.__name__)
    except Exception as e:  # noqa: BLE001
        _log("plugin: gdn tune-T not applied (%s: %s)", type(e).__name__, e)


def _patch_gdn_flashinfer_sm80() -> None:
    """GDN (Gated DeltaNet) prefill on FlashInfer's fused SM80 kernel (chunk_gated_delta_rule_sm80, CuTe DSL, tuned on
    CC 8.0, fp32 state) instead of vLLM's 6-kernel FLA Triton chain. vLLM v0.34 only picks FlashInfer on SM90/SM10x/
    SM12x; FlashInfer itself dispatches CC 8.x to the SM80 kernel. Same algorithm (summation order differs). Track B
    action 2 (docs/research/qps_deepdive3/B_sm80_kernels.md). Applies only on CC 8.x with head_k_dim 128."""
    try:
        import torch
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as m
        orig = m._resolve_gdn_prefill_backend
        if getattr(orig, "_hermes", False):
            return

        def resolve(vllm_config):
            backend, active = orig(vllm_config)
            try:
                hk = getattr(vllm_config.model_config.hf_text_config, "linear_key_head_dim", None)
                cc = torch.cuda.get_device_capability()
                if active == "triton" and backend in ("auto", "flashinfer") and cc[0] == 8 and hk == 128:
                    _log("plugin: GDN prefill -> FlashInfer SM80 fused kernel (cc %d.%d)", *cc)
                    return backend, "flashinfer"
            except Exception as e:  # noqa: BLE001
                _log("plugin: GDN SM80 check failed (%s), keeping %s", e, active)
            return backend, active
        resolve._hermes = True
        m._resolve_gdn_prefill_backend = resolve
    except Exception as e:  # noqa: BLE001
        _log("plugin: GDN FlashInfer SM80 patch not installed (%s: %s)", type(e).__name__, e)

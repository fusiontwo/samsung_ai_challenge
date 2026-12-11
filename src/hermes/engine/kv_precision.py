"""KV-precision research tools (dev configs only): static per-layer FP8 K-cache scales (HERMES_KV_K_SCALES) and
quantize-dequantize emulation of KV formats on a BF16 cache (HERMES_KV_FAKEQUANT)."""
from __future__ import annotations

import os

from hermes.engine.plugin_log import _log


def fakequant(x, mode: str):
    """Quantize-dequantize a [tokens, heads, dim] tensor in place of a KV format (research emulation only)."""
    import torch
    if mode == "fp8":
        return x.to(torch.float8_e4m3fn).to(x.dtype)            # vLLM fp8_e4m3 KV with k/v scale 1.0
    if mode == "int8tok":
        s = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0    # per token, per head
        return (torch.round(x.float() / s).clamp(-127, 127) * s).to(x.dtype)
    if mode == "fp8tok":
        s = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
        return ((x.float() / s).to(torch.float8_e4m3fn).float() * s).to(x.dtype)
    if mode == "none":
        return x
    if mode == "fp8pt":
        s = x.float().abs().amax().clamp_min(1e-8) / 448.0                 # one scale per tensor (per layer, per call)
        return ((x.float() / s).to(torch.float8_e4m3fn).float() * s).to(x.dtype)
    raise ValueError(mode)


def parse_k_scales(spec: str) -> dict[int, float]:
    """"3:0.0625,7:0.125" -> {3: 0.0625, 7: 0.125}"""
    out = {}
    for item in spec.split(","):
        if item.strip():
            k, v = item.split(":")
            out[int(k)] = float(v)
            if not (0 < out[int(k)] <= 1e3):
                raise ValueError(item)
    return out


def apply_k_scales(model, scales: dict[int, float]) -> list[str]:
    """Per-layer static FP8 K-cache scale (stored = K / s): layers whose keys are small lose precision in e4m3 with
    vLLM's default scale 1.0 (values below 2^-6 are subnormal). Sets the device tensor used by the cache write and the
    host copies used by FlashInfer / SEG-FA2, before any forward / CUDA-graph capture."""
    import re
    import torch
    done = []
    for name, mod in model.named_modules():
        if not hasattr(mod, "_k_scale") or not hasattr(mod, "_k_scale_float"):
            continue
        m = re.search(r"layers\.(\d+)\.", name + ".")
        if not m or int(m.group(1)) not in scales:
            continue
        sc = scales[int(m.group(1))]
        mod._k_scale.fill_(sc)
        mod._k_scale_float = sc
        if hasattr(mod, "_k_scale_cpu"):
            mod._k_scale_cpu = torch.tensor(sc, dtype=torch.float32)
        done.append(f"{name}={sc}")
    return done


def _patch_kv_k_scales(spec: str) -> None:
    try:
        scales = parse_k_scales(spec)
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        orig = GPUModelRunner.load_model

        def load_model(self, *args, **kwargs):
            res = orig(self, *args, **kwargs)
            done = apply_k_scales(self.model, scales)
            _log("plugin: FP8 K-cache scales %s", ", ".join(done) or "NONE MATCHED")
            if not done:
                raise RuntimeError("HERMES_KV_K_SCALES matched no attention layer")
            return res
        GPUModelRunner.load_model = load_model
        _log("plugin: FP8 K-cache scale hook installed (%s)", spec)
    except Exception as e:  # noqa: BLE001
        _log("plugin: FP8 K-cache scale hook NOT installed (%s: %s)", type(e).__name__, e)
        raise


_FQ_STATS: dict = {}


def _fq_stats(name, key, value):
    """Print once per layer: magnitude profile of the K/V written to the cache (e4m3 normal range starts at 2^-6)."""
    import torch
    if name in _FQ_STATS or key.shape[0] < 1024:
        return
    _FQ_STATS[name] = True
    out = []
    for tag, x in (("k", key), ("v", value)):
        a = x.float().abs()
        out.append(f"{tag}: amax {a.max().item():.4g} p50 {a.median().item():.4g} "
                   f"frac<2^-6 {(a < 2 ** -6).float().mean().item():.3f} frac<2^-9 {(a < 2 ** -9).float().mean().item():.3f} "
                   f"frac>448 {(a > 448).float().mean().item():.2e}")
    _log("fq stats %s tokens=%d %s", name, key.shape[0], " | ".join(out))


_FQ_MAX: dict = {}


def _fq_maxstats(name, key, value):
    """Running per-layer max |K|, |V| over every cache write (dev only; syncs). Logs when a max grows by > 2 %, plus
    the running count of K values above the e4m3 range of the candidate static scales (448 * s)."""
    import torch
    if key.shape[0] == 0 or torch.cuda.is_current_stream_capturing():
        return  # no host sync inside CUDA-graph capture (fq-kmax failed there on A100)
    k = key.float().abs()
    km, vm = k.max().item(), value.float().abs().max().item()
    over = [(k > 448 * s).sum().item() for s in (0.03, 0.045, 0.0625)]
    d = _FQ_MAX.setdefault(name, {"k": 0.0, "v": 0.0, "n": 0, "over": [0, 0, 0]})
    d["n"] += key.shape[0]
    d["over"] = [a + b for a, b in zip(d["over"], over)]
    if km > 1.02 * d["k"] or vm > 1.02 * d["v"] or any(over):
        d["k"], d["v"] = max(d["k"], km), max(d["v"], vm)
        _log("fq max %s tokens=%d kmax %.4g vmax %.4g k>448s(0.03,0.045,0.0625) %s", name, d["n"], d["k"], d["v"],
             d["over"])


def _patch_kv_fakequant(spec: str) -> None:
    """RESEARCH ONLY (never in a submission config): KV-precision sensitivity on a BF16 KV cache (FLASH_ATTN backend).
    spec = "<target>:<format>", target k | v | kv, format fp8 | int8tok | fp8tok: the written K and/or V values are
    replaced by their quantize-dequantize image before the cache write, so every later read (prefill chunks and
    decode) sees the emulated storage precision while the rest of the computation stays BF16.
    HERMES_KV_FAKEQUANT_LAYERS = comma-separated decoder layer indices to emulate (default: every attention layer)."""
    import re
    try:
        target, fmt = spec.split(":")
        layers = {int(x) for x in os.environ.get("HERMES_KV_FAKEQUANT_LAYERS", "").split(",") if x.strip()}
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        orig = FlashAttentionImpl.do_kv_cache_update

        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            if layers:
                m = re.search(r"layers\.(\d+)\.", getattr(layer, "layer_name", "") or "")
                if not m or int(m.group(1)) not in layers:
                    return orig(self, layer, key, value, kv_cache, slot_mapping)
            n = slot_mapping.shape[0]
            st = os.environ.get("HERMES_KV_FAKEQUANT_STATS")
            if st == "1":
                _fq_stats(getattr(layer, "layer_name", "?"), key[:n], value[:n])
            elif st == "max":
                _fq_maxstats(getattr(layer, "layer_name", "?"), key[:n], value[:n])
            if "k" in target:
                key = key.clone()
                key[:n] = fakequant(key[:n], fmt)
            if "v" in target:
                value = value.clone()
                value[:n] = fakequant(value[:n], fmt)
            return orig(self, layer, key, value, kv_cache, slot_mapping)
        FlashAttentionImpl.do_kv_cache_update = do_kv_cache_update
        _log("plugin: KV fake-quant %s layers=%s (research emulation on the BF16 cache)", spec, sorted(layers) or "all")
    except Exception as e:  # noqa: BLE001
        _log("plugin: KV fake-quant NOT installed (%s: %s)", type(e).__name__, e)
        raise

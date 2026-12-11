"""Load serving configs and translate them to vLLM arguments and HERMES flags."""
from __future__ import annotations

import json
import os
from pathlib import Path

import yaml


def load_config(path: str | os.PathLike) -> dict:
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    base = cfg.pop("extends", None)
    if base:
        cfg = _deep_merge(load_config(path.parent / base), cfg)
    return cfg


def _deep_merge(parent: dict, child: dict) -> dict:
    """Apply child overrides while preserving inherited nested settings."""
    out = dict(parent)
    for k, v in child.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def build_argv(cfg: dict, plan: dict | None, host_kv: dict | None = None) -> list[str]:
    va = dict(cfg.get("vllm_args", {}) or {})
    if host_kv and host_kv.get("enabled"):
        va.setdefault("kv_offloading_backend", "native")
        va["kv_offloading_size"] = host_kv["size_GiB"]
    model = os.environ.get("MODEL_PATH", "/model")
    argv = ["vllm", "serve", model,
            "--served-model-name", os.environ.get("SERVED_MODEL_NAME", "submission"),
            "--host", os.environ.get("HERMES_BIND_HOST", "0.0.0.0"), "--port", os.environ.get("PORT", "8000")]
    if plan is not None and "gpu_memory_utilization" not in va and "kv_cache_memory_bytes" not in va:
        va["gpu_memory_utilization"] = plan["gpu_memory_utilization"]
    for k, v in va.items():
        flag = "--" + k.replace("_", "-")
        if v is True:
            argv.append(flag)
        elif v is False:
            # vLLM 0.34 EnableDisableAction: --enable-X/--disable-X; other booleans: --X/--no-X
            argv.append("--disable-" + k[len("enable_"):].replace("_", "-") if k.startswith("enable_")
                        else "--no-" + k.replace("_", "-"))
        elif isinstance(v, list) and all(isinstance(x, (str, int, float)) for x in v):
            argv += [flag, *map(str, v)]          # list[str] engine args are nargs="+" (e.g. kv_cache_dtype_skip_layers)
        elif isinstance(v, (dict, list)):
            argv += [flag, json.dumps(v)]
        else:
            argv += [flag, str(v)]
    return argv


def feature_env(cfg: dict) -> dict:
    h = cfg.get("hermes", {})
    emb = h.get("embed_on_cpu", False)
    emb = "copy" if emb is True else (str(emb) if emb else "0")
    if emb not in ("0", "copy", "uva"):
        raise ValueError(f"embed_on_cpu must be false|copy|uva, got {emb}")
    seg_fa2 = h.get("seg_fa2")
    pth_seg = h.get("pth_seg")
    kv_compress = h.get("kv_compress")
    last_layer_dce = h.get("lldce")
    spa = "0"
    if seg_fa2 and h.get("spa"):
        spa = "shadow" if str(h["spa"]).lower() == "shadow" else "1"

    env = {
        "HERMES_EMBED_ON_CPU": emb,
        "HERMES_PREFIX_DEFER": "1" if h.get("prefix_defer") else "0",
        "HERMES_READY_RESERVE": "1" if h.get("ready_reserve") else "0",
        "HERMES_SLO": "1" if h.get("slo_controller") else "0",
        "HERMES_HOSTKV_PRIVATE": "1" if h.get("host_kv_gib") and h.get("host_kv_private", True) else "0",
        "HERMES_SEG_FA2": "1" if seg_fa2 else "0",
        "HERMES_PTH_SEG": "1" if pth_seg else "0",
        "HERMES_KVC": "1" if kv_compress and (seg_fa2 or pth_seg) else "0",
        "HERMES_LLDCE": "1" if last_layer_dce and seg_fa2 else "0",
        "HERMES_PTH_LLDCE": "1" if last_layer_dce and pth_seg else "0",
        "HERMES_KVX": "1" if h.get("kv_exact") and kv_compress and seg_fa2 else "0",
        "HERMES_SPA": spa,
        "HERMES_EXPANDABLE_SEGMENTS": "1" if h.get("expandable_segments") else "0",
        "HERMES_GDN_FI_SM80": "1" if h.get("gdn_flashinfer_sm80") else "0",
        # feature_check.py uses this value to check for compilation during serving.
        "HERMES_JIT_PREWARM_MODE": str(h.get("jit_prewarm_mode", "profile")) if h.get("jit_prewarm") else "off",
        # Outlive the official client's 15 s idle connection timeout.
        "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": str(int(h.get("http_keep_alive_s", 75))),
    }
    env.update({str(key): str(value) for key, value in (h.get("env") or {}).items()})
    return env

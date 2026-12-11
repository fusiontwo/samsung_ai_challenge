"""What the launcher hands to `vllm serve`: the argv of a config (with the memory and host KV plans applied) and
the HERMES_* feature environment read by the vLLM plugin (src/hermes/engine/vllm_plugin.py)."""
from __future__ import annotations

import json
import os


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
    env = {"HERMES_EMBED_ON_CPU": emb,
           "HERMES_METRICS": "1" if h.get("metrics", True) else "0",
           "HERMES_PREFIX_DEFER": "1" if h.get("prefix_defer") else "0",
           "HERMES_READY_RESERVE": "1" if h.get("ready_reserve") else "0",
           "HERMES_SLO": "1" if h.get("slo_controller") else "0",
           "HERMES_HOSTKV_PRIVATE": "1" if (h.get("host_kv_gib") and h.get("host_kv_private", True)) else "0",
           "HERMES_SEG_FA2": "1" if h.get("seg_fa2") else "0",
           "HERMES_PTH_SEG": "1" if h.get("pth_seg") else "0",
           "HERMES_KVC": "1" if (h.get("kv_compress") and (h.get("seg_fa2") or h.get("pth_seg"))) else "0",
           "HERMES_LLDCE": "1" if (h.get("lldce") and h.get("seg_fa2")) else "0",
           "HERMES_PTH_LLDCE": "1" if (h.get("lldce") and h.get("pth_seg")) else "0",
           "HERMES_KVX": "1" if (h.get("kv_exact") and h.get("kv_compress") and h.get("seg_fa2")) else "0",
           "HERMES_SPA": (("shadow" if str(h.get("spa")).lower() == "shadow" else "1")
                          if (h.get("spa") and h.get("seg_fa2")) else "0"),
           "HERMES_EXPANDABLE_SEGMENTS": "1" if h.get("expandable_segments") else "0",
           "HERMES_GDN_FI_SM80": "1" if h.get("gdn_flashinfer_sm80") else "0",
           "HERMES_CONFIG_NAME": str(cfg.get("name", "unnamed")),
           # read by nothing in the server: echoed in the `features` line so that feature_check.py can hold a run to
           # "no kernel compiled while serving" when the full prewarm was asked for
           "HERMES_JIT_PREWARM_MODE": (str(h.get("jit_prewarm_mode", "profile")) if h.get("jit_prewarm") else "off"),
           # The official client (aiohttp TCPConnector defaults) keeps idle connections 15 s; vLLM's uvicorn closes
           # them after 5 s. A request sent on a connection the server is closing fails with ServerDisconnectedError
           # (A100, official client, 0.1 rps: 1 of 60 in v105m8-official). The server must outlive the client's
           # idle timeout, so the client always closes first.
           "VLLM_HTTP_TIMEOUT_KEEP_ALIVE": str(int(h.get("http_keep_alive_s", 75)))}
    for k, v in (h.get("env", {}) or {}).items():
        env[str(k)] = str(v)
    return env

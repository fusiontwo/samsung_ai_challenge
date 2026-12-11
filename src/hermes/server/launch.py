"""HERMES launcher: turn a YAML config into a vLLM server process under the 24GiB GPU cap.

Responsibilities
- Resolve the config (HERMES_CONFIG env or --config) and apply the official environment contract
  (MODEL_PATH, SERVED_MODEL_NAME, PORT, host 0.0.0.0).
- Compliance guard: refuse configs that set forbidden engine options (weight quantization, speculative
  decoding, UVA weight offload in production) before anything starts.
- Memory budget: size vLLM so that the whole process stays under `memory_cap_gib - memory_margin_gib`,
  measured from the device's *free* memory at start (the evaluator exposes only part of a 40GB A100).
- Export HERMES_* feature flags read by the hermes vLLM plugin (src/hermes/engine/vllm_plugin.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shlex
import sys
from pathlib import Path

import yaml

GiB = 1 << 30

# Keys that may never appear in any config that can be released.
FORBIDDEN_ALWAYS = {
    "quantization": "weight quantization is prohibited (BF16 fixed)",
    "speculative_model": "separate draft model is prohibited",
    "num_speculative_tokens": "set it inside speculative_config",
    "load_format": "weights must be loaded unchanged from /model",
}
# Speculative decoding. Official Q&A (relayed by the user 2026-12-10 ~21:30 KST, docs/competition_rules.md): ALLOWED are
# the model's native MTP head and candidates taken from the request's own prompt / output, verified by the designated
# model; a separate draft model stays prohibited. So: only these methods, never a `model` entry that names other
# weights, and no cache of OTHER requests' outputs (suffix decoding's global cache).
SPEC_METHODS_ALLOWED = {
    "mtp": "native MTP head of the served checkpoint",
    "qwen3_5_mtp": "native MTP head of the served checkpoint",
    "ngram": "prompt lookup: n-grams of the request's own prompt and output",
    "ngram_gpu": "prompt lookup: n-grams of the request's own prompt and output",
    "suffix": "suffix match over the request's own prompt and output (global cache must be 0)",
}


def check_speculative(sc) -> list[str]:
    if not isinstance(sc, dict):
        return ["speculative_config: must be a mapping with an allowed method"]
    errs = []
    method = sc.get("method")
    if method not in SPEC_METHODS_ALLOWED:
        errs.append(f"speculative_config.method={method}: only {sorted(SPEC_METHODS_ALLOWED)} are allowed "
                    "(native MTP, or candidates from the request's own prompt / output); a draft model is prohibited")
    model = sc.get("model")
    if model not in (None, "/model", "${MODEL_PATH}"):
        errs.append(f"speculative_config.model={model}: no weights other than the served checkpoint")
    if method == "suffix" and int(sc.get("suffix_decoding_max_cached_requests", 0) or 0) != 0:
        errs.append("speculative_config: suffix decoding must not cache other requests' outputs "
                    "(suffix_decoding_max_cached_requests: 0)")
    return errs
# Keys allowed only in dev configs (configs/experiments with dev_only: true).
FORBIDDEN_PRODUCTION = {
    "cpu_offload_gb": "zero-copy UVA weight access: compliance unclear, dev-only",
    "enforce_eager": "allowed but slow; production must say so explicitly via hermes.allow_eager",
}


def load_config(path: str | os.PathLike) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    base = cfg.pop("extends", None)
    if base:
        cfg = _deep_merge(load_config(Path(path).parent / base), cfg)
    return cfg


def _deep_merge(parent: dict, child: dict) -> dict:
    """child overrides parent; nested dicts (e.g. hermes.env) are merged recursively, not replaced."""
    out = dict(parent)
    for k, v in child.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def check_compliance(cfg: dict) -> list[str]:
    errs = []
    va = cfg.get("vllm_args", {}) or {}
    dtype = va.get("dtype", "bfloat16")
    if dtype not in ("bfloat16", "auto"):
        errs.append(f"dtype={dtype}: weights must stay BF16")
    for k, why in FORBIDDEN_ALWAYS.items():
        if k in va:
            errs.append(f"{k}: {why}")
    if "speculative_config" in va:
        errs += check_speculative(va["speculative_config"])
    h = cfg.get("hermes", {}) or {}
    if "memory_cap_gib" in h and h["memory_cap_gib"] is None and not h.get("reference_only"):
        errs.append("memory_cap_gib may be omitted from the memory plan only for a BF16 reference")
    if str(h.get("embed_on_cpu", "")).lower() == "uva" and not h.get("dev_only"):
        errs.append("embed_on_cpu=uva: zero-copy UVA weight access, compliance unclear, dev-only")
    if h.get("embed_on_cpu") and h.get("embed_on_cpu") != "uva" and not (va.get("enable_prompt_embeds") and va.get("language_model_only")):
        errs.append("embed_on_cpu=copy needs enable_prompt_embeds and language_model_only (embeddings outside the graph)")
    if h.get("spa") and not (h.get("dev_only") or h.get("gray_ack")):
        errs.append("spa: sparse prefill attention is GRAY (compliance matrix row 13b); dev configs only, or a "
                    "candidate with hermes.gray_ack naming the user's approval")
    if any(int((h.get("env") or {}).get(k) or 0) > 0 for k in ("HERMES_MTP_W", "HERMES_MTP_VOCAB")) \
            and not (h.get("dev_only") or h.get("gray_ack")):
        errs.append("HERMES_MTP_W / HERMES_MTP_VOCAB: a restricted draft head is RULE_UNCERTAIN (compliance matrix row 4c); "
                    "dev configs only, or hermes.gray_ack naming the approval / the research purpose")
    if (h.get("env") or {}).get("HERMES_KV_FAKEQUANT") and not h.get("dev_only"):
        errs.append("HERMES_KV_FAKEQUANT: KV-precision emulation is a research tool (dev_only configs only)")
    if (h.get("env") or {}).get("HERMES_STEP_PROF") and not h.get("dev_only"):
        errs.append("HERMES_STEP_PROF: the step profiler is an observation tool (environment of a diagnostic run or "
                    "dev_only configs only)")
    if str((h.get("env") or {}).get("HERMES_NVTX", "0")) == "1" and not h.get("dev_only"):
        errs.append("HERMES_NVTX tracing requires a diagnostics-only configuration")
    if int((h.get("env") or {}).get("HERMES_SCHED_PROF", 0) or 0) >= 2 and not h.get("dev_only"):
        errs.append("HERMES_SCHED_PROF=2: cProfile of the scheduler is an observation tool (environment of a "
                    "diagnostic run or dev_only configs only)")
    if h.get("spa") and not h.get("seg_fa2"):
        errs.append("spa needs seg_fa2 (it runs on the SEG-FA2 prefill path)")
    if not h.get("dev_only", False):
        for k, why in FORBIDDEN_PRODUCTION.items():
            if k in va and not (k == "enforce_eager" and cfg.get("hermes", {}).get("allow_eager")):
                errs.append(f"{k}: {why}")
    return errs


def memory_plan(cfg: dict) -> dict:
    """Return the gpu_memory_utilization to pass to vLLM and the numbers behind it."""
    h = cfg.get("hermes", {})
    cap_gib = h.get("memory_cap_gib", 24)
    cap = math.inf if cap_gib is None else float(cap_gib) * GiB
    margin = float(h.get("memory_margin_gib", 1.0)) * GiB
    import torch  # local import: only needed when actually launching

    free, total = torch.cuda.mem_get_info()
    # The CUDA context created by this probe is released when the launcher execs vLLM.
    extra = 0
    # vLLM v0.34's extensible KV cache sizes itself AFTER kernel warmup (measure_kv_cache_bytes: non_kv_used =
    # init_free - free_after_warmup - committed), and the SEG-FA2 / SPA scratch is allocated during that warmup, so
    # vLLM already counts it. Subtracting it here as well double-counted it (A100 log 2026-12-08: "scratch allocated
    # (352 MiB)" precedes "Memory after warmup"; docs/research/qps_deepdive3/A_memory_kv_capacity.md 1.1).
    # scratch_after_profile: true restores the old subtraction (profile-based sizing).
    if h.get("seg_fa2") and h.get("scratch_after_profile", False):
        # SEG-FA2 scratch is allocated after vLLM's memory profile: reserve it here
        from hermes.engine.seg_fa2_patch import scratch_bytes
        extra = scratch_bytes()
        if h.get("spa"):
            # SPA selection buffers (+ the dense side buffer of shadow mode), also allocated after the profile
            from hermes.kernels.spa_budget import spa_scratch_bytes
            extra += spa_scratch_bytes(str(h.get("spa")).lower() == "shadow")
    # Driver-reserved memory: NVML's device total minus the total CUDA reports (0.75 GiB on an A100-SXM4-80GB pod,
    # present with no process running). An nvidia-smi/NVML "used" reading includes it, cudaMemGetInfo and vLLM's
    # accounting do not, so with count_driver_reserved the cap holds under the strictest reading (NVML used incl.
    # the reservation): budget -= reserved, and memory_margin_gib only has to cover our own CUDA context + safety.
    reserved = 0
    if h.get("count_driver_reserved", False):
        nt = nvml_total_bytes()
        if nt is not None and nt > total:
            reserved = nt - total
    budget = min(cap - margin, free - margin) - extra - reserved
    util = budget / total
    max_util = float(h.get("max_gpu_memory_utilization", 0.95))
    util = max(0.05, min(util, max_util))
    return {"free_GiB": free / GiB, "total_GiB": total / GiB, "cap_GiB": None if cap_gib is None else cap / GiB,
            "margin_GiB": margin / GiB,
            "budget_GiB": budget / GiB, "driver_reserved_GiB": reserved / GiB,
            "gpu_memory_utilization": round(util - 0.0005, 3)}


def _read_int(path):
    try:
        v = open(path).read().strip().split()[0]
        return None if v in ("max", "") else int(v)
    except (OSError, ValueError, IndexError):
        return None


def host_memory_bytes(cgroup_root="/sys/fs/cgroup", meminfo="/proc/meminfo", shm_path="/dev/shm") -> dict:
    """Memory this container may still use: min(cgroup limit - cgroup usage, MemAvailable). None = unknown."""
    lim = _read_int(f"{cgroup_root}/memory.max") or _read_int(f"{cgroup_root}/memory/memory.limit_in_bytes")
    use = _read_int(f"{cgroup_root}/memory.current") or _read_int(f"{cgroup_root}/memory/memory.usage_in_bytes") or 0
    if lim is not None and lim >= 1 << 60:      # cgroup v1 "unlimited"
        lim = None
    avail = None
    try:
        for line in open(meminfo):
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    cands = [x for x in (None if lim is None else lim - use, avail) if x is not None]
    shm_free = None
    try:
        import shutil
        shm_free = shutil.disk_usage(shm_path).free
    except OSError:
        pass
    return {"cgroup_limit": lim, "cgroup_usage": use, "mem_available": avail, "usable": min(cands) if cands else None,
            "shm_free": shm_free}


def host_kv_plan(cfg: dict, mem: dict | None = None) -> dict:
    """Size of the host (CPU) KV tier: the configured GiB, but never more than half of what the container may
    still use minus a reserve (the container limit is not published; OOM-kill would be an error)."""
    h = cfg.get("hermes", {}) or {}
    want = float(h.get("host_kv_gib", 0) or 0)
    if want <= 0:
        return {"enabled": False, "reason": "not configured"}
    mem = host_memory_bytes() if mem is None else mem
    usable = mem.get("usable")
    reserve = float(h.get("host_kv_reserve_gib", 16))
    if usable is None:
        return {"enabled": False, "reason": "host memory unknown", **mem}
    allowed = 0.5 * usable / GiB - reserve
    # vLLM 0.34 backs the CPU tier with an mmap file in /dev/shm and refuses to start if it does not fit
    # (docker's default /dev/shm is 64 MiB): never ask for more than 90 % of the free /dev/shm space.
    if not h.get("host_kv_private", True):
        shm_free = mem.get("shm_free")
        if shm_free is None:
            return {"enabled": False, "reason": "/dev/shm unavailable", **mem}
        allowed = min(allowed, 0.9 * shm_free / GiB - 0.5)
    size = int(min(want, allowed))
    if size < int(h.get("host_kv_min_gib", 4)):
        return {"enabled": False, "reason": f"only {allowed:.1f} GiB allowed", "allowed_GiB": allowed, **mem}
    return {"enabled": True, "size_GiB": size, "allowed_GiB": round(allowed, 1), **mem}


def nvml_total_bytes() -> int | None:
    """Device memory total as NVML reports it (includes the driver reservation CUDA does not expose)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("HERMES_NVML_INDEX", "0")))
            return int(pynvml.nvmlDeviceGetMemoryInfo(h).total)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None


def device_used_before_us() -> int | None:
    """NVML device-used bytes, read BEFORE this process creates a CUDA context: memory that is not ours (other
    processes, if any). torch.cuda.mem_get_info() would include our own launcher context (~0.4 GiB on an A100) and
    loosen the device cap guard by that much; NVML process lists do not help inside a container (host PIDs)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("HERMES_NVML_INDEX", "0")))
            # No other compute process -> nothing is foreign (an idle driver reservation, if NVML shows one, would
            # count against us in an nvidia-smi reading, so it stays inside our cap).
            if not pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                return 0
            return int(pynvml.nvmlDeviceGetMemoryInfo(h).used)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None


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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=os.environ.get("HERMES_CONFIG", "/opt/hermes/configs/production/submission.yaml"))
    ap.add_argument("--dry-run", action="store_true", help="print the command and exit (no GPU needed)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    errs = check_compliance(cfg)
    if errs:
        print("[hermes] config rejected by compliance guard:\n  " + "\n  ".join(errs), file=sys.stderr)
        sys.exit(2)

    h0 = cfg.get("hermes", {}) or {}
    marker = _jit_prewarm_marker(os.environ, cfg)
    if (not args.dry_run and h0.get("jit_prewarm") and not os.environ.get("HERMES_JIT_PREWARM")
            and (_jit_caches_empty(os.environ) or not marker.exists())):
        # before this process touches CUDA (memory_plan creates a context that would stay alive during the prewarm).
        # Not only for an empty cache: a cache filled by other kernels (A100 2026-12-09: 307 entries from kernel
        # tests) skipped the prewarm and the start failed the same way -> the marker of THIS build's profiling pass
        me = [sys.executable, "-m", "hermes.server.launch", "--config", str(args.config)]
        full = h0.get("jit_prewarm_mode", "profile") == "full"
        import time as _time
        t_launch = _time.time()
        _jit_prewarm(me, {**os.environ, "HERMES_JIT_PREWARM_MARKER": "" if full else str(marker)},
                     float(h0.get("jit_prewarm_timeout_s", 900)))
        if full:
            # Readiness window: the evaluator waits 15 min from container start. The serve pass costs about one more
            # start (model from the page cache, CUDA graphs, the synthetic requests) and the real start another one
            # (A100 80GB PCIe pod 2026-12-09: profiling pass 176 s, real start 122 s). It runs only if both still fit
            # `startup_budget_s`, and its own timeout leaves the real start its share: a slow host loses the serve
            # prewarm (kernels then compile on first use, as before S8), never the readiness deadline.
            t1 = _time.time() - t_launch
            budget = float(h0.get("startup_budget_s", 780))
            real = float(h0.get("startup_real_frac", 0.8)) * t1
            serve_to = min(float(h0.get("jit_prewarm_serve_timeout_s", 900)), budget - t1 - real - 30.0)
            if serve_to >= real + 60.0:
                _jit_prewarm_serve(me, dict(os.environ), marker, serve_to,
                                   int((cfg.get("vllm_args", {}) or {}).get("max_model_len", 262144)))
            else:
                print("[hermes] jit prewarm (serve): SKIPPED, profiling pass took %.0f s and the start-up budget is "
                      "%.0f s (kernels of the serving path compile on first use)" % (t1, budget), flush=True)
    pre = None if args.dry_run else device_used_before_us()
    plan = None if args.dry_run else memory_plan(cfg)
    if plan is not None:
        plan["preexisting_used_bytes"] = pre
    host_kv = host_kv_plan(cfg)
    cmd = build_argv(cfg, plan, host_kv)
    env = {**os.environ, **feature_env(cfg)}
    h = cfg.get("hermes", {}) or {}
    if plan and h.get("device_cap_guard"):
        # torch allocator cap derived from the device-level rule (vllm_plugin._patch_device_cap_torch_limit)
        env["HERMES_DEVICE_CAP_GIB"] = str(float(h.get("memory_cap_gib", 24)) - float(h.get("device_cap_slack_gib", 0.1)))
        env["HERMES_NONTORCH_RESERVE_GIB"] = str(h.get("nontorch_reserve_gib", 0.5))
        pre = plan.get("preexisting_used_bytes")
        if pre is None:
            pre = max(int((plan["total_GiB"] - plan["free_GiB"] - 0.4) * GiB), 0)
        env["HERMES_PREEXISTING_USED_BYTES"] = str(pre)
    # Offline by construction: the evaluation server has no internet.
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    env.setdefault("VLLM_NO_USAGE_STATS", "1")
    env.setdefault("DO_NOT_TRACK", "1")
    import hashlib
    chash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    print(f"[hermes] config={args.config} name={cfg.get('name')} config_hash={chash}", flush=True)
    if plan:
        print("[hermes] memory plan " + json.dumps(plan), flush=True)
    if (cfg.get("hermes", {}) or {}).get("host_kv_gib"):
        print("[hermes] host kv tier " + json.dumps(host_kv), flush=True)
    print("[hermes] exec " + shlex.join(cmd), flush=True)
    print("[hermes] features " + json.dumps(feature_env(cfg)), flush=True)
    if args.dry_run:
        return
    os.execvpe(cmd[0], cmd, env)


def _jit_caches_empty(env) -> bool:
    d = Path(env.get("TRITON_CACHE_DIR") or Path(env.get("HOME", str(Path.home()))) / ".triton" / "cache")
    try:
        return not any(d.iterdir())
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _jit_prewarm_marker(env, cfg) -> Path:
    """Marker written by the prewarm engine after a successful profiling pass of this exact build (config incl. the
    feature env, hermes and vLLM versions) into the Triton cache dir; its absence means the server's kernels may not
    be in the cache, whatever else the cache holds."""
    import hashlib
    import importlib.metadata as md
    import json as _json
    vers = []
    for pkg in ("hermes", "vllm", "triton"):
        try:
            vers.append(md.version(pkg))
        except Exception:  # noqa: BLE001
            vers.append("?")
    key = hashlib.sha1((_json.dumps(cfg, sort_keys=True, default=str) + "|" + "|".join(vers)).encode()).hexdigest()
    d = Path(env.get("TRITON_CACHE_DIR") or Path(env.get("HOME", str(Path.home()))) / ".triton" / "cache")
    return d / (".hermes_prewarm_" + key[:16])


def _jit_prewarm(cmd, env, timeout_s: float) -> None:
    """Fresh container (empty Triton cache): the first vLLM start compiles its kernels inside the memory profiling
    pass and then reports ~2.2 GiB more consumed memory (A100 2026-12-09, v1.0.5 and v1.2.0: 17.2-17.5 vs 15.0-15.3
    GiB), which leaves less KV than one 262144-token request needs, and the start fails. So a fresh container runs
    the identical launcher once (HERMES_JIT_PREWARM=1: same plan and argv, the engine exits right after that pass and
    takes its process group with it; nothing is served, the API port is never opened because the engine never
    becomes ready), then starts for real with the filled caches. Costs one model load + profiling pass (~1.7 min on
    the A100 pod); no request is affected."""
    import signal
    import subprocess
    import time
    t0 = time.time()
    print("[hermes] jit prewarm: no prewarm marker for this build in the JIT cache, running the profiling pass once",
          flush=True)
    p = subprocess.Popen(cmd, env={**env, "HERMES_JIT_PREWARM": "1"}, start_new_session=True)
    try:
        rc = p.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    # the engine's CUDA context must be gone before the real start measures free memory
    for _ in range(30):
        if device_used_before_us() in (None, 0):
            break
        time.sleep(1)
    print("[hermes] jit prewarm: done in %.0f s (rc %s)" % (time.time() - t0, rc), flush=True)


def _http_json(url: str, body: dict | None = None, timeout: float = 600.0):
    import urllib.request
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode() or "null")


def _prewarm_text(n_words: int, seed: int) -> str:
    """Synthetic filler (no evaluation data): ~n_words tokens of deterministic pseudo-words."""
    import random
    rnd = random.Random(seed)
    vocab = ["alpha", "river", "stone", "light", "north", "garden", "silver", "window", "morning", "letter",
             "harbor", "candle", "forest", "bridge", "winter", "signal", "copper", "meadow", "lantern", "voyage"]
    return " ".join(rnd.choice(vocab) for _ in range(n_words))


def _prewarm_requests(base: str, model: str, long_words: int = 40000) -> list:
    """Drive the real serving paths once so every kernel they JIT-compile lands in the on-disk caches: a long
    multi-chunk prefill while a short request decodes (mixed steps), a prefix hit on it with a new suffix (block-aligned
    recompute + hybrid-state reuse), a burst of short requests (decode batches). Returns [(name, ok, detail)]."""
    import threading
    res = []

    def go(name, prompt, max_tokens):
        try:
            st, js = _http_json(base + "/v1/completions", {"model": model, "prompt": prompt, "max_tokens": max_tokens,
                                                           "temperature": 0.0})
            res.append((name, st == 200, js["usage"]["prompt_tokens"] if st == 200 else st))
        except Exception as e:  # noqa: BLE001
            res.append((name, False, "%s: %s" % (type(e).__name__, e)))

    long_p = _prewarm_text(long_words, 1)
    ts = [threading.Thread(target=go, args=("short-decode", _prewarm_text(300, 2), 96)),
          threading.Thread(target=go, args=("long-prefill", long_p, 8))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    ts = [threading.Thread(target=go, args=("prefix-hit", long_p + " " + _prewarm_text(200, 3), 24)),
          threading.Thread(target=go, args=("short-decode-2", _prewarm_text(700, 4), 48))]
    ts += [threading.Thread(target=go, args=("burst-%d" % i, _prewarm_text(50 + 37 * i, 10 + i), 6 + i))
           for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return res


def _jit_prewarm_serve(cmd, env, marker: Path, timeout_s: float, max_model_len: int = 262144) -> None:
    """Second prewarm phase (`jit_prewarm_mode: full`). The profiling-pass prewarm leaves kernels that are first
    compiled while serving (A100 2026-12-09, every run: _merge_kernel and kernel_unified_attention on the first long
    prefill chunk, _fused_gdn_gated_rms_norm_kernel on a later mixed step); in a fresh container each is a multi-second
    stall inside a measured request (TTFT, or TPOT of whatever decodes then). So: start the identical server once on
    a private loopback port, send synthetic requests that exercise those paths, stop it, then start for real. Nothing
    of this server survives (no prefix cache, no responses); the evaluator's port opens only with the real start."""
    import signal
    import subprocess
    import time
    t0 = time.time()
    port = int(env.get("HERMES_PREWARM_PORT", "18731"))
    model = env.get("SERVED_MODEL_NAME", "submission")
    print("[hermes] jit prewarm (serve): private server on 127.0.0.1:%d" % port, flush=True)
    p = subprocess.Popen(cmd, env={**env, "HERMES_JIT_PREWARM": "2", "PORT": str(port), "HERMES_BIND_HOST": "127.0.0.1",
                                   "HERMES_JIT_PREWARM_MARKER": ""}, start_new_session=True)
    base = "http://127.0.0.1:%d" % port
    ok, res = False, []
    try:
        while time.time() - t0 < timeout_s and p.poll() is None:
            try:
                if _http_json(base + "/v1/models", timeout=5)[0] == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        if p.poll() is None and time.time() - t0 < timeout_s:
            # the long prompt must fit the context limit (dev configs: 32K; a 400 would leave the multi-segment
            # prefill kernels uncompiled) and span several 16,384-token attention segments where the limit allows
            res = _prewarm_requests(base, model, long_words=max(2000, min(40000, int(0.6 * max_model_len))))
            ok = bool(res) and all(r[1] for r in res)
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            pass
        for _ in range(60):
            if device_used_before_us() in (None, 0):
                break
            time.sleep(1)
    if ok:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("serving prewarm completed\n")
        except OSError as e:
            print("[hermes] jit prewarm (serve): marker not written (%s)" % e, flush=True)
    print("[hermes] jit prewarm (serve): %s in %.0f s %s" % ("done" if ok else "INCOMPLETE", time.time() - t0, res),
          flush=True)


if __name__ == "__main__":
    main()

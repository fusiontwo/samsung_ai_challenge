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
import os
import shlex
import sys

# The launcher is split by responsibility; every name stays importable from here (tests, scripts and the image's
# entry point `python -m hermes.server.launch` use this module).
from hermes.server.compliance import (FORBIDDEN_ALWAYS, FORBIDDEN_PRODUCTION, SPEC_METHODS_ALLOWED,  # noqa: F401
                                      check_compliance, check_speculative)
from hermes.server.config import _deep_merge, load_config  # noqa: F401
from hermes.server.engine_args import build_argv, feature_env  # noqa: F401
from hermes.server.prewarm import (_http_json, _jit_caches_empty, _jit_prewarm, _jit_prewarm_marker,  # noqa: F401
                                   _jit_prewarm_serve, _prewarm_requests, _prewarm_text)
from hermes.server.resources import (GiB, _read_int, device_used_before_us, host_kv_plan,  # noqa: F401
                                     host_memory_bytes, memory_plan, nvml_total_bytes)


def main(argv: list[str] | None = None) -> None:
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


if __name__ == "__main__":
    main()

"""Launch vLLM using the evaluator environment and the HERMES serving config."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import sys

from hermes.memory.runtime import GiB, device_used_before_us, host_kv_plan, memory_plan
from hermes.server.compliance import check_compliance
from hermes.server.config import build_argv, feature_env, load_config
from hermes.server.prewarm import prewarm_if_needed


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

    if not args.dry_run:
        prewarm_if_needed(args.config, cfg)
    pre = None if args.dry_run else device_used_before_us()
    plan = None if args.dry_run else memory_plan(cfg)
    if plan is not None:
        plan["preexisting_used_bytes"] = pre
    host_kv = host_kv_plan(cfg)
    cmd = build_argv(cfg, plan, host_kv)
    features = feature_env(cfg)
    env = {**os.environ, **features}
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
    chash = hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]
    print(f"[hermes] config={args.config} name={cfg.get('name')} config_hash={chash}", flush=True)
    if plan:
        print("[hermes] memory plan " + json.dumps(plan), flush=True)
    if h.get("host_kv_gib"):
        print("[hermes] host kv tier " + json.dumps(host_kv), flush=True)
    print("[hermes] exec " + shlex.join(cmd), flush=True)
    print("[hermes] features " + json.dumps(features), flush=True)
    if args.dry_run:
        return
    os.execvpe(cmd[0], cmd, env)


if __name__ == "__main__":
    main()

"""Synthetic run artifacts for the detectors (feature_check, final_run_gate): what a server start of the PRODUCTION
config writes, built from the launcher's own flag export and the controller's own installed line. CPU only.

`production_log()` = the launcher's `[hermes] features {json}` line for configs/production/submission.yaml plus one
activation line per requested feature, worded as the source logs it (format strings in src/hermes: vllm_plugin.py,
api_flush.py, fe_tok.py, gdn_bv8.py, pth_seg_patch.py, kernel_warm.py, last_layer_dce.py, prefix_defer.py), and the
SLO controller's real `installed (...)` line: slo_controller is imported in a child process whose environment is the
production feature_env, and install() runs on a stub vLLM Scheduler (options are read from the environment at import).
"""
from __future__ import annotations

import functools
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from hermes.server import launch  # noqa: E402

PROD_CONFIG = ROOT / "configs/production/submission.yaml"
PID = "[hermes] (pid 4242) "

# flag -> the line the feature writes when it is active (arguments are plausible values; the wording is the source's)
ACTIVATION = {
    "HERMES_EXPANDABLE_SEGMENTS": "plugin: torch allocator expandable_segments:True",
    "HERMES_EMBED_ON_CPU": "plugin: embed_on_cpu=copy patch installed on vllm.model_executor.models.qwen3_5.Qwen3_5Model",
    "HERMES_EMB_SO": "plugin: EMB-SO stream-ordered embedding gather active (8 pool threads)",
    "HERMES_GDN_BV8": "plugin: GDN-BV8 installed (SM80 + FP32 state: packed GDN decode BV 32 -> 8; 2 references rebound)",
    "HERMES_FE_TOK": "fe_tok: installed (min 65536 chars, 8 pieces)",
    "HERMES_API_FLUSH": "api_flush: installed (yields=3, AsyncMPClient.get_output_async)",
    "HERMES_PREFIX_DEFER": "plugin: prefix_defer installed (min_blocks=4, max_hold=60s)",
    "HERMES_PREFIX_PIN": "prefix_defer: junction pin on (max 30s, max 25% of the pool)",
    "HERMES_HOSTKV_PRIVATE": "plugin: host KV tier uses a private pinned tensor (no /dev/shm region)",
    "HERMES_PTH_SEG": "pth_seg: installed (Triton backend, per-token-head KV: decode rows stock kernel, prefill rows "
                      "SEG-FA2)",
    "HERMES_PTH_DEC": "pth_seg: split-KV decode kernel on (tile 64, warps 4, stages 2, waves 8, max seqs 64, max splits "
                      "32)",
    "HERMES_PTH_DEC_SPEC": "pth_seg: speculative rows on the split-KV decode kernel (k=1: ragged, up to 64 requests per "
                           "step)",
    "HERMES_KERNEL_WARM": "kernel_warm: done in 38.4 s (12 norm variants, segmented vs stock attention rel_l2 1.10e-03)",
    "HERMES_PTH_LLDCE": "lldce: installed (enabled=True)",
}


def prod_cfg() -> dict:
    return launch.load_config(PROD_CONFIG)


def prod_features() -> dict:
    return launch.feature_env(prod_cfg())


@functools.lru_cache(maxsize=None)
def slo_installed_line(env_items: tuple | None = None) -> str:
    """The controller's own `slo: installed (...)` line under `env` (default: the production feature_env)."""
    env = dict(prod_features() if env_items is None else env_items)
    code = (
        "import sys, types\n"
        "for m in ('vllm', 'vllm.v1', 'vllm.v1.core', 'vllm.v1.core.sched', 'vllm.v1.core.sched.scheduler'):\n"
        "    sys.modules[m] = types.ModuleType(m)\n"
        "class Scheduler:\n"
        "    def schedule(self): pass\n"
        "    def update_from_output(self, *a): pass\n"
        "sys.modules['vllm.v1.core.sched.scheduler'].Scheduler = Scheduler\n"
        "from hermes.scheduler import slo_controller\n"
        "slo_controller.install()\n")
    child_env = {k: v for k, v in os.environ.items() if not k.startswith("HERMES_")}
    child_env.update({k: str(v) for k, v in env.items()})
    child_env["PYTHONPATH"] = os.pathsep.join([str(ROOT / "src"), str(ROOT)])
    p = subprocess.run([sys.executable, "-c", code], env=child_env, capture_output=True, text=True, timeout=60,
                       check=True)
    lines = [l for l in p.stderr.splitlines() if "slo: installed (" in l]
    assert len(lines) == 1, p.stderr
    return lines[0]


def production_log(features: dict | None = None, drop=(), extra=(), prewarm: str = "") -> str:
    """server.log of a start of the production config: features line, every activation line except the flags in
    `drop`, the controller's real installed line, then `extra` lines (failures, runtime fallbacks)."""
    feats = prod_features() if features is None else features
    lines = [f"[hermes] config={PROD_CONFIG} name={feats.get('HERMES_CONFIG_NAME', 'x')}",
             "[hermes] features " + json.dumps(feats)]
    lines += [PID + text for flag, text in ACTIVATION.items() if flag not in drop and str(feats.get(flag, "0")) not in
              ("0", "", "False")]
    if "HERMES_SLO" not in drop:
        lines.append(slo_installed_line(None if features is None else tuple(sorted(features.items()))))
    lines += [PID + e for e in extra]
    return prewarm + "\n".join(lines) + "\n"

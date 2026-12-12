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
    "HERMES_GDN_TRIL_ILP": "gdn_tril: solve_tril BT=64 -> interleaved forward substitution (bit-identical per launch config; solve_tril, chunk, kda)",
    "HERMES_PTH_DEC_PAGE_SCALAR": "pth_seg: split-KV decode kernel on (tile 64, warps 4, stages 2, waves 8, max seqs 16, max splits 256, page scalar True, early V False)",
    "HERMES_HX_ATTN": "hx_attn: HX-PV2 hd256 prefill attention on (sm_80 128 x 64 tile, PV warps 4 x 2; bit-identical to vLLM FA2 on 5 self-check shapes)",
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
    "HERMES_PTH_DEC_CONV": "pth_seg: decode int8->bf16 by byte permute + packed FMA (CONV 1, bit-identical)",
    "HERMES_PTH_DEC_MERGE_DB": "pth_seg: split-KV merge tiled over the head dimension (DB 64; fp32 summation order differs)",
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


# ---------------------------------------------------------------------------------------------------------------
# a release-image run and its same-pod cold BF16 reference, as final_run_gate.evaluate reads them
# ---------------------------------------------------------------------------------------------------------------
IMAGE_ID = "sha256:" + "5e" * 32
GPU, HOST = "NVIDIA A100 80GB PCIe", "pod-regress"
MODEL_REV = "regress-checkpoint"
REF_CMD = ("vllm serve /model --served-model-name submission --dtype bfloat16 --kv-cache-dtype auto "
           "--disable-prefix-caching")


def _write_run(d: pathlib.Path, rows: dict, prov: dict, duration: float, extra: dict) -> pathlib.Path:
    """rows: id -> (input_tokens, output_tokens, ttft_ms, tpot_ms, score)"""
    d.mkdir(parents=True)
    reqs = [{"id": i, "kind": i.split("/")[0], "score": s, "error": None, "input_tokens": n_in, "output_tokens": n_out}
            for i, (n_in, n_out, _, _, s) in rows.items()]
    tasks = [{"seq": k, "id": i, "ttft_ms": ttft, "tpot_ms": tpot, "output_tokens": n_out}
             for k, (i, (_, n_out, ttft, tpot, _)) in enumerate(rows.items())]
    (d / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in reqs))
    (d / "tasks.json").write_text(json.dumps({"stages": [{"name": "x", "requests": tasks}]}))
    (d / "summary.json").write_text(json.dumps({"overall": {"num_requests": len(rows), "num_errors": 0,
                                                            "duration_s": duration,
                                                            "req_throughput": round(len(rows) / duration, 4),
                                                            "output_tok_throughput": round(
                                                                sum(r[1] for r in rows.values()) / duration, 2)}}))
    (d / "provenance.json").write_text(json.dumps(prov))
    for name, obj in extra.items():
        (d / name).write_text(obj if isinstance(obj, str) else json.dumps(obj))
    return d


def release_pair(tmp: pathlib.Path, seed: int = 0, n: int = 12, jit=(812, 812), server_log: str | None = None,
                 peak_gib: float = 22.7, slow: float = 2.0):
    """(candidate dir, reference dir) of a release run that passes every check of final_run_gate.evaluate, unless the
    arguments say otherwise: `jit` = Triton cache entries (at readiness, at the end) or None for no jit_cache.json,
    `server_log` = the candidate's server.log (default: a clean start of the production config), `slow` = the
    candidate's TTFT / TPOT as a multiple of the reference."""
    import random
    rng = random.Random(f"regress:release:{seed}")
    ref, cand = {}, {}
    for i in range(n):
        n_in, n_out = rng.randint(30_000, 200_000), rng.choice([3, 5, 40, 120, 900])
        rid = f"{'sum' if n_out > 128 else 'q'}/{seed * 100 + i}/0"
        t_ref, p_ref, score = n_in * 1.1e-4 * 1e3, 13.0 + n_in * 2e-5, rng.choice([0.5, 1.0])
        ref[rid] = (n_in, n_out, t_ref, p_ref, score)
        cand[rid] = (n_in, n_out, t_ref * slow, p_ref * slow, score)
    rprov = {"gpu": GPU, "host": HOST, "model_revision": MODEL_REV, "config_name": "ref-bf16-uncapped-cold", "server_cmd": REF_CMD,
             "memory_plan": {"cap_GiB": None}, "client": "single"}
    cprov = {"gpu": GPU, "host": HOST, "model_revision": MODEL_REV, "mode": "image-overlay", "image_id": IMAGE_ID, "startup_s": 203.0,
             "cache_state": "cold", "trace": False, "config_name": "v1.3.5-rc9-flush", "model_dir_unchanged": True}
    extra = {"gpu_mem.json": {"peak_used_GiB": peak_gib, "peak_device_used_GiB": peak_gib},
             "server.log": production_log() if server_log is None else server_log}
    if jit is not None:
        extra["jit_cache.json"] = {"at_ready": jit[0], "at_end": jit[1]}
    r = _write_run(tmp / "ref", ref, rprov, 600.0, {})
    c = _write_run(tmp / "cand", cand, cprov, 300.0, extra)
    return c, r


def gate_module():
    ev = ROOT / "benchmarks/evaluation"
    if str(ev) not in sys.path:
        sys.path.insert(0, str(ev))            # final_run_gate imports its siblings as top-level modules
    import final_run_gate
    return final_run_gate


def final_gate(cand: pathlib.Path, ref: pathlib.Path, cold: bool = True) -> dict:
    return gate_module().evaluate(cand, ref, IMAGE_ID, cold)

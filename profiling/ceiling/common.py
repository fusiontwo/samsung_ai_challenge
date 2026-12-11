"""Shared paths, tags and hardware figures for the performance-ceiling tools (CPU only, no torch).

Every number written by these tools carries one of three tags:
  MEASURED-A100-80GB  read from a file of an A100 80GB PCIe pod run (the path is given next to the number)
  NOMINAL             vendor figure (datasheet); never measured by the team on the evaluator card
  MODEL               arithmetic of these tools (FLOP / byte counts, compositions, simulations)
A MODEL number is never a measurement, also when all of its inputs are measured.
"""
from __future__ import annotations

import json
import os
import pathlib

MEASURED = "MEASURED-A100-80GB"
NOMINAL = "NOMINAL"
MODEL = "MODEL"
UNKNOWN = "UNKNOWN"

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
OUT = HERE


def model_dir() -> pathlib.Path:
    return pathlib.Path(os.environ.get("HERMES_MODEL_DIR", "/home/yereum/models/Qwen3.5-9B"))


def records_root() -> pathlib.Path:
    """Checkout that holds the measurement records (results/a100pod/...). This worktree is cut from the release commit
    and has only the records up to 2026-12-11 02:00; the main checkout has all of them (read-only here)."""
    env = os.environ.get("HERMES_RECORDS_ROOT")
    if env:
        return pathlib.Path(env)
    main = pathlib.Path("/home/yereum/proj/samsung_ai_challenge")
    return main if (main / "results/a100pod/20261211-rc9-holdout").is_dir() else REPO


# ---------------------------------------------------------------------------------------------------------------
# Hardware figures. NOMINAL = NVIDIA A100 datasheet values as quoted in the task and in the repo's records
# (docs/research/bubble_1210/README.md section 4, docs/research/hx_1211/final_validation_1211.md). None of them was
# measured on the evaluator card (A100 40GB PCIe): the team never had one.
# ---------------------------------------------------------------------------------------------------------------
GB = 1e9
GiB = float(1 << 30)

A100_40GB_PCIE = {
    "name": "NVIDIA A100 40GB PCIe (evaluator)",
    "tag": NOMINAL,
    "bf16_tensor_tflops": 312.0,      # dense FP16 / BF16 tensor core peak
    "tf32_tensor_tflops": 156.0,      # TF32 tensor core peak
    "fp32_tflops": 19.5,              # FP32 without tensor cores
    "hbm_GBps": 1555.0,
    "tdp_W": 250.0,
    "sm_clock_max_MHz": 1410.0,
    "l2_MB": 40.0,
    "pcie": "gen4 x16 (nominal 31.5 GB/s raw; NOT MEASURED on the evaluator host)",
    "note": "never measured by the team; power cap, clock under load, HBM and PCIe rates: UNKNOWN",
}
A100_80GB_PCIE = {
    "name": "NVIDIA A100 80GB PCIe (RunPod pods of 2026-12-10/11)",
    "tag": NOMINAL,
    "bf16_tensor_tflops": 312.0,
    "tf32_tensor_tflops": 156.0,
    "fp32_tflops": 19.5,
    "hbm_GBps": 1935.0,
    "tdp_W": 300.0,
    "sm_clock_max_MHz": 1410.0,
    "l2_MB": 40.0,
}


def write_json(path: pathlib.Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=1, sort_keys=False) + "\n")


def rel(path) -> str:
    """Path relative to the records root (or the repo) for provenance strings."""
    p = pathlib.Path(path)
    for root in (records_root(), REPO):
        try:
            return str(p.resolve().relative_to(root.resolve()))
        except ValueError:
            continue
    return str(p)

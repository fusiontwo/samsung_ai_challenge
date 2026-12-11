"""Failure 9: a kernel compiled while serving (Triton cache growth after readiness). CPU part: the detectors.

Records: 2026-12-09 (AGENTS.md): every image so far failed to start from an empty Triton cache at 262K -> JIT prewarm.
docs/forensics/v130_official_failure/README.md ("Open, not changed", audit R4): three kernels JIT-compiled on first
use after every fresh start, first chunks 0.72-1.90 s against 0.51-0.69 s steady. 2026-12-11 04:02 (AGENTS.md) and
docs/research/hx_1211/root_cause.md: native MTP measured with a kernel compile while serving (0.95 s stall).
rc5 / rc6 / rc9 A100 runs: "0 runtime Triton cache growth" is part of every release record since.

Protection (golden 35de7ca): prevention = `hermes.jit_prewarm` (`hermes.jit_prewarm: true`, mode profile) and
`src/hermes/engine/kernel_warm.py::run` (`HERMES_KERNEL_WARM=1`, every split-KV / speculative-row kernel class warmed at
start); detection = benchmarks/evaluation/final_run_gate.py::evaluate check `runtime_triton_jit` (the on-disk Triton
cache entries at readiness == at the end of the run, from jit_cache.json; release_check.sh runs it over the release
suite) and feature_check (kernel_warm FAILED / NOT done = MISMATCH).

NOT covered on CPU: whether a kernel really compiles while serving (GPU; tests/correctness/test_kernel_warm.py exists:
GPU part NOT RUN here). feature_check does NOT judge cache growth for the production prewarm mode "profile" (only for
"full"); the release gate is the only automatic line for it.
"""
import pytest

import detector_lib as dl


def test_production_config_prewarms_and_warms_every_kernel_class_at_start():
    cfg, feats = dl.prod_cfg(), dl.prod_features()
    assert cfg["hermes"].get("jit_prewarm") is True
    assert feats["HERMES_JIT_PREWARM_MODE"] in ("profile", "full")
    assert feats["HERMES_KERNEL_WARM"] == "1"


def test_a_clean_release_run_passes_the_release_gate(tmp_path):
    g = dl.final_gate(*dl.release_pair(tmp_path, seed=1))
    assert g["verdict"] == "PASS", g["checks"]


@pytest.mark.parametrize("at_ready, grown", [(0, 1), (812, 1), (812, 3), (1500, 40)])
def test_triton_cache_growth_while_serving_fails_the_release_gate(tmp_path, at_ready, grown):
    g = dl.final_gate(*dl.release_pair(tmp_path, seed=at_ready + grown, jit=(at_ready, at_ready + grown)))
    assert g["verdict"] == "FAIL"
    assert [k for k, v in g["checks"].items() if v == "FAIL"] == ["runtime_triton_jit"], g["checks"]


@pytest.mark.parametrize("jit", [(None, 812), ("812", "812")])
def test_an_unrecorded_cache_state_is_not_a_pass(tmp_path, jit):
    g = dl.final_gate(*dl.release_pair(tmp_path, jit=jit))
    assert g["checks"]["runtime_triton_jit"] == "FAIL" and g["verdict"] == "FAIL"


def test_a_run_without_jit_cache_json_is_not_measured(tmp_path):
    c, r = dl.release_pair(tmp_path, jit=None)
    assert dl.gate_module().check_run(c, r, dl.IMAGE_ID, True)["verdict"] == "NOT MEASURED"


@pytest.mark.parametrize("line", [
    "kernel_warm: FAILED in 40.1 s (12 norm variants, segmented vs stock attention rel_l2 3.00e-01)",
    "kernel_warm: NOT done (RuntimeError: CUDA error: out of memory)"])
def test_a_start_whose_kernel_warm_failed_fails_the_release_gate(tmp_path, line):
    log = dl.production_log(drop={"HERMES_KERNEL_WARM"}, extra=[line])
    g = dl.final_gate(*dl.release_pair(tmp_path, server_log=log))
    assert g["checks"]["features"] == "FAIL" and g["verdict"] == "FAIL"

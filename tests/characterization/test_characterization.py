"""Characterisation of golden (v1.3.5, 35de7ca): regenerate every snapshot and compare it with the fixture.

Each harness runs in its own interpreter (as from the command line), so no state of other tests can leak in and the
fixtures are compared exactly as `python tests/characterization/<harness>.py --check` compares them.

  launcher_snapshot.py   every YAML under configs/ through the launcher: compliance verdict (error texts), exact
                         `vllm serve` argv, the full environment of os.execvpe, memory plan, host KV plan, JIT prewarm
                         passes, stdout; the production config on 7 simulated hosts and 6 cache / environment states;
                         synthetic configs for unreached branches and 22 configs that must be rejected
  plugin_inventory.py    every environment variable the sources touch (name, role, default, parser, function), and
                         register() under recording stubs of vLLM / torch / triton for the environment of every accepted
                         config: ordered patches + log lines, option constants that differ from the defaults
  decision_trace.py      the SLO controller + prefix_defer driven by benchmarks/sim/ctrl_sim.py over 23 cases with the
                         production option set (checked against a fresh import under the production environment)
  feature_flags.py       docs/architecture/feature_flags.json is current (locations may change in a refactor; the
                         file is regenerated, never edited by hand)

NOT covered (needs the GPU comparison of a refactored image against golden): that the patches still fit the real
vLLM 0.34 classes and run (tensors, kernels, CUDA graphs, numerics, token outputs), patches applied lazily at run time
(e.g. inside load_weights, the attention builders, the model runner), the API server / SSE path (FE-TOK pieces,
API-FLUSH yields), the real scheduler and KV manager under the controller (the simulator never drafts n-gram tokens,
does not pad decode-only steps to 1 + k, assumes a 1,088-token page and models step times), the JIT prewarm
subprocesses themselves (replaced by fakes), NVML / cgroup reads on a real host, and memory use.
"""
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent


@pytest.mark.parametrize("harness", ["launcher_snapshot", "plugin_inventory", "decision_trace", "feature_flags"])
def test_snapshot_identical(harness):
    p = subprocess.run([sys.executable, str(HERE / f"{harness}.py"), "--check"], capture_output=True, text=True,
                       cwd=HERE.parents[1], timeout=900)
    assert p.returncode == 0, f"{harness} differs from its fixture:\n{p.stdout[-6000:]}\n{p.stderr[-3000:]}"

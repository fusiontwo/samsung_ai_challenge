"""The pod queue scripts of the current session (scripts/runpod/q29..q33) refer only to things that exist.

A queue script runs on a rented GPU: a config path or a scenario name that does not exist costs approved minutes
(2026-12-10 22:19 KST: the session was started with a script name that did not resolve and the chain ran nothing)."""
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
QUEUES = sorted((ROOT / "scripts/runpod").glob("q29_*.sh")) + sorted((ROOT / "scripts/runpod").glob("q3[0-5]_*.sh"))
LIBS = [ROOT / "scripts/runpod" / n for n in ("lib_campaign.sh", "lib_slo.sh", "lib_image.sh", "lib_session.sh",
                                              "lib_ledger.sh", "image_overlay_ledger.sh")]


def test_there_are_queue_scripts():
    assert len(QUEUES) >= 4, QUEUES


@pytest.mark.parametrize("path", QUEUES + LIBS, ids=lambda p: p.name)
def test_bash_syntax(path):
    r = subprocess.run(["bash", "-n", str(path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("path", QUEUES, ids=lambda p: p.name)
def test_configs_scenarios_and_sources_exist(path):
    text = path.read_text()
    for cfg in re.findall(r"\$\(cfg ([A-Za-z0-9_./-]+)\)", text):
        assert (ROOT / "configs" / cfg).is_file(), cfg
    loadgen = (ROOT / "benchmarks/stress/loadgen.py").read_text()
    for sc in re.findall(r"--scenario ([a-z0-9-]+)", text):
        assert f'"{sc}":' in loadgen, sc
    for src in re.findall(r"^source (/root/hermes/\S+)", text, flags=re.M):
        assert (ROOT / src.removeprefix("/root/hermes/")).is_file(), src
    for tool in re.findall(r"\.venv/bin/python (benchmarks/\S+\.py)", text):
        assert (ROOT / tool).is_file(), tool


def test_helpers_used_by_the_queues_are_defined():
    defined = set()
    for lib in LIBS:
        defined |= set(re.findall(r"^([a-z_0-9]+)\(\) *\{", lib.read_text(), flags=re.M))
    for path in QUEUES:
        text = path.read_text()
        local = set(re.findall(r"^([a-z_0-9]+)\(\) *\{", text, flags=re.M))
        for name in ("irun", "slo", "slo_table", "started", "art", "jitstall", "kvsrc", "kvpool", "spec", "shed",
                     "refline", "pod_within", "age", "bundle_id", "cpa", "slo_all", "slo_att", "ok_in_ledger", "elapsed_min", "_l", "cfg"):
            if re.search(rf"(^|[ ;(\"]){name}( |$|\))", text, flags=re.M):
                assert name in defined | local, (path.name, name)


def test_arm_names_resolve_to_configs():
    arms = ROOT / "artifacts/image_overlay/SPEC_ARMS"
    if not arms.exists():
        pytest.skip("no SPEC_ARMS file")
    for arm in arms.read_text().split():
        assert (ROOT / f"configs/experiments/a100/exp_v132_{arm}.yaml").is_file(), arm

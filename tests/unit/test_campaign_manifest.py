"""scripts/runpod/campaign_manifest.py: a manifest is refused when it no longer describes what the pod would run."""
import importlib.util
import json
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("campaign_manifest", ROOT / "scripts/runpod/campaign_manifest.py")
cm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cm)


def _git(root, *a):
    subprocess.run(["git", "-C", str(root), "-c", "user.name=t", "-c", "user.email=t@t", *a], check=True,
                   capture_output=True)


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "configs/a").mkdir(parents=True)
    (tmp_path / "configs/a/arm.yaml").write_text("x: 1\n")
    (tmp_path / "configs/ref.yaml").write_text("ref: 1\n")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/q1.sh").write_text("echo 1\n")
    (tmp_path / "scripts/q2.sh").write_text("echo 2\n")
    for n, i in (("cand", "sha256:aaa"), ("fb", "sha256:bbb")):
        d = tmp_path / "artifacts/image_overlay" / n
        d.mkdir(parents=True)
        (d / "manifest.json").write_text(json.dumps({"image": {"id": i, "revision": "r"}}))
    (tmp_path / ".gitignore").write_text("artifacts/\n")
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "add", "-A")
    _git(tmp_path, "commit", "-q", "-m", "c")
    return tmp_path


def _plan(**over):
    p = {"campaign_id": "t", "target_gpu_sku": [{"sku": "A100 80GB PCIe", "request_files": ["r.json"]}],
         "approved_budget": {"pod_minutes": 160, "usd_per_hour": 2.09},
         "maximum_runtime": {"cap_min": 150, "deadman_min": 158},
         "images": {"candidate": "cand", "fallback": "fb", "arm": None},
         "runtime_configs": ["a/arm.yaml"], "reference_ids": {"R1": {"config": "configs/ref.yaml"}},
         "workload_ids": {"T1": "official sample"}, "queues": ["scripts/q1.sh", "scripts/q2.sh"],
         "experiment_order": [{"run": "a", "queue": "scripts/q1.sh", "est_min": 70},
                              {"run": "b", "queue": "scripts/q2.sh", "est_min": 60}],
         "expected_measurements": ["x"], "stop_conditions": ["y"], "fallback_conditions": ["z"],
         "artifact_output_path": "results/x", "watchdog_configuration": {}}
    p.update(over)
    return p


def _man(tree, **over):
    plan = _plan(**over)
    return {**plan, "derived": cm.derive(plan, tree)}


def test_fresh_manifest_matches(tree):
    man = _man(tree)
    assert cm.problems(man, tree, first_queue="scripts/q1.sh", cap=150, deadman=158) == []
    assert man["derived"]["image_ids"]["candidate"]["image_id"] == "sha256:aaa"
    assert man["derived"]["image_ids"]["arm"] is None


def test_changed_queue_config_or_image_is_refused(tree):
    man = _man(tree)
    (tree / "scripts/q2.sh").write_text("echo changed\n")
    bad = cm.problems(man, tree)
    assert any("uncommitted" in b for b in bad) and any("queue_sha256" in b for b in bad)
    _git(tree, "commit", "-qam", "c2")
    assert any("git_commits" in b for b in cm.problems(man, tree))
    man = _man(tree)
    (tree / "artifacts/image_overlay/cand/manifest.json").write_text(json.dumps({"image": {"id": "sha256:ccc"}}))
    assert any("image_ids" in b for b in cm.problems(man, tree))


def test_budget_and_launcher_arguments(tree):
    assert any("beyond the approved" in b for b in
               cm.problems(_man(tree, maximum_runtime={"cap_min": 150, "deadman_min": 170}), tree))
    assert any("not below the deadman" in b for b in
               cm.problems(_man(tree, maximum_runtime={"cap_min": 158, "deadman_min": 158}), tree))
    man = _man(tree)
    assert any("starts with" in b for b in cm.problems(man, tree, first_queue="scripts/q2.sh"))
    assert any("launcher cap" in b for b in cm.problems(man, tree, cap=140))
    assert any("launcher deadman" in b for b in cm.problems(man, tree, deadman=200))
    long = _man(tree, experiment_order=[{"run": "a", "queue": "scripts/q1.sh", "est_min": 200}])
    assert any("add up to" in b for b in cm.problems(long, tree))
    stray = _man(tree, experiment_order=[{"run": "a", "queue": "scripts/q9.sh", "est_min": 1}])
    assert any("not in the manifest's queues" in b for b in cm.problems(stray, tree))


def test_missing_fields(tree):
    man = _man(tree)
    del man["stop_conditions"]
    assert cm.problems(man, tree) == ["missing field: stop_conditions"]

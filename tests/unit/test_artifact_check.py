"""Release-artifact gate (D8): only a release-mode run of the image to be pushed counts."""
import importlib.util
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("artifact_check", ROOT / "benchmarks/evaluation/artifact_check.py")
ac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ac)

IMG = "sha256:" + "a" * 64
GOOD = {"mode": "image-overlay", "image_id": IMG, "trace": False, "startup_s": 297, "model_dir_unchanged": True,
        "config_name": "v1.3.2-parity", "overlay_site_drift": [], "inherited_from_shell": []}


def test_release_mode_run_of_the_image_passes():
    r = ac.check(dict(GOOD), IMG)
    assert r["ok"] and not r["problems"]


def test_source_install_run_is_not_the_artifact():
    r = ac.check({"config_name": "v1.3.0-exact", "git_commit": "cb7169f"}, IMG)
    assert not r["ok"] and any("source install" in p for p in r["problems"])


def test_arm_traced_other_image_and_slow_start_fail():
    assert any("ARM" in p for p in ac.check({**GOOD, "mode": "image-overlay-arm", "config_override": "/x.yaml"}, IMG)["problems"])
    assert any("tracing" in p for p in ac.check({**GOOD, "trace": True}, IMG)["problems"])
    assert any("not the image to release" in p for p in ac.check({**GOOD, "image_id": "sha256:" + "b" * 64}, IMG)["problems"])
    assert any("startup 901" in p for p in ac.check({**GOOD, "startup_s": 901}, IMG)["problems"])
    assert any("model directory" in p for p in ac.check({**GOOD, "model_dir_unchanged": False}, IMG)["problems"])
    assert any("inherited" in p for p in ac.check({**GOOD, "inherited_from_shell": ["HERMES_STEP_TRACE"]}, IMG)["problems"])


def test_site_drift_is_reported_not_failed():
    r = ac.check({**GOOD, "overlay_site_drift": ["extra: /usr/lib/python3/dist-packages/foo"]}, IMG)
    assert r["ok"] and r["facts"]["site_drift"] == 1 and any("site drift" in n for n in r["notes"])


def test_docker_run_of_the_image_counts():
    r = ac.check({"mode": "docker", "image": "hermes:v1.3.2", "image_id": IMG, "config_override": None}, IMG)
    assert r["ok"] and any("docker run" in n for n in r["notes"])
    r = ac.check({"mode": "docker", "image": "hermes:v1.3.2", "image_id": IMG,
                  "config_override": "/opt/hermes/configs/experiments/dev/dev_submission.yaml"}, IMG)
    assert not r["ok"] and any("ARM" in p for p in r["problems"])
    # a docker run from before the mode was recorded cannot prove which config ran
    assert not ac.check({"image": "hermes:v1.3.2", "image_id": IMG}, IMG)["ok"]

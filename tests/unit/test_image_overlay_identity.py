"""Pushed-image identity check (scripts/release/verify_pushed_identity.py) and the shell entry points of the
release-artifact overlay: offline, no docker, no registry.

The identity check answers one question after an approved push: is the tag in the registry byte for byte the image
that was validated? It must FAIL on any differing digest and must not pass by skipping.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "release"))
import verify_pushed_identity as vpi  # noqa: E402


def dg(b: bytes) -> str:
    return "sha256:" + hashlib.sha256(b).hexdigest()


def make_image(n_base=3, n_own=2, seed="A"):
    """Documents of a pushed image as a registry serves them, and the bundle manifest that describes the same image."""
    layers = [dg(f"{seed if i >= n_base else 'base'}-layer-{i}".encode()) for i in range(n_base + n_own)]
    diff_ids = [dg(f"{seed if i >= n_base else 'base'}-diff-{i}".encode()) for i in range(n_base + n_own)]
    cfg = {"config": {"Entrypoint": ["/opt/hermes/entrypoint.sh"], "Env": ["PATH=/bin", "PORT=8000"],
                      "WorkingDir": "/vllm-workspace", "Labels": {"org.opencontainers.image.revision": "abc123"}},
           "rootfs": {"type": "layers", "diff_ids": diff_ids}}
    cfg_raw = json.dumps(cfg).encode()
    man_raw = json.dumps({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.manifest.v1+json",
                          "config": {"digest": dg(cfg_raw), "size": len(cfg_raw)},
                          "layers": [{"digest": d, "size": 1} for d in layers]}, indent=2).encode()
    att = dg(f"{seed}-attestation".encode())
    idx_raw = json.dumps({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json", "manifests": [
        {"digest": dg(man_raw), "platform": {"architecture": "amd64", "os": "linux"}},
        {"digest": att, "platform": {"architecture": "unknown", "os": "unknown"},
         "annotations": {"vnd.docker.reference.type": "attestation-manifest"}}]}, indent=2).encode()
    bundle = {"image": {"id": dg(idx_raw), "index_digest": dg(idx_raw), "manifest_digest": dg(man_raw),
                        "config_digest": dg(cfg_raw), "revision": "abc123", "other_manifests": [{"digest": att}]},
              "layers": {"total": n_base + n_own, "base": n_base, "own": n_own, "diff_ids": diff_ids, "digests": layers},
              "own_layers": [{"digest": d} for d in layers[n_base:]],
              "config": {"Entrypoint": ["/opt/hermes/entrypoint.sh"], "Cmd": None, "Env": ["PATH=/bin", "PORT=8000"],
                         "WorkingDir": "/vllm-workspace", "User": ""}}
    return {"index": idx_raw, "manifest": man_raw, "config": cfg, "bundle": bundle, "id": dg(idx_raw)}


def run(img, served=None, local="same", tag="v9"):
    served = served or {"index": img["index"], "manifest": img["manifest"], "image": img["config"], "digest": img["id"]}
    if local == "same":
        local = {"Id": img["id"], "RootFS": {"Layers": img["bundle"]["layers"]["diff_ids"]},
                 "RepoTags": [f"ghcr.io/fusiontwo/fusiontwo1ssai:{tag}", "hermes:" + tag]}
    return vpi.compare(img["id"], tag, img["bundle"], served, local,
                       {"index": img["index"], "manifest": img["manifest"]})


def failed(r):
    return [item for item, ok, _ in r.rows if ok is False]


def test_identical_push_passes_every_item(capsys):
    r = run(make_image())
    assert r.failed == 0 and len(r.rows) >= 18 and all(ok is True for _, ok, _ in r.rows)
    out = capsys.readouterr().out
    assert "PASS  registry index digest of :v9 == image id" in out and "FAIL" not in out


def test_another_image_under_the_tag_fails_on_index_manifest_config_and_own_layers(capsys):
    a, b = make_image(seed="A"), make_image(seed="B")
    r = run(a, served={"index": b["index"], "manifest": b["manifest"], "image": b["config"], "digest": b["id"]})
    f = failed(r)
    assert "registry index digest of :v9 == image id" in f and "linux/amd64 manifest digest" in f
    assert "config digest" in f and "own layer digests" in f and "layer digests, all, in order" in f
    assert "base layer digests" not in f          # same base: the difference is located in the own layers
    assert "served config diff_ids" in f


def test_one_changed_layer_is_found_even_when_everything_else_matches():
    a = make_image()
    man = json.loads(a["manifest"])
    man["layers"][-1]["digest"] = dg(b"rebuilt layer")
    man_raw = json.dumps(man, indent=2).encode()
    idx = json.loads(a["index"])
    idx["manifests"][0]["digest"] = dg(man_raw)
    idx_raw = json.dumps(idx, indent=2).encode()
    r = run(a, served={"index": idx_raw, "manifest": man_raw, "image": a["config"], "digest": dg(idx_raw)})
    assert {"own layer digests", "linux/amd64 manifest digest", "registry index digest of :v9 == image id"} <= set(failed(r))


def test_manifest_bytes_that_do_not_match_the_index_fail():
    a = make_image()
    r = run(a, served={"index": a["index"], "manifest": a["manifest"] + b" ", "image": None, "digest": None})
    assert failed(r) == ["served manifest bytes hash to the digest in the index"]


def test_missing_documents_are_failures_or_explicit_skips_never_silent_passes(capsys):
    a = make_image()
    r = run(a, served={"index": a["index"], "manifest": None, "image": None, "digest": None})
    assert "linux/amd64 manifest fetched" in failed(r)
    r = run(a, served={"index": a["index"], "manifest": a["manifest"], "image": None, "digest": None}, local=None)
    assert r.failed == 0
    skipped = [item for item, ok, _ in r.rows if ok is None]
    assert skipped == ["local docker image id", "served image config (diff_ids, Entrypoint, Env)"]
    assert "SKIP  local docker image id" in capsys.readouterr().out


def test_trailing_newline_of_the_cli_is_tolerated_and_wrong_local_image_fails():
    a = make_image()
    r = run(a, served={"index": a["index"] + b"\n", "manifest": a["manifest"] + b"\n", "image": a["config"],
                       "digest": a["id"]})
    assert r.failed == 0
    r = run(a, local={"Id": dg(b"other"), "RootFS": {"Layers": []}, "RepoTags": ["hermes:v8"]})
    assert set(failed(r)) == {"local docker image id", "local diff_ids == bundle diff_ids", "local image carries a tag :v9"}


def test_bundle_of_another_image_fails_first():
    a, b = make_image(seed="A"), make_image(seed="B")
    r = vpi.compare(a["id"], "v9", b["bundle"], {"index": a["index"], "manifest": a["manifest"], "image": None,
                                                 "digest": None}, None, {})
    assert failed(r)[0] == "bundle is the image named on the command line (manifest.json image.id)"


def test_image_config_shapes():
    cfg = {"rootfs": {"diff_ids": []}}
    assert vpi.image_config(cfg) is cfg
    assert vpi.image_config({"linux/amd64": cfg, "unknown/unknown": {}}) is cfg
    assert vpi.image_config(None) is None and vpi.image_config({"linux/arm64": cfg}) is None


def test_cli_offline_with_saved_documents(tmp_path, capsys):
    a = make_image()
    bundle, served = tmp_path / "bundle", tmp_path / "served"
    (bundle / "oci").mkdir(parents=True)
    served.mkdir()
    (bundle / "manifest.json").write_text(json.dumps(a["bundle"]))
    (bundle / "oci/index.json").write_bytes(a["index"])
    (bundle / "oci/manifest.json").write_bytes(a["manifest"])
    (served / "index.json").write_bytes(a["index"])
    (served / "manifest.json").write_bytes(a["manifest"])
    assert vpi.main(["--image-id", a["id"][7:], "--tag", "v9", "--bundle", str(bundle), "--served", str(served)]) == 0
    out = capsys.readouterr().out
    assert "PASS  registry index is byte-identical to the validated one" in out
    assert out.strip().splitlines()[-1].startswith("IDENTITY PASS items=")
    (served / "index.json").write_bytes(make_image(seed="B")["index"])
    assert vpi.main(["--image-id", a["id"], "--tag", "v9", "--bundle", str(bundle), "--served", str(served)]) == 1
    assert capsys.readouterr().out.strip().splitlines()[-1].startswith("IDENTITY FAIL")
    (served / "index.json").unlink()
    assert vpi.main(["--image-id", a["id"], "--tag", "v9", "--bundle", str(bundle), "--served", str(served)]) == 1


# ---------------------------------------------------------------- shell entry points
SCRIPTS = ["scripts/runpod/image_overlay_apply.sh", "scripts/runpod/pod_image_bench.sh",
           "scripts/runpod/image_overlay_ledger.sh", "scripts/release/verify_pushed_identity.sh",
           "scripts/release/overlay_equivalence_proof.sh", "scripts/release/overlay_bench_selftest.sh"]


@pytest.mark.parametrize("script", SCRIPTS)
def test_shell_scripts_parse_and_are_defensive(script):
    assert subprocess.run(["bash", "-n", str(ROOT / script)]).returncode == 0
    text = (ROOT / script).read_text()
    if not script.endswith("_ledger.sh"):      # the ledger file is sourced into the caller's shell
        assert "set -uo pipefail" in text


@pytest.mark.parametrize("script", ["scripts/release/verify_pushed_identity.sh", "scripts/release/verify_pushed_identity.py",
                                    "scripts/release/image_manifest.py", "scripts/release/image_overlay.py",
                                    "scripts/runpod/pod_image_bench.sh", "scripts/runpod/image_overlay_apply.sh"])
def test_release_tools_never_push_login_or_pull(script):
    """The tools read: no command that writes to a registry, authenticates or downloads may appear in them."""
    code = [ln for ln in (ROOT / script).read_text().splitlines() if not ln.lstrip().startswith("#")]
    text = "\n".join(code)
    for forbidden in ("docker push", "docker login", "imagetools create", "docker pull", "docker tag", "buildx build",
                      '"push"', '"login"', '"pull"', "curl -X POST https", "runpodctl", "api.runpod"):
        assert forbidden not in text, f"{script}: {forbidden}"


def test_pod_image_bench_usage_errors_exit_2_before_touching_anything(tmp_path):
    sh = str(ROOT / "scripts/runpod/pod_image_bench.sh")
    env = {"PATH": os.environ["PATH"]}
    assert subprocess.run(["bash", sh], capture_output=True, env=env).returncode == 2
    assert subprocess.run(["bash", sh, "--bogus", "a", "b"], capture_output=True, env=env).returncode == 2
    r = subprocess.run(["bash", sh, str(tmp_path / "nobundle"), str(tmp_path / "out")], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "no bundle" in r.stderr and not (tmp_path / "out").exists()
    (tmp_path / "b").mkdir()
    (tmp_path / "b/manifest.json").write_text("{}")
    for args in (["--config", "relative.yaml"], ["--uid", "root"], ["--config"]):
        r = subprocess.run(["bash", sh, *args, str(tmp_path / "b"), str(tmp_path / "out")], capture_output=True, text=True, env=env)
        assert r.returncode == 2, args
    r = subprocess.run(["bash", sh, str(tmp_path / "b"), str(tmp_path / "out"), "nsyswin:1:2:x"], capture_output=True, text=True, env=env)
    assert r.returncode == 2 and "unknown client" in r.stderr
    assert not (tmp_path / "out").exists()
    r = subprocess.run(["bash", sh, "--help"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "--config PATH" in r.stdout and "--trace" in r.stdout and "--warm" in r.stdout and "--uid N" in r.stdout


@pytest.mark.skipif(os.geteuid() == 0, reason="needs a non-root user")
def test_apply_refuses_without_root_and_without_bundle(tmp_path):
    sh = str(ROOT / "scripts/runpod/image_overlay_apply.sh")
    r = subprocess.run(["bash", sh, str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 2 and "no bundle" in r.stderr
    (tmp_path / "manifest.json").write_text("{}")
    r = subprocess.run(["bash", sh, str(tmp_path)], capture_output=True, text=True)
    assert r.returncode == 2 and "must run as root" in r.stderr
    r = subprocess.run(["bash", sh, "--help"], capture_output=True, text=True)
    assert r.returncode == 0 and "image_overlay_apply.sh DIR" in r.stdout


def _ledger_run(tmp_path, stub_body: str, write_files: str, *opts):
    """run_image in a scratch checkout: the real lib_ledger.sh + image_overlay_ledger.sh, a stub pod_image_bench.sh."""
    (tmp_path / "scripts/runpod").mkdir(parents=True, exist_ok=True)
    stub = tmp_path / "scripts/runpod/pod_image_bench.sh"
    stub.write_text("#!/usr/bin/env bash\n" + 'echo "ARGS $*" > "$PWD/stub_args.txt"\n'
                    'for a in "$@"; do case "$a" in --*|/*x.yaml|[0-9]*) ;; *) POS+=("$a");; esac; done\n'
                    'OUT="${POS[1]}"; mkdir -p "$OUT"\n' + write_files + "\n" + stub_body + "\n")
    stub.chmod(0o755)
    script = (f'export LEDGER="{tmp_path}/ledger.tsv"; source "{ROOT}/scripts/runpod/lib_ledger.sh"; '
              f'source "{ROOT}/scripts/runpod/image_overlay_ledger.sh"; '
              f'run_image t1 "{tmp_path}/res/t1" "{tmp_path}/bundles/v1.3.2-rc1" official {" ".join(opts)}; echo "rc=$?"')
    r = subprocess.run(["bash", "-c", script], capture_output=True, text=True, cwd=tmp_path)
    line = (tmp_path / "ledger.tsv").read_text().strip().splitlines()[-1].split("\t")
    return r, line


OK_FILES = ('echo \'{"overall": {"num_requests": 2, "num_errors": 0, "req_throughput": 0.1}}\' > "$OUT/summary.json"; '
            'printf "{}\\n{}\\n" > "$OUT/requests.jsonl"; '
            'echo \'{"mode": "image-overlay", "startup_s": 301, "image_id": "sha256:d4da7f59d5c6ef14"}\' > "$OUT/provenance.json"')


def test_run_image_files_an_ok_run_with_the_image_in_the_config_column(tmp_path):
    r, line = _ledger_run(tmp_path, "exit 0", OK_FILES)
    assert "rc=0" in r.stdout
    assert line[1:6] == ["run", "t1", "image:v1.3.2-rc1", "official", "OK"]
    assert "requests=2 lines=2 errors=0" in line[6] and "mode=image-overlay startup_s=301" in line[6]
    assert (tmp_path / "stub_args.txt").read_text().split() == ["ARGS", f"{tmp_path}/bundles/v1.3.2-rc1",
                                                                   f"{tmp_path}/res/t1", "official"]


def test_run_image_marks_arms_mismatches_and_failures(tmp_path):
    r, line = _ledger_run(tmp_path, "exit 0", OK_FILES, "--trace", "--config", "/root/hermes/configs/x.yaml")
    assert line[3] == "image:v1.3.2-rc1 --trace --config /root/hermes/configs/x.yaml" and line[5] == "OK"
    assert (tmp_path / "stub_args.txt").read_text().split()[1:4] == ["--trace", "--config", "/root/hermes/configs/x.yaml"]
    (tmp_path / "ledger.tsv").unlink()
    mism = OK_FILES + ('; echo "FEATURE MISMATCH (features_active.json)" > "$OUT/warnings.txt"; '
                       'echo \'{"not_active": [{"flag": "HERMES_EMB_SO"}]}\' > "$OUT/features_active.json"')
    r, line = _ledger_run(tmp_path, "exit 0", mism)
    assert line[5] == "MISMATCH" and "HERMES_EMB_SO" in line[6] and "rc=1" in r.stdout
    (tmp_path / "ledger.tsv").unlink()
    r, line = _ledger_run(tmp_path, 'echo "STARTUP FAIL not ready within 900 s (evaluator limit)"; exit 3', ":")
    assert line[5] == "FAIL" and "rc=3" in line[6] and "STARTUP FAIL not ready within 900 s" in line[6]

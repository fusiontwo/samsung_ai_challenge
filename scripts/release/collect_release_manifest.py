#!/usr/bin/env python3
"""Collect the reproducibility manifest of one release image (CPU only, no GPU, no network).

    scripts/release/collect_release_manifest.py IMAGE GIT_REV --out docs/release/v1.3.5

Reads the local Docker image and the git revision it was built from, and writes

    manifest.json     identity, base image, toolchain versions, file hashes, environment, launcher command, features
    pip_freeze.txt    every Python distribution in the image
    image_history.txt the layer history (commands)

The manifest states what was CHECKED (image source == git source, config == git config) next to what was only READ.
It never pushes, pulls or changes the image. A remote digest can be added with --remote-ref (needs registry access).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import tempfile

VERSION_PROBE = r"""
import json, importlib.metadata as m, sys, platform
names = ["vllm", "torch", "triton", "transformers", "tokenizers", "flashinfer-python", "numpy", "safetensors",
         "fastapi", "uvicorn", "uvloop", "pydantic", "xgrammar", "numba", "hermes"]
out = {"python": platform.python_version()}
for n in names:
    try:
        out[n] = m.version(n)
    except Exception:
        out[n] = None
try:
    import torch
    out["torch_cuda"] = torch.version.cuda
    out["torch_cudnn"] = torch.backends.cudnn.version()
    out["torch_git"] = torch.version.git_version
except Exception as e:
    out["torch_import_error"] = repr(e)[:200]
print(json.dumps(out))
"""

IMAGE_FILES = [
    "/opt/hermes/entrypoint.sh",
    "/opt/hermes/lib/libkvx.so",
    "/opt/hermes/lib/libembso.so",
    "/opt/hermes/configs/production/submission.yaml",
]

ENV_PREFIXES = ("HERMES", "VLLM", "HF_", "TRANSFORMERS", "MODEL_PATH", "PORT", "SERVED", "CUDA", "NV_CUDA",
                "TORCH_CUDA", "DO_NOT_TRACK", "LD_LIBRARY_PATH", "NVIDIA_VISIBLE", "NVIDIA_DRIVER_CAP")


def sh(*cmd: str, check: bool = True, **kw) -> str:
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if check and r.returncode != 0:
        raise SystemExit(f"command failed ({r.returncode}): {' '.join(cmd)}\n{r.stderr[-2000:]}")
    return r.stdout


def sha256_file(p: pathlib.Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tree_hash(root: pathlib.Path) -> tuple[str, int]:
    """sha256 over (relative path, file sha256) of every file except caches; order-independent of the filesystem."""
    h = hashlib.sha256()
    n = 0
    for p in sorted(root.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            h.update(p.relative_to(root).as_posix().encode() + b"\0" + sha256_file(p).encode() + b"\n")
            n += 1
    return h.hexdigest(), n


def docker_run(image: str, script: str) -> str:
    return sh("docker", "run", "--rm", "--network", "none", "--entrypoint", "bash", image, "-c", script)


def git_tree(rev: str, path: str, dest: pathlib.Path, repo: pathlib.Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    tar = subprocess.run(["git", "-C", str(repo), "archive", rev, path], capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(dest)], input=tar, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("git_rev")
    ap.add_argument("--out", required=True, type=pathlib.Path)
    ap.add_argument("--repo", default=".", type=pathlib.Path)
    ap.add_argument("--remote-ref", help="registry reference to compare with the local image (docker buildx imagetools)")
    args = ap.parse_args()
    out: pathlib.Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    repo = args.repo.resolve()

    insp = json.loads(sh("docker", "image", "inspect", args.image))[0]
    cfg = insp["Config"]
    full_rev = sh("git", "-C", str(repo), "rev-parse", f"{args.git_rev}^{{commit}}").strip()
    m: dict = {
        "schema": "hermes.release_manifest/1",
        "image": {
            "ref": args.image,
            "id": insp["Id"],
            "repo_digests": insp.get("RepoDigests", []),
            "created": insp.get("Created"),
            "architecture": f"{insp.get('Os')}/{insp.get('Architecture')}",
            "size_bytes": insp.get("Size"),
            "layers": len(insp["RootFS"]["Layers"]),
            "top_layer": insp["RootFS"]["Layers"][-1],
            "labels": cfg.get("Labels") or {},
            "entrypoint": cfg.get("Entrypoint"),
            "cmd": cfg.get("Cmd"),
            "user": cfg.get("User") or "(root)",
            "exposed_ports": sorted((cfg.get("ExposedPorts") or {}).keys()),
        },
        "git": {
            "rev": full_rev,
            "subject": sh("git", "-C", str(repo), "log", "-1", "--format=%s", full_rev).strip(),
            "commit_date": sh("git", "-C", str(repo), "log", "-1", "--format=%cI", full_rev).strip(),
            "label_matches_rev": (cfg.get("Labels") or {}).get("org.opencontainers.image.revision") == full_rev,
        },
    }

    if args.remote_ref:
        txt = sh("docker", "buildx", "imagetools", "inspect", args.remote_ref, check=False)
        digests = [ln.split()[-1] for ln in txt.splitlines() if ln.strip().startswith("Digest:")]
        manifests = [ln.split("@")[-1].strip() for ln in txt.splitlines() if ln.strip().startswith("Name:") and "@" in ln]
        m["remote"] = {
            "ref": args.remote_ref,
            "index_digest": digests[0] if digests else None,
            "manifests": manifests,
            "matches_local_id": bool(digests) and digests[0] == insp["Id"],
            "matches_local_repo_digest": bool(digests) and any(d.endswith(digests[0]) for d in insp.get("RepoDigests", [])),
        }

    # Dockerfile and base image as recorded in git at the build revision
    dockerfile = sh("git", "-C", str(repo), "show", f"{full_rev}:docker/hermes/Dockerfile")
    base = next((ln.split()[1] for ln in dockerfile.splitlines() if ln.startswith("FROM ")), None)
    m["build"] = {
        "dockerfile": "docker/hermes/Dockerfile",
        "dockerfile_sha256": hashlib.sha256(dockerfile.encode()).hexdigest(),
        "base_image": base,
        "native_libraries": "g++ -O3 -mavx2 -mfma -mf16c (libkvx.so), g++ -O3 (libembso.so); see the Dockerfile",
    }
    for name in ("pyproject.toml", "requirements-dev.lock", "docker/hermes/entrypoint.sh", "configs/production/submission.yaml"):
        blob = subprocess.run(["git", "-C", str(repo), "show", f"{full_rev}:{name}"], capture_output=True)
        m["build"][f"git_sha256:{name}"] = hashlib.sha256(blob.stdout).hexdigest() if blob.returncode == 0 else None

    # toolchain versions, environment and file hashes read inside the image
    versions = json.loads(docker_run(args.image, f"python3 - <<'PY'\n{VERSION_PROBE}\nPY").strip().splitlines()[-1])
    m["versions"] = versions
    m["versions"]["cuda_toolkit_env"] = next((e.split("=", 1)[1] for e in cfg.get("Env", []) if e.startswith("CUDA_VERSION=")), None)
    m["versions"]["gcc"] = docker_run(args.image, "g++ --version | head -1").strip()
    m["versions"]["os"] = docker_run(args.image, ". /etc/os-release; echo $PRETTY_NAME").strip()
    m["environment"] = {e.split("=", 1)[0]: e.split("=", 1)[1] for e in sorted(cfg.get("Env", []))
                        if e.split("=", 1)[0].startswith(ENV_PREFIXES) and not e.startswith("NVIDIA_REQUIRE")}
    hashes = docker_run(args.image, "sha256sum " + " ".join(IMAGE_FILES))
    m["image_files_sha256"] = {ln.split()[1]: ln.split()[0] for ln in hashes.splitlines() if ln.strip()}

    (out / "pip_freeze.txt").write_text(docker_run(args.image, "python3 -m pip freeze 2>/dev/null"))
    (out / "image_history.txt").write_text(
        sh("docker", "history", "--no-trunc", "--format", "{{.CreatedBy}}\t{{.Size}}", args.image))
    m["pip_freeze_sha256"] = sha256_file(out / "pip_freeze.txt")

    # CHECK: the Python package and the config inside the image are the files of the git revision
    with tempfile.TemporaryDirectory() as td:
        t = pathlib.Path(td)
        cid = sh("docker", "create", args.image).strip()
        try:
            site = docker_run(args.image, "python3 -c 'import hermes,os;print(os.path.dirname(hermes.__file__))' 2>/dev/null").strip().splitlines()[-1]
            sh("docker", "cp", f"{cid}:{site}", str(t / "site"))
            sh("docker", "cp", f"{cid}:/opt/hermes/src-pkg/src/hermes", str(t / "srcpkg"))
            sh("docker", "cp", f"{cid}:/opt/hermes/configs/production", str(t / "cfg"))
        finally:
            sh("docker", "rm", cid)
        git_tree(full_rev, "src/hermes", t / "git", repo)
        git_tree(full_rev, "configs/production", t / "gitcfg", repo)
        g, gn = tree_hash(t / "git" / "src" / "hermes")
        s, sn = tree_hash(t / "site")
        p, pn = tree_hash(t / "srcpkg")
        c, _ = tree_hash(t / "cfg")
        gc, _ = tree_hash(t / "gitcfg" / "configs" / "production")
        m["identity_checks"] = {
            "git_source_tree_sha256": g,
            "git_source_files": gn,
            "installed_package_equals_git": s == g,
            "installed_package_path": site,
            "source_copy_equals_git": p == g,
            "production_config_equals_git": c == gc,
            "production_config_tree_sha256": c,
            "files_compared": {"git": gn, "installed": sn, "source_copy": pn},
        }

    # launcher view of the shipped config (what the entrypoint executes), from the git revision, no GPU
    with tempfile.TemporaryDirectory() as td:
        t = pathlib.Path(td)
        for path in ("src", "configs/production"):
            git_tree(full_rev, path, t, repo)
        r = subprocess.run([sys.executable, "-m", "hermes.server.launch", "--config",
                            str(t / "configs/production/submission.yaml"), "--dry-run"],
                           capture_output=True, text=True, cwd=t, env={"PYTHONPATH": str(t / "src"), "PATH": "/usr/bin:/bin"})
        launch: dict = {"dry_run_exit": r.returncode}
        for ln in (r.stdout + r.stderr).splitlines():
            if ln.startswith("[hermes] config="):
                launch["config_line"] = ln[len("[hermes] "):].replace(str(t) + "/", "")
            elif ln.startswith("[hermes] exec "):
                launch["command"] = ln[len("[hermes] exec "):]
            elif ln.startswith("[hermes] features "):
                try:
                    launch["features_env"] = json.loads(ln[len("[hermes] features "):])
                except json.JSONDecodeError:
                    launch["features_env_raw"] = ln
        m["launcher"] = launch

    all_ok = (m["git"]["label_matches_rev"] and m["identity_checks"]["installed_package_equals_git"]
              and m["identity_checks"]["source_copy_equals_git"] and m["identity_checks"]["production_config_equals_git"]
              and m.get("remote", {"matches_local_id": True})["matches_local_id"])
    m["identity_verdict"] = "PASS" if all_ok else "FAIL"
    (out / "manifest.json").write_text(json.dumps(m, indent=1, sort_keys=False) + "\n")
    print(f"{m['identity_verdict']} image {insp['Id'][:19]} rev {full_rev[:7]} -> {out}/manifest.json")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

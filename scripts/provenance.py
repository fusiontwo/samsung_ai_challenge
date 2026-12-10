#!/usr/bin/env python3
"""Attach provenance to a result directory: git commit/dirty state, image id+digest, model revision,
GPU, client, config, and the server's printed memory plan/features. Written atomically."""
import argparse
import json
import os
import re
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sh(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--image")
    ap.add_argument("--client")
    ap.add_argument("--model-dir")
    ap.add_argument("--mode", help="how the server was started: docker (run_bench.sh); pod_image_bench.sh adds its own")
    ap.add_argument("--config-override", default=None,
                    help="HERMES_CONFIG given to the container ('' = none: the image ran its baked-in config)")
    a = ap.parse_args()
    out = Path(a.out)
    log = (out / "server.log").read_text(errors="replace") if (out / "server.log").exists() else ""
    plan = re.search(r"\[hermes\] memory plan (\{.*\})", log)
    feats = re.search(r"\[hermes\] features (\{.*\})", log)
    execl = re.search(r"\[hermes\] exec (.*)", log)
    chash = re.search(r"config_hash=([0-9a-f]+)", log)
    cname = re.search(r"\[hermes\] config=(\S+) name=(\S+)", log)
    prov = {
        "git_commit": sh("git", "-C", str(ROOT), "rev-parse", "HEAD"),
        "git_dirty": bool(sh("git", "-C", str(ROOT), "status", "--porcelain")),
        "image": a.image,
        "image_id": sh("docker", "image", "inspect", "-f", "{{.Id}}", a.image) if a.image else None,
        "image_repo_digests": sh("docker", "image", "inspect", "-f", "{{json .RepoDigests}}", a.image) if a.image else None,
        "model_revision": (Path(a.model_dir) / "REVISION").read_text().strip() if a.model_dir and (Path(a.model_dir) / "REVISION").exists() else None,
        "gpu": sh("nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"),
        "host": os.uname().nodename,
        "client": a.client,
        "memory_plan": json.loads(plan.group(1)) if plan else None,
        "features": json.loads(feats.group(1)) if feats else None,
        "server_cmd": execl.group(1) if execl else None,
        "config_path": cname.group(1) if cname else None,
        "config_name": cname.group(2) if cname else None,
        "config_hash": chash.group(1) if chash else None,
    }
    if a.mode:
        prov["mode"] = a.mode
        prov["config_override"] = a.config_override or None
    fd, tmp = tempfile.mkstemp(dir=out)
    with os.fdopen(fd, "w") as f:
        json.dump(prov, f, indent=1)
    os.replace(tmp, out / "provenance.json")
    print(json.dumps(prov, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fetch a Docker Hub image (pinned by index digest) for linux/amd64 into an OCI layout directory,
verifying every blob's sha256, so it can be `docker load`ed with the original digest.

Dev-box helper for slow default routes: honours HTTPS_PROXY. Resumable (verified blobs are skipped).
Usage: fetch_image_oci.py <repo> <tag> <index-digest> <out-dir>
  e.g. fetch_image_oci.py vllm/vllm-openai v0.34.0 sha256:20fd... /tmp/vllm-oci
Then: tar -C <out-dir> -cf - . | docker load
"""
import hashlib
import json
import os
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor

REPO, TAG, INDEX_DIGEST, OUT = sys.argv[1:5]
REG = "https://registry-1.docker.io/v2"
ACCEPT = ", ".join([
    "application/vnd.oci.image.index.v1+json", "application/vnd.docker.distribution.manifest.list.v2+json",
    "application/vnd.oci.image.manifest.v1+json", "application/vnd.docker.distribution.manifest.v2+json"])


def token():
    url = f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{REPO}:pull"
    return json.load(urllib.request.urlopen(url, timeout=60))["token"]


TOKEN = token()


def get(path, accept=ACCEPT):
    req = urllib.request.Request(f"{REG}/{REPO}/{path}", headers={"Authorization": f"Bearer {TOKEN}", "Accept": accept})
    return urllib.request.urlopen(req, timeout=120)


def blob_path(digest):
    return os.path.join(OUT, "blobs", "sha256", digest.split(":", 1)[1])


def verify(digest):
    p = blob_path(digest)
    if not os.path.exists(p):
        return False
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(1 << 22):
            h.update(chunk)
    return "sha256:" + h.hexdigest() == digest


def save_bytes(digest, data):
    assert "sha256:" + hashlib.sha256(data).hexdigest() == digest, f"digest mismatch {digest}"
    with open(blob_path(digest), "wb") as f:
        f.write(data)


def fetch_blob(desc):
    global TOKEN
    d = desc["digest"]
    if verify(d):
        return f"have {d[:19]} {desc['size']/1e6:.0f}MB"
    tmp = blob_path(d) + ".part"
    for attempt in range(8):
        try:
            have = os.path.getsize(tmp) if os.path.exists(tmp) else 0
            req = urllib.request.Request(f"{REG}/{REPO}/blobs/{d}", headers={"Authorization": f"Bearer {TOKEN}",
                                                                           "Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if r.status == 206 else "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            os.replace(tmp, blob_path(d))
            if verify(d):
                return f"got  {d[:19]} {desc['size']/1e6:.0f}MB"
            os.remove(blob_path(d))
        except Exception as e:  # token expiry / transient errors
            print(f"retry {d[:19]} ({type(e).__name__}: {e})", flush=True)
            TOKEN = token()
    raise SystemExit(f"failed {d}")


def main():
    os.makedirs(os.path.join(OUT, "blobs", "sha256"), exist_ok=True)
    idx_raw = get(f"manifests/{INDEX_DIGEST}").read()
    save_bytes(INDEX_DIGEST, idx_raw)
    idx = json.loads(idx_raw)
    plat = next(m for m in idx["manifests"] if m.get("platform", {}).get("architecture") == "amd64"
                and m["platform"].get("os") == "linux")
    man_raw = get(f"manifests/{plat['digest']}", plat["mediaType"]).read()
    save_bytes(plat["digest"], man_raw)
    man = json.loads(man_raw)
    blobs = [man["config"]] + man["layers"]
    print(f"{len(man['layers'])} layers, {sum(b['size'] for b in blobs)/1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(4) as ex:
        for msg in ex.map(fetch_blob, sorted(blobs, key=lambda b: -b["size"])):
            print(msg, flush=True)
    # index.json points at the single-platform manifest: `docker load` then needs no other-platform blobs.
    # The multi-arch index blob is kept in blobs/ for provenance (its digest is the pinned reference).
    with open(os.path.join(OUT, "oci-layout"), "w") as f:
        json.dump({"imageLayoutVersion": "1.0.0"}, f)
    with open(os.path.join(OUT, "index.json"), "w") as f:
        json.dump({"schemaVersion": 2, "mediaType": "application/vnd.oci.image.index.v1+json",
                   "manifests": [{"mediaType": plat["mediaType"], "digest": plat["digest"], "size": plat["size"],
                                  "platform": plat["platform"],
                                  "annotations": {"io.containerd.image.name": f"docker.io/{REPO}:{TAG}",
                                                  "org.opencontainers.image.ref.name": TAG}}]}, f)
    print(f"OCI layout ready: {OUT} (amd64 manifest {plat['digest']}, index {INDEX_DIGEST})")


if __name__ == "__main__":
    main()

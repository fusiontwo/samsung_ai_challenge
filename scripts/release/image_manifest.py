#!/usr/bin/env python3
"""Describe a release image as "base + own layers" and export exactly the own layers (host side, local docker).

    scripts/release/image_manifest.py IMAGE [--base BASE] --out DIR

Why: A100 pods are containers of the image's base and cannot run docker, so until now pod runs used a pip source
install with repo configs: not the artifact we submit (2026-12-10: EMB-SO silently inactive in 28 pod runs; the
shipped combination had never been executed, defect D8). The own layers are a few MB. This tool writes a bundle that
`scripts/runpod/image_overlay_apply.sh` lays over a pod's root filesystem and proves file by file:

    DIR/manifest.json       identity (image id, amd64 manifest, config digest, layers), image config (Entrypoint, Cmd,
                            full Env, WorkingDir, User, ExposedPorts), every path the own layers define, base fingerprint
    DIR/MANIFEST.sha256     sha256 of manifest.json (compare host and pod copies)
    DIR/layers/NN.tar       the own layers, uncompressed, in order (sha256 == diff_id)
    DIR/files.sha256        sha256 of every regular file the own layers create or modify, read from a container of the
                            real image (sha256sum format: `sha256sum -c files.sha256` is an independent re-check)
    DIR/whiteouts.txt       deletions of the own layers (`whiteout PATH` / `opaque DIR`)
    DIR/base_probe.sha256   files of the BASE the pod must have unchanged (whole vLLM package, .pth files, every
                            dist-info RECORD, interpreter, os-release)
    DIR/tools/              copies of the pod-side tools, so the bundle works inside a bare base container

Nothing is pushed or pulled (`--pull never`), no GPU flag is used, the server is never started: containers run only
`python3 -I -S image_overlay.py probe` with `--network none --read-only`. `docker save` is read as a stream; only blobs
below --spool-mb are written to a temporary directory (the 36 GB image never lands on disk or in memory).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import posixpath
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import image_overlay as ovl  # noqa: E402

ROOT = HERE.parents[1]
POD_TOOLS = [HERE / "image_overlay.py", ROOT / "scripts/runpod/image_overlay_apply.sh",
             ROOT / "scripts/runpod/pod_image_bench.sh"]
DEFAULT_BASE = "vllm/vllm-openai:v0.34.0"


class Fail(Exception):
    pass


def docker(*args: str, check: bool = True) -> str:
    r = subprocess.run(["docker", *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise Fail(f"docker {' '.join(args[:3])} ...: {r.stderr.strip()[:400]}")
    return r.stdout


def inspect(ref: str) -> dict:
    return json.loads(docker("image", "inspect", ref))[0]


def store_layout() -> dict:
    """Which image store this daemon uses decides what `docker save` emits (containerd store: OCI layout with the
    registry's compressed blobs and an index; graph drivers: uncompressed layers; docker < 25: legacy layout)."""
    info = json.loads(docker("info", "--format", "{{json .}}"))
    status = dict((k, v) for k, v in (info.get("DriverStatus") or []) if isinstance(k, str))
    containerd = status.get("driver-type") == "io.containerd.snapshotter.v1"
    return {"server_version": info.get("ServerVersion"), "driver": info.get("Driver"),
            "driver_type": status.get("driver-type"),
            "image_store": "containerd" if containerd else "graph-driver"}


# ---------------------------------------------------------------- `docker save` stream
def read_save_stream(fileobj, spool_dir: str, spool_bytes: int, want: set | None = None) -> dict:
    """One pass over a `docker save` tar stream. -> member name -> spooled file path.
    Members above spool_bytes are skipped (the stream reader discards them) unless named in `want`: the order of the
    stream is by digest, so which blobs are the own layers is only known once index.json arrives at the end."""
    got = {}
    with tarfile.open(fileobj=fileobj, mode="r|") as tf:
        for m in tf:
            if not m.isreg():
                continue
            name = posixpath.normpath(m.name)
            if not ((want is not None and name in want) or (want is None and m.size <= spool_bytes)):
                continue
            dst = os.path.join(spool_dir, hashlib.sha256(name.encode()).hexdigest())
            src = tf.extractfile(m)
            with open(dst, "wb") as f:
                shutil.copyfileobj(src, f, 1 << 20)
            got[name] = dst
    return got


def resolve_save(got: dict) -> dict:
    """Parse what `docker save` wrote. -> {layout, index_digest, manifest_digest, config_digest, config (dict),
    layers: [{name (member), digest, size, media_type}]}. Handles the OCI layout (containerd store: index -> platform
    manifest; graph driver: manifest directly) and the legacy layout (manifest.json only)."""
    def blob(digest: str) -> bytes:
        name = "blobs/" + digest.replace(":", "/")
        if name not in got:
            raise Fail(f"blob {digest} not in the docker save stream (raise --spool-mb?)")
        data = open(got[name], "rb").read()
        if "sha256:" + hashlib.sha256(data).hexdigest() != digest:
            raise Fail(f"blob {digest}: content does not match its digest")
        return data

    legacy = json.loads(open(got["manifest.json"], "rb").read()) if "manifest.json" in got else None
    if "index.json" in got:
        desc = json.loads(open(got["index.json"], "rb").read())["manifests"]
        if len(desc) != 1:
            raise Fail(f"docker save wrote {len(desc)} images, expected 1")
        desc, index_digest, index_raw = desc[0], None, None
        man_raw = blob(desc["digest"])
        doc = json.loads(man_raw)
        if "manifests" in doc:  # image index: pick linux/amd64, skip attestation manifests (platform unknown)
            index_digest, index_raw = desc["digest"], man_raw
            plat = [m for m in doc["manifests"]
                    if (m.get("platform") or {}).get("os") == "linux"
                    and (m.get("platform") or {}).get("architecture") == "amd64"]
            if len(plat) != 1:
                raise Fail(f"index {index_digest}: {len(plat)} linux/amd64 manifests")
            manifest_digest = plat[0]["digest"]
            others = [{"digest": m["digest"], "platform": m.get("platform"), "annotations": m.get("annotations")}
                      for m in doc["manifests"] if m["digest"] != manifest_digest]
            man_raw = blob(manifest_digest)
            doc = json.loads(man_raw)
        else:
            manifest_digest, others = desc["digest"], []
        cfg_raw = blob(doc["config"]["digest"])
        # raw: the documents byte for byte, as a registry serves them after a push (verify_pushed_identity.sh)
        res = {"layout": "oci", "index_digest": index_digest, "manifest_digest": manifest_digest,
               "raw": {"index": index_raw, "manifest": man_raw, "config": cfg_raw},
               "manifest_media_type": doc.get("mediaType"), "other_manifests": others,
               "config_digest": doc["config"]["digest"], "config": json.loads(cfg_raw),
               "layers": [{"name": "blobs/" + ly["digest"].replace(":", "/"), "digest": ly["digest"],
                           "size": ly["size"], "media_type": ly.get("mediaType")} for ly in doc["layers"]]}
        if legacy and [posixpath.normpath(p) for p in legacy[0]["Layers"]] != [ly["name"] for ly in res["layers"]]:
            raise Fail("manifest.json and the OCI manifest of the docker save stream list different layers")
        return res
    if not legacy:
        raise Fail("docker save stream has neither index.json nor manifest.json")
    if len(legacy) != 1:
        raise Fail(f"docker save wrote {len(legacy)} images, expected 1")
    cfg_name = posixpath.normpath(legacy[0]["Config"])
    cfg_raw = open(got[cfg_name], "rb").read()
    return {"layout": "docker-legacy", "index_digest": None, "manifest_digest": None, "manifest_media_type": None,
            "raw": {"index": None, "manifest": None, "config": cfg_raw},
            "other_manifests": [], "config_digest": "sha256:" + hashlib.sha256(cfg_raw).hexdigest(),
            "config": json.loads(cfg_raw),
            "layers": [{"name": posixpath.normpath(p), "digest": None, "size": None, "media_type": None}
                       for p in legacy[0]["Layers"]]}


def save_and_resolve(image: str, spool_dir: str, spool_bytes: int):
    """-> (spooled members, resolved documents, function for a second pass over named members)."""
    def one_pass(want):
        p = subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            got = read_save_stream(p.stdout, spool_dir, spool_bytes, want)
        finally:
            p.stdout.close()
            err = p.stderr.read().decode(errors="replace")
            rc = p.wait()
        if rc != 0:
            raise Fail(f"docker save {image}: rc={rc} {err.strip()[:300]}")
        return got
    got = one_pass(None)
    res = resolve_save(got)
    return got, res, one_pass


def uncompress_to(src: str, dst: str) -> tuple[str, int, str, str]:
    """Layer blob -> plain tar file. -> (sha256 of the tar = diff_id, tar size, sha256 of the blob, compression)."""
    head = open(src, "rb").read(4)
    hb = hashlib.sha256()
    with open(src, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            hb.update(chunk)
    h, n = hashlib.sha256(), 0
    if head[:2] == b"\x1f\x8b":
        comp, stream, proc = "gzip", gzip.open(src, "rb"), None
    elif head == b"\x28\xb5\x2f\xfd":
        proc = subprocess.Popen(["zstd", "-dc", src], stdout=subprocess.PIPE)  # stdlib has no zstd before 3.14
        comp, stream = "zstd", proc.stdout
    else:
        comp, stream, proc = "none", open(src, "rb"), None
    with stream, open(dst, "wb") as out:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
            n += len(chunk)
            out.write(chunk)
    if proc and proc.wait() != 0:
        raise Fail(f"zstd failed on {src}")
    return "sha256:" + h.hexdigest(), n, "sha256:" + hb.hexdigest(), comp


def chain_id(diff_ids: list[str]) -> str:
    """OCI ChainID of a layer stack: identifies the base's whole filesystem content in one value."""
    cur = diff_ids[0]
    for d in diff_ids[1:]:
        cur = "sha256:" + hashlib.sha256(f"{cur} {d}".encode()).hexdigest()
    return cur


# ---------------------------------------------------------------- probes inside containers (CPU only, no network)
_probe_n = 0


def container_probe(image: str, req: dict, tmp: str) -> dict:
    global _probe_n
    _probe_n += 1
    name = f"overlay-test-probe-{os.getpid()}-{_probe_n}"
    rp = os.path.join(tmp, f"req{_probe_n}.json")
    with open(rp, "w") as f:
        json.dump(req, f)
    try:
        out = docker("run", "--rm", "--name", name, "--pull", "never", "--network", "none", "--read-only",
                     "--entrypoint", "python3", "-v", f"{HERE / 'image_overlay.py'}:/ovl/image_overlay.py:ro",
                     "-v", f"{rp}:/ovl/req.json:ro", image, "-I", "-S", "-B", "/ovl/image_overlay.py", "probe",
                     "/ovl/req.json")
    finally:
        docker("rm", "-f", name, check=False)  # --rm already removed it unless docker itself failed
    return json.loads(out)


def build(image: str, base: str, out: str, spool_mb: int) -> dict:
    notes = []
    ii, bi, store = inspect(image), inspect(base), store_layout()
    diff_ids, base_ids = ii["RootFS"]["Layers"], bi["RootFS"]["Layers"]
    # the base must be a strict prefix: otherwise "pod filesystem + own layers" is not this image
    if not (len(diff_ids) > len(base_ids) and diff_ids[:len(base_ids)] == base_ids):
        first = next((i for i, (a, b) in enumerate(zip(diff_ids, base_ids)) if a != b), min(len(diff_ids), len(base_ids)))
        raise Fail(f"BASE IS NOT A STRICT PREFIX: {base} has {len(base_ids)} layers, {image} has {len(diff_ids)}, "
                   f"first difference at layer {first}")
    n_own = len(diff_ids) - len(base_ids)
    os.makedirs(os.path.join(out, "layers"), exist_ok=True)
    for old in Path(out, "layers").glob("*.tar"):
        old.unlink()
    with tempfile.TemporaryDirectory(prefix="imgman-", dir=out) as tmp:
        got, sv, one_pass = save_and_resolve(image, tmp, spool_mb << 20)
        if sv["config"]["rootfs"]["diff_ids"] != diff_ids:
            raise Fail("diff_ids of the saved config differ from docker image inspect")
        own_desc = sv["layers"][len(base_ids):]
        missing = {ly["name"] for ly in own_desc if ly["name"] not in got}
        if missing:  # an own layer above the spool limit: second pass, now that its name is known
            got.update(one_pass(missing))
        hist = [h for h in sv["config"].get("history", []) if not h.get("empty_layer")]
        if len(hist) != len(diff_ids):
            notes.append(f"history has {len(hist)} layer entries for {len(diff_ids)} layers: created_by not mapped")
            hist = [{}] * len(diff_ids)
        own_layers, scanned = [], []
        for i, ly in enumerate(own_desc):
            rel = f"layers/{i:02d}.tar"
            diff_id, tar_size, blob_digest, comp = uncompress_to(got[ly["name"]], os.path.join(out, rel))
            want = diff_ids[len(base_ids) + i]
            if diff_id != want:
                raise Fail(f"own layer {i}: uncompressed sha256 {diff_id} != diff_id {want}")
            if ly["digest"] and ly["digest"] != blob_digest:
                raise Fail(f"own layer {i}: blob sha256 {blob_digest} != manifest digest {ly['digest']}")
            h = hist[len(base_ids) + i]
            own_layers.append({"index": len(base_ids) + i, "file": rel, "diff_id": diff_id,
                               "digest": ly["digest"] or blob_digest, "media_type": ly["media_type"],
                               "compression": comp, "size": ly["size"] if ly["size"] is not None else tar_size,
                               "tar_size": tar_size, "created": h.get("created"), "created_by": h.get("created_by")})
            scanned.append(ovl.scan_layer(os.path.join(out, rel)))
        state, deleted, opaque = ovl.merge_layers(scanned)
        state.pop("/", None)
        paths = sorted(state)
        # site-packages directory and project name of the image's own python distribution(s)
        dist_infos = [p for p in paths if state[p]["kind"] == "dir" and p.endswith(".dist-info")
                      and posixpath.basename(posixpath.dirname(p)) in ("dist-packages", "site-packages")]
        site_dirs = sorted({posixpath.dirname(p) for p in dist_infos})
        if len(site_dirs) > 1:
            raise Fail(f"own layers install into several site dirs: {site_dirs}")
        site = site_dirs[0] if site_dirs else None
        apt_site = "/usr/lib/python3/dist-packages"  # where apt puts python modules; also on the interpreter's path
        # --- base container: which own paths exist in the base, base fingerprint
        breq = {"paths": paths + deleted + opaque, "listdirs": [d for d in (site, apt_site) if d],
                "sha_trees": [posixpath.join(site, "vllm")] if site else [],
                "globs": ([posixpath.join(site, "*.dist-info", "RECORD"), posixpath.join(site, "*.pth")] if site else [])
                + ["/usr/bin/python3*", "/usr/lib/os-release"]}
        bp = container_probe(base, breq, tmp)
        for p in paths:
            b = bp["paths"][p]
            state[p]["in_base"] = b is not None
            if b is not None and b["kind"] == "file":
                state[p]["base_sha256"] = b["sha256"]
            if b is not None and b["kind"] == "dir":  # what the directory looks like without this image (--remove)
                state[p]["base_meta"] = {k: b[k] for k in ("mode", "uid", "gid", "mtime_ns")}
        owned_roots = [p for p in paths if state[p]["kind"] == "dir" and not state[p]["in_base"]
                       and (posixpath.dirname(p) not in state or state[posixpath.dirname(p)]["in_base"])]
        base_overrides = [{"path": p, "base_kind": bp["paths"][p]["kind"], "base_sha256": bp["paths"][p].get("sha256")}
                          for p in paths if state[p]["in_base"] and state[p]["kind"] != "dir"]
        base_deleted = [p for p in deleted + opaque if bp["paths"][p] is not None]
        # --- container of the real image: the truth the bundle is checked against
        ireq = {"paths": paths + deleted, "trees": sorted(set(owned_roots) | set(opaque)),
                "listdirs": ["/root", "/tmp"] + ([site] if site else [])}
        ip = container_probe(image, ireq, tmp)
        bad = []
        for p in paths:
            e, r = state[p], ip["paths"][p]
            if r is None:
                bad.append(f"{p}: in the layers, missing in the image")
                continue
            for k in ("kind", "mode", "uid", "gid", "size", "sha256", "link"):
                if k in e and not (k == "mode" and e["kind"] == "symlink") and e[k] != r.get(k):
                    bad.append(f"{p}: {k} layers={e[k]} image={r.get(k)}")
            if e["kind"] == "file" and e["mtime_ns"] != r["mtime_ns"]:
                notes.append(f"mtime of {p} differs between layer tar and container")
        for p in deleted:
            if ip["paths"][p] is not None:
                bad.append(f"{p}: whiteout in the layers, present in the image")
        for t, listing in ip["trees"].items():
            want = {p for p in paths if p == t or p.startswith(t.rstrip("/") + "/")}
            if set(listing) != want:
                bad.append(f"tree {t}: image has {sorted(set(listing) - want)[:5]} extra, "
                           f"{sorted(want - set(listing))[:5]} missing vs the layers")
        if bad:
            raise Fail("LAYER MODEL != IMAGE (the bundle would not reproduce the image):\n  " + "\n  ".join(bad[:30]))
        # --- files
        files = [(ip["paths"][p]["sha256"], p) for p in paths if state[p]["kind"] == "file"]
        with open(os.path.join(out, "files.sha256"), "w") as f:
            f.writelines(f"{h}  {p}\n" for h, p in files)
        with open(os.path.join(out, "whiteouts.txt"), "w") as f:
            f.writelines(f"whiteout {p}\n" for p in deleted)
            f.writelines(f"opaque {p}\n" for p in opaque)
        probe_files = dict(bp["globs"])
        for t in bp["sha_trees"].values():
            probe_files.update(t)
        own_set = set(paths)
        probe_files = {p: h for p, h in probe_files.items() if p not in own_set}
        with open(os.path.join(out, "base_probe.sha256"), "w") as f:
            f.writelines(f"{h}  {p}\n" for p, h in sorted(probe_files.items()))
        vllm_di = [n for n in (bp["listdirs"].get(site) or []) if n.startswith("vllm-") and n.endswith(".dist-info")]
        # the image's index / amd64 manifest / config exactly as stored: what a registry must serve after a push
        os.makedirs(os.path.join(out, "oci"), exist_ok=True)
        for k, raw in sv["raw"].items():
            p = os.path.join(out, "oci", f"{k}.json")
            if raw is None:
                if os.path.exists(p):
                    os.unlink(p)
            else:
                with open(p, "wb") as f:
                    f.write(raw)
        tools = {}
        os.makedirs(os.path.join(out, "tools"), exist_ok=True)
        for t in POD_TOOLS:
            if t.exists():
                shutil.copy2(t, os.path.join(out, "tools", t.name))
                tools[t.name] = ovl.sha256_file(str(t))
    cfg = ii["Config"]
    labels = cfg.get("Labels") or {}
    man = {
        "schema": ovl.SCHEMA,
        "docker": store,
        "save_layout": sv["layout"],
        "image": {"ref": image, "id": ii["Id"], "repo_tags": ii.get("RepoTags") or [],
                  "repo_digests": ii.get("RepoDigests") or [], "created": ii.get("Created"),
                  "revision": labels.get("org.opencontainers.image.revision"),
                  "source": labels.get("org.opencontainers.image.source"),
                  "architecture": ii.get("Architecture"), "os": ii.get("Os"), "size": ii.get("Size"),
                  "index_digest": sv["index_digest"], "manifest_digest": sv["manifest_digest"],
                  "manifest_media_type": sv["manifest_media_type"], "config_digest": sv["config_digest"],
                  "other_manifests": sv["other_manifests"]},
        "base": {"ref": base, "id": bi["Id"], "repo_digests": bi.get("RepoDigests") or [],
                 "layers": len(base_ids), "chain_id": chain_id(base_ids)},
        "layers": {"total": len(diff_ids), "base": len(base_ids), "own": n_own, "diff_ids": diff_ids,
                   "digests": [ly["digest"] for ly in sv["layers"]]},
        "own_layers": own_layers,
        "config": {"Entrypoint": cfg.get("Entrypoint"), "Cmd": cfg.get("Cmd"), "Env": cfg.get("Env") or [],
                   "WorkingDir": cfg.get("WorkingDir") or "", "User": cfg.get("User") or "",
                   "ExposedPorts": cfg.get("ExposedPorts") or {}},
        "own_paths": [state[p] for p in paths],
        "deleted": deleted, "opaque": opaque, "owned_roots": owned_roots,
        "base_overrides": base_overrides, "base_deleted": base_deleted,
        "python": {"site_dir": site, "dist_info": [posixpath.basename(p) for p in dist_infos],
                   "projects": sorted({posixpath.basename(p).split("-")[0] for p in dist_infos}),
                   "top_level": sorted(posixpath.basename(p) for p in paths if site and posixpath.dirname(p) == site)},
        "base_fingerprint": {"python_version": bp["python_version"],
                             "vllm_version": vllm_di[0][len("vllm-"):-len(".dist-info")] if vllm_di else None,
                             "site_dir": site, "site_listing": bp["listdirs"].get(site) or [],
                             "apt_site_dir": apt_site, "apt_site_listing": bp["listdirs"].get(apt_site),
                             "probe_file": "base_probe.sha256", "probe_files": len(probe_files)},
        "fresh_container": {"/root": ip["listdirs"].get("/root"), "/tmp": ip["listdirs"].get("/tmp")},
        "notes": notes,
    }
    # manifest.json depends on the image, the base and this tool's logic only (no time stamp, no tool hashes), so
    # two runs on the same image give the same MANIFEST.sha256; what varies goes to bundle_info.json
    with open(os.path.join(out, "bundle_info.json"), "w") as f:
        json.dump({"generated_at": time.strftime("%FT%TZ", time.gmtime()), "host": os.uname().nodename,
                   "tools_sha256": tools}, f, indent=1)
    # image id must be the index digest for our (containerd store) builds: that is the value a registry push reports
    if sv["index_digest"] and sv["index_digest"] != ii["Id"]:
        raise Fail(f"image id {ii['Id']} != index digest of the saved image {sv['index_digest']}")
    raw = json.dumps(man, indent=1).encode()
    with open(os.path.join(out, "manifest.json"), "wb") as f:
        f.write(raw)
    with open(os.path.join(out, "MANIFEST.sha256"), "w") as f:
        f.write(f"{hashlib.sha256(raw).hexdigest()}  manifest.json\n")
    man["_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    return man


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image")
    ap.add_argument("--base", default=DEFAULT_BASE, help=f"local base image (default {DEFAULT_BASE})")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spool-mb", type=int, default=32,
                    help="blobs of the docker save stream up to this size are spooled to disk in the first pass")
    a = ap.parse_args(argv)
    try:
        man = build(a.image, a.base, a.out, a.spool_mb)
    except (Fail, ovl.OverlayError) as e:
        print(f"IMAGE MANIFEST FAIL {e}", file=sys.stderr)
        return 1
    img, nfiles = man["image"], sum(1 for e in man["own_paths"] if e["kind"] == "file")
    print(f"image        {img['ref']}  id={img['id']}")
    print(f"revision     {img['revision']}")
    print(f"amd64        manifest={img['manifest_digest']}  config={img['config_digest']}")
    print(f"base         {man['base']['ref']}  id={man['base']['id']}  layers={man['base']['layers']} (strict prefix: yes)")
    print(f"own layers   {man['layers']['own']}  bytes={sum(ly['tar_size'] for ly in man['own_layers'])}  "
          f"paths={len(man['own_paths'])} files={nfiles} deleted={len(man['deleted'])} opaque={len(man['opaque'])}")
    print(f"owned roots  {' '.join(man['owned_roots'])}")
    print(f"base changes files_overridden={len(man['base_overrides'])} deleted={len(man['base_deleted'])}")
    print(f"base probe   {man['base_fingerprint']['probe_files']} files, python {man['base_fingerprint']['python_version']}, "
          f"vllm {man['base_fingerprint']['vllm_version']}")
    for n in man["notes"]:
        print(f"NOTE {n}")
    print(f"MANIFEST OK image={img['id']} files={nfiles} manifest_sha256={man['_manifest_sha256']} out={a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

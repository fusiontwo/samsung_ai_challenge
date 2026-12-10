#!/usr/bin/env python3
"""Compare what a registry serves for a tag with the local image and the validated bundle (pure comparison: this
file never talks to docker or the network; verify_pushed_identity.sh fetches the documents read-only).

    verify_pushed_identity.py --image-id sha256:... --tag vX --bundle DIR --served DIR [--local-inspect FILE]

--served DIR holds what the registry returned: index.json (raw bytes of the tag's index or manifest), manifest.json
(raw bytes of the linux/amd64 manifest when the tag is an index), optionally image.json (the image config as
`docker buildx imagetools inspect --format '{{json .Image}}'` prints it) and digest.txt (the digest the registry
reported for the tag). --bundle DIR is the image_manifest.py bundle of the artifact that was validated on the pod.

Why: the tag that is evaluated must be the very image that was measured. The image id of our builds is the digest of
the OCI index, so "registry index digest == validated image id" plus identical manifest, config and layer digests
means every byte the evaluator pulls is the validated one. One line per item: PASS / FAIL / SKIP.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys


def digest(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def raw_candidates(raw: bytes) -> list[bytes]:
    """CLI tools may append a newline to the raw document; the registry's bytes are one of these."""
    out = [raw]
    if raw.endswith(b"\n"):
        out.append(raw[:-1])
    return out


def norm_id(s: str) -> str:
    s = s.strip()
    return s if s.startswith("sha256:") else "sha256:" + s


class Report:
    def __init__(self):
        self.rows = []

    def add(self, item: str, ok: bool | None, detail: str = "") -> None:
        self.rows.append((item, ok, detail))
        print(f"{'SKIP' if ok is None else 'PASS' if ok else 'FAIL'}  {item}{'  ' + detail if detail else ''}")

    def eq(self, item: str, got, want, show=lambda v: str(v)) -> None:
        self.add(item, got == want, show(got) if got == want else f"served/local {show(got)} != expected {show(want)}")

    @property
    def failed(self) -> int:
        return sum(1 for _, ok, _ in self.rows if ok is False)


def pick_amd64(index: dict) -> tuple[list[dict], list[dict]]:
    plat = [m for m in index.get("manifests", [])
            if (m.get("platform") or {}).get("os") == "linux" and (m.get("platform") or {}).get("architecture") == "amd64"]
    return plat, [m for m in index.get("manifests", []) if m not in plat]


def image_config(doc: dict) -> dict | None:
    """`{{json .Image}}` is the config itself for a single manifest and a platform -> config map for an index."""
    if doc is None:
        return None
    if "rootfs" in doc or "config" in doc:
        return doc
    for k, v in doc.items():
        if k.replace(" ", "") in ("linux/amd64",) and isinstance(v, dict):
            return v
    return None


def compare(image_id: str, tag: str, bundle: dict, served: dict, local: dict | None, bundle_oci: dict) -> Report:
    """served: {"index": bytes, "manifest": bytes|None, "image": dict|None, "digest": str|None}."""
    r = Report()
    image_id = norm_id(image_id)
    b_img = bundle["image"]
    r.eq("bundle is the image named on the command line (manifest.json image.id)", b_img["id"], image_id)
    if local is None:
        r.add("local docker image id", None, "no local inspect given")
    else:
        r.eq("local docker image id", local.get("Id"), image_id)
        r.eq("local diff_ids == bundle diff_ids", (local.get("RootFS") or {}).get("Layers"), bundle["layers"]["diff_ids"],
             lambda v: f"{len(v or [])} layers")
        tags = local.get("RepoTags") or []
        want = [t for t in tags if t.endswith(":" + tag)]
        r.add(f"local image carries a tag :{tag}", bool(want), ", ".join(want) or f"local tags: {', '.join(tags) or 'none'}")

    # the tag's top document: index (containerd-store builds) or a single manifest
    top_raw = next((c for c in raw_candidates(served["index"]) if digest(c) == (served.get("digest") or digest(c))),
                   served["index"])
    top_digest = digest(top_raw)
    if served.get("digest"):
        r.eq("served bytes hash to the digest the registry reported", top_digest, norm_id(served["digest"]))
    top = json.loads(top_raw)
    if "manifests" in top:
        r.eq(f"registry index digest of :{tag} == image id", top_digest, image_id)
        if bundle_oci.get("index") is not None:
            r.add("registry index is byte-identical to the validated one", top_raw == bundle_oci["index"],
                  f"{len(top_raw)} bytes")
        plat, others = pick_amd64(top)
        r.add("index has exactly one linux/amd64 manifest", len(plat) == 1, f"{len(plat)} found")
        if len(plat) != 1:
            return r
        man_digest = plat[0]["digest"]
        r.eq("linux/amd64 manifest digest", man_digest, b_img["manifest_digest"])
        r.eq("other manifests of the index (attestation)", sorted(m["digest"] for m in others),
             sorted(m["digest"] for m in b_img.get("other_manifests", [])), lambda v: f"{len(v)}: {' '.join(x[:19] for x in v)}")
        if served.get("manifest") is None:
            r.add("linux/amd64 manifest fetched", False, "manifest.json missing in --served")
            return r
        man_raw = next((c for c in raw_candidates(served["manifest"]) if digest(c) == man_digest), None)
        r.add("served manifest bytes hash to the digest in the index", man_raw is not None,
              man_digest if man_raw is not None else f"got {digest(served['manifest'])}")
        if man_raw is None:
            return r
    else:
        r.add(f"registry serves an index for :{tag}", b_img.get("index_digest") is None,
              "a single manifest is served" + ("" if b_img.get("index_digest") is None else
                                                f"; the validated image is an index {b_img['index_digest']}"))
        man_raw, man_digest = top_raw, top_digest
        r.eq("manifest digest", man_digest, b_img["manifest_digest"])
    if bundle_oci.get("manifest") is not None:
        r.add("registry manifest is byte-identical to the validated one", man_raw == bundle_oci["manifest"],
              f"{len(man_raw)} bytes")
    man = json.loads(man_raw)
    r.eq("config digest", man["config"]["digest"], b_img["config_digest"])
    layers = [ly["digest"] for ly in man["layers"]]
    want = bundle["layers"]["digests"]
    r.eq("layer digests, all, in order", layers, want, lambda v: f"{len(v)} layers")
    n_base = bundle["layers"]["base"]
    r.eq("base layer digests", layers[:n_base], want[:n_base], lambda v: f"{len(v)} layers")
    r.eq("own layer digests", layers[n_base:], [ly["digest"] for ly in bundle["own_layers"]],
         lambda v: f"{len(v)} layers: {' '.join(x[7:19] for x in v)}")
    cfg = image_config(served.get("image"))
    if cfg is None:
        r.add("served image config (diff_ids, Entrypoint, Env)", None, "image.json not fetched")
    else:
        r.eq("served config diff_ids", (cfg.get("rootfs") or {}).get("diff_ids"), bundle["layers"]["diff_ids"],
             lambda v: f"{len(v or [])} layers")
        c = cfg.get("config") or {}
        r.eq("served config Entrypoint", c.get("Entrypoint"), bundle["config"]["Entrypoint"])
        r.eq("served config Cmd", c.get("Cmd"), bundle["config"]["Cmd"])
        r.eq("served config Env", c.get("Env"), bundle["config"]["Env"], lambda v: f"{len(v or [])} variables")
        r.eq("served config WorkingDir", c.get("WorkingDir") or "", bundle["config"]["WorkingDir"])
        r.eq("served config User", c.get("User") or "", bundle["config"]["User"])
        r.eq("served label org.opencontainers.image.revision",
             (c.get("Labels") or {}).get("org.opencontainers.image.revision"), b_img.get("revision"))
    return r


def _read(path: str) -> bytes | None:
    return open(path, "rb").read() if os.path.isfile(path) else None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image-id", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--served", required=True)
    ap.add_argument("--local-inspect")
    a = ap.parse_args(argv)
    bundle = json.loads(open(os.path.join(a.bundle, "manifest.json"), "rb").read())
    index = _read(os.path.join(a.served, "index.json"))
    if index is None:
        print(f"FAIL  nothing fetched: {a.served}/index.json missing")
        print("IDENTITY FAIL items=1 failed=1")
        return 1
    img = _read(os.path.join(a.served, "image.json"))
    dg = _read(os.path.join(a.served, "digest.txt"))
    try:
        img_doc = json.loads(img) if img and img.strip() else None
    except ValueError:
        img_doc = None
    served = {"index": index, "manifest": _read(os.path.join(a.served, "manifest.json")),
              "image": img_doc, "digest": dg.decode().strip() if dg and dg.strip() else None}
    local = None
    if a.local_inspect and os.path.isfile(a.local_inspect):
        doc = json.loads(open(a.local_inspect).read() or "null")
        local = doc[0] if isinstance(doc, list) and doc else doc
    oci = {k: _read(os.path.join(a.bundle, "oci", f"{k}.json")) for k in ("index", "manifest")}
    r = compare(a.image_id, a.tag, bundle, served, local, oci)
    print(f"IDENTITY {'PASS' if r.failed == 0 else 'FAIL'} items={len(r.rows)} failed={r.failed} "
          f"skipped={sum(1 for _, ok, _ in r.rows if ok is None)} image={norm_id(a.image_id)} tag={a.tag}")
    return 0 if r.failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

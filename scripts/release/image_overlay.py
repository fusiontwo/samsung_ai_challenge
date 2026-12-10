#!/usr/bin/env python3
"""Release-artifact overlay: shared logic (stdlib only).

Why: A100 pods are containers of the image's BASE and cannot run docker. The image's own layers on top of the base are
a few MB, so "pod root filesystem + own layers" is the image's filesystem. This module applies those layers the way a
container runtime would (OCI whiteouts, opaque directories, modes, owners, mtimes), proves the result file by file
against hashes taken from a container of the real image, and builds the server environment from the image config
instead of the pod shell (release-process defect D8, docs/forensics/v130_official_failure/README.md).

It runs on the pod with `python3 -I -S` (no site-packages: the pod's system python imports a CUDA package from a .pth
file at every start, and this module also rewrites site-packages). The bundle directory (image_manifest.py) carries a
copy of this file in tools/, so the pod-side scripts work inside a bare container of the base image too.

Subcommands: probe | apply | verify | env | provenance | model-lock | model-unlock | model-snapshot
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import hashlib
import json
import os
import posixpath
import re
import shutil
import stat
import sys
import tarfile
import time
from decimal import Decimal

SCHEMA = 1
WH_PREFIX = ".wh."
WH_OPAQUE = ".wh..wh..opq"
MARKER = "/opt/hermes/OVERLAY_IMAGE_ID"          # required by the task: one line, the image id
STATE = "/var/lib/hermes-image-overlay/state.json"  # outside every image-owned tree: what the last apply put there
SECRET_NAME_RE = re.compile(r"TOKEN|KEY|SECRET|PASSWORD", re.I)
EVALUATOR_ENV = {"MODEL_PATH": "/model", "SERVED_MODEL_NAME": "submission", "PORT": "8000"}
TRACE_ENV = {"HERMES_STEP_TRACE": "2", "HERMES_SCHED_PROF": "1"}  # compliance row 21 diagnostics, opt-in only
STARTUP_LIMIT_S = 900  # the evaluator waits 15 minutes


class OverlayError(Exception):
    """A condition under which the overlay must not be used (never downgraded to a warning)."""


# ---------------------------------------------------------------- hashing and probing of a live filesystem
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def live(root: str, path: str) -> str:
    """Image path -> path on the filesystem under `root` (root='/' on a pod; a temp dir in tests)."""
    return os.path.join(root, path.lstrip("/")) if root != "/" else path


def lstat_info(p: str, with_hash: bool = True) -> dict | None:
    """Type, permissions, owner (and content hash / link target) of one path. Symlinks are never followed."""
    try:
        st = os.lstat(p)
    except (FileNotFoundError, NotADirectoryError):
        return None
    d = {"mode": stat.S_IMODE(st.st_mode), "uid": st.st_uid, "gid": st.st_gid, "mtime_ns": st.st_mtime_ns}
    if stat.S_ISDIR(st.st_mode):
        d["kind"] = "dir"
    elif stat.S_ISLNK(st.st_mode):
        d["kind"] = "symlink"
        d["link"] = os.readlink(p)
    elif stat.S_ISREG(st.st_mode):
        d["kind"] = "file"
        d["size"] = st.st_size
        if with_hash:
            d["sha256"] = sha256_file(p)
    else:
        d["kind"] = "other"
    return d


def walk_tree(root: str, top: str, with_hash: bool = True) -> dict:
    """Every entry at and below image path `top` (image paths as keys). Empty when `top` does not exist."""
    out = {}
    info = lstat_info(live(root, top), with_hash)
    if info is None:
        return out
    out[top] = info
    if info["kind"] != "dir":
        return out
    for name in sorted(os.listdir(live(root, top))):
        out.update(walk_tree(root, posixpath.join(top, name), with_hash))
    return out


def probe(req: dict, root: str = "/") -> dict:
    """Answer a probe request. Runs inside containers of the image and of the base (image_manifest.py) and on the
    pod. Request keys: paths (lstat + hash each), trees (full listing with hashes), sha_trees (regular files only,
    __pycache__ skipped), listdirs (names only)."""
    res = {"python_version": sys.version.split()[0], "paths": {}, "trees": {}, "sha_trees": {}, "listdirs": {},
           "globs": {}}

    def img(fp):  # live path -> image path
        return fp if root == "/" else "/" + os.path.relpath(fp, root)
    for g in req.get("globs", []):  # regular files matching a pattern -> sha256 (symlinks skipped)
        for fp in sorted(glob.glob(live(root, g))):
            if os.path.isfile(fp) and not os.path.islink(fp):
                res["globs"][img(fp)] = sha256_file(fp)
    for p in req.get("paths", []):
        res["paths"][p] = lstat_info(live(root, p))
    for t in req.get("trees", []):
        res["trees"][t] = walk_tree(root, t)
    for t in req.get("sha_trees", []):
        files = {}
        for dp, dns, fns in os.walk(live(root, t)):
            dns[:] = sorted(d for d in dns if d != "__pycache__")
            for fn in sorted(fns):
                fp = os.path.join(dp, fn)
                if os.path.isfile(fp) and not os.path.islink(fp):
                    files[img(fp)] = sha256_file(fp)
        res["sha_trees"][t] = files
    for d in req.get("listdirs", []):
        try:
            res["listdirs"][d] = sorted(os.listdir(live(root, d)))
        except (FileNotFoundError, NotADirectoryError):
            res["listdirs"][d] = None
    return res


# ---------------------------------------------------------------- OCI layer tar files
def norm_member(name: str) -> str:
    """Tar member name -> absolute image path. '..' is rejected: a layer never needs it and it could leave root."""
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise OverlayError(f"unsafe path in layer: {name!r}")
    if any("\n" in p or "\\" in p for p in parts):
        raise OverlayError(f"path with newline/backslash cannot be listed in files.sha256: {name!r}")
    return "/" + "/".join(parts)


def _mtime_ns(m: tarfile.TarInfo) -> int:
    # pax headers carry sub-second mtimes as decimal strings; float(m.mtime) would round them
    s = m.pax_headers.get("mtime")
    return int(Decimal(s) * 1_000_000_000) if s is not None else int(m.mtime) * 1_000_000_000


def _classify(m: tarfile.TarInfo) -> tuple[str, str]:
    """-> (kind, image path). Whiteouts name the path they hide; an opaque marker names its directory."""
    p = norm_member(m.name)
    parent, base = posixpath.split(p)
    if base == WH_OPAQUE:
        return "opaque", parent
    if base.startswith(WH_PREFIX):
        return "whiteout", posixpath.join(parent, base[len(WH_PREFIX):])
    if m.isdir():
        return "dir", p
    if m.isreg():
        return "file", p
    if m.issym():
        return "symlink", p
    if m.islnk():
        return "hardlink", p
    return "other", p


def scan_layer(tar_path: str) -> list[dict]:
    """Entries of one layer in tar order, with the sha256 of every regular file (streamed, nothing kept in memory)."""
    out, by_path = [], {}
    with tarfile.open(tar_path, "r:*") as tf:
        for m in tf:
            kind, p = _classify(m)
            e = {"path": p, "kind": kind}
            if kind in ("whiteout", "opaque"):
                out.append(e)
                continue
            if kind == "other":
                raise OverlayError(f"{tar_path}: unsupported entry type {m.type!r} at {p}")
            e.update(mode=stat.S_IMODE(m.mode), uid=m.uid, gid=m.gid, mtime_ns=_mtime_ns(m))
            xattrs = sorted(k[len("SCHILY.xattr."):] for k in m.pax_headers if k.startswith("SCHILY.xattr."))
            if xattrs:
                e["xattrs"] = xattrs
            if kind == "file":
                h = hashlib.sha256()
                f = tf.extractfile(m)
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
                e.update(size=m.size, sha256=h.hexdigest())
            elif kind == "symlink":
                e["link"] = m.linkname
            elif kind == "hardlink":
                tgt = by_path.get(norm_member(m.linkname))
                if tgt is None or tgt["kind"] != "file":
                    raise OverlayError(f"{tar_path}: hard link {p} -> {m.linkname} has no target in the same layer")
                # a hard link is a regular file with the target's content in the final image
                e.update(kind="file", size=tgt["size"], sha256=tgt["sha256"], hardlink_to=tgt["path"])
            by_path[p] = e
            out.append(e)
    return out


def _drop_children(state: dict, p: str) -> None:
    pre = p.rstrip("/") + "/"
    for k in [k for k in state if k.startswith(pre)]:
        del state[k]


def merge_layers(layers: list[list[dict]]) -> tuple[dict, list[str], list[str]]:
    """Final state of everything the given layers touch: (path -> entry, deleted lower paths, opaque dirs).
    Whiteouts of a layer act on the layers below it only, so they are processed before that layer's entries."""
    state: dict = {}
    deleted: set = set()
    opaque: set = set()
    for idx, entries in enumerate(layers):
        for e in entries:
            if e["kind"] == "whiteout":
                state.pop(e["path"], None)
                _drop_children(state, e["path"])
                deleted.add(e["path"])
            elif e["kind"] == "opaque":
                _drop_children(state, e["path"])
                opaque.add(e["path"])
        for e in entries:
            if e["kind"] in ("whiteout", "opaque"):
                continue
            p = e["path"]
            if e["kind"] != "dir":
                _drop_children(state, p)  # a non-directory replaces a whole subtree
            state[p] = dict(e, layer=idx)
            if p in deleted:
                deleted.discard(p)
                if e["kind"] == "dir":
                    opaque.add(p)  # removed and re-created directory: the base content stays hidden
    return state, sorted(deleted), sorted(opaque)


def _rm(p: str) -> bool:
    """Remove whatever is at p (never through a symlink). -> True when something was removed."""
    try:
        st = os.lstat(p)
    except (FileNotFoundError, NotADirectoryError):
        return False
    if stat.S_ISDIR(st.st_mode):
        shutil.rmtree(p)
    else:
        os.unlink(p)
    return True


def _real_parents(root: str, p: str) -> None:
    """Every parent of image path p must be a real directory. In an image the parents of a layer entry are real
    directories; a symlinked parent on the live system would silently redirect the write somewhere else."""
    cur = root.rstrip("/") or "/"
    for comp in p.strip("/").split("/")[:-1]:
        cur = os.path.join(cur, comp)
        try:
            st = os.lstat(cur)
        except FileNotFoundError:
            os.mkdir(cur, 0o755)
            continue
        if not stat.S_ISDIR(st.st_mode):
            raise OverlayError(f"parent {cur} of layer entry {p} is not a directory on this system (unexpected base)")


def _set_meta(p: str, m: tarfile.TarInfo, owner: bool, link: bool = False) -> None:
    ns = _mtime_ns(m)
    if owner:
        os.chown(p, m.uid, m.gid, follow_symlinks=False)
    if not link:
        os.chmod(p, stat.S_IMODE(m.mode))  # after chown: chown clears setuid/setgid
        for k, v in m.pax_headers.items():
            if k.startswith("SCHILY.xattr."):
                os.setxattr(p, k[len("SCHILY.xattr."):], v.encode("utf-8", "surrogateescape"))
    os.utime(p, ns=(ns, ns), follow_symlinks=False)


def apply_layer(tar_path: str, root: str = "/", owner: bool | None = None) -> int:
    """Extract one layer onto root with container-runtime semantics. -> number of entries written.
    owner=None: preserve uid/gid only when running as root (as tar does)."""
    owner = (os.geteuid() == 0) if owner is None else owner
    n = 0
    with tarfile.open(tar_path, "r:*") as tf:
        members = tf.getmembers()
        # pass 1: whiteouts hide what the layers below put there; this layer's own entries come afterwards
        for m in members:
            kind, p = _classify(m)
            if kind == "opaque":
                d = live(root, p)
                if os.path.isdir(d) and not os.path.islink(d):
                    for name in os.listdir(d):
                        _rm(os.path.join(d, name))
            elif kind == "whiteout":
                _rm(live(root, p))
        dirs = []
        for m in members:
            kind, p = _classify(m)
            if kind in ("opaque", "whiteout"):
                continue
            dest = live(root, p)
            _real_parents(root, p)
            if kind == "dir":
                if p == "/":
                    continue
                if os.path.islink(dest) or (os.path.lexists(dest) and not os.path.isdir(dest)):
                    os.unlink(dest)
                if not os.path.isdir(dest):
                    os.mkdir(dest)
                _set_meta(dest, m, owner)
                dirs.append((dest, m))
            elif kind == "file":
                if os.path.isdir(dest) and not os.path.islink(dest):
                    shutil.rmtree(dest)
                # write beside the target and rename: no half-written file, a running binary is not truncated,
                # and an existing hard link or symlink at the target is replaced instead of written through
                tmp = dest + ".ovl-tmp"
                _rm(tmp)
                src = tf.extractfile(m)
                with open(tmp, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
                _set_meta(tmp, m, owner)
                os.replace(tmp, dest)
            elif kind == "symlink":
                _rm(dest)
                os.symlink(m.linkname, dest)
                _set_meta(dest, m, owner, link=True)
            elif kind == "hardlink":
                _rm(dest)
                os.link(live(root, norm_member(m.linkname)), dest)
            else:
                raise OverlayError(f"{tar_path}: unsupported entry type {m.type!r} at {p}")
            n += 1
        # directory mtimes last: creating children changed them
        for dest, m in reversed(dirs):
            ns = _mtime_ns(m)
            os.utime(dest, ns=(ns, ns))
    return n


# ---------------------------------------------------------------- the bundle (image_manifest.py output)
def load_bundle(d: str) -> dict:
    mp = os.path.join(d, "manifest.json")
    if not os.path.isfile(mp):
        raise OverlayError(f"{d}: no manifest.json (not an image_manifest.py bundle)")
    raw = open(mp, "rb").read()
    man = json.loads(raw)
    if man.get("schema") != SCHEMA:
        raise OverlayError(f"{mp}: schema {man.get('schema')} != {SCHEMA}")
    man["_manifest_sha256"] = sha256_bytes(raw)
    side = os.path.join(d, "MANIFEST.sha256")
    if os.path.isfile(side):
        want = open(side).read().split()[0]
        if want != man["_manifest_sha256"]:
            raise OverlayError(f"{mp}: sha256 {man['_manifest_sha256']} != MANIFEST.sha256 {want} (bundle damaged)")
    return man


def read_sha256_list(path: str) -> list[tuple[str, str]]:
    """sha256sum format ('<hex>  <path>'), so `sha256sum -c` can re-check the same file independently."""
    out = []
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip("\n")
            if not ln:
                continue
            h, sep, p = ln.partition("  ")
            if not sep or len(h) != 64:
                raise OverlayError(f"{path}: malformed line {ln!r}")
            out.append((h, p))
    return out


def check_layer_files(d: str, man: dict) -> None:
    """The layer tars in the bundle must be the image's layers: sha256 of the uncompressed tar == diff_id."""
    for ly in man["own_layers"]:
        p = os.path.join(d, ly["file"])
        if not os.path.isfile(p):
            raise OverlayError(f"{p}: layer file missing")
        got = "sha256:" + sha256_file(p)
        if got != ly["diff_id"]:
            raise OverlayError(f"{p}: {got} != diff_id {ly['diff_id']} (bundle damaged or not this image)")


def _site_owned(man: dict) -> set:
    return set(man["python"].get("top_level", []))


def _stale_patterns(man: dict) -> list[str]:
    """Top-level site-packages names that an earlier `pip install [-e] /root/hermes` of the source leaves behind."""
    pats = []
    for proj in man["python"].get("projects", []):
        dash = proj.replace("_", "-")
        pats += [f"{proj}-*.dist-info", f"{proj}-*.egg-info", f"{proj}.egg-info", f"{proj}.egg-link",
                 f"{dash}.egg-link", f"__editable__.{proj}-*.pth", f"__editable___{proj}_*"]
    return pats


def _is_stale(name: str, man: dict) -> bool:
    return name not in _site_owned(man) and any(fnmatch.fnmatch(name, p) for p in _stale_patterns(man))


def check_base(d: str, man: dict, root: str = "/", allow_site_drift: bool = False,
               prev_paths: frozenset | set = frozenset()) -> list[str]:
    """Refuse a root filesystem that is not the image's base. -> site drift entries (empty = identical listing).
    Checked: python version, every file of base_probe.sha256 (the complete vLLM package, every dist-info RECORD,
    interpreter, os-release), and the top-level listing of site-packages. prev_paths: what the previously applied
    image put there (about to be removed by the switch): not drift of the pod."""
    fp = man["base_fingerprint"]
    problems = []
    if sys.version.split()[0] != fp["python_version"] and root == "/":
        problems.append(f"python {sys.version.split()[0]} != base {fp['python_version']}")
    bad = 0
    for h, p in read_sha256_list(os.path.join(d, fp["probe_file"])):
        lp = live(root, p)
        if not os.path.isfile(lp):
            problems.append(f"base file missing: {p}")
            bad += 1
        elif sha256_file(lp) != h:
            problems.append(f"base file differs: {p}")
            bad += 1
        if bad >= 20:
            problems.append("... (more base differences not listed)")
            break
    drift = []
    ignore = _site_owned(man) | {"__pycache__"}
    # pip's site dir and apt's: both are on the interpreter's path; a module that exists only on the pod is a
    # difference from the image even when nothing of the image is overwritten
    for key, lkey in (("site_dir", "site_listing"), ("apt_site_dir", "apt_site_listing")):
        sdir, base_names = fp.get(key), fp.get(lkey)
        if not sdir:
            continue
        try:
            names = set(os.listdir(live(root, sdir)))
        except (FileNotFoundError, NotADirectoryError):
            names = None
        if names is None or base_names is None:
            if (names is None) != (base_names is None):
                drift.append(f"{'-' if names is None else '+'}{sdir}/")
            continue
        own_here = ignore if key == "site_dir" else {"__pycache__"}
        have = {n for n in names if n not in own_here and not (key == "site_dir" and _is_stale(n, man))
                and posixpath.join(sdir, n) not in prev_paths}
        want = set(base_names) - own_here
        drift += [f"+{posixpath.join(sdir, n)}" for n in sorted(have - want)]
        drift += [f"-{posixpath.join(sdir, n)}" for n in sorted(want - have)]
    if drift and not allow_site_drift:
        problems.append(f"python module directories differ from the base ({len(drift)} entries: "
                        f"{' '.join(drift[:12])}{' ...' if len(drift) > 12 else ''}); "
                        "--allow-site-drift records them instead of refusing")
    if problems:
        raise OverlayError("root filesystem is not the expected base "
                           f"({man['base']['ref']}):\n  " + "\n  ".join(problems))
    return drift


def _tree_roots(man: dict) -> list[str]:
    """Directories whose complete content the image defines: created by the own layers, or made opaque by them."""
    return sorted(set(man["owned_roots"]) | set(man["opaque"]))


def _under(p: str, roots: list[str]) -> bool:
    return any(p == r or p.startswith(r.rstrip("/") + "/") for r in roots)


def verify_bundle(d: str, man: dict, root: str = "/", owner: bool | None = None) -> tuple[list[str], int]:
    """Compare the live filesystem with the image. -> (problems, number of files.sha256 entries checked)."""
    owner = (os.geteuid() == 0) if owner is None else owner
    problems = []
    own = {e["path"]: e for e in man["own_paths"]}
    # 1. every entry of files.sha256, read from the file itself (it is the artifact's statement, not the manifest)
    listed = read_sha256_list(os.path.join(d, "files.sha256"))
    for h, p in listed:
        lp = live(root, p)
        if os.path.islink(lp) or not os.path.isfile(lp):
            problems.append(f"missing or not a regular file: {p}")
        elif sha256_file(lp) != h:
            problems.append(f"content differs: {p}")
    if {p for _, p in listed} != {p for p, e in own.items() if e["kind"] == "file"}:
        problems.append("files.sha256 and manifest.json list different files (bundle inconsistent)")
    # 2. type, permissions, owner, link targets, file mtimes (a .pyc is only valid for its source's mtime)
    for p, e in own.items():
        if p == "/":
            continue
        info = lstat_info(live(root, p), with_hash=False)
        if info is None:
            problems.append(f"missing: {p}")
            continue
        if info["kind"] != e["kind"]:
            problems.append(f"type {info['kind']} != {e['kind']}: {p}")
            continue
        if info["mode"] != e["mode"] and e["kind"] != "symlink":
            problems.append(f"mode {info['mode']:o} != {e['mode']:o}: {p}")
        if owner and (info["uid"], info["gid"]) != (e["uid"], e["gid"]):
            problems.append(f"owner {info['uid']}:{info['gid']} != {e['uid']}:{e['gid']}: {p}")
        if e["kind"] == "symlink" and info["link"] != e["link"]:
            problems.append(f"link target {info['link']!r} != {e['link']!r}: {p}")
        if e["kind"] == "file" and info["mtime_ns"] != e["mtime_ns"]:
            problems.append(f"mtime differs: {p}")
    # 3. deletions of the image
    for p in man["deleted"]:
        if os.path.lexists(live(root, p)):
            problems.append(f"deleted in the image but present: {p}")
    # 4. nothing extra inside the trees the image defines completely (stale files of another build)
    marker = MARKER
    for r in _tree_roots(man):
        for p in walk_tree(root, r, with_hash=False):
            if p not in own and p != marker:
                problems.append(f"not in the image: {p}")
    # 5. no second installation of the package beside the image's
    site = man["python"].get("site_dir")
    if site and os.path.isdir(live(root, site)):
        for n in sorted(os.listdir(live(root, site))):
            if _is_stale(n, man):
                problems.append(f"stale installation metadata: {posixpath.join(site, n)}")
    return problems, len(listed)


def _read_state(root: str) -> dict | None:
    try:
        return json.load(open(live(root, STATE)))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        raise OverlayError(f"{STATE} unreadable ({e}): the previous overlay is unknown, use a fresh pod")


def _plan_switch(prev: dict, man: dict, root: str) -> tuple[list[str], list[dict]]:
    """Paths the previous overlay put there and this image lacks -> (paths to remove, base directories whose
    mode / owner / mtime go back to the base's). Raises when the previous image changed or deleted a BASE path that
    this image leaves alone: the base content is gone and cannot be restored."""
    own = {e["path"] for e in man["own_paths"]}
    remove, lost, restore = [], [], []
    for e in prev.get("own_paths", []):
        p = e["path"]
        if p in own or p == "/":
            continue
        if not e.get("in_base"):
            remove.append(p)
        elif e["kind"] == "dir":
            if e.get("base_meta"):
                restore.append(e)
        else:
            cur = lstat_info(live(root, p))
            if not (cur and cur.get("sha256") and cur.get("sha256") == e.get("base_sha256")):
                lost.append(p)
    for p in list(prev.get("deleted", [])) + list(prev.get("opaque", [])):
        if p not in own and p not in man["deleted"] and p not in man["opaque"]:
            lost.append(p)
    if lost:
        raise OverlayError(f"previous overlay ({prev.get('image_id')}) changed base paths that this image does not "
                           f"provide; they cannot be restored, use a fresh pod: {' '.join(sorted(lost)[:20])}")
    return sorted(remove, key=lambda p: -p.count("/")), restore


def _restore_base_dirs(restore: list[dict], root: str, owner: bool | None) -> None:
    """A layer lists every parent directory of what it adds, with the image's metadata. When that image is taken
    away, the directories that belong to the base get the base's mode, owner and mtime back (deepest first)."""
    owner = (os.geteuid() == 0) if owner is None else owner
    for e in sorted(restore, key=lambda e: -e["path"].count("/")):
        p, m = live(root, e["path"]), e["base_meta"]
        if os.path.isdir(p) and not os.path.islink(p):
            if owner:
                os.chown(p, m["uid"], m["gid"])
            os.chmod(p, m["mode"])
            os.utime(p, ns=(m["mtime_ns"], m["mtime_ns"]))


def _clean_stale_dists(man: dict, root: str, protect: set) -> list[str]:
    """Undo an earlier `pip install` of the source: remove other versions' dist-info / editable hooks and the files
    their RECORD lists (console scripts live outside the package directory), unless the image has that path."""
    removed = []
    site = man["python"].get("site_dir")
    if not site or not os.path.isdir(live(root, site)):
        return removed
    own = {e["path"] for e in man["own_paths"]}
    for n in sorted(os.listdir(live(root, site))):
        if not _is_stale(n, man):
            continue
        rec = os.path.join(live(root, site), n, "RECORD")
        if os.path.isfile(rec):
            for ln in open(rec, errors="replace"):
                rel = ln.split(",")[0].strip()
                if not rel:
                    continue
                p = posixpath.normpath(posixpath.join(site, rel))
                if p in own or p in protect or not p.startswith("/"):
                    continue
                lp = live(root, p)
                if os.path.islink(lp) or os.path.isfile(lp):
                    os.unlink(lp)
                    removed.append(p)
        _rm(os.path.join(live(root, site), n))
        removed.append(posixpath.join(site, n))
    pyc = os.path.join(live(root, site), "__pycache__")
    if os.path.isdir(pyc):
        for n in sorted(os.listdir(pyc)):
            if any(n.startswith(f"__editable___{proj}_") for proj in man["python"].get("projects", [])):
                os.unlink(os.path.join(pyc, n))
                removed.append(posixpath.join(site, "__pycache__", n))
    return removed


def apply_bundle(d: str, root: str = "/", allow_site_drift: bool = False, owner: bool | None = None,
                 log=lambda s: None) -> str:
    """Make root's image-owned files exactly this image's. Idempotent. -> the 'OVERLAY OK ...' line."""
    man = load_bundle(d)
    check_layer_files(d, man)
    prev = _read_state(root)
    # both checks may refuse, and nothing has been modified yet. The switch plan comes first: "the previous image
    # changed a base file" is the more precise reason than "this is not the base".
    remove, restore = _plan_switch(prev, man, root) if prev else ([], [])
    drift = check_base(d, man, root, allow_site_drift,
                       {e["path"] for e in prev.get("own_paths", [])} if prev else frozenset())
    for p in remove:
        if _rm(live(root, p)):
            log(f"removed (previous overlay {prev.get('image_id', '?')[:19]}): {p}")
    for ly in man["own_layers"]:
        n = apply_layer(os.path.join(d, ly["file"]), root, owner)
        log(f"layer {ly['file']} {ly['diff_id'][:19]}: {n} entries")
    own = {e["path"] for e in man["own_paths"]}
    for r in _tree_roots(man):
        for p in sorted(walk_tree(root, r, with_hash=False), key=lambda p: -p.count("/")):
            if p not in own and p != MARKER and _rm(live(root, p)):
                log(f"removed (not in the image): {p}")
    protect = {p for _, p in read_sha256_list(os.path.join(d, man["base_fingerprint"]["probe_file"]))}
    for p in _clean_stale_dists(man, root, protect):
        log(f"removed (stale installation): {p}")
    # removing children changed directory mtimes inside the image's trees: put the image's values back
    for e in man["own_paths"]:
        if e["kind"] == "dir" and e["path"] != "/" and os.path.isdir(live(root, e["path"])):
            os.utime(live(root, e["path"]), ns=(e["mtime_ns"], e["mtime_ns"]))
    _restore_base_dirs(restore, root, owner)  # base directories only the previous image had touched
    problems, nfiles = verify_bundle(d, man, root, owner)
    if problems:
        raise OverlayError(f"verification failed after apply ({len(problems)} problems):\n  "
                           + "\n  ".join(problems[:40]))
    image_id = man["image"]["id"]
    line = f"OVERLAY OK image={image_id} files={nfiles}"
    if drift:
        line += f" site_drift={len(drift)}"
    state = {"schema": SCHEMA, "image_id": image_id, "image_ref": man["image"]["ref"],
             "manifest_sha256": man["_manifest_sha256"], "applied_at": time.strftime("%FT%TZ", time.gmtime()),
             "site_drift": drift, "line": line, "deleted": man["deleted"], "opaque": man["opaque"],
             "own_paths": [{"path": e["path"], "kind": e["kind"], "in_base": e["in_base"],
                            "base_sha256": e.get("base_sha256"), "base_meta": e.get("base_meta")}
                           for e in man["own_paths"]]}
    sp = live(root, STATE)
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    with open(sp + ".tmp", "w") as f:
        json.dump(state, f)
    os.replace(sp + ".tmp", sp)
    mk = live(root, MARKER)
    with open(mk + ".tmp", "w") as f:
        f.write(image_id + "\n")
    os.replace(mk + ".tmp", mk)
    return line


def remove_overlay(root: str = "/", log=lambda s: None) -> str:
    """Take the applied image's files away again: back to the base, e.g. before a source-install run (pod_bench.sh)
    on the same pod. Without this the image's package and /opt/hermes/lib would silently serve that run."""
    prev = _read_state(root)
    if not prev:
        if os.path.lexists(live(root, MARKER)):
            raise OverlayError(f"{MARKER} exists but {STATE} does not: what was applied is unknown, use a fresh pod")
        return "OVERLAY REMOVED image=none paths=0"
    n = 0
    remove, restore = _plan_switch(prev, {"own_paths": [], "deleted": [], "opaque": []}, root)  # may refuse
    for p in remove:
        if _rm(live(root, p)):
            n += 1
            log(f"removed: {p}")
    _rm(live(root, MARKER))
    os.unlink(live(root, STATE))
    _restore_base_dirs(restore, root, None)
    return f"OVERLAY REMOVED image={prev.get('image_id')} paths={n}"


def verify_applied(d: str, root: str = "/", owner: bool | None = None) -> str:
    """Read-only: is this bundle's image what the filesystem holds right now? -> the 'OVERLAY OK ...' line."""
    man = load_bundle(d)
    mk = live(root, MARKER)
    cur = open(mk).read().strip() if os.path.isfile(mk) else None
    if cur != man["image"]["id"]:
        raise OverlayError(f"{MARKER} says {cur}, bundle is {man['image']['id']}: run image_overlay_apply.sh first")
    st = _read_state(root) or {}
    problems, nfiles = verify_bundle(d, man, root, owner)
    if problems:
        raise OverlayError(f"live filesystem differs from the image ({len(problems)} problems):\n  "
                           + "\n  ".join(problems[:40]))
    line = f"OVERLAY OK image={man['image']['id']} files={nfiles}"
    if st.get("site_drift"):
        line += f" site_drift={len(st['site_drift'])}"
    return line


# ---------------------------------------------------------------- server environment and command of the image
def assert_no_secret_names(env: dict) -> None:
    bad = sorted(k for k in env if SECRET_NAME_RE.search(k))
    if bad:
        raise OverlayError(f"environment variable names look like secrets (must not reach the server or "
                           f"image_env.json): {' '.join(bad)}")


def docker_home(uid: int, passwd_path: str = "/etc/passwd") -> str:
    """HOME as docker sets it: the passwd home of the uid, '/' for a uid without an entry (image audit, D7)."""
    try:
        for ln in open(passwd_path):
            f = ln.rstrip("\n").split(":")
            if len(f) >= 6 and f[2] == str(uid):
                return f[5] or "/"
    except OSError:
        pass
    return "/"


def build_env(man: dict, *, hostname: str, uid: int = 0, home: str | None = None, config: str | None = None,
              trace: bool = False, port: int | None = None) -> tuple[dict, dict]:
    """The environment a container of this image gets from docker and the evaluator, and nothing else.
    -> (env, source of every variable). Nothing is inherited from the calling shell."""
    env, src = {}, {}
    for kv in man["config"].get("Env") or []:
        k, _, v = kv.partition("=")
        env[k], src[k] = v, "image"
    for k, v in (("HOSTNAME", hostname), ("HOME", home if home is not None else docker_home(uid))):
        if k not in env:  # docker adds these only when the image does not set them
            env[k], src[k] = v, "docker"
    for k, v in EVALUATOR_ENV.items():
        env[k], src[k] = v, "evaluator"
    if port is not None:
        env["PORT"], src["PORT"] = str(port), "override:port"
    if config is not None:
        env["HERMES_CONFIG"], src["HERMES_CONFIG"] = config, "override:config"
    if trace:
        for k, v in TRACE_ENV.items():
            env[k], src[k] = v, "trace"
    allowed = {kv.partition("=")[0] for kv in man["config"].get("Env") or []} | {"HOSTNAME", "HOME"} \
        | set(EVALUATOR_ENV) | (set(TRACE_ENV) if trace else set())
    extra = sorted(set(env) - allowed)
    if extra:
        raise OverlayError(f"variables outside the image / docker / evaluator set: {' '.join(extra)}")
    if not trace:
        diag = sorted(k for k in env if re.search(r"TRACE|SCHED_PROF", k))
        if diag:
            raise OverlayError(f"diagnostic variables in the image environment: {' '.join(diag)}")
    assert_no_secret_names(env)
    return env, src


def image_argv(man: dict) -> list[str]:
    argv = list(man["config"].get("Entrypoint") or []) + list(man["config"].get("Cmd") or [])
    if not argv:
        raise OverlayError("image has neither Entrypoint nor Cmd")
    return argv


def config_chain(path: str) -> list[dict]:
    """sha256 of a launcher config and of every file it `extends` (relative to the extending file, as launch.py)."""
    out, seen = [], set()
    while path and path not in seen:
        seen.add(path)
        raw = open(path, "rb").read()
        out.append({"path": path, "sha256": sha256_bytes(raw)})
        m = re.search(rb"(?m)^extends:\s*[\"']?([^\s\"'#]+)", raw)
        path = os.path.normpath(os.path.join(os.path.dirname(path), m.group(1).decode())) if m else None
    return out


def image_provenance(man: dict, *, verify_line: str, config: str | None = None, trace: bool = False,
                     warm: bool = False, uid: int = 0, extra: dict | None = None) -> dict:
    """Fields added to provenance.json by pod_image_bench.sh. A config override makes the run an ARM."""
    img_env = dict(kv.partition("=")[::2] for kv in man["config"].get("Env") or [])
    image_cfg = img_env.get("HERMES_CONFIG")
    own = {e["path"]: e for e in man["own_paths"]}
    d = {
        "mode": "image-overlay-arm" if config else "image-overlay",
        "image": man["image"]["ref"],
        "image_id": man["image"]["id"],
        "image_revision": man["image"].get("revision"),
        "image_manifest_digest": man["image"].get("manifest_digest"),
        "image_config_digest": man["image"].get("config_digest"),
        "base_image": man["base"]["ref"],
        "base_image_id": man["base"]["id"],
        "own_layer_diff_ids": [ly["diff_id"] for ly in man["own_layers"]],
        "own_layer_digests": [ly["digest"] for ly in man["own_layers"]],
        "overlay_manifest_sha256": man.get("_manifest_sha256"),
        "overlay_verification": verify_line,
        "config_path": config or image_cfg,
        "image_config_path": image_cfg,
        "image_config_sha256": (own.get(image_cfg) or {}).get("sha256"),
        "trace": bool(trace),
        "cache_state": "warm" if warm else "cold",
        "server_uid": uid,
    }
    if config:
        chain = config_chain(config)
        d["config_override"] = config
        d["config_sha256"] = chain[0]["sha256"]
        d["config_chain_sha256"] = chain
    d.update(extra or {})
    return d


# ---------------------------------------------------------------- /model: write protection and change detection
def model_lock(model_dir: str, state_file: str) -> int:
    """Clear every write bit below model_dir (the evaluator mounts /model read-only); modes go to state_file."""
    saved = []
    for dp, dns, fns in os.walk(model_dir):
        for n in [""] + fns:
            p = os.path.realpath(os.path.join(dp, n)) if n else dp
            try:
                mode = stat.S_IMODE(os.stat(p).st_mode)
            except OSError:
                continue
            if mode & 0o222:
                saved.append([p, mode])
    with open(state_file, "w") as f:   # written before the first chmod: an interrupted lock can still be undone
        json.dump(saved, f)
    for p, mode in saved:
        os.chmod(p, mode & ~0o222)
    return len(saved)


def model_unlock(state_file: str) -> int:
    saved = json.load(open(state_file))
    for p, mode in saved:
        try:
            os.chmod(p, mode)
        except OSError as e:
            print(f"WARN could not restore mode of {p}: {e}", file=sys.stderr)
    return len(saved)


def model_snapshot(model_dir: str) -> dict:
    """Names, sizes and mtimes below model_dir (no content read: 18 GB). Equal before and after a run = the server
    did not write into /model, which is what a read-only mount would have enforced."""
    h, n, total = hashlib.sha256(), 0, 0
    for dp, dns, fns in os.walk(model_dir):
        dns.sort()
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            try:
                st = os.stat(p)
            except OSError:
                continue
            h.update(f"{os.path.relpath(p, model_dir)}\0{st.st_size}\0{st.st_mtime_ns}\n".encode())
            n += 1
            total += st.st_size
        h.update(f"{os.path.relpath(dp, model_dir)}/\0{os.stat(dp).st_mtime_ns}\n".encode())
    return {"files": n, "bytes": total, "digest": h.hexdigest()}


def compare_probes(ref: dict, got: dict, ignore: set = frozenset()) -> tuple[int, int, list[str]]:
    """Compare the `trees` of two probe results (reference = container of the real image). -> (entries, files,
    differences). Everything is compared except directory mtimes (they change when a child is written)."""
    diffs, n, nf = [], 0, 0
    for t in sorted(set(ref["trees"]) | set(got["trees"])):
        a, b = ref["trees"].get(t, {}), got["trees"].get(t, {})
        for p in sorted((set(a) | set(b)) - set(ignore)):
            n += 1
            if p not in a:
                diffs.append(f"extra (not in the image): {p}")
                continue
            if p not in b:
                diffs.append(f"missing: {p}")
                continue
            nf += a[p]["kind"] == "file"
            for k in ("kind", "mode", "uid", "gid", "size", "sha256", "link"):
                if a[p].get(k) != b[p].get(k):
                    diffs.append(f"{k} image={a[p].get(k)} live={b[p].get(k)}: {p}")
            if a[p]["kind"] == "file" and a[p]["mtime_ns"] != b[p]["mtime_ns"]:
                diffs.append(f"mtime image={a[p]['mtime_ns']} live={b[p]['mtime_ns']}: {p}")
    return n, nf, diffs


# ---------------------------------------------------------------- command line
def _write_nul(path: str, items: list[str]) -> None:
    with open(path, "wb") as f:
        for s in items:
            if "\0" in s:
                raise OverlayError("NUL in an environment value / argument")
            f.write(s.encode() + b"\0")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("probe"); s.add_argument("request"); s.add_argument("--root", default="/")
    for name in ("apply", "verify"):
        s = sub.add_parser(name); s.add_argument("bundle"); s.add_argument("--root", default="/")
        s.add_argument("--allow-site-drift", action="store_true")
        s.add_argument("--quiet", action="store_true")
    s = sub.add_parser("remove"); s.add_argument("--root", default="/"); s.add_argument("--quiet", action="store_true")
    s = sub.add_parser("env"); s.add_argument("bundle"); s.add_argument("--out", required=True)
    s.add_argument("--uid", type=int, default=0); s.add_argument("--hostname", required=True)
    s.add_argument("--config"); s.add_argument("--trace", action="store_true"); s.add_argument("--port", type=int)
    s = sub.add_parser("provenance"); s.add_argument("bundle"); s.add_argument("--out", required=True)
    s.add_argument("--verify-line", required=True); s.add_argument("--config"); s.add_argument("--trace", action="store_true")
    s.add_argument("--warm", action="store_true"); s.add_argument("--uid", type=int, default=0)
    s.add_argument("--extra", default="{}")
    s = sub.add_parser("compare"); s.add_argument("ref"); s.add_argument("got")
    s.add_argument("--ignore", action="append", default=[])
    s = sub.add_parser("model-lock"); s.add_argument("model_dir"); s.add_argument("state")
    s = sub.add_parser("model-unlock"); s.add_argument("state")
    s = sub.add_parser("model-snapshot"); s.add_argument("model_dir")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "probe":
            json.dump(probe(json.load(open(a.request)), a.root), sys.stdout)
        elif a.cmd == "apply":
            print(apply_bundle(a.bundle, a.root, a.allow_site_drift,
                               log=(lambda s: None) if a.quiet else (lambda s: print("  " + s))))
        elif a.cmd == "verify":
            print(verify_applied(a.bundle, a.root))
        elif a.cmd == "remove":
            print(remove_overlay(a.root, log=(lambda s: None) if a.quiet else (lambda s: print("  " + s))))
        elif a.cmd == "env":
            man = load_bundle(a.bundle)
            env, src = build_env(man, hostname=a.hostname, uid=a.uid, config=a.config, trace=a.trace, port=a.port)
            cmd = image_argv(man)
            os.makedirs(a.out, exist_ok=True)
            doc = {"env": env, "source": src, "argv": cmd, "cwd": man["config"].get("WorkingDir") or "/",
                   "uid": a.uid, "image_id": man["image"]["id"], "inherited_from_shell": []}
            with open(os.path.join(a.out, "image_env.json"), "w") as f:
                json.dump(doc, f, indent=1)
            _write_nul(os.path.join(a.out, "image_env.0"), [f"{k}={v}" for k, v in env.items()])
            _write_nul(os.path.join(a.out, "image_cmd.0"), cmd)
            print(doc["cwd"])
        elif a.cmd == "provenance":
            man = load_bundle(a.bundle)
            pp = os.path.join(a.out, "provenance.json")
            prov = json.load(open(pp)) if os.path.isfile(pp) else {}
            logged = prov.get("config_path")
            add = image_provenance(man, verify_line=a.verify_line, config=a.config, trace=a.trace, warm=a.warm,
                                   uid=a.uid, extra=json.loads(a.extra))
            if logged and logged != add["config_path"]:
                add["config_path_logged"] = logged  # the server named another file than the one it was given
            # extra / missing python modules of this pod relative to the base (apply --allow-site-drift)
            add["overlay_site_drift"] = (_read_state("/") or {}).get("site_drift", [])
            prov.update(add)
            with open(pp + ".tmp", "w") as f:
                json.dump(prov, f, indent=1)
            os.replace(pp + ".tmp", pp)
            if add.get("config_path_logged"):
                print(f"WARN server.log names config {logged}, expected {add['config_path']}")
                return 5
        elif a.cmd == "compare":
            n, nf, diffs = compare_probes(json.load(open(a.ref)), json.load(open(a.got)), set(a.ignore))
            for d in diffs[:40]:
                print("  " + d)
            print(f"entries={n} files={nf} mismatches={len(diffs)}")
            return 1 if diffs or n == 0 else 0
        elif a.cmd == "model-lock":
            print(model_lock(a.model_dir, a.state))
        elif a.cmd == "model-unlock":
            print(model_unlock(a.state))
        elif a.cmd == "model-snapshot":
            json.dump(model_snapshot(a.model_dir), sys.stdout)
    except OverlayError as e:
        print(f"OVERLAY FAIL {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

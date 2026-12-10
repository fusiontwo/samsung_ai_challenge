"""Release-artifact overlay (scripts/release/image_overlay.py, image_manifest.py): offline, no docker.

The overlay puts the image's own layers on a pod's base filesystem and starts the server from the image config.
What must hold: OCI whiteouts and opaque directories are applied as a container runtime applies them; switching
between two images leaves exactly the second one's files; a pip source install is undone; the server environment
is the image's (plus docker's and the evaluator's variables) and nothing from the calling shell; a config override
is recorded as an ARM.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tarfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "release"))
import image_manifest as im  # noqa: E402
import image_overlay as ovl  # noqa: E402

SITE = "/usr/local/lib/python3.12/dist-packages"
MT = 1_765_000_000


def make_layer(path: Path, entries: list[tuple]) -> Path:
    """entries: (name, kind, payload). kind: f(ile bytes) | d(ir) | l(symlink target) | h(ardlink target) |
    w(hiteout) | o(paque marker in dir `name`)."""
    with tarfile.open(path, "w", format=tarfile.PAX_FORMAT) as tf:
        for name, kind, payload in entries:
            if kind == "w":
                d, b = os.path.split(name)
                name, kind, payload = os.path.join(d, ".wh." + b), "f", b""
            elif kind == "o":
                name, kind, payload = os.path.join(name, ".wh..wh..opq"), "f", b""
            ti = tarfile.TarInfo(name.lstrip("/"))
            ti.mtime, ti.uid, ti.gid = MT, 0, 0
            if kind == "d":
                ti.type, ti.mode = tarfile.DIRTYPE, 0o755
                tf.addfile(ti)
            elif kind == "l":
                ti.type, ti.linkname, ti.mode = tarfile.SYMTYPE, payload, 0o777
                tf.addfile(ti)
            elif kind == "h":
                ti.type, ti.linkname = tarfile.LNKTYPE, payload.lstrip("/")
                tf.addfile(ti)
            else:
                data = payload if isinstance(payload, bytes) else payload[0]
                ti.mode = 0o644 if isinstance(payload, bytes) else payload[1]
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
    return path


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def make_base(root: Path) -> None:
    """A miniature base image: vLLM package, one .pth, an unrelated file that an own layer will delete."""
    for rel, data in {f"{SITE}/vllm/version.py": b"__version__ = '0.34.0'\n",
                      f"{SITE}/vllm-0.34.0.dist-info/RECORD": b"vllm/version.py,,\n",
                      f"{SITE}/base.pth": b"import sys\n",
                      "/usr/lib/os-release": b"NAME=test\n",
                      "/etc/base_removed_by_image": b"x\n",
                      "/etc/base_dir/keep": b"k\n", "/etc/base_dir/drop": b"d\n"}.items():
        p = root / rel.lstrip("/")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    (root / "opt").mkdir(exist_ok=True)


def make_bundle(tmp: Path, name: str, layers: list[list[tuple]], base_root: Path, env=None, entrypoint=None) -> Path:
    """What image_manifest.py writes, built from synthetic layers and a directory standing in for the base."""
    d = tmp / name
    (d / "layers").mkdir(parents=True)
    own_layers, scanned = [], []
    for i, entries in enumerate(layers):
        p = make_layer(d / "layers" / f"{i:02d}.tar", entries)
        own_layers.append({"index": i, "file": f"layers/{i:02d}.tar", "diff_id": "sha256:" + ovl.sha256_file(str(p)),
                           "digest": "sha256:" + sha(f"{name}{i}".encode())})
        scanned.append(ovl.scan_layer(str(p)))
    state, deleted, opaque = ovl.merge_layers(scanned)
    for p, e in state.items():
        bp = ovl.lstat_info(ovl.live(str(base_root), p))
        e["in_base"] = bp is not None
        if bp and bp["kind"] == "file":
            e["base_sha256"] = bp["sha256"]
        if bp and bp["kind"] == "dir":
            e["base_meta"] = {k: bp[k] for k in ("mode", "uid", "gid", "mtime_ns")}
    paths = sorted(state)
    roots = [p for p in paths if state[p]["kind"] == "dir" and not state[p]["in_base"]
             and (os.path.dirname(p) not in state or state[os.path.dirname(p)]["in_base"])]
    (d / "files.sha256").write_text("".join(f"{state[p]['sha256']}  {p}\n" for p in paths if state[p]["kind"] == "file"))
    probe = ovl.probe({"sha_trees": [f"{SITE}/vllm"], "globs": [f"{SITE}/*.dist-info/RECORD", f"{SITE}/*.pth",
                                                                  "/usr/lib/os-release"]}, str(base_root))
    files = dict(probe["globs"])
    files.update(probe["sha_trees"][f"{SITE}/vllm"])
    (d / "base_probe.sha256").write_text("".join(f"{h}  {p}\n" for p, h in sorted(files.items())))
    dist = [p for p in paths if p.endswith(".dist-info") and os.path.dirname(p) == SITE]
    man = {"schema": ovl.SCHEMA,
           "image": {"ref": f"test:{name}", "id": "sha256:" + sha(name.encode()), "revision": "abc",
                     "manifest_digest": "sha256:" + sha(b"m" + name.encode()),
                     "config_digest": "sha256:" + sha(b"c" + name.encode())},
           "base": {"ref": "base:test", "id": "sha256:" + sha(b"base")},
           "own_layers": own_layers,
           "config": {"Entrypoint": entrypoint or ["/opt/hermes/entrypoint.sh"], "Cmd": None,
                      "Env": env or ["PATH=/usr/bin:/bin", "NVIDIA_VISIBLE_DEVICES=all", "LD_LIBRARY_PATH=/usr/local/cuda/lib64",
                                     "MODEL_PATH=/model", "SERVED_MODEL_NAME=submission", "PORT=8000",
                                     "HERMES_CONFIG=/opt/hermes/configs/production/submission.yaml"],
                      "WorkingDir": "/vllm-workspace", "User": "", "ExposedPorts": {"8000/tcp": {}}},
           "own_paths": [state[p] for p in paths], "deleted": deleted, "opaque": opaque, "owned_roots": roots,
           "python": {"site_dir": SITE, "dist_info": [os.path.basename(p) for p in dist],
                      "projects": sorted({os.path.basename(p).split("-")[0] for p in dist}),
                      "top_level": sorted(os.path.basename(p) for p in paths if os.path.dirname(p) == SITE)},
           "base_fingerprint": {"python_version": sys.version.split()[0], "site_dir": SITE,
                                "site_listing": sorted(os.listdir(base_root / SITE.lstrip("/"))),
                                "apt_site_dir": "/usr/lib/python3/dist-packages", "apt_site_listing": None,
                                "probe_file": "base_probe.sha256"}}
    (d / "manifest.json").write_text(json.dumps(man))
    return d


def image_layers(version: str, extra: list[tuple] = ()) -> list[list[tuple]]:
    di = f"{SITE}/hermes_serving-{version}.dist-info"
    return [
        [("/opt", "d", None), ("/opt/hermes", "d", None), ("/opt/hermes/entrypoint.sh", "f", (b"#!/bin/sh\n", 0o644)),
         ("/opt/hermes/configs", "d", None), ("/opt/hermes/configs/submission.yaml", "f", f"name: {version}\n".encode())],
        [(f"{SITE}/hermes", "d", None), (f"{SITE}/hermes/__init__.py", "f", f"v = '{version}'\n".encode()),
         (di, "d", None), (f"{di}/RECORD", "f", b"hermes/__init__.py,,\n"),
         (f"{di}/entry_points.txt", "f", b"[vllm.general_plugins]\nhermes = hermes.engine.vllm_plugin:register\n")],
        # a later layer changes the mode of a file of an earlier one (the Dockerfile's `RUN chmod 0755`)
        [("/opt/hermes/entrypoint.sh", "f", (b"#!/bin/sh\n", 0o755))] + list(extra),
    ]


def tree(root: Path, top: str) -> dict:
    return {p: (i["kind"], i.get("sha256"), i["mode"], i.get("link")) for p, i in ovl.walk_tree(str(root), top).items()
            if p != ovl.MARKER}


@pytest.fixture
def base(tmp_path):
    root = tmp_path / "rootfs"
    make_base(root)
    return root


# ---------------------------------------------------------------- whiteouts and layer semantics
def test_whiteout_and_opaque_are_applied_like_a_runtime(tmp_path, base):
    layers = [
        [("/opt/hermes", "d", None), ("/opt/hermes/a", "f", b"a1"), ("/opt/hermes/sub", "d", None),
         ("/opt/hermes/sub/x", "f", b"x"), ("/opt/hermes/sub/y", "f", b"y"), ("/opt/hermes/gone", "f", b"g")],
        # whiteout of a file of the layer below and of a BASE file; opaque dir keeps only this layer's entries
        [("/opt/hermes/gone", "w", None), ("/etc/base_removed_by_image", "w", None),
         ("/opt/hermes/sub", "d", None), ("/opt/hermes/sub", "o", None), ("/opt/hermes/sub/z", "f", b"z"),
         ("/etc/base_dir", "d", None), ("/etc/base_dir", "o", None), ("/etc/base_dir/new", "f", b"n")],
    ]
    d = make_bundle(tmp_path, "wh", layers, base)
    man = json.loads((d / "manifest.json").read_text())
    assert man["deleted"] == ["/etc/base_removed_by_image", "/opt/hermes/gone"]
    assert man["opaque"] == ["/etc/base_dir", "/opt/hermes/sub"]
    assert {e["path"] for e in man["own_paths"] if e["kind"] == "file"} == {
        "/opt/hermes/a", "/opt/hermes/sub/z", "/etc/base_dir/new"}

    line = ovl.apply_bundle(str(d), str(base))
    assert line == f"OVERLAY OK image={man['image']['id']} files=3"
    assert not (base / "etc/base_removed_by_image").exists()          # base file deleted by the image
    assert sorted(os.listdir(base / "etc/base_dir")) == ["new"]       # opaque: base content of the dir hidden
    assert sorted(os.listdir(base / "opt/hermes/sub")) == ["z"]
    assert not (base / "opt/hermes/gone").exists()
    assert not (base / "opt/hermes/.wh.gone").exists()                # markers are never materialised
    assert (base / "opt/hermes/OVERLAY_IMAGE_ID").read_text().strip() == man["image"]["id"]


def test_whiteouts_act_on_lower_layers_only_and_type_changes_are_followed(tmp_path, base):
    layers = [
        [("/opt/hermes", "d", None), ("/opt/hermes/p", "d", None), ("/opt/hermes/p/inner", "f", b"1"),
         ("/opt/hermes/f", "f", b"file")],
        # same layer: whiteout of p AND a new file p -> the file wins (the whiteout hides the lower directory)
        [("/opt/hermes/p", "w", None), ("/opt/hermes/p", "f", b"now a file"),
         ("/opt/hermes/f", "w", None), ("/opt/hermes/f", "d", None), ("/opt/hermes/f/child", "f", b"c")],
    ]
    state, deleted, opaque = ovl.merge_layers([ovl.scan_layer(str(make_layer(tmp_path / f"{i}.tar", e)))
                                               for i, e in enumerate(layers)])
    assert state["/opt/hermes/p"]["kind"] == "file" and "/opt/hermes/p/inner" not in state
    assert state["/opt/hermes/f"]["kind"] == "dir" and state["/opt/hermes/f/child"]["sha256"] == sha(b"c")
    assert deleted == [] and opaque == ["/opt/hermes/f"]  # removed, then re-created as a directory
    d = make_bundle(tmp_path, "types", layers, base)
    ovl.apply_bundle(str(d), str(base))
    assert (base / "opt/hermes/p").read_bytes() == b"now a file"
    assert (base / "opt/hermes/f/child").read_bytes() == b"c"


def test_later_layer_overrides_mode_and_mtimes_are_exact(tmp_path, base):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    ovl.apply_bundle(str(d), str(base))
    st = os.stat(base / "opt/hermes/entrypoint.sh")
    assert st.st_mode & 0o777 == 0o755
    assert st.st_mtime_ns == MT * 1_000_000_000  # a .pyc is only valid for its source's mtime


def test_symlinks_hardlinks_and_unsafe_paths(tmp_path, base):
    layers = [[("/opt/hermes", "d", None), ("/opt/hermes/real", "f", b"data"),
               ("/opt/hermes/link", "l", "real"), ("/opt/hermes/hard", "h", "/opt/hermes/real")]]
    d = make_bundle(tmp_path, "links", layers, base)
    ovl.apply_bundle(str(d), str(base))
    assert os.readlink(base / "opt/hermes/link") == "real"
    assert os.stat(base / "opt/hermes/hard").st_ino == os.stat(base / "opt/hermes/real").st_ino
    assert [h for h, p in ovl.read_sha256_list(str(d / "files.sha256")) if p.endswith("/hard")] == [sha(b"data")]
    with pytest.raises(ovl.OverlayError, match="unsafe path"):
        ovl.norm_member("opt/../../etc/passwd")


def test_symlinked_parent_is_refused(tmp_path, base):
    # the live system has a symlink where the image has a directory: writing through it would land elsewhere
    (tmp_path / "elsewhere").mkdir()
    os.symlink(tmp_path / "elsewhere", base / "opt" / "hermes")
    layer = make_layer(tmp_path / "l.tar", [("/opt/hermes/x", "f", b"x")])
    with pytest.raises(ovl.OverlayError, match="not a directory"):
        ovl.apply_layer(str(layer), str(base))
    assert not (tmp_path / "elsewhere" / "x").exists()


# ---------------------------------------------------------------- exactness: idempotence, switching, pip-first
def test_apply_is_idempotent_and_verify_reads_every_file(tmp_path, base):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    l1 = ovl.apply_bundle(str(d), str(base))
    before = tree(base, "/opt/hermes"), tree(base, f"{SITE}/hermes")
    assert ovl.apply_bundle(str(d), str(base)) == l1 == ovl.verify_applied(str(d), str(base))
    assert (tree(base, "/opt/hermes"), tree(base, f"{SITE}/hermes")) == before
    (base / "opt/hermes/configs/submission.yaml").write_text("name: edited on the pod\n")
    with pytest.raises(ovl.OverlayError, match="content differs: /opt/hermes/configs/submission.yaml"):
        ovl.verify_applied(str(d), str(base))


def test_switching_a_b_a_leaves_exactly_each_images_files(tmp_path, base):
    a = make_bundle(tmp_path, "A", image_layers("1.3.2", [("/opt/hermes/only_in_a.so", "f", b"A"),
                                                         (f"{SITE}/hermes/new_in_a.py", "f", b"a = 1\n"),
                                                         # a second top-level package only A ships: for B it is not
                                                         # "a foreign module on the pod", the switch removes it
                                                         (f"{SITE}/hermes_tools", "d", None),
                                                         (f"{SITE}/hermes_tools/__init__.py", "f", b""),
                                                         ("/usr/local/bin/hermes-a", "f", (b"#!/bin/sh\n", 0o755))]), base)
    b = make_bundle(tmp_path, "B", image_layers("1.3.0", [("/opt/hermes/only_in_b.so", "f", b"B")]), base)
    ovl.apply_bundle(str(a), str(base))
    snap_a = {t: tree(base, t) for t in ("/opt/hermes", SITE, "/usr/local/bin")}
    ovl.apply_bundle(str(b), str(base))
    assert not (base / "opt/hermes/only_in_a.so").exists()
    assert not (base / SITE.lstrip("/") / "hermes_tools").exists()
    assert not (base / SITE.lstrip("/") / "hermes/new_in_a.py").exists()
    assert not (base / SITE.lstrip("/") / "hermes_serving-1.3.2.dist-info").exists()   # the other version's metadata
    assert not (base / "usr/local/bin/hermes-a").exists()        # a file outside the image-defined trees, via the state
    assert (base / "opt/hermes/only_in_b.so").read_bytes() == b"B"
    assert (base / "opt/hermes/configs/submission.yaml").read_text() == "name: 1.3.0\n"
    ovl.apply_bundle(str(a), str(base))
    assert {t: tree(base, t) for t in ("/opt/hermes", SITE, "/usr/local/bin")} == snap_a
    assert not (base / "opt/hermes/only_in_b.so").exists()


def test_remove_returns_to_the_base_and_refuses_when_base_files_were_changed(tmp_path, base):
    before = {t: tree(base, t) for t in ("/opt", "/usr", "/etc")}
    a = make_bundle(tmp_path, "A", image_layers("1.3.2", [("/usr/local/bin/hermes-a", "f", (b"#!/bin/sh\n", 0o755))]), base)
    assert ovl.remove_overlay(str(base)) == "OVERLAY REMOVED image=none paths=0"       # nothing applied yet
    ovl.apply_bundle(str(a), str(base))
    line = ovl.remove_overlay(str(base))
    assert line.startswith("OVERLAY REMOVED image=sha256:" + sha(b"A") + " paths=")
    after = {t: tree(base, t) for t in ("/opt", "/usr", "/etc")}
    after["/usr"].pop("/usr/local/bin", None)          # an empty directory the image created inside a base directory
    assert after == before
    assert not (base / ovl.STATE.lstrip("/")).exists()
    # an image that overrides a base file cannot be taken away: the base content is gone
    c = make_bundle(tmp_path, "C", image_layers("1.3.2", [(f"{SITE}/base.pth", "f", b"patched\n")]), base)
    ovl.apply_bundle(str(c), str(base))
    with pytest.raises(ovl.OverlayError, match="cannot be restored"):
        ovl.remove_overlay(str(base))


def test_switch_refuses_when_previous_image_changed_a_base_file(tmp_path, base):
    a = make_bundle(tmp_path, "A", image_layers("1.3.2", [(f"{SITE}/base.pth", "f", b"patched by image A\n")]), base)
    b = make_bundle(tmp_path, "B", image_layers("1.3.0"), base)
    ovl.apply_bundle(str(a), str(base))
    with pytest.raises(ovl.OverlayError, match="cannot be restored"):
        ovl.apply_bundle(str(b), str(base))
    assert (base / "opt/hermes/OVERLAY_IMAGE_ID").read_text().strip().endswith(sha(b"A"))  # nothing was switched


def test_pip_installed_source_is_undone(tmp_path, base):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    site = base / SITE.lstrip("/")
    # what `pip install /root/hermes` of a newer checkout leaves in the same dist-packages (no overlay state yet)
    (site / "hermes").mkdir()
    (site / "hermes/__init__.py").write_text("v = 'from the working tree'\n")
    (site / "hermes/extra.py").write_text("x = 1\n")
    (site / "hermes/__pycache__").mkdir()
    (site / "hermes/__pycache__/extra.cpython-312.pyc").write_bytes(b"pyc")
    old = site / "hermes_serving-9.9.9.dist-info"
    old.mkdir()
    (old / "RECORD").write_text("hermes/__init__.py,,\n../../../bin/hermes-cli,,\n../vllm/version.py,,\n")
    (old / "entry_points.txt").write_text("[vllm.general_plugins]\nstale = hermes.stale:register\n")
    (base / "usr/local/bin").mkdir(parents=True)
    (base / "usr/local/bin/hermes-cli").write_text("#!/bin/sh\n")
    (site / "__editable__.hermes_serving-9.9.9.pth").write_text("/root/hermes/src\n")
    (base / "opt/hermes").mkdir()
    (base / "opt/hermes/stale.so").write_bytes(b"old build")

    ovl.apply_bundle(str(d), str(base))
    assert (site / "hermes/__init__.py").read_text() == "v = '1.3.2'\n"
    assert sorted(os.listdir(site / "hermes")) == ["__init__.py"]
    assert not old.exists() and not (site / "__editable__.hermes_serving-9.9.9.pth").exists()
    assert not (base / "usr/local/bin/hermes-cli").exists()              # console script named by the stale RECORD
    assert (site / "vllm/version.py").exists()                           # a base file named by a RECORD is never removed
    assert not (base / "opt/hermes/stale.so").exists()
    assert sorted(n for n in os.listdir(site) if "hermes" in n) == ["hermes", "hermes_serving-1.3.2.dist-info"]


# ---------------------------------------------------------------- refusing a filesystem that is not the base
def test_modified_base_is_refused_before_anything_is_written(tmp_path, base):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    (base / SITE.lstrip("/") / "vllm/version.py").write_text("__version__ = '0.34.0+patched'\n")
    with pytest.raises(ovl.OverlayError, match="base file differs: .*vllm/version.py"):
        ovl.apply_bundle(str(d), str(base))
    assert not (base / "opt/hermes").exists()


def test_site_drift_is_refused_unless_allowed_and_then_recorded(tmp_path, base):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    (base / SITE.lstrip("/") / "foreign_pkg").mkdir()
    with pytest.raises(ovl.OverlayError, match=r"\+/usr/local/lib/python3.12/dist-packages/foreign_pkg"):
        ovl.apply_bundle(str(d), str(base))
    line = ovl.apply_bundle(str(d), str(base), allow_site_drift=True)
    assert line.endswith(" site_drift=1")
    state = json.loads((base / ovl.STATE.lstrip("/")).read_text())
    assert state["site_drift"] == [f"+{SITE}/foreign_pkg"]


def test_damaged_bundle_is_refused(tmp_path, base):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    with open(d / "layers/01.tar", "ab") as f:
        f.write(b"\0" * 512)
    with pytest.raises(ovl.OverlayError, match="diff_id"):
        ovl.apply_bundle(str(d), str(base))
    (d / "MANIFEST.sha256").write_text("0" * 64 + "  manifest.json\n")
    with pytest.raises(ovl.OverlayError, match="bundle damaged"):
        ovl.load_bundle(str(d))


# ---------------------------------------------------------------- environment of the server
def test_env_is_image_plus_docker_plus_evaluator_and_nothing_from_the_shell(tmp_path, base, monkeypatch):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    man = ovl.load_bundle(str(d))
    for k in ("HF_TOKEN", "RUNPOD_POD_ID", "HERMES_STEP_TRACE", "HERMES_MEM_TRACE_S", "LD_LIBRARY_PATH"):
        monkeypatch.setenv(k, "from-the-pod-shell")
    env, src = ovl.build_env(man, hostname="pod-1", uid=0, home="/root")
    assert set(env) == {"PATH", "NVIDIA_VISIBLE_DEVICES", "LD_LIBRARY_PATH", "MODEL_PATH", "SERVED_MODEL_NAME",
                        "PORT", "HERMES_CONFIG", "HOME", "HOSTNAME"}
    assert env["LD_LIBRARY_PATH"] == "/usr/local/cuda/lib64" and src["LD_LIBRARY_PATH"] == "image"
    assert (env["HOME"], env["HOSTNAME"], src["HOME"]) == ("/root", "pod-1", "docker")
    assert (env["MODEL_PATH"], env["SERVED_MODEL_NAME"], env["PORT"]) == ("/model", "submission", "8000")
    assert env["HERMES_CONFIG"] == "/opt/hermes/configs/production/submission.yaml" and src["HERMES_CONFIG"] == "image"
    assert ovl.image_argv(man) == ["/opt/hermes/entrypoint.sh"]


def test_env_trace_and_config_are_opt_in(tmp_path, base):
    man = ovl.load_bundle(str(make_bundle(tmp_path, "A", image_layers("1.3.2"), base)))
    env, src = ovl.build_env(man, hostname="h", home="/root", config="/root/hermes/configs/arm.yaml", trace=True)
    assert env["HERMES_CONFIG"] == "/root/hermes/configs/arm.yaml" and src["HERMES_CONFIG"] == "override:config"
    assert {k: env[k] for k in ovl.TRACE_ENV} == {"HERMES_STEP_TRACE": "2", "HERMES_SCHED_PROF": "1"}
    plain, _ = ovl.build_env(man, hostname="h", home="/root")
    assert not any("TRACE" in k or "SCHED_PROF" in k for k in plain)


def test_docker_home_for_a_uid_without_passwd_entry(tmp_path):
    pw = tmp_path / "passwd"
    pw.write_text("root:x:0:0:root:/root:/bin/bash\nsvc:x:1001:1001::/home/svc:/bin/sh\n")
    assert ovl.docker_home(0, str(pw)) == "/root"
    assert ovl.docker_home(1001, str(pw)) == "/home/svc"
    assert ovl.docker_home(12345, str(pw)) == "/"   # image audit D7: docker sets HOME=/ for an unknown uid


@pytest.mark.parametrize("name", ["HF_TOKEN", "RUNPOD_API_KEY", "GHCR_PASSWORD", "MY_SECRET", "api_key"])
def test_secret_looking_names_are_refused(tmp_path, base, name):
    with pytest.raises(ovl.OverlayError, match="look like secrets"):
        ovl.assert_no_secret_names({"PATH": "/bin", name: "x"})
    d = make_bundle(tmp_path, "S", image_layers("1.3.2"), base, env=["PATH=/bin", f"{name}=x"])
    with pytest.raises(ovl.OverlayError, match="look like secrets"):
        ovl.build_env(ovl.load_bundle(str(d)), hostname="h", home="/root")


def test_diagnostic_variable_baked_into_an_image_is_refused(tmp_path, base):
    d = make_bundle(tmp_path, "T", image_layers("1.3.2"), base, env=["PATH=/bin", "HERMES_STEP_TRACE=2"])
    with pytest.raises(ovl.OverlayError, match="diagnostic variables"):
        ovl.build_env(ovl.load_bundle(str(d)), hostname="h", home="/root")


def test_env_cli_writes_json_and_nul_separated_files(tmp_path, base, capsys):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    out = tmp_path / "out"
    assert ovl.main(["env", str(d), "--out", str(out), "--hostname", "h", "--trace"]) == 0
    assert capsys.readouterr().out.strip() == "/vllm-workspace"   # cwd of the server = image WorkingDir
    doc = json.loads((out / "image_env.json").read_text())
    kv = [x.decode() for x in (out / "image_env.0").read_bytes().split(b"\0") if x]
    assert dict(x.split("=", 1) for x in kv) == doc["env"] and doc["source"]["HERMES_SCHED_PROF"] == "trace"
    assert (out / "image_cmd.0").read_bytes() == b"/opt/hermes/entrypoint.sh\0"


# ---------------------------------------------------------------- provenance
def test_provenance_release_mode(tmp_path, base):
    man = ovl.load_bundle(str(make_bundle(tmp_path, "A", image_layers("1.3.2"), base)))
    p = ovl.image_provenance(man, verify_line="OVERLAY OK image=x files=4")
    assert p["mode"] == "image-overlay" and "config_override" not in p and p["trace"] is False
    assert p["config_path"] == p["image_config_path"] == "/opt/hermes/configs/production/submission.yaml"
    assert p["image_id"] == man["image"]["id"] and len(p["own_layer_digests"]) == 3 == len(p["own_layer_diff_ids"])
    assert p["overlay_verification"] == "OVERLAY OK image=x files=4" and p["cache_state"] == "cold"


def test_provenance_config_override_is_an_arm_with_hashes_of_the_extends_chain(tmp_path, base):
    man = ovl.load_bundle(str(make_bundle(tmp_path, "A", image_layers("1.3.2"), base)))
    cfg = tmp_path / "cfg"
    (cfg / "a100").mkdir(parents=True)
    (cfg / "release.yaml").write_text("name: release\n")
    (cfg / "a100/mid.yaml").write_text("# comment\nextends: ../release.yaml\nname: mid\n")
    (cfg / "a100/arm.yaml").write_text('extends: "mid.yaml"  # same directory\nname: arm\n')
    p = ovl.image_provenance(man, verify_line="OVERLAY OK", config=str(cfg / "a100/arm.yaml"), trace=True, warm=True, uid=7)
    assert p["mode"] == "image-overlay-arm" and p["config_override"] == str(cfg / "a100/arm.yaml") == p["config_path"]
    assert p["image_config_path"] == "/opt/hermes/configs/production/submission.yaml"
    assert p["config_sha256"] == sha((cfg / "a100/arm.yaml").read_bytes())
    assert [(c["path"], c["sha256"]) for c in p["config_chain_sha256"]] == [
        (str(cfg / "a100/arm.yaml"), sha((cfg / "a100/arm.yaml").read_bytes())),
        (str(cfg / "a100/mid.yaml"), sha((cfg / "a100/mid.yaml").read_bytes())),
        (str(cfg / "release.yaml"), sha(b"name: release\n"))]
    assert (p["trace"], p["cache_state"], p["server_uid"]) == (True, "warm", 7)


def test_provenance_cli_keeps_existing_fields_and_flags_a_config_the_server_did_not_use(tmp_path, base, monkeypatch):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    monkeypatch.setattr(ovl, "_read_state", lambda root: {"site_drift": ["+x"]})
    out = tmp_path / "run"
    out.mkdir()
    (out / "provenance.json").write_text(json.dumps({"git_commit": "abc", "gpu": "A100", "config_path": "/other.yaml",
                                                     "features": {"HERMES_EMB_SO": "1"}}))
    rc = ovl.main(["provenance", str(d), "--out", str(out), "--verify-line", "OVERLAY OK", "--extra", '{"startup_s": 301}'])
    prov = json.loads((out / "provenance.json").read_text())
    assert rc == 5 and prov["config_path_logged"] == "/other.yaml"
    assert prov["git_commit"] == "abc" and prov["features"] == {"HERMES_EMB_SO": "1"} and prov["startup_s"] == 301
    assert prov["mode"] == "image-overlay" and prov["overlay_site_drift"] == ["+x"]


# ---------------------------------------------------------------- /model protection
def test_model_lock_unlock_and_change_detection(tmp_path):
    m = tmp_path / "model"
    m.mkdir()
    (m / "config.json").write_text("{}")
    os.chmod(m / "config.json", 0o644)
    s0 = ovl.model_snapshot(str(m))
    assert ovl.model_lock(str(m), str(tmp_path / "modes.json")) == 2
    assert os.stat(m / "config.json").st_mode & 0o222 == 0 and os.stat(m).st_mode & 0o222 == 0
    assert ovl.model_snapshot(str(m)) == s0            # chmod alone is not a change of the model
    ovl.model_unlock(str(tmp_path / "modes.json"))
    assert os.stat(m / "config.json").st_mode & 0o777 == 0o644
    (m / "written_by_server.bin").write_bytes(b"x")
    assert ovl.model_snapshot(str(m)) != s0


# ---------------------------------------------------------------- parsing of `docker save` (both store layouts)
def _blob(spool: Path, got: dict, data: bytes) -> str:
    dg = "sha256:" + sha(data)
    p = spool / dg[7:]
    p.write_bytes(data)
    got["blobs/sha256/" + dg[7:]] = str(p)
    return dg


def test_resolve_save_containerd_index_picks_amd64_and_skips_attestation(tmp_path):
    got: dict = {}
    cfg = _blob(tmp_path, got, json.dumps({"rootfs": {"diff_ids": ["sha256:a", "sha256:b"]}}).encode())
    l1, l2 = _blob(tmp_path, got, b"layer1"), _blob(tmp_path, got, b"layer2")
    man = _blob(tmp_path, got, json.dumps({"mediaType": "application/vnd.oci.image.manifest.v1+json",
                                           "config": {"digest": cfg},
                                           "layers": [{"digest": l1, "size": 6, "mediaType": "x+gzip"},
                                                      {"digest": l2, "size": 6, "mediaType": "x+gzip"}]}).encode())
    att = _blob(tmp_path, got, b'{"layers": []}')
    idx = _blob(tmp_path, got, json.dumps({"manifests": [
        {"digest": att, "platform": {"architecture": "unknown", "os": "unknown"},
         "annotations": {"vnd.docker.reference.type": "attestation-manifest"}},
        {"digest": man, "platform": {"architecture": "amd64", "os": "linux"}}]}).encode())
    (tmp_path / "index.json").write_text(json.dumps({"manifests": [{"digest": idx}]}))
    got["index.json"] = str(tmp_path / "index.json")
    r = im.resolve_save(got)
    assert (r["layout"], r["index_digest"], r["manifest_digest"], r["config_digest"]) == ("oci", idx, man, cfg)
    assert [ly["digest"] for ly in r["layers"]] == [l1, l2] and r["other_manifests"][0]["digest"] == att
    # a blob whose content does not match its digest is an error, not a warning
    Path(got["blobs/sha256/" + man[7:]]).write_bytes(b"tampered")
    with pytest.raises(im.Fail, match="does not match its digest"):
        im.resolve_save(got)


def test_resolve_save_graph_driver_and_legacy_layouts(tmp_path):
    got: dict = {}
    cfg = _blob(tmp_path, got, json.dumps({"rootfs": {"diff_ids": ["sha256:a"]}}).encode())
    l1 = _blob(tmp_path, got, b"plain tar")
    man = _blob(tmp_path, got, json.dumps({"config": {"digest": cfg}, "layers": [{"digest": l1, "size": 9}]}).encode())
    (tmp_path / "index.json").write_text(json.dumps({"manifests": [{"digest": man}]}))
    got["index.json"] = str(tmp_path / "index.json")
    r = im.resolve_save(got)   # docker >= 25 without the containerd store: the index entry is the manifest itself
    assert r["index_digest"] is None and r["manifest_digest"] == man and r["layers"][0]["name"] == "blobs/sha256/" + l1[7:]

    legacy: dict = {}
    (tmp_path / "abc.json").write_text(json.dumps({"rootfs": {"diff_ids": ["sha256:a"]}}))
    (tmp_path / "manifest.json").write_text(json.dumps([{"Config": "abc.json", "RepoTags": ["x:1"],
                                                         "Layers": ["111/layer.tar", "222/layer.tar"]}]))
    legacy.update({"abc.json": str(tmp_path / "abc.json"), "manifest.json": str(tmp_path / "manifest.json")})
    r = im.resolve_save(legacy)   # docker < 25: no digests of compressed blobs exist
    assert r["layout"] == "docker-legacy" and r["manifest_digest"] is None
    assert [ly["name"] for ly in r["layers"]] == ["111/layer.tar", "222/layer.tar"]


def test_read_save_stream_spools_small_members_and_named_ones_only(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in (("blobs/sha256/big", b"x" * 5000), ("blobs/sha256/small", b"s" * 10), ("index.json", b"{}")):
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    spool = tmp_path / "spool"
    spool.mkdir()
    buf.seek(0)
    got = im.read_save_stream(buf, str(spool), 1000)
    assert set(got) == {"blobs/sha256/small", "index.json"}          # the big blob never touches the disk
    buf.seek(0)
    got = im.read_save_stream(buf, str(spool), 1000, want={"blobs/sha256/big"})
    assert set(got) == {"blobs/sha256/big"} and os.path.getsize(got["blobs/sha256/big"]) == 5000


def test_uncompress_layer_gives_diff_id_and_chain_id(tmp_path):
    import gzip
    raw = make_layer(tmp_path / "l.tar", [("/opt/hermes/x", "f", b"x")]).read_bytes()
    (tmp_path / "l.tar.gz").write_bytes(gzip.compress(raw))
    diff_id, size, blob, comp = im.uncompress_to(str(tmp_path / "l.tar.gz"), str(tmp_path / "out.tar"))
    assert (diff_id, size, comp) == ("sha256:" + sha(raw), len(raw), "gzip")
    assert blob == "sha256:" + sha((tmp_path / "l.tar.gz").read_bytes())
    assert im.uncompress_to(str(tmp_path / "l.tar"), str(tmp_path / "out2.tar"))[3] == "none"
    assert im.chain_id(["sha256:a"]) == "sha256:a"
    assert im.chain_id(["sha256:a", "sha256:b"]) == "sha256:" + sha(b"sha256:a sha256:b")


def test_compare_probes_reports_every_kind_of_difference(tmp_path, base):
    d = make_bundle(tmp_path, "A", image_layers("1.3.2"), base)
    ovl.apply_bundle(str(d), str(base))
    ref = ovl.probe({"trees": ["/opt/hermes"]}, str(base))
    assert ovl.compare_probes(ref, ref)[2] == []
    (base / "opt/hermes/extra").write_text("x")
    os.chmod(base / "opt/hermes/entrypoint.sh", 0o700)
    (base / "opt/hermes/configs/submission.yaml").unlink()
    n, nf, diffs = ovl.compare_probes(ref, ovl.probe({"trees": ["/opt/hermes"]}, str(base)), {ovl.MARKER})
    assert any(x.startswith("extra") and x.endswith("/opt/hermes/extra") for x in diffs)
    assert any(x.startswith("missing") for x in diffs) and any(x.startswith("mode") for x in diffs)

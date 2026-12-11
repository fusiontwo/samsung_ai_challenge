"""Failure 12: the run was not the configuration (or the image) it was filed under. CPU only; detectors and scripts.

Records (AGENTS.md and docs/forensics/v130_official_failure/README.md):
  - 2026-12-10, A100 80GB PCIe pod: the pod's pip install shipped no csrc/, EMB-SO printed "NOT active, synchronous
    gather kept" and every A100 number of v1.3.0 (28 runs that asked for EMB-SO) was the fallback path; found 12 h later.
  - 2026-12-10: LL-DCE switched itself off at model build ("lldce: DISABLED (...)") in runs that asked for it.
  - D7 (image audit 12-10): with a uid that has no passwd entry Docker sets HOME=/; `${HOME:-/tmp}` keeps "/" and
    FlashInfer / the Qwen3.5 module raise PermissionError on '/.cache'.
  - 2026-12-10 22:19 KST: the pod chain was started with a bare queue-script name, found nothing in /root/hermes,
    printed "done" after 20 s, and the watcher would have terminated a pod that had measured nothing.
  - D8: the shipped combination (image + its config) had never run; artifact_check covers it
    (tests/unit/test_artifact_check.py::test_source_install_run_is_not_the_artifact, not duplicated here).

Protection (golden 35de7ca): benchmarks/evaluation/feature_check.py `check` / `verdict` (run by run_bench.sh,
pod_bench.sh, release_check.sh: a requested feature that is not ACTIVE = MISMATCH, the run is not a measurement of its
config), docker/hermes/entrypoint.sh (any HOME that is not a writable directory -> /tmp), scripts/runpod/pod_chain.sh
(a bare first-script name resolves to scripts/runpod/<name>; a missing one exits 3 with "nothing was run").

Inputs: the server log of a start of the PRODUCTION config built from the launcher's own flag export and the SLO
controller's own installed line (detector_lib), with one feature's line replaced by the failure it logs.
"""
import os
import pathlib
import shutil
import subprocess

import pytest

import detector_lib as dl
from benchmarks.evaluation import feature_check as fc

ROOT = dl.ROOT
FEATS = dl.prod_features()


def _not_active(log):
    r = fc.check(log)
    return fc.verdict(r), {x["flag"]: x["status"] for x in r["not_active"]}


def test_a_clean_start_of_the_production_config_is_all_active():
    """Every feature the production config asks for has an activation line the detector recognises, and the SLO
    controller, imported under the production environment, echoes every option the config asked for."""
    r = fc.check(dl.production_log())
    assert fc.verdict(r) == "ALL_ACTIVE", r["not_active"]
    requested = set(r["requested"])
    assert {"HERMES_EMB_SO", "HERMES_PTH_LLDCE", "HERMES_API_FLUSH", "HERMES_KERNEL_WARM", "HERMES_PTH_DEC_SPEC",
            "HERMES_SLO_SETTLE_QUIET_S", "HERMES_SLO_OC_PACE_IDLE", "HERMES_SLO_EDF_SHED"} <= requested
    # every flag the production config switches on that the detector knows is judged, none silently skipped
    on = {f for f, (is_on, *_ ) in fc.FEATURES.items() if f in FEATS and is_on(FEATS[f])}
    assert on <= requested


FAILURES = [
    # (flag, line the feature writes, expected status, its activation line is in the log too)
    ("HERMES_EMB_SO", "plugin: EMB-SO NOT active, synchronous gather kept (FileNotFoundError: csrc/emb_so.cpp)",
     "INACTIVE", False),
    ("HERMES_EMB_SO", "plugin: EMB-SO disabled after a runtime error, synchronous gather from now on (RuntimeError: x)",
     "DEGRADED", True),
    ("HERMES_PTH_LLDCE", "lldce: DISABLED (speculative decoding configured: method mtp)", "INACTIVE", True),
    ("HERMES_API_FLUSH", "plugin: api_flush NOT installed (ImportError: AsyncMPClient)", "INACTIVE", False),
    ("HERMES_API_FLUSH", "api_flush: disabled after an error (KeyError: 'x'); stock behaviour from here on", "DEGRADED",
     True),
    ("HERMES_KERNEL_WARM", "kernel_warm: FAILED in 40.1 s (12 norm variants, segmented vs stock attention rel_l2 "
                           "3.00e-01)", "INACTIVE", False),
    ("HERMES_PTH_DEC_SPEC", "pth_seg: speculative split-KV decode DISABLED, stock kernel for speculative rows from now "
                            "on (AssertionError: )", "DEGRADED", True),
    ("HERMES_SLO", "slo: controller error, falling back to stock scheduling: KeyError: 'r'", "DEGRADED", True),
]


@pytest.mark.parametrize("flag, line, status, keep", FAILURES, ids=[f"{f}-{s}" for f, _, s, _ in FAILURES])
def test_a_feature_that_reports_its_fallback_makes_the_run_a_mismatch(flag, line, status, keep):
    r = fc.check(dl.production_log(drop=() if keep else {flag}, extra=[line]))
    bad = {x["flag"]: x for x in r["not_active"]}
    assert fc.verdict(r) == "MISMATCH" and bad[flag]["status"] == status, bad
    assert line[:30] in bad[flag]["evidence"]          # the failure line itself is the evidence, not a missing line


@pytest.mark.parametrize("flag", sorted(f for f in dl.ACTIVATION if str(FEATS.get(f, "0")) not in ("0", "")))
def test_a_requested_feature_that_logs_nothing_is_not_active(flag):
    verdict, bad = _not_active(dl.production_log(drop={flag}))
    assert verdict == "MISMATCH" and bad.get(flag) == "INACTIVE", bad


@pytest.mark.parametrize("option", ["HERMES_SLO_SETTLE_QUIET_S", "HERMES_SLO_OC_PACE_IDLE", "HERMES_SLO_EDF_SHED",
                                    "HERMES_SLO_REF_DEC0", "HERMES_SLO_SPRINT_GUARD"])
def test_an_slo_option_the_running_controller_did_not_take_is_a_mismatch(option):
    """The config asked for an option, the controller that ran did not apply it (older image, env not exported): its
    real installed line, produced with that option missing from the environment, must fail the check."""
    env = {k: v for k, v in FEATS.items() if k != option}
    line = dl.slo_installed_line(tuple(sorted(env.items())))
    log = dl.production_log(drop={"HERMES_SLO"}) + line + "\n"
    verdict, bad = _not_active(log)
    assert verdict == "MISMATCH" and option in bad, bad


def test_the_detector_regexes_match_what_the_source_logs():
    """The activation and failure phrases the detector looks for are written by the code (a reworded log line would
    turn every run into a MISMATCH or, worse, hide a fallback)."""
    src = "\n".join(p.read_text() for p in (ROOT / "src/hermes").rglob("*.py"))
    for phrase in ["EMB-SO stream-ordered embedding gather active", "EMB-SO NOT active, synchronous gather kept",
                   "EMB-SO disabled after a runtime error", "lldce: DISABLED (", "lldce: installed (enabled=",
                   "api_flush: installed (", "api_flush NOT installed", "kernel_warm: %s in", "kernel_warm: NOT done",
                   "pth_seg: speculative rows on the split-KV decode kernel",
                   "pth_seg: speculative split-KV decode DISABLED", "installed (kappa="]:
        assert phrase in src, phrase


# ---------------------------------------------------------------------------------------------------------------
# D7: non-root uid / HOME that is not a writable directory
# ---------------------------------------------------------------------------------------------------------------
def _entrypoint(tmp_path, home):
    stub = tmp_path / "bin"
    stub.mkdir(exist_ok=True)
    (stub / "python3").write_text('#!/bin/sh\necho "HOME=$HOME"\necho "ARGS=$*"\n')
    (stub / "python3").chmod(0o755)
    env = {"PATH": f"{stub}:{os.environ['PATH']}", "HERMES_CONFIG": "/opt/hermes/configs/production/submission.yaml"}
    if home is not None:
        env["HOME"] = str(home)
    p = subprocess.run(["bash", str(ROOT / "docker/hermes/entrypoint.sh")], env=env, capture_output=True, text=True,
                       timeout=30)
    assert p.returncode == 0, p.stderr
    out = dict(l.split("=", 1) for l in p.stdout.splitlines() if "=" in l)
    assert out["ARGS"] == "-m hermes.server.launch --config /opt/hermes/configs/production/submission.yaml"
    return out["HOME"]


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere: the non-writable cases need a normal uid")
@pytest.mark.parametrize("case", ["root-dir", "missing", "read-only", "unset"])
def test_entrypoint_replaces_a_home_that_is_not_a_writable_directory(tmp_path, case):
    home = {"root-dir": pathlib.Path("/"), "missing": tmp_path / "no-such-home", "unset": None,
            "read-only": tmp_path / "ro"}[case]
    if case == "read-only":
        home.mkdir()
        home.chmod(0o555)
    try:
        assert _entrypoint(tmp_path, home) == "/tmp"
    finally:
        if case == "read-only":
            home.chmod(0o755)


def test_entrypoint_keeps_a_writable_home(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    assert _entrypoint(tmp_path, home) == str(home)


# ---------------------------------------------------------------------------------------------------------------
# pod_chain.sh: a bare first-script name
# ---------------------------------------------------------------------------------------------------------------
def _chain(tmp_path, first, create=None):
    """pod_chain.sh with its /root/ paths moved into tmp_path; `sleep` is a no-op (BASH_ENV) so the empty-queue grace
    does not cost 20 s."""
    root = tmp_path / "root"
    (root / "hermes/scripts/runpod").mkdir(parents=True)
    if create:
        (root / "hermes" / create).write_text(f'echo ran > "{tmp_path}/marker"\n')
    script = tmp_path / "pod_chain.sh"
    script.write_text((ROOT / "scripts/runpod/pod_chain.sh").read_text().replace("/root/", f"{root}/"))
    (tmp_path / "env.sh").write_text("sleep() { :; }\n")
    p = subprocess.run(["bash", str(script), "S1", first], env={**os.environ, "BASH_ENV": str(tmp_path / "env.sh")},
                       capture_output=True, text=True, timeout=30)
    return p.returncode, p.stdout, (tmp_path / "marker").exists()


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
@pytest.mark.parametrize("name", ["q91_probe.sh", "qx-another_queue.sh"])
def test_pod_chain_resolves_a_bare_queue_script_name(tmp_path, name):
    rc, out, ran = _chain(tmp_path, name, create=f"scripts/runpod/{name}")
    assert rc == 0 and ran, out
    assert f"chain S1: scripts/runpod/{name}" in out and out.rstrip().endswith("S1 done")


def test_pod_chain_refuses_a_missing_first_script(tmp_path):
    rc, out, ran = _chain(tmp_path, "q99_missing.sh")
    assert rc == 3 and not ran and "nothing was run" in out

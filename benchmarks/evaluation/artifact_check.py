#!/usr/bin/env python3
"""Is this result a run of THE IMAGE (not of a source install, not of an arm, not traced)?

Defect D8 of docs/forensics/v130_official_failure/README.md: every A100 number behind v1.3.0 came from a pip source
install with a repo config; the shipped combination (image files + image ENV + image ENTRYPOINT + baked-in config)
had never been executed. A release-deciding result must come from scripts/runpod/pod_image_bench.sh (image-overlay
mode: the image's own layers on its base, verified file by file) or from scripts/run_bench.sh (docker run of the
image), and must name the image that is about to be pushed.

usage: artifact_check.py RESULT_DIR --image-id sha256:... [--json OUT]
exit 0 = the result is a release-mode run of that image; 1 = it is not (reasons printed); 2 = usage / unreadable.
"""
import argparse
import json
import pathlib
import sys

STARTUP_LIMIT_S = 900          # the evaluator waits 15 minutes for readiness


def check(prov: dict, image_id: str) -> dict:
    """-> {"ok": bool, "problems": [...], "notes": [...], "facts": {...}} for one provenance.json."""
    problems, notes = [], []
    mode = prov.get("mode")
    got = prov.get("image_id")
    if mode == "image-overlay":
        pass
    elif mode == "image-overlay-arm":
        problems.append(f"ARM: config override {prov.get('config_override')} (the image did not run its baked-in config)")
    elif mode == "docker":
        notes.append("docker run of the image (scripts/run_bench.sh)")
        if prov.get("config_override"):
            problems.append(f"ARM: config override {prov['config_override']} in a docker run (not the baked-in config)")
    else:
        problems.append(f"not a run of an image (mode {mode!r}): a source install measures another artifact")
    if not got:
        problems.append("provenance has no image_id")
    elif got != image_id:
        problems.append(f"image_id {got[:19]} is not the image to release ({image_id[:19]})")
    if prov.get("trace"):
        problems.append("tracing was on (HERMES_STEP_TRACE / HERMES_SCHED_PROF): diagnostic run, not the release configuration")
    if prov.get("git_dirty") and mode == "docker":
        notes.append("working tree was dirty when the docker run was made (the image is what ran)")
    st = prov.get("startup_s")
    if st is None:
        if mode in ("image-overlay", "image-overlay-arm"):
            problems.append("no startup_s recorded")
    elif st > STARTUP_LIMIT_S:
        problems.append(f"startup {st} s > {STARTUP_LIMIT_S} s (evaluator limit)")
    if prov.get("model_dir_unchanged") is False:
        problems.append("the server wrote into the model directory")
    drift = prov.get("overlay_site_drift") or []
    if drift:
        notes.append(f"site drift: {len(drift)} python module entries of the pod differ from the base image "
                     f"(recorded; first: {str(drift[0])[:80]})")
    if prov.get("inherited_from_shell"):
        problems.append(f"server environment inherited from the calling shell: {prov['inherited_from_shell'][:5]}")
    return {"ok": not problems, "problems": problems, "notes": notes,
            "facts": {"mode": mode, "image_id": got, "startup_s": st, "trace": prov.get("trace"),
                      "config_name": prov.get("config_name"), "model_ro": prov.get("model_ro"),
                      "runas": prov.get("runas"), "site_drift": len(drift)}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("result")
    ap.add_argument("--image-id", required=True)
    ap.add_argument("--json")
    a = ap.parse_args(argv)
    try:
        prov = json.loads((pathlib.Path(a.result) / "provenance.json").read_text())
    except (OSError, ValueError) as e:
        print(f"ARTIFACT CHECK ERROR {a.result}: provenance.json unreadable ({type(e).__name__})")
        return 2
    r = check(prov, a.image_id)
    if a.json:
        pathlib.Path(a.json).write_text(json.dumps(r, indent=1))
    f = r["facts"]
    print(f"ARTIFACT {'OK' if r['ok'] else 'NOT THE RELEASE ARTIFACT'} {a.result}: mode {f['mode']} image "
          f"{str(f['image_id'])[:19]} startup_s {f['startup_s']} config {f['config_name']}")
    for p in r["problems"]:
        print("  problem:", p)
    for n in r["notes"]:
        print("  note:", n)
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())

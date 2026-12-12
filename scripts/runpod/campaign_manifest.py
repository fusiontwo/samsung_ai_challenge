#!/usr/bin/env python3
"""Campaign manifest of a pod session: what will run, on what, for how long, and when it stops (HERMES-X section 99).

    campaign_manifest.py write OUT.json --plan PLAN.json     # plan + the state of the working tree -> manifest
    campaign_manifest.py check MANIFEST.json [--first-queue SCRIPT] [--cap MIN] [--deadman MIN]

Why a tool and not a note: a pod session costs approved minutes, and twice a session started on something other than
what was meant (2026-12-10: a queue name that did not resolve; pod runs of a source install that was not the image).
`write` takes the human part from PLAN.json and derives the rest; `check` derives it again and refuses a manifest that
no longer describes the tree (`pod_retry_multi.sh` calls it before it asks for a pod).

PLAN.json (all required unless marked):
    campaign_id            e.g. "hx-s2-20261211"
    target_gpu_sku         list, most wanted first; each {"sku": ..., "request_files": [...], "note": ...}
    approved_budget        {"pod_minutes": N, "usd_per_hour": X, "approved_by": "...", "approved_at": "..."}
    maximum_runtime        {"cap_min": N, "deadman_min": N}     (cap = watcher, counted from its start; deadman =
                           last-resort termination, minutes after pod creation; deadman_min <= pod_minutes)
    images                 {"candidate": BUNDLE, "fallback": BUNDLE or null, "arm": BUNDLE or null, ...}
                           BUNDLE = a directory name under artifacts/image_overlay
    runtime_configs        list of config paths under configs/ that the queues use besides the image's own
    reference_ids          {"R1": {"config": PATH, "definition": "..."}, ...}
    workload_ids           {"NAME": "generator + arguments", ...}
    queues                 list of queue scripts in the order they are meant to run (the first one starts the session)
    experiment_order       list of {"run": NAME, "queue": SCRIPT, "what": ..., "est_min": N, "decides": ...}
    expected_measurements  list of strings
    stop_conditions        list of strings
    fallback_conditions    list of strings
    artifact_output_path   results directory of the session
    watchdog_configuration free-form dict (watcher, deadman, pod-age marks)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REQUIRED = ["campaign_id", "target_gpu_sku", "approved_budget", "maximum_runtime", "images", "runtime_configs",
            "reference_ids", "workload_ids", "queues", "experiment_order", "expected_measurements", "stop_conditions",
            "fallback_conditions", "artifact_output_path", "watchdog_configuration"]
# What the pod receives from the working tree: a change here after `write` means the manifest describes another run.
TRACKED = ["src", "configs", "scripts", "benchmarks", "pyproject.toml"]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, text=True, check=True).stdout.strip()


def bundle(root: Path, name: str | None) -> dict | None:
    if not name:
        return None
    d = root / "artifacts/image_overlay" / name
    m = json.loads((d / "manifest.json").read_text())
    return {"bundle": name, "image_id": m["image"]["id"], "revision": m["image"].get("revision"),
            "manifest_sha256": sha256(d / "manifest.json")}


def derive(plan: dict, root: Path = ROOT) -> dict:
    """The machine part of the manifest, from the plan's names and the tree as it is now."""
    dirty = [ln for ln in git(root, "status", "--porcelain", "--", *TRACKED).splitlines() if ln.strip()]
    out = {
        "git_commits": {"head": git(root, "rev-parse", "HEAD"), "branch": git(root, "rev-parse", "--abbrev-ref", "HEAD"),
                        "dirty": dirty},
        "image_ids": {role: bundle(root, name) for role, name in plan["images"].items()},
        "config_sha256": {p: sha256(root / "configs" / p) for p in plan["runtime_configs"]},
        "reference_sha256": {k: sha256(root / v["config"]) for k, v in plan["reference_ids"].items()},
        "queue_sha256": {q: sha256(root / q) for q in plan["queues"]},
    }
    return out


def problems(man: dict, root: Path = ROOT, first_queue: str | None = None, cap: int | None = None,
             deadman: int | None = None) -> list[str]:
    bad = [f"missing field: {k}" for k in REQUIRED + ["derived"] if k not in man]
    if bad:
        return bad
    b, r = man["approved_budget"], man["maximum_runtime"]
    if r["deadman_min"] > b["pod_minutes"]:
        bad.append(f"deadman {r['deadman_min']} min is beyond the approved {b['pod_minutes']} pod minutes")
    if r["cap_min"] >= r["deadman_min"]:
        bad.append(f"cap {r['cap_min']} min is not below the deadman {r['deadman_min']} min")
    est = sum(float(e.get("est_min", 0)) for e in man["experiment_order"])
    if est > r["deadman_min"]:
        bad.append(f"the planned runs add up to {est:.0f} min > deadman {r['deadman_min']} min")
    for e in man["experiment_order"]:
        if e.get("queue") not in man["queues"]:
            bad.append(f"run {e.get('run')}: queue {e.get('queue')} is not in the manifest's queues")
    if not man["images"].get("candidate"):
        bad.append("no candidate image")
    try:
        now = derive(man, root)
    except (OSError, KeyError, subprocess.CalledProcessError, json.JSONDecodeError) as e:
        return bad + [f"cannot derive the tree state: {e}"]
    was = man["derived"]
    if now["git_commits"]["dirty"]:
        bad.append("uncommitted changes in what the pod receives: " + "; ".join(now["git_commits"]["dirty"][:6]))
    for k in ("git_commits", "image_ids", "config_sha256", "reference_sha256", "queue_sha256"):
        if now[k] != was.get(k):
            bad.append(f"{k} changed since the manifest was written")
    if first_queue is not None and (not man["queues"] or Path(first_queue).name != Path(man["queues"][0]).name):
        bad.append(f"session starts with {first_queue}, manifest with {man['queues'][0] if man['queues'] else None}")
    for q in man["queues"]:   # 12-12 q72 / q75: a traced release run fails the artifact check and stops the queue
        qp = root / q
        if qp.exists():
            for n, line in enumerate(qp.read_text().splitlines(), 1):
                code = line.split("#", 1)[0]
                if re.search(r"\b(cand|irun)\s+release-\S*\b.*--trace\b", code):
                    bad.append(f"{q}:{n}: release run with --trace (diagnostic, never the release artifact)")
    if cap is not None and cap != r["cap_min"]:
        bad.append(f"launcher cap {cap} min != manifest {r['cap_min']} min")
    if deadman is not None and deadman != r["deadman_min"]:
        bad.append(f"launcher deadman {deadman} min != manifest {r['deadman_min']} min")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write")
    w.add_argument("out")
    w.add_argument("--plan", required=True)
    c = sub.add_parser("check")
    c.add_argument("manifest")
    c.add_argument("--first-queue")
    c.add_argument("--cap", type=int)
    c.add_argument("--deadman", type=int)
    a = ap.parse_args()
    if a.cmd == "write":
        plan = json.loads(Path(a.plan).read_text())
        miss = [k for k in REQUIRED if k not in plan]
        if miss:
            print("plan lacks: " + ", ".join(miss), file=sys.stderr)
            return 2
        man = {**plan, "derived": derive(plan)}
        bad = problems(man)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(man, indent=1, ensure_ascii=False) + "\n")
        for p in bad:
            print("NOT READY: " + p, file=sys.stderr)
        print(f"{a.out}: {'NOT READY' if bad else 'ready'} (head {man['derived']['git_commits']['head'][:7]}, "
              f"candidate {man['derived']['image_ids']['candidate']['image_id'][:19]})")
        return 1 if bad else 0
    man = json.loads(Path(a.manifest).read_text())
    bad = problems(man, first_queue=a.first_queue, cap=a.cap, deadman=a.deadman)
    for p in bad:
        print("MANIFEST: " + p, file=sys.stderr)
    if not bad:
        print(f"manifest {man['campaign_id']}: matches the tree")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())

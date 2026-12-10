#!/usr/bin/env python3
"""Session-level SLO matrix: every run of a pod session that carries `slo_eval.json` (written by
scripts/runpod/lib_slo.sh), one row per (run, reference), in the report format of the recovery directive
(Version | Hardware | Workload | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Accuracy | Peak Memory),
plus the worst ratios, the internal <= 7x verdict and the violation classes of `slo_forensics_<n>.json`.

A run whose feature check says MISMATCH is listed as such and carries no numbers (it is not a measurement of its
config). Nothing here is an official verdict: the evaluator's reference is not published.

usage: slo_matrix.py SESSION_DIR [--md OUT.md] [--json OUT.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def feature_verdict(d: Path) -> str:
    f = d / "features_active.json"
    if not f.exists():
        return "UNKNOWN"
    try:
        j = json.loads(f.read_text())
    except ValueError:
        return "UNKNOWN"
    return "MISMATCH" if j.get("not_active") else "ALL_ACTIVE"


def classes(d: Path, ref_dir: str) -> dict | None:
    """Violation classes of the forensics file whose reference directory is ref_dir (derived references have none)."""
    for f in sorted(d.glob("slo_forensics_*.json")):
        try:
            j = json.loads(f.read_text())
        except ValueError:
            continue
        if Path(j.get("reference", "")).name == Path(ref_dir).name:
            return j.get("clusters", {})
    return None


def collect(session: Path) -> list[dict]:
    rows = []
    for f in sorted(session.glob("*/slo_eval.json"), key=lambda p: p.stat().st_mtime):
        d = f.parent
        try:
            j = json.loads(f.read_text())
        except ValueError:
            continue
        fv = feature_verdict(d)
        acc = j.get("accuracy")
        for name, r in j["references"].items():
            rows.append({
                "run": d.name, "version": j["label"].get("version", "?"), "hardware": j["label"].get("hardware", "?"),
                "workload": j["label"].get("workload", "?"), "reference": name, "features": fv,
                "n": r["num_requests"], "errors": r["num_errors"], "raw_qps": r["raw_qps"], "valid_qps": r["valid_qps"],
                "ttft_pass": r["num_requests"] - r["ttft_violations"], "tpot_pass": r["num_requests"] - r["tpot_violations"],
                "joint": r["joint_attainment"], "worst_ttft": r["worst_ttft_ratio"], "worst_tpot": r["worst_tpot_ratio"],
                "internal_pass": r["internal"]["pass"],
                "acc_mean": None if acc is None else acc["mean_ratio"], "acc_min": None if acc is None else acc["min_ratio"],
                "acc_pass": None if acc is None else acc["official_pass"], "peak_gib": j.get("peak_memory_GiB"),
                "classes": classes(d, r.get("ref_dir", "")),
            })
    return rows


def md(rows: list[dict]) -> str:
    out = ["| Version | Hardware | Workload | Run | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | "
           "worst TTFT | worst TPOT | <= 7x | Accuracy | Peak Memory | Violation classes |",
           "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|"]
    for r in rows:
        if r["features"] == "MISMATCH":
            out.append(f"| {r['version']} | {r['hardware']} | {r['workload']} | {r['run']} | {r['reference']} | "
                       "MISMATCH (a requested feature was not active: not a measurement of this config) |||||||||||")
            continue
        f = lambda v: "-" if v is None else f"{v:.2f}x"   # noqa: E731
        acc = "NOT MEASURED" if r["acc_mean"] is None else \
            f"mean {r['acc_mean']:.3f}, min {r['acc_min']:.3f} {'PASS' if r['acc_pass'] else 'FAIL'}"
        peak = "-" if r["peak_gib"] is None else f"{r['peak_gib']:.2f} GiB"
        cl = "-" if not r["classes"] else ", ".join(f"{k} {v}" for k, v in sorted(r["classes"].items()))
        err = f" ({r['errors']} errors)" if r["errors"] else ""
        out.append(f"| {r['version']} | {r['hardware']} | {r['workload']} | {r['run']} | {r['reference']} | "
                   f"{r['raw_qps']:.4f} | {r['valid_qps']:.4f} | {r['ttft_pass']}/{r['n']} | {r['tpot_pass']}/{r['n']} | "
                   f"{100 * r['joint']:.0f}%{err} | {f(r['worst_ttft'])} | {f(r['worst_tpot'])} | "
                   f"{'PASS' if r['internal_pass'] else 'FAIL'} | {acc} | {peak} | {cl} |")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--md")
    ap.add_argument("--json")
    a = ap.parse_args()
    rows = collect(Path(a.session))
    text = md(rows)
    if a.md:
        Path(a.md).write_text(text + "\n")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

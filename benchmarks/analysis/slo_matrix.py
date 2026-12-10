#!/usr/bin/env python3
"""Session-level SLO matrix: every run directory of a session that carries `slo_eval.json` (written by
scripts/runpod/lib_slo.sh with benchmarks/evaluation/slo_eval.py), one row per (run, reference).

  A. result table   | Version | Hardware | Workload | Valid QPS | Raw QPS | TTFT Pass | TPOT Pass | Joint SLO | Peak GiB |
                    Accuracy |   (the Workload cell names the class of a capacity workload and the reference)
  B. safety table   | Reference | TTFT Max | TPOT Max | Joint Pass | Status |   per run: each reference as measured
                    and multiplied by 0.8 / 0.7 / 0.6 (as if the reference were faster); --excl-tiny adds the reading
                    in which the TPOT of tiny answers is not checked
  --wide            the table this tool printed before 2026-12-10 (worst ratios, <= 7x verdict, violation classes
                    of `slo_forensics_<n>.json`) instead of A and B

Pass counts are requests that met the limit: an error or a request without reference is not a pass. A run whose
feature check says MISMATCH is listed as such and carries no numbers (it is not a measurement of its config).
Status CAPACITY = a capacity-class workload below 100%: saturation characterization, not a release failure (its valid
QPS is 0 all the same). Nothing here is an official verdict: the evaluator's reference is not published.

usage: slo_matrix.py SESSION_DIR [--md OUT.md] [--json OUT.json] [--wide] [--excl-tiny]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import slo_eval  # noqa: E402

MISMATCH = "MISMATCH (a requested feature was not active: not a measurement of this config)"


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
        w = j.get("workload") or {}          # absent in files written before 2026-12-10
        for name, r in j["references"].items():
            n = r["num_requests"]
            rows.append({
                "run": d.name, "version": j["label"].get("version", "?"), "hardware": j["label"].get("hardware", "?"),
                "workload": j["label"].get("workload", "?"), "reference": name, "features": fv,
                "n": n, "errors": r["num_errors"], "raw_qps": r["raw_qps"], "valid_qps": r["valid_qps"],
                "ttft_pass": round(r["ttft_attainment"] * n), "tpot_pass": round(r["tpot_attainment"] * n),
                "joint": r["joint_attainment"], "worst_ttft": r["worst_ttft_ratio"], "worst_tpot": r["worst_tpot_ratio"],
                "internal_pass": r["internal"]["pass"],
                "acc_mean": None if acc is None else acc["mean_ratio"], "acc_min": None if acc is None else acc["min_ratio"],
                "acc_pass": None if acc is None else acc["official_pass"], "peak_gib": j.get("peak_memory_GiB"),
                "classes": classes(d, r.get("ref_dir", "")),
                "workload_id": w.get("id"), "workload_class": w.get("class", "unknown"),
                "offered_load": w.get("offered_load"), "safety": r.get("safety"),
                "joint_excl_tiny_tpot": r.get("joint_excl_tiny_tpot"), "robust_margin": r.get("robust_margin"),
                "request_set": (r.get("request_set") or {}).get("status"),
            })
    return rows


def md(rows: list[dict]) -> str:
    out = ["| Version | Hardware | Workload | Run | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | "
           "worst TTFT | worst TPOT | <= 7x | Accuracy | Peak Memory | Violation classes |",
           "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---|"]
    for r in rows:
        if r["features"] == "MISMATCH":
            out.append(f"| {r['version']} | {r['hardware']} | {r['workload']} | {r['run']} | {r['reference']} | "
                       f"{MISMATCH} |||||||||||")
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


def _workload(r: dict) -> str:
    cls = " [capacity]" if r["workload_class"] == "capacity" else ""
    return f"{r['workload']}{cls}, ref: {r['reference']}"


def result_md(rows: list[dict]) -> str:
    """Table A, one row per (run, reference)."""
    out = ["| Version | Hardware | Workload | Valid QPS | Raw QPS | TTFT Pass | TPOT Pass | Joint SLO | Peak GiB | Accuracy |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        if r["features"] == "MISMATCH":
            out.append(f"| {r['version']} | {r['hardware']} | {_workload(r)} | {MISMATCH} |||||||")
            continue
        acc = "NOT MEASURED" if r["acc_mean"] is None else \
            f"mean {r['acc_mean']:.3f}, min {r['acc_min']:.3f} {'PASS' if r['acc_pass'] else 'FAIL'}"
        peak = "NOT MEASURED" if r["peak_gib"] is None else f"{r['peak_gib']:.2f}"
        err = f" ({r['errors']} errors)" if r["errors"] else ""
        out.append(f"| {r['version']} | {r['hardware']} | {_workload(r)} | {r['valid_qps']:.4f} | {r['raw_qps']:.4f} | "
                   f"{r['ttft_pass']}/{r['n']} | {r['tpot_pass']}/{r['n']} | {100 * r['joint']:.0f}%{err} | {peak} | {acc} |")
    return "\n".join(out)


def safety_md(rows: list[dict], excl_tiny: bool = False) -> str:
    """Table B, one block per run (a session holds several runs and each has its own references)."""
    out, runs = [], {}
    for r in rows:
        runs.setdefault(r["run"], []).append(r)
    for run, rs in runs.items():
        head = rs[0]
        out += ["", f"{run}: {head['version']}, {head['hardware']}, {head['workload']} "
                f"(class {head['workload_class']}" + (f"; {head['offered_load']})" if head["offered_load"] else ")")]
        if head["features"] == "MISMATCH":
            out.append(MISMATCH)
            continue
        refs = {r["reference"]: {"safety": r["safety"]} for r in rs if r["safety"]}
        if not refs:
            out.append("no safety data: slo_eval.json was written before 2026-12-10 (run slo_eval.py again)")
            continue
        out += [slo_eval.SAFETY_HEADER, *slo_eval.safety_md(refs, head["workload_class"])]
        if excl_tiny:
            out += ["", "TPOT of tiny answers not checked:", slo_eval.SAFETY_HEADER,
                    *slo_eval.safety_md(refs, head["workload_class"], excl_tiny=True)]
        other = sorted({r["reference"] for r in rs if r["request_set"] == "different"})
        if other:
            out.append(f"WARNING: {', '.join(other)} ran other prompts under the same ids (ratios compare different "
                       "requests)")
    return "\n".join(out[1:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("session")
    ap.add_argument("--md")
    ap.add_argument("--json")
    ap.add_argument("--wide", action="store_true", help="the pre-2026-12-10 table instead of A and B")
    ap.add_argument("--excl-tiny", action="store_true", help="add the tiny-answer reading to table B")
    a = ap.parse_args()
    rows = collect(Path(a.session))
    text = md(rows) if a.wide else "\n".join(["A. Results", result_md(rows), "", "B. SLO safety (reference x 0.8 / "
                                              "0.7 / 0.6 = as if the reference were faster)", safety_md(rows, a.excl_tiny)])
    if a.md:
        Path(a.md).write_text(text + "\n")
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())

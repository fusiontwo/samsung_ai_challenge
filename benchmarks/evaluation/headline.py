#!/usr/bin/env python3
"""Headline numbers of a pod window, from its ledger + gate files. Missing = NOT MEASURED (never estimated).
Usage: headline.py results/a100pod/<day>"""
import json
import sys
from pathlib import Path

SYSTEMS = [("stock vLLM (B1, BF16 KV)", "b1", "w03-b1"), ("v1.0.2 (previous record)", "v102", "w03-v102"),
           ("production v1.0.4+SM80 fix", "prod", "w03-prod"), ("v1.0.5-safe", "v105safe", "w03-v105safe"),
           ("v1.0.5-guard", "v105guard", "w03-v105guard"), ("v1.0.5-all", None, "sample-burst-v105all")]
NM = "NOT MEASURED"


def ledger(day):
    p = Path(day, "ledger.tsv")
    return [l.split("\t") for l in p.read_text().splitlines()] if p.exists() else []


def msvt(rows, tag, dirname="msvt_heldout12"):
    for r in rows:
        if len(r) >= 7 and r[1] == "msvt" and r[2] == tag:
            return r[4], r[5], r[6]
    return None


def gate(day, run, tag):
    p = Path(day, run, f"gates_{tag}.json")
    return json.loads(p.read_text()) if p.exists() else None


def main(day):
    rows = ledger(day)
    print("| system | W03 burst QPS | W03 verdict (same-workload ref) | failed checks | mean acc ratio | min acc ratio |"
          " SLO viol | worst TTFT x / TPOT x | peak GiB | errors | W03 cold reading: verdict, viol |"
          " MSVT held-out (cold reading): rate -> achieved |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name, tag, w03 in SYSTEMS:
        g = gate(day, w03, "w03")
        m = msvt(rows, tag) if tag else None
        if g:
            failed = ",".join(k for k, v in g["checks"].items() if not v) or "none"
            cells = [g["req_throughput"], g["verdict"], failed, g["mean_ratio"], g["min_ratio"],
                     len(g["slo"]["violations"]), f"{(g.get('worst_ttft_ratio') or [NM])[0]} / "
                     f"{(g.get('worst_tpot_ratio') or [NM])[0]}", g["peak_gpu_GiB"], g["num_errors"]]
        else:
            cells = [NM] * 9
        gc = gate(day, w03, "w03cold")
        cold = f"{gc['verdict']}, {len(gc['slo']['violations'])}" if gc else NM
        ms = f"{m[0]} -> {m[1]} ({m[2]})" if m else NM
        print("| " + " | ".join(str(c) for c in [name] + cells + [cold, ms]) + " |")
    print("\nledger problems:")
    for r in rows:
        if len(r) >= 6 and r[5] in ("FAIL", "INCOMPLETE", "GATE_ERROR", "ABORT") or (len(r) > 4 and r[4] == "GATE_ERROR"):
            print("  " + " ".join(r))


if __name__ == "__main__":
    main(sys.argv[1])

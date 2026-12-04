#!/usr/bin/env python3
"""Per-run SLO table from tasks.json (+ metrics.prom): errors, req/s, TTFT of short requests, worst TPOT and the number
of requests whose TPOT exceeds k x a single-run TPOT. Usage: slo_table.py --single-tpot-ms 230 DIR [DIR...]"""
import argparse
import json
import pathlib
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from prom_summary import summarize  # noqa: E402


def row(d, single_tpot_ms):
    t = json.load(open(pathlib.Path(d) / "tasks.json"))
    st = t["stages"][0]
    reqs = st["requests"]
    short = [r for r in reqs if r["kind"] != "en_sum" and r["ttft_ms"] is not None]
    tp = [r["tpot_ms"] for r in reqs if r["tpot_ms"] is not None]
    out = {
        "run": str(d), "n": st["num_requests"], "errors": st["num_errors"], "req_s": st["req_throughput"],
        "short_ttft_mean_s": round(statistics.mean(r["ttft_ms"] for r in short) / 1000, 1) if short else None,
        "short_ttft_max_s": round(max(r["ttft_ms"] for r in short) / 1000, 1) if short else None,
        "max_tpot_ms": max(tp) if tp else None,
        "max_tpot_x": round(max(tp) / single_tpot_ms, 2) if tp else None,
        "n_tpot_over_5x": sum(1 for x in tp if x > 5 * single_tpot_ms),
        "n_tpot_over_10x": sum(1 for x in tp if x > 10 * single_tpot_ms),
        "summary_out": [r["output_tokens"] for r in reqs if r["kind"] == "en_sum"],
        "accuracy_mean": round(statistics.mean(r["accuracy"] for r in reqs if r["accuracy"] is not None), 4),
    }
    try:
        p = summarize(d)
        out.update({k: p[k] for k in ("prefill_tokens_computed", "cached_fraction", "preemptions", "queue_time_s_sum") if k in p})
    except Exception:
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-tpot-ms", type=float, required=True)
    ap.add_argument("dirs", nargs="+")
    a = ap.parse_args()
    for d in a.dirs:
        print(json.dumps(row(d, a.single_tpot_ms)))


if __name__ == "__main__":
    main()

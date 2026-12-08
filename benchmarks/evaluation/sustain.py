#!/usr/bin/env python3
"""Sustainability verdict of an open-loop run (not '80% of the offered rate'):
  sojourn s_i = e2e_i of request i (done - sent); with a stable queue s_i is stationary, with a growing backlog it rises
  with the arrival time. SUSTAINED requires all of:
    - gates VALID under the given reference (errors 0, accuracy, every request's TTFT/TPOT <= 10x, memory)
    - achieved QPS >= 0.95 x offered (steady-state throughput keeps up)
    - backlog slope: least-squares slope of s_i over arrival offset < 0.05 s per s
    - last third median sojourn <= 1.5 x first third median + 5 s
Prints: SUSTAINED|NOT_SUSTAINED|ERROR achieved slope ratio reasons. Usage: sustain.py RUN_DIR OFFERED GATES_JSON"""
import json
import statistics
import sys
from pathlib import Path


def main(d, offered, gates):
    d = Path(d)
    try:
        g = json.load(open(gates))
        tr = {r["id"]: r["offset"] for r in json.load(open(d / "trace.json"))["requests"]}
        reqs = [json.loads(l) for l in open(d / "requests.jsonl")]
    except Exception as e:  # noqa: BLE001
        print(f"ERROR 0 0 0 cannot-read:{type(e).__name__}"); return
    pts = sorted((tr[r["id"]], r["e2e_s"]) for r in reqs if r["id"] in tr and r["e2e_s"] is not None)
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs) or 1e-9
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    k = max(len(ys) // 3, 1)
    first, last = statistics.median(ys[:k]), statistics.median(ys[-k:])
    q = g["req_throughput"]
    reasons = []
    if g["verdict"] != "VALID":
        reasons.append("invalid:" + ",".join(c for c, v in g["checks"].items() if not v))
    if q < 0.95 * offered:
        reasons.append(f"throughput {q:.4f}<0.95x{offered}")
    if slope >= 0.05:
        reasons.append(f"backlog slope {slope:.3f}")
    if last > 1.5 * first + 5:
        reasons.append(f"sojourn {first:.1f}->{last:.1f}s")
    print(("SUSTAINED" if not reasons else "NOT_SUSTAINED"), q, round(slope, 4), round(last / max(first, 1e-9), 2),
          ";".join(reasons) or "-")


if __name__ == "__main__":
    main(sys.argv[1], float(sys.argv[2]), sys.argv[3])

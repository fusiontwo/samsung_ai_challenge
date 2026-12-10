#!/usr/bin/env python3
"""Sustainability of an open-loop run: does the server keep up with the arrivals, or does a backlog build up?

Queue-growth mode (2026-12-10):
  sustain.py RUN_DIR [--ref NAME=DIR[@cold] ...] [--slo-eval slo_eval.json] [--json OUT] [--official-sample]

  From requests.jsonl + trace.json (arrival offsets; the official sample's seeded schedule with --official-sample):
    in system N(t)    requests that have arrived and are not done at t (arrival = trace offset, or `sent_s` where
                      loadgen recorded it; done = `done_s`, else arrival + e2e)
    arrival window    [first arrival, last arrival]; H = its second half (the first half may still be warm-up)
    backlog slope     least-squares slope of N(t) over H, sampled on a regular grid          [requests / s]
    growth share      backlog slope / arrival rate in H: the share of the arriving requests that piles up
    completion ratio  requests completed in H / requests arrived in H (completed rate vs arrival rate; reported,
                      not part of the criterion: one request more or less at the edges of H moves it by 1 / arrivals)
  Criterion "the backlog does not grow": growth share <= GROWTH_TOL = 0.10. A stable queue has a stationary N(t)
  (slope 0); under overload at lambda > mu the backlog grows at lambda - mu, i.e. growth share 1 - mu / lambda, so
  in the long run the tolerance flags an offered rate more than about 11% above capacity.
  What 60 requests can show (MODEL: synthetic single-server FIFO queue, Poisson arrivals, 1,500 runs per point; not
  a measurement of the server): the criterion flags 1% of the runs at 40% utilisation, 17% at 70%, 34% at 90%, 51%
  at 110%, 63% at 120%, 84% at 150%, 96% at 200% (130 requests: 0% / 4% / 21% / 51% / 65% / 92% / 99%). It detects
  clear overload only; near saturation the SLO half of the verdict decides (queueing shows in TTFT) and the run has
  to be longer or repeated. The verdict is about THIS run, not a proof of stability.
  Verdict:
    sustainable       the backlog does not grow AND every request meets both limits of EVERY reference given
                      (slo_eval.py: joint attainment 100%, 0 errors). No reference = SLO unknown = not sustainable.
    not_sustainable   otherwise (reasons listed)
    not_applicable    no open-loop arrival window (one burst, closed loop) or fewer than MIN_ARRIVALS in H

Legacy mode (scripts/runpod/pod_msvt.sh; output format unchanged): sustain.py RUN_DIR OFFERED GATES_JSON
  sojourn s_i = e2e_i of request i (done - sent); with a stable queue s_i is stationary, with a growing backlog it rises
  with the arrival time. SUSTAINED requires all of:
    - gates VALID under the given reference (errors 0, accuracy, every request's TTFT/TPOT <= 10x, memory)
    - achieved QPS >= 0.95 x offered (steady-state throughput keeps up)
    - backlog slope: least-squares slope of s_i over arrival offset < 0.05 s per s
    - last third median sojourn <= 1.5 x first third median + 5 s
  Prints: SUSTAINED|NOT_SUSTAINED|ERROR achieved slope ratio reasons.
"""
import argparse
import json
import random
import statistics
import sys
from pathlib import Path

GROWTH_TOL = 0.10        # backlog slope as a share of the arrival rate (see the module docstring)
MIN_ARRIVALS = 8         # arrivals in H below which a slope says nothing
GRID = 200               # samples of N(t) over H


def legacy(d, offered, gates):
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


def spans(d, official_sample=False):
    """(arrival, done) of every request on the run clock, in arrival order. None when the run has no arrival
    schedule to read."""
    d = Path(d)
    reqs = [json.loads(l) for l in (d / "requests.jsonl").read_text().splitlines() if l.strip()]
    trace = d / "trace.json"
    if trace.exists() and not official_sample:
        arr = {r["id"]: r["offset"] for r in json.loads(trace.read_text())["requests"]}
    elif official_sample:
        tasks = json.loads((d / "tasks.json").read_text())
        rng = random.Random(f"{tasks['seed']}:sample:arrival")       # bench.build_requests, RATE_RPS = 0.1
        arr, now = {}, 0.0
        for r in sorted(tasks["stages"][0]["requests"], key=lambda r: r["seq"]):
            now += rng.expovariate(0.1)
            arr[r["id"]] = now
    else:
        return None
    out = []
    for r in reqs:
        if r["id"] not in arr or r.get("e2e_s") is None:
            continue
        a = r["sent_s"] if r.get("sent_s") is not None else arr[r["id"]]
        out.append((a, r["done_s"] if r.get("done_s") is not None else a + r["e2e_s"]))
    return sorted(out)


def backlog(sp, tol=GROWTH_TOL):
    """Queue-growth figures of a list of (arrival, done): see the module docstring."""
    n = len(sp)
    if n < 2 or sp[-1][0] - sp[0][0] <= 0:
        return {"applicable": False, "why": "no arrival window (one burst or a closed loop)", "num_requests": n}
    t0, t1 = sp[0][0], sp[-1][0]
    mid = t0 + (t1 - t0) / 2
    arrived = sum(1 for a, _ in sp if mid <= a <= t1)
    completed = sum(1 for _, d in sp if mid <= d <= t1)
    in_system = lambda t: sum(1 for a, d in sp if a <= t < d)   # noqa: E731
    base = {"applicable": True, "num_requests": n, "arrival_window_s": round(t1 - t0, 2),
            "arrival_rps": round((n - 1) / (t1 - t0), 4), "completed_rps": round(sum(1 for _, d in sp if d <= t1) / (t1 - t0), 4),
            "second_half": {"from_s": round(mid, 2), "to_s": round(t1, 2), "arrived": arrived, "completed": completed}}
    if arrived < MIN_ARRIVALS:
        return {**base, "applicable": False, "why": f"{arrived} arrivals in the second half (< {MIN_ARRIVALS})"}
    ts = [mid + (t1 - mid) * k / GRID for k in range(GRID + 1)]
    ns = [in_system(t) for t in ts]
    mt, mn = statistics.mean(ts), statistics.mean(ns)
    slope = sum((t - mt) * (q - mn) for t, q in zip(ts, ns)) / sum((t - mt) ** 2 for t in ts)
    rate_h = arrived / (t1 - mid)
    growth = slope / rate_h
    done_all = max(d for _, d in sp)
    return {**base, "backlog_slope_rps": round(slope, 5), "arrival_rps_second_half": round(rate_h, 4),
            "growth_share": round(growth, 4), "growth_tolerance": tol,
            "completion_ratio": round(completed / arrived, 4),
            "in_system": {"at_half": in_system(mid), "at_last_arrival": in_system(t1), "max": max(in_system(a) for a, _ in sp),
                          "mean_second_half": round(mn, 2)},
            "drain_s": round(done_all - t1, 2),          # last arrival -> last completion
            "backlog_stable": growth <= tol}


def verdict(b, slo):
    """slo: {reference name: {"joint_attainment": .., "num_errors": ..}} (slo_eval.py), empty = no reference."""
    if not b["applicable"]:
        return "not_applicable", [b["why"]]
    reasons = []
    if not b["backlog_stable"]:
        reasons.append(f"backlog grows: slope {b['backlog_slope_rps']:+.4f} req/s = {100 * b['growth_share']:.0f}% of "
                       f"the arrival rate (tolerance {100 * b['growth_tolerance']:.0f}%)")
    if not slo:
        reasons.append("no reference given: SLO unknown")
    for name, r in slo.items():
        if r["joint_attainment"] < 1.0 or r["num_errors"]:
            reasons.append(f"joint {100 * r['joint_attainment']:.0f}% vs {name}"
                           + (f", {r['num_errors']} errors" if r["num_errors"] else ""))
    return ("sustainable" if not reasons else "not_sustainable"), reasons


def md_line(name, b, v, reasons, slo):
    if not b["applicable"]:
        return f"| {name} | {v} | - | - | - | - | - | {'; '.join(reasons)} |"
    joint = ", ".join(f"{100 * r['joint_attainment']:.0f}% {k}" for k, r in slo.items()) or "UNKNOWN"
    return (f"| {name} | {v} | {b['arrival_rps']:.4f} | {b['completion_ratio']:.2f} | "
            f"{b['backlog_slope_rps']:+.4f} ({100 * b['growth_share']:+.0f}%) | {b['in_system']['max']} | {joint} | "
            f"{'; '.join(reasons) or '-'} |")


MD_HEADER = ("| Run | Verdict | Arrival req/s | Completed / arrived (2nd half) | Backlog slope req/s (share of arrivals) | "
             "Max in system | Joint SLO | Reasons |\n|---|---|---:|---:|---:|---:|---|---|")


def main():
    if len(sys.argv) == 4 and not any(x.startswith("--") for x in sys.argv[1:]):
        return legacy(sys.argv[1], float(sys.argv[2]), sys.argv[3])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run")
    ap.add_argument("--ref", action="append", default=[], metavar="NAME=DIR[@cold]")
    ap.add_argument("--slo-eval", help="slo_eval.json of this run (instead of --ref)")
    ap.add_argument("--official-sample", action="store_true", help="arrivals from the official seed, not trace.json")
    ap.add_argument("--json")
    ap.add_argument("--md-header", action="store_true", help="print the table header before the line")
    a = ap.parse_args()
    slo = {}
    if a.slo_eval:
        slo = {k: {"joint_attainment": r["joint_attainment"], "num_errors": r["num_errors"]}
               for k, r in json.loads(Path(a.slo_eval).read_text())["references"].items()}
    if a.ref:
        try:
            from benchmarks.evaluation import gates, slo_eval
        except ImportError:                  # run as a script: this directory is sys.path[0]
            import gates
            import slo_eval
        cand = gates.load_run(a.run)
        for spec in a.ref:
            name, _, d = spec.partition("=")
            ref = slo_eval.derive_cold(gates.load_run(d[:-5])) if d.endswith("@cold") else gates.load_run(d)
            r = slo_eval.against(cand, ref)
            slo[name] = {"joint_attainment": r["joint_attainment"], "num_errors": r["num_errors"]}
    sp = spans(a.run, a.official_sample)
    b = backlog(sp) if sp is not None else {"applicable": False, "why": "no trace.json (arrival schedule unknown)"}
    v, reasons = verdict(b, slo)
    res = {"run": str(a.run), "verdict": v, "reasons": reasons, "slo": slo, **b}
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    if a.md_header:
        print(MD_HEADER)
    print(md_line(Path(a.run).name, b, v, reasons, slo))
    return 0


if __name__ == "__main__":
    sys.exit(main() or 0)

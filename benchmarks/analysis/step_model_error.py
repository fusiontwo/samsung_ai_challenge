#!/usr/bin/env python3
"""Prediction error of the SLO controller's online step-time model (`slo_controller.StepModel`) on real runs.

Two sources, never mixed in one table:

  trace    the controller's own per-step lines (HERMES_SLO_TRACE=1): `slo: step done t=.. n_pf=.. attn=.. n_dec=..
           pred=.. actual=..` in a run's server.log. pred is the prediction the plan was made with, actual the time
           the controller observed (both printed with 1 ms resolution). MEASURED predicted-vs-actual pairs.
  replay   runs without those lines but with the scheduler trace tables of critical_path.py (steps.csv,
           engine_requests.csv): the MEASURED step times are fed, in order, through the real StepModel class with
           step shapes RECONSTRUCTED from the tables (decode context from the requests' first-token / end times,
           prefill start positions from each request's prefix hit and the tokens scheduled so far, shortest remaining
           first as the controller orders them). Steps whose shape cannot be reconstructed exactly are left out of the
           fit and of the statistics (coverage is printed). A REPLAY of measured step times, not the controller's
           logged prediction: the prediction is made one step later than in the server (same refit cadence).

Error = actual - predicted (positive = the model UNDER-predicted: the step ran longer than the plan assumed).
Classes: decode-only, mixed-partial (decode rows + < 7,000 prefill tokens), mixed-full (decode rows + a full chunk),
prefill-only. Read-only; request records are read for numeric fields only.

Two more views of the same question, for runs that carry neither:

  overrun  decode-only steps of steps.csv that took more than 1.3x the median of their row count, split by whether
           the NEXT step carries prefill tokens (the engine thread launches step k+1 before it waits for step k, so
           the launch of a chunk is booked on the decode step in front of it: systematic, part of what the fit and
           ctrl_sim's launch_frac see) or not (a stall nothing predicts).
  target   realised client TPOT of every request (requests.jsonl, or critical_path/requests.csv) in units of the
           line the controller's target is a multiple of: `ref` = the reference TPOT 0.01186 + 0.01986 x Mtok (S12),
           `own` = our batch-1 decode step 0.01344 + 0.0126 x Mtok (v1.3.0: kappa x own step), both measured on the
           A100 80GB PCIe pod of 2026-12-10. A request above CEILING has overshot the controller's target.

usage: step_model_error.py trace   SERVER_LOG [...]
       step_model_error.py replay  CRITICAL_PATH_DIR [...]
       step_model_error.py overrun CRITICAL_PATH_DIR [...]
       step_model_error.py target  {ref|own} CEILING REQUESTS_JSONL_OR_CRITICAL_PATH_DIR [...]
"""
from __future__ import annotations

import csv
import json
import pathlib
import re
import statistics
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

DONE = re.compile(r"slo: step done t=([\d.]+) n_pf=(\d+) attn=([\d.]+) n_dec=(\d+) pred=([\d.]+) actual=([\d.]+)")
STAT_MEDIAN = re.compile(r"'median_abs_rel_err': ([\d.]+|nan)")
CLASSES = ("decode-only", "mixed-partial", "mixed-full", "prefill-only")
FULL_CHUNK = 7000


def step_class(n_pf: int, n_dec: int) -> str:
    if n_pf == 0:
        return "decode-only"
    if n_dec == 0:
        return "prefill-only"
    return "mixed-full" if n_pf >= FULL_CHUNK else "mixed-partial"


def _q(v, p):
    v = sorted(v)
    return v[int(p * (len(v) - 1))] if v else float("nan")


def error_stats(pairs) -> dict | None:
    """pairs: (predicted s, actual s)."""
    if not pairs:
        return None
    e = [a - p for p, a in pairs]
    rel = [(a - p) / max(p, 1e-9) for p, a in pairs]
    return {"n": len(pairs), "mean_pred_ms": 1e3 * statistics.mean(p for p, _ in pairs),
            "mae_ms": 1e3 * statistics.mean(abs(x) for x in e), "bias_ms": 1e3 * statistics.mean(e),
            "p50_rel": _q(rel, 0.5), "p90_rel": _q(rel, 0.9), "p95_rel": _q(rel, 0.95), "p99_rel": _q(rel, 0.99),
            "p95_ms": 1e3 * _q(e, 0.95), "max_under_ms": 1e3 * max(e), "max_under_rel": max(rel),
            "over_15pct": sum(1 for x in rel if x > 0.15) / len(pairs),
            "over_30pct": sum(1 for x in rel if x > 0.30) / len(pairs)}


def fmt(s: dict | None) -> str:
    if s is None:
        return "-"
    return (f"n {s['n']:6d} | pred {s['mean_pred_ms']:7.1f} ms | MAE {s['mae_ms']:6.1f} ms | bias {s['bias_ms']:+7.1f} ms | "
            f"P95 err {s['p95_ms']:+7.1f} ms | rel under-prediction p50 {s['p50_rel']:+.2f} p90 {s['p90_rel']:+.2f} "
            f"p95 {s['p95_rel']:+.2f} p99 {s['p99_rel']:+.2f} max {s['max_under_rel']:+.2f} ({s['max_under_ms']:.0f} ms) | "
            f"> +15%: {100 * s['over_15pct']:4.1f}%  > +30%: {100 * s['over_30pct']:4.1f}%")


def report(title: str, by: dict) -> None:
    print(f"\n## {title}")
    for c in CLASSES:
        if by.get(c):
            print(f"   {c:14s} {fmt(error_stats(by[c]))}")


# ----------------------------------------------------------------------------------------------------------------
# trace: the controller's own lines
# ----------------------------------------------------------------------------------------------------------------
def trace_pairs(log: pathlib.Path) -> dict:
    by: dict = {}
    with open(log, errors="replace") as f:
        for line in f:
            m = DONE.search(line) if "step done" in line else None
            if m:
                _, n_pf, _attn, n_dec, pred, act = m.groups()
                by.setdefault(step_class(int(n_pf), int(n_dec)), []).append((float(pred), float(act)))
    return by


def stat_line_medians(log: pathlib.Path) -> list:
    """`median_abs_rel_err` of the controller's periodic stat lines (median |actual - pred| / actual over its last
    200 steps, all classes together): all a run without trace lines says about the prediction."""
    out = []
    with open(log, errors="replace") as f:
        for line in f:
            m = STAT_MEDIAN.search(line) if "median_abs_rel_err" in line else None
            if m and m.group(1) != "nan":
                out.append(float(m.group(1)))
    return out


# ----------------------------------------------------------------------------------------------------------------
# replay: measured step times through the real StepModel, shapes reconstructed from the scheduler trace tables
# ----------------------------------------------------------------------------------------------------------------
def replay_pairs(cpdir: pathlib.Path) -> tuple[dict, dict]:
    from hermes.scheduler.slo_controller import StepModel
    steps = list(csv.DictReader(open(cpdir / "steps.csv")))
    reqs = []
    for r in csv.DictReader(open(cpdir / "engine_requests.csv")):
        s0 = float(r["arrive_s"]) + float(r["queue_s"])
        ft = s0 + float(r["prefill_s"])
        reqs.append({"prompt": int(r["prompt"]), "out": int(r["out"]), "s0": s0, "ft": ft, "end": ft + float(r["decode_s"]),
                     "done_tok": int(r["hit_gpu"]) + max(int(r["hit_host"]), 0), "preempt": int(r["preempt"])})
    model = StepModel()
    by: dict = {}
    cov = {"steps": 0, "used": 0, "ambiguous_decode": 0, "ambiguous_prefill": 0,
           "preempted_requests": sum(1 for r in reqs if r["preempt"])}
    eps = 0.002
    for s in steps:
        n_pf, pf_req, n_dec = int(s["pf_tok"]), int(s["pf_req"]), int(s["dec_req"])
        t0, t1, dt = float(s["t0"]), float(s["t1"]), float(s["dt"])
        if not (n_pf or n_dec):
            continue
        cov["steps"] += 1
        ok = True
        # decode rows: requests between their first token and their end during this step
        live = [r for r in reqs if r["ft"] <= t0 + eps and r["end"] >= t1 - eps and r["out"] > 1]
        if len(live) == n_dec:
            ctx = sum(r["prompt"] + r["out"] * (t0 - r["ft"]) / max(r["end"] - r["ft"], 1e-6) for r in live)
        elif n_dec:
            ok = False
            cov["ambiguous_decode"] += 1
            ctx = 0.0
        else:
            ctx = 0.0
        # prefill pieces: the requests that have started and not finished their prompt, in the order in which they
        # actually produced their first token (the controller serves running prefills shortest-remaining-first)
        attn = 0.0
        if n_pf:
            cand = sorted((r for r in reqs if r["s0"] <= t1 and r["ft"] >= t0 - eps and r["done_tok"] < r["prompt"]
                           and not r["preempt"]), key=lambda r: r["ft"])
            left, pieces = n_pf, []
            for r in cand:
                if left <= 0 or len(pieces) == pf_req:
                    break
                n = min(left, r["prompt"] - r["done_tok"])
                pieces.append((r, n))
                left -= n
            if left or len(pieces) != pf_req:
                ok = False                      # the bookkeeping goes on with this best guess
                cov["ambiguous_prefill"] += 1
            for r, n in pieces:
                # a request first scheduled after the previous output was processed: the server was idle until then
                # (the controller measures from max(t_sched, last_update) as well)
                dt = min(dt, t1 - max(t0, r["s0"]))
                attn += n * (r["done_tok"] + n / 2.0)
                r["done_tok"] += n
                if r["done_tok"] >= r["prompt"]:
                    cov["finished"] = cov.get("finished", 0) + 1
                    if abs(t1 - r["ft"]) <= max(dt, 0.05) + eps:
                        cov["finished_on_time"] = cov.get("finished_on_time", 0) + 1
        if not ok:
            continue
        shape = (n_pf, attn / 1e9, n_dec, ctx / 1e6)
        pred = model.predict(*shape)
        by.setdefault(step_class(n_pf, n_dec), []).append((pred, dt))
        model.observe(*shape, dt)
        cov["used"] += 1
    cov["model"] = model.summary()
    return by, cov


# ----------------------------------------------------------------------------------------------------------------
# overrun: decode-only steps far above their class median, with / without a prefill launch behind them
# ----------------------------------------------------------------------------------------------------------------
def decode_overruns(cpdir: pathlib.Path, factor: float = 1.3) -> dict:
    rows = list(csv.DictReader(open(cpdir / "steps.csv")))
    by_rows: dict = {}
    for r in rows:
        if int(r["pf_tok"]) == 0 and int(r["dec_req"]) > 0:
            by_rows.setdefault(int(r["dec_req"]), []).append(float(r["dt"]))
    med = {k: statistics.median(v) for k, v in by_rows.items()}
    out = {"decode_only": 0, "over": 0, "launch": 0, "pure_ms": []}
    for i, r in enumerate(rows):
        if int(r["pf_tok"]) or not int(r["dec_req"]):
            continue
        out["decode_only"] += 1
        dt, m = float(r["dt"]), med[int(r["dec_req"])]
        if dt <= factor * m:
            continue
        out["over"] += 1
        if i + 1 < len(rows) and int(rows[i + 1]["pf_tok"]) > 0:
            out["launch"] += 1
        else:
            out["pure_ms"].append(1e3 * (dt - m))
    return out


def fmt_overruns(o: dict) -> str:
    pm, n = sorted(o["pure_ms"]), max(o["decode_only"], 1)
    return (f"decode-only steps {o['decode_only']:6d} | > 1.3x median {o['over']:4d} ({100 * o['over'] / n:.2f}%) | next step "
            f"carries prefill {o['launch']:4d} | not {len(pm):3d} ({100 * len(pm) / n:.3f}%): overrun p50 "
            f"{_q(pm, 0.5):.0f} ms, max {pm[-1] if pm else 0:.0f} ms, > 100 ms: {sum(1 for x in pm if x > 100)}")


# ----------------------------------------------------------------------------------------------------------------
# target: realised client TPOT against the controller's ceiling
# ----------------------------------------------------------------------------------------------------------------
UNIT = {"ref": (0.01186, 0.01986), "own": (0.01344, 0.0126)}     # s, s per Mtok (A100 80GB PCIe, 2026-12-10)
TINY = 6


def client_tpots(path: pathlib.Path) -> list:
    """(id, input tokens, output tokens, client TPOT s) of the requests with at least 2 tokens and no error."""
    out = []
    if path.is_dir():
        for r in csv.DictReader(open(path / "requests.csv")):
            if r["err"] or r["first"] in ("", "None") or r["done"] in ("", "None") or int(r["out"] or 0) < 2:
                continue
            out.append((r["id"], int(r["inp"]), int(r["out"]), (float(r["done"]) - float(r["first"])) / (int(r["out"]) - 1)))
    else:
        for line in open(path):
            d = json.loads(line)
            if d.get("error") or (d.get("output_tokens") or 0) < 2:
                continue
            out.append((d["id"], d["input_tokens"], d["output_tokens"],
                        (d["e2e_s"] - d["ttft_s"]) / (d["output_tokens"] - 1)))
    return out


def target_ratios(rows, unit: str) -> list:
    a, b = UNIT[unit]
    return sorted(((tpot / (a + b * (inp + out / 2.0) / 1e6), rid, out) for rid, inp, out, tpot in rows), reverse=True)


def report_target(path: pathlib.Path, unit: str, ceiling: float) -> None:
    res = target_ratios(client_tpots(path), unit)
    print(f"\n## {path}  [MEASURED client TPOT / {'reference TPOT line' if unit == 'ref' else 'own batch-1 step line'}; "
          f"controller ceiling {ceiling:g}]")
    for name, grp in (("more than 6 tokens", [x for x in res if x[2] > TINY]),
                      ("more than 128 tokens", [x for x in res if x[2] > 128])):
        if grp:
            v = sorted(x[0] for x in grp)
            print(f"   {name:21s} n {len(v):3d} | p50 {_q(v, 0.5):.2f} p90 {_q(v, 0.9):.2f} max {v[-1]:.2f} "
                  f"({grp[0][1]}, {grp[0][2]} tokens) = {v[-1] / ceiling:.2f} of the ceiling | above the ceiling: "
                  f"{sum(1 for x in v if x > ceiling)}")


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] not in ("trace", "replay", "overrun", "target"):
        print(__doc__)
        return 2
    if argv[0] == "target":
        if len(argv) < 4 or argv[1] not in UNIT:
            print(__doc__)
            return 2
        for arg in argv[3:]:
            report_target(pathlib.Path(arg), argv[1], float(argv[2]))
        return 0
    if argv[0] == "overrun":
        tot = {"decode_only": 0, "over": 0, "launch": 0, "pure_ms": []}
        for arg in argv[1:]:
            o = decode_overruns(pathlib.Path(arg))
            print(f"{arg}: {fmt_overruns(o)}")
            for k in tot:
                tot[k] += o[k]
        if len(argv) > 2:
            print(f"POOLED over {len(argv) - 1} runs [MEASURED step times]: {fmt_overruns(tot)}")
        return 0
    mode, pooled = argv[0], {}
    for arg in argv[1:]:
        p = pathlib.Path(arg)
        if mode == "trace":
            by = trace_pairs(p)
            if not by:
                med = stat_line_medians(p)
                tail = (f"; {len(med)} stat lines, median |error| of the last 200 steps: min {min(med):.3f} / median "
                        f"{statistics.median(med):.3f} / max {max(med):.3f} (no class, no tail)") if med else ""
                print(f"\n## {p}: no 'slo: step done' lines (HERMES_SLO_TRACE was off): predicted vs actual NOT MEASURED{tail}")
                continue
            report(f"{p}  [MEASURED predicted vs actual, controller trace]", by)
        else:
            by, cov = replay_pairs(p)
            report(f"{p}  [REPLAY of measured step times through StepModel; {cov['used']} of {cov['steps']} steps, "
                   f"ambiguous decode {cov['ambiguous_decode']} / prefill {cov['ambiguous_prefill']}, "
                   f"preempted requests {cov['preempted_requests']}; self-check: {cov.get('finished_on_time', 0)} of "
                   f"{cov.get('finished', 0)} reconstructed prompts end in the step of their measured first token]", by)
            print(f"   fit at the end: {cov['model']}")
        for c, v in by.items():
            pooled.setdefault(c, []).extend(v)
    if len(argv) > 2 and pooled:
        report(f"POOLED over {len(argv) - 1} runs [{'MEASURED trace' if mode == 'trace' else 'REPLAY'}]", pooled)
    return 0


if __name__ == "__main__":
    sys.exit(main())

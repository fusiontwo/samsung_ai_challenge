"""Arrival-bound tail of an official-sample run (RCR-8): where the per-request latency of requests that arrive at an
idle engine goes, and what the last request costs the measured duration.

Inputs (a run directory of scripts/run_bench.sh / pod_bench.sh with the `official` client): requests.jsonl (client
TTFT / E2E per request), summary.json (duration), server.log with `[hermes] step` lines (HERMES_STEP_TRACE >= 1) and,
when HERMES_STEP_TRACE=2, `[hermes] req` lines (vLLM arrival = after tokenization, epoch; first schedule / first token /
end on the engine's monotonic clock).

Clock alignment: the client's send offsets are recomputed from the official client's Poisson schedule (same code and
seed); engine monotonic minus client time is the median over the idle transitions (run -> 0 steps) of
step end - matching client done (spread printed). Epoch -> engine monotonic (for vLLM's arrival time) comes from the
`[hermes] memtrace` records (epoch) that the plugin prints in the same call as the following step line (monotonic),
when HERMES_MEM_TRACE_S is set. Then, per request: frontend = vLLM arrival - send (HTTP + tokenization + rendering),
queue = first schedule - vLLM arrival, prefill = first token - first schedule (engine side).

Output: a table per request (prompt tokens, recomputed tokens of the first prefill step, send -> first-prefill end,
client TTFT / E2E) for requests that arrived at an idle engine, a least-squares split of send -> first-prefill end into
per-prompt-token and per-recomputed-token terms, and the last request's breakdown.
Usage: python benchmarks/analysis/arrival_tail.py RUN_DIR [--seed 20261201] [--json OUT]"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

RATE_RPS = 0.1          # official client constants (third_party/official_challenge/2627/client/bench.py)
STAGE = "sample"


def offsets(seed: int, n: int) -> list[float]:
    arr = random.Random(f"{seed}:{STAGE}:arrival")
    t, out = 0.0, []
    for _ in range(n):
        t += arr.expovariate(RATE_RPS)
        out.append(t)
    return out


def parse_log(path: Path):
    steps, reqs, e2m, pending = [], [], [], None
    for line in path.open(errors="replace"):
        i = line.find("[hermes] step ")
        if i >= 0:
            try:
                steps.append([float(x) for x in line[i + 14:].strip().split(",")])
                if pending is not None:
                    e2m.append(pending - steps[-1][0])   # memtrace epoch and step monotonic of the same call
            except ValueError:
                pass
            pending = None
            continue
        i = line.find("[hermes] memtrace ")
        if i >= 0:
            try:
                pending = float(json.loads(line[i + 18:])["t"])
            except (ValueError, KeyError):
                pending = None
            continue
        i = line.find("[hermes] req ")
        if i >= 0:
            try:
                reqs.append(json.loads(line[i + 13:]))
            except ValueError:
                pass
    return steps, reqs, (statistics.median(e2m) if e2m else None)


def lstsq(rows, cols):
    """Tiny normal-equation least squares (no numpy dependency)."""
    n = len(cols[0])
    k = len(cols)
    ata = [[sum(cols[a][i] * cols[b][i] for i in range(n)) for b in range(k)] for a in range(k)]
    aty = [sum(cols[a][i] * rows[i] for i in range(n)) for a in range(k)]
    # Gauss-Jordan
    m = [r[:] + [v] for r, v in zip(ata, aty)]
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        if abs(m[c][c]) < 1e-12:
            return None
        for r in range(k):
            if r != c:
                f = m[r][c] / m[c][c]
                m[r] = [x - f * y for x, y in zip(m[r], m[c])]
    return [m[i][k] / m[i][i] for i in range(k)]


def analyse(run: Path, seed: int) -> dict:
    rows = [json.loads(line) for line in (run / "requests.jsonl").open()]
    summ = json.loads((run / "summary.json").read_text())
    duration = summ.get("overall", {}).get("duration_s")
    offs = offsets(seed, max(r["seq"] for r in rows) + 1)
    steps, reqs, e2m = parse_log(run / "server.log")
    if not steps:
        raise SystemExit("no [hermes] step lines (HERMES_STEP_TRACE not set)")
    done = sorted(offs[r["seq"]] + r["e2e_s"] for r in rows if r.get("error") is None)
    ends = [s[0] for i, s in enumerate(steps) if i and s[6] == 0 and steps[i - 1][6] > 0]
    off = ends[-1] - done[-1]
    diffs = []
    for _ in range(3):
        diffs = [e - min(done, key=lambda d: abs(d + off - e)) for e in ends]
        off = statistics.median(diffs)
    table = []
    for r in rows:
        a = offs[r["seq"]] + off
        prev = [s for s in steps if s[0] <= a]
        if prev and prev[-1][6] != 0:
            continue                                   # engine busy at arrival: not arrival-bound
        if r["seq"] and offs[r["seq"]] - offs[r["seq"] - 1] < 2.0:
            continue                                   # previous request may still be in the frontend / engine
        nxt = [s for s in steps if s[0] > a and s[2] > 0]
        if not nxt:
            continue
        table.append({"id": r["id"], "seq": r["seq"], "prompt": r["input_tokens"], "pf_tok": int(nxt[0][2]),
                      "send_to_pf_end": nxt[0][0] - a, "ttft": r["ttft_s"], "e2e": r["e2e_s"],
                      "out": r["output_tokens"]})
    cached = [t for t in table if t["pf_tok"] < 7616]
    fit = None
    if len(cached) >= 4:
        co = lstsq([t["send_to_pf_end"] for t in cached],
                   [[1.0] * len(cached), [t["prompt"] / 1e5 for t in cached], [t["pf_tok"] / 1e3 for t in cached]])
        if co:
            pred = [co[0] + co[1] * t["prompt"] / 1e5 + co[2] * t["pf_tok"] / 1e3 for t in cached]
            rms = (sum((p - t["send_to_pf_end"]) ** 2 for p, t in zip(pred, cached)) / len(cached)) ** 0.5
            fit = {"intercept_s": co[0], "s_per_100k_prompt": co[1], "s_per_1k_recomputed": co[2], "rms_s": rms,
                   "n": len(cached)}
    last = max(rows, key=lambda r: offs[r["seq"]] + r["e2e_s"])
    out = {"run": str(run), "duration_s": duration, "last_arrival_s": offs[-1], "clock_offset": off,
           "clock_spread_s": [min(diffs) - off, max(diffs) - off], "n_idle_transitions": len(diffs),
           "last_request": {"id": last["id"], "overhang_s": offs[last["seq"]] + last["e2e_s"] - offs[-1],
                            "ttft_s": last["ttft_s"], "e2e_s": last["e2e_s"], "prompt": last["input_tokens"],
                            "out": last["output_tokens"]},
           "fit": fit, "requests": table, "epoch_minus_mono": e2m}
    # with v2 request records (HERMES_STEP_TRACE=2): frontend / queue / prefill split per request
    if reqs:
        for t in table:
            send_mono = offs[t["seq"]] + off
            cand = [q for q in reqs if q.get("prompt") == t["prompt"] and q.get("s0") is not None]
            if not cand:
                continue
            q = min(cand, key=lambda q: abs(q["s0"] - send_mono))
            t["queue_plus_front_s"] = q["s0"] - send_mono
            t["prefill_s"] = q["ft"] - q["s0"]
            t["hit_gpu"], t["hit_host"] = q.get("hit_gpu"), q.get("hit_host")
            if e2m is not None:
                arr_mono = q["arrival"] - e2m
                t["frontend_s"] = arr_mono - send_mono
                t["queue_s"] = q["s0"] - arr_mono
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--json")
    a = ap.parse_args()
    res = analyse(Path(a.run), a.seed)
    lr = res["last_request"]
    print(f"{res['run']}: duration {res['duration_s']} s, last arrival {res['last_arrival_s']:.2f} s, clock offset "
          f"spread {res['clock_spread_s'][0]:+.3f}..{res['clock_spread_s'][1]:+.3f} s over {res['n_idle_transitions']}")
    print(f"last done {lr['id']}: {lr['overhang_s']:.3f} s after the last arrival (TTFT {lr['ttft_s']}, E2E "
          f"{lr['e2e_s']}, prompt {lr['prompt']}, out {lr['out']})")
    if res["fit"]:
        f = res["fit"]
        print(f"send -> first prefill end = {f['intercept_s']:+.3f} + {f['s_per_100k_prompt']:.3f} s/100K prompt + "
              f"{f['s_per_1k_recomputed']:.3f} s/1K recomputed  (n {f['n']}, rms {f['rms_s']:.3f} s)")
    extra = any("prefill_s" in t for t in res["requests"])
    print(f"{'id':22s} {'prompt':>7s} {'pf_tok':>6s} {'send->pf':>8s} {'ttft':>6s} {'e2e':>6s}"
          + ("  frontend   queue  prefill  hit_gpu" if extra else ""))
    for t in sorted(res["requests"], key=lambda t: t["pf_tok"]):
        line = (f"{t['id']:22s} {t['prompt']:7d} {t['pf_tok']:6d} {t['send_to_pf_end']:8.3f} {t['ttft']:6.2f} "
                f"{t['e2e']:6.2f}")
        if extra and "prefill_s" in t:
            line += (f"  {t.get('frontend_s', float('nan')):8.3f} {t.get('queue_s', float('nan')):7.3f} "
                     f"{t['prefill_s']:8.3f} {t.get('hit_gpu')!s:>8s}")
        print(line)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    sys.exit(main())

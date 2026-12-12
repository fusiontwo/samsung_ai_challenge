#!/usr/bin/env python3
"""Critical-path decomposition of one serving run from what the run already records (Level 1, no profiler):

  server.log  `[hermes] step t,dt,pf_tok,pf_req,dec_tok,dec_req,run,wait`  (monotonic, one line per engine step)
              `[hermes] memtrace {...}`  (epoch; KV blocks used, printed in the same update_from_output call)
  requests.jsonl  per request: id, kind, ref (book), input/output tokens, ttft_s, e2e_s (relative to its send time)
  trace.json      offsets of the arrival schedule (loadgen)

The engine runs one step at a time (no overlap between steps), so the steps tile the engine's busy time and every
second of the makespan falls in exactly one class below (exclusive; they sum to the traced span):
  prefill-only | mixed | decode-only (nothing waiting) | decode-only, prefill blocked (waiting > 0) split by the KV
  pool use at that moment (>= KV_FULL of the blocks used -> "kv-full", else "kv-free") | empty/idle steps.
Decode-only steps are further tagged "short-in-flight" when a short request (max_tokens <= 128) was decoding at that
time (the S6 sprint protects their TPOT with decode-only steps) -- a tag, not a separate class.

Attribution (2026-12-10): `dt` of a step line is the time between two update_from_output calls, and the engine thread
launches step k+1 (schedule + execute_model + sample_tokens, synchronous Python) BEFORE it waits for step k. A
decode-only step in front of a prefill-carrying step is therefore logged with the eager launch of that step in it
(0.08-0.16 s instead of ~16 ms on the A100). That time is GPU time of the next step, not idle time (measured: at equal
context the pair costs the same as a chunk after a chunk). `reattribute()` moves it: with the main-thread timers of
HERMES_SCHED_PROF (fields sched, launch, wait after the 15 trace fields) a step whose output was already there
(wait ~ 0) has an unobserved end; without them a decode-only step in front of a prefill step that is > 2x the
decode-step model counts as such. Its duration is then the decode-step model (median of decode-only steps followed by
a step without prefill, same number of rows) and the rest goes to the next step. Both tables are reported.

Per book: leader (en_sum) first token vs the siblings' first tokens (the sibling stall of docs/research/hermes_next_r1).
Outputs (OUT dir): steps.csv, requests.csv, critical_path.json, critical_path.md. Values not derivable from the logs
are written as NOT MEASURED; the anchor between the client clock and the engine clock is estimated (first prefill step
of the burst) and its uncertainty is stated in the report.

Usage: critical_path.py RUN_DIR [--out OUT] [--kv-full 0.9]"""
import argparse
import bisect
import collections
import csv
import json
import re
import statistics
from pathlib import Path

SHORT_MAX = 128
EPS_WAIT = 0.0005          # s; a wait for the step output shorter than this = the output was already there


def reattribute(rows):
    """Adds r['dt_attr'] to every row and returns the attribution record (see the module docstring). rows: dicts with
    cls, dt, pf_tok, dec_tok, dec_req and optionally wait_out (seconds the engine thread waited for this step)."""
    clean = collections.defaultdict(list)
    for r, nx in zip(rows, rows[1:]):
        if r["cls"].startswith("decode-only") and not nx["pf_tok"] and r["dt"] < 0.5:
            clean[min(r["dec_req"], 8)].append(r["dt"])
    model = {n: statistics.median(v) for n, v in clean.items() if len(v) >= 5}
    timers = sum(1 for r in rows if r.get("wait_out") is not None)
    for r in rows:
        r["dt_attr"] = r["dt"]
    n, moved, other = 0, 0.0, 0
    for r, nx in zip(rows, rows[1:]):
        w = r.get("wait_out")
        if not r["cls"].startswith("decode-only") or not nx["pf_tok"]:
            if w is not None and w < EPS_WAIT and (r["pf_tok"] or r["dec_tok"]) and (nx["pf_tok"] or nx["dec_tok"]):
                other += 1                   # end not observed, no model for this class: left as logged
            continue
        m = model.get(min(r["dec_req"], 8))
        if m is None or r["dt"] <= m:
            continue
        if (w < EPS_WAIT) if w is not None else (r["dt"] > 2.0 * m):
            sh = r["dt"] - m
            r["dt_attr"] = round(m, 4)
            nx["dt_attr"] = round(nx["dt_attr"] + sh, 4)
            n += 1
            moved += sh
    return dict(mode="main-thread timers (HERMES_SCHED_PROF)" if timers else
                "decode-step model, > 2x (no main-thread timers in this trace)",
                steps_with_timers=timers, moved_steps=n, moved_s=round(moved, 3), unobserved_not_moved=other,
                decode_model_ms={k: round(1e3 * v, 2) for k, v in sorted(model.items())})


def parse_log(path):
    steps, mems, reqs = [], [], []
    pending_mem = None
    for line in open(path, errors="replace"):
        i = line.find("[hermes] step ")
        if i >= 0:
            try:
                v = [float(x) for x in line[i + 14:].strip().split(",")]
            except ValueError:
                continue
            steps.append(v)
            if pending_mem is not None:
                mems.append((pending_mem, v[0]))      # (memtrace record, monotonic t of the same call)
                pending_mem = None
            continue
        i = line.find("[hermes] req ")
        if i >= 0:
            try:
                reqs.append(json.loads(line[i + 13:]))
            except ValueError:
                pass
            continue
        i = line.find("[hermes] memtrace ")
        if i >= 0:
            try:
                pending_mem = json.loads(line[i + 18:])
            except ValueError:
                pending_mem = None
    return steps, mems, reqs


SPEC = re.compile(r"pth_seg: speculative decoding \(k=(\d+)\)")


def spec_rows_as_decode(steps, k: int):
    """With a speculator a decode row schedules 1..1+k tokens and the trace books it as prefill (tokens > 1). A step whose
    prefill rows average <= 1 + k tokens has no prompt chunk: its rows are decode rows. A step with a chunk keeps its
    label (its few speculative tokens stay in pf_tok: < 0.1% of a chunk). No effect for k = 0."""
    if k <= 0:
        return steps
    return [[v[0], v[1], 0, 0, v[4] + v[2], v[5] + v[3], *v[6:]] if 0 < v[2] <= (1 + k) * v[3] else v for v in steps]


def rides_from_requests(steps, ereqs, k: int):
    """A decode row that rides a prompt chunk with a speculative draft schedules 1 + k tokens, so the step line books it
    as a prefill row and the step looked like 'prefill-only' (golden T8, 12-12: 0 of 398 chunks seemed to carry a
    decode row; in fact 206 did). In a step with a chunk, rows beyond the first that belong to requests already past
    their first token (ft < step start, end > step end) are decode rows: move them (and 1 + k tokens each) to the
    decode fields. Needs the engine's req lines; without them the steps are returned unchanged."""
    if k <= 0 or not ereqs:
        return steps
    win = [(e["ft"], e["end"]) for e in ereqs if "ft" in e and "end" in e]
    out = []
    for v in steps:
        if v[3] >= 2 and v[2] > (1 + k) * v[3]:
            t1, t0 = v[0], v[0] - v[1]
            alive = sum(1 for ft, end in win if ft < t0 and end > t1)
            r = min(alive, v[3] - 1)
            if r:
                v = [v[0], v[1], v[2] - (1 + k) * r, v[3] - r, v[4] + (1 + k) * r, v[5] + r, *v[6:]]
        out.append(v)
    return out


def blocked_reason(v, kv_full, kv_u):
    """Why a step with waiting requests scheduled no prefill. With the HERMES_STEP_TRACE=2 fields (free, held,
    partial prefills, their outstanding blocks, overcommit credit, head need, head hit): held / kv-paced /
    kv-admission / policy. Without them: kv-full / kv-free by the pool use at that time (memtrace)."""
    wait = v[7]
    if len(v) >= 15:
        free, held, part, pf_out, credit, need = v[8:14]
        if held >= wait:
            return "held (S3, all waiting)"
        if part > 0 and pf_out > free:
            return "kv-paced (admitted prefill waits for blocks)"
        if need >= 0 and need > free + max(credit, 0):
            return "kv-admission (head prompt does not fit)"
        return "policy (S6 budget/sprint, other)"
    return "kv-full" if kv_u is not None and kv_u >= kv_full else "kv-free"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out")
    ap.add_argument("--kv-full", type=float, default=0.9)
    a = ap.parse_args()
    run = Path(a.run)
    out = Path(a.out) if a.out else run / "critical_path"
    out.mkdir(parents=True, exist_ok=True)

    steps, mems, ereqs = parse_log(run / "server.log")
    if not steps:
        print(f"{run}: NOT MEASURED (no step trace)")
        return 2
    m = SPEC.search((run / "server.log").read_text(errors="replace"))
    steps = spec_rows_as_decode(steps, int(m[1]) if m else 0)
    steps = rides_from_requests(steps, ereqs, int(m[1]) if m else 0)
    # epoch = mono + offset (memtrace and step lines come from the same update_from_output call)
    offs = [m["t"] - t for m, t in mems if "t" in m]
    off = statistics.median(offs) if offs else None
    kv_t = [t for m, t in mems if "kv_used_blocks" in m]
    kv_u = [m["kv_used_blocks"] / max(1, m.get("kv_blocks", 1)) for m, t in mems if "kv_used_blocks" in m]

    def kv_at(t):
        if not kv_t:
            return None
        j = bisect.bisect_right(kv_t, t) - 1
        return kv_u[max(0, j)]

    reqs = [json.loads(l) for l in open(run / "requests.jsonl")]
    sched = {}
    try:
        tr = json.load(open(run / "trace.json"))
        sched = {r["id"]: r for r in tr.get("requests", [])}
    except (OSError, ValueError):
        pass

    # burst anchor: the first prefill step after the idle period before the client starts. Its logged dt includes that
    # idle time, so its own duration is estimated by the next step's dt (same chunk size, same request).
    first_pf = next((k for k, s in enumerate(steps) if s[2] > 0 and s[1] > 2.0), None)
    if first_pf is None:
        first_pf = next(k for k, s in enumerate(steps) if s[2] > 0)
    est = steps[first_pf + 1][1] if first_pf + 1 < len(steps) else 1.0
    steps[first_pf] = [steps[first_pf][0], est] + list(steps[first_pf][2:])
    t0 = steps[first_pf][0] - est          # start of that step (client t0 + tokenization of request 0)
    rq = []
    for r in reqs:
        o = sched.get(r["id"], {}).get("offset", 0.0)
        ttft, e2e = r.get("ttft_s"), r.get("e2e_s")
        mt = sched.get(r["id"], {}).get("max_tokens")
        rq.append(dict(id=r["id"], kind=r.get("kind"), book=r.get("ref"), inp=r.get("input_tokens"),
                       out=r.get("output_tokens"), max_tokens=mt, arrive=o,
                       first=None if ttft is None else o + ttft, done=None if e2e is None else o + e2e,
                       err=r.get("error")))
    t_end_client = max(x["done"] for x in rq if x["done"] is not None)

    # per-step rows, times relative to t0 (engine clock)
    rows = []
    for k, v in enumerate(steps):
        if k < first_pf:
            continue
        t, dt, pf, pr, dc, dr, nrun, wait = v[:8]
        s0, s1 = t - dt - t0, t - t0
        if pf and not dc:
            cls = "prefill-only"
        elif pf:
            cls = "mixed"
        elif dc:
            if wait <= 0:
                cls = "decode-only, nothing waiting"
            else:
                cls = "decode-only, blocked, " + blocked_reason(v, a.kv_full, kv_at(t))
        else:
            cls = "empty/idle (waiting>0)" if wait > 0 else "empty/idle"
        short_live = sum(1 for x in rq if x["max_tokens"] is not None and x["max_tokens"] <= SHORT_MAX
                         and x["first"] is not None and x["first"] <= s1 and x["done"] >= s0)
        long_live = sum(1 for x in rq if (x["max_tokens"] is None or x["max_tokens"] > SHORT_MAX)
                        and x["first"] is not None and x["first"] <= s1 and x["done"] >= s0)
        mt = v[15:18] if len(v) >= 18 else (None, None, None)       # main-thread timers (HERMES_SCHED_PROF)
        rows.append(dict(k=k, t0=round(s0, 4), t1=round(s1, 4), dt=round(s1 - s0, 4), cls=cls, pf_tok=int(pf),
                         pf_req=int(pr), dec_tok=int(dc), dec_req=int(dr), running=int(nrun), waiting=int(wait),
                         kv_used=None if kv_at(t) is None else round(kv_at(t), 4), short_decoding=short_live,
                         long_decoding=long_live, sched=mt[0], launch=mt[1], wait_out=mt[2]))
    span = rows[-1]["t1"] - rows[0]["t0"]
    attribution = reattribute(rows)

    agg = collections.OrderedDict()
    for r in rows:
        e = agg.setdefault(r["cls"], dict(steps=0, s=0.0, s_attr=0.0, pf_tok=0, dec_tok=0, s_short=0.0))
        e["steps"] += 1
        e["s"] += r["dt"]
        e["s_attr"] += r["dt_attr"]
        e["pf_tok"] += r["pf_tok"]
        e["dec_tok"] += r["dec_tok"]
        if r["short_decoding"]:
            e["s_short"] += r["dt"]
    # decode-only step-time model: wall per step vs decode requests in the step (attributed time: without it the
    # steps in front of a prefill step carry the launch of that step)
    dmodel = collections.defaultdict(list)
    for r in rows:
        if r["cls"].startswith("decode-only") and r["dt"] < 0.5:
            dmodel[min(r["dec_req"], 8)].append(r["dt_attr"])
    dm = {n: dict(steps=len(v), mean_ms=round(1e3 * statistics.mean(v), 2), p50_ms=round(1e3 * statistics.median(v), 2),
                  p95_ms=round(1e3 * sorted(v)[int(0.95 * (len(v) - 1))], 2)) for n, v in sorted(dmodel.items())}
    gaps = [r for r in rows if r["dt"] > 0.05 and not r["pf_tok"] and not r["dec_tok"]]

    # books: leader vs siblings
    books = collections.defaultdict(list)
    for x in rq:
        books[x["book"]].append(x)
    brows = []
    for b, xs in books.items():
        lead = [x for x in xs if x["kind"] == "en_sum"]
        sib = [x for x in xs if x["kind"] != "en_sum" and x["first"] is not None]
        lf = lead[0]["first"] if lead and lead[0]["first"] is not None else None
        ld = lead[0]["done"] if lead else None
        brows.append(dict(book=b, prompt_tok=max(x["inp"] or 0 for x in xs), leader_first=lf, leader_done=ld,
                          leader_out=lead[0]["out"] if lead else None,
                          sib_first_min=min((x["first"] for x in sib), default=None),
                          sib_first_max=max((x["first"] for x in sib), default=None),
                          gap_s=None if lf is None or not sib else round(max(x["first"] for x in sib) - lf, 2)))
    brows.sort(key=lambda r: r["leader_first"] or 1e9)

    erows = []
    for e in ereqs:
        if off is None or e.get("s0") is None:
            continue
        arr = e["arrival"] - off - t0                       # epoch -> engine monotonic -> relative to t0
        erows.append(dict(id=e["id"], prompt=e["prompt"], out=e["out"], hit_gpu=e["hit_gpu"], hit_host=e["hit_host"],
                          computed=e["prompt"] - max(0, e["hit_gpu"]) - max(0, e["hit_host"]), preempt=e["preempt"],
                          queue_s=round(e["s0"] - t0 - arr, 3), prefill_s=round(e["ft"] - e["s0"], 3),
                          decode_s=round(e["end"] - e["ft"], 3), arrive_s=round(arr, 3)))
    if erows:
        with open(out / "engine_requests.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(erows[0]))
            w.writeheader()
            w.writerows(erows)

    res = dict(run=str(run), anchor=dict(t0_mono=t0, epoch_offset=off, note="t0 = start of the first prefill step of"
                                         " the burst; client send time is earlier by the API tokenization of the first"
                                         " request (NOT MEASURED, est. < 1 s)"),
               span_s=round(span, 3), client_makespan_s=round(t_end_client, 3),
               classes={k: dict(v, s=round(v["s"], 3), s_attr=round(v["s_attr"], 3), s_short=round(v["s_short"], 3),
                                frac=round(v["s"] / span, 4), frac_attr=round(v["s_attr"] / span, 4))
                        for k, v in agg.items()},
               attribution=attribution,
               decode_step_model=dm, idle_gaps=dict(n=len(gaps), s=round(sum(g["dt"] for g in gaps), 3)),
               books=brows, engine_requests=dict(n=len(erows), prompt=sum(r["prompt"] for r in erows),
                                                 hit_gpu=sum(max(0, r["hit_gpu"]) for r in erows),
                                                 hit_host=sum(max(0, r["hit_host"]) for r in erows),
                                                 computed=sum(r["computed"] for r in erows),
                                                 preemptions=sum(r["preempt"] for r in erows)) if erows else
               "NOT MEASURED (HERMES_STEP_TRACE=2 off)")
    with open(out / "steps.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(out / "requests.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rq[0]))
        w.writeheader()
        w.writerows(rq)
    json.dump(res, open(out / "critical_path.json", "w"), indent=1)

    md = [f"# Critical path — {run}", "",
          f"Traced engine span {span:.1f} s (client makespan {t_end_client:.1f} s from t0). Exclusive classes:", "",
          "| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok |"
          " logged wall s with a short request decoding |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in sorted(agg.items(), key=lambda x: -x[1]["s_attr"]):
        md.append(f"| {k} | {v['steps']} | {v['s']:.1f} | {v['s_attr']:.1f} | {100 * v['s_attr'] / span:.1f}% | "
                  f"{v['pf_tok']} | {v['dec_tok']} | {v['s_short']:.1f} |")
    md += ["", f"Attribution: {attribution['moved_s']:.1f} s of {attribution['moved_steps']} decode-only steps in front"
           f" of a prefill-carrying step are the launch of that step and count for it ({attribution['mode']}).",
           "", "Decode-only step wall time (attributed) by decode requests in the step:", "",
           "| decode reqs | steps | mean ms | p50 ms | p95 ms |", "|---:|---:|---:|---:|---:|"]
    md += [f"| {n} | {v['steps']} | {v['mean_ms']} | {v['p50_ms']} | {v['p95_ms']} |" for n, v in dm.items()]
    md += ["", "Books (leader = en_sum; gap = last sibling first token - leader first token):", "",
           "| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |",
           "|---:|---:|---:|---:|---:|---|---:|"]
    for b in brows:
        f = lambda v: "-" if v is None else f"{v:.1f}"   # noqa: E731
        md.append(f"| {b['book']} | {b['prompt_tok']} | {f(b['leader_first'])} | {f(b['leader_done'])} | "
                  f"{b['leader_out']} | {f(b['sib_first_min'])}-{f(b['sib_first_max'])} | {f(b['gap_s'])} |")
    (out / "critical_path.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

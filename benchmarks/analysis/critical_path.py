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
import statistics
from pathlib import Path

SHORT_MAX = 128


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
        rows.append(dict(k=k, t0=round(s0, 4), t1=round(s1, 4), dt=round(s1 - s0, 4), cls=cls, pf_tok=int(pf),
                         pf_req=int(pr), dec_tok=int(dc), dec_req=int(dr), running=int(nrun), waiting=int(wait),
                         kv_used=None if kv_at(t) is None else round(kv_at(t), 4), short_decoding=short_live,
                         long_decoding=long_live))
    span = rows[-1]["t1"] - rows[0]["t0"]

    agg = collections.OrderedDict()
    for r in rows:
        e = agg.setdefault(r["cls"], dict(steps=0, s=0.0, pf_tok=0, dec_tok=0, s_short=0.0))
        e["steps"] += 1
        e["s"] += r["dt"]
        e["pf_tok"] += r["pf_tok"]
        e["dec_tok"] += r["dec_tok"]
        if r["short_decoding"]:
            e["s_short"] += r["dt"]
    # decode-only step-time model: wall per step vs decode requests in the step
    dmodel = collections.defaultdict(list)
    for r in rows:
        if r["cls"].startswith("decode-only") and r["dt"] < 0.5:
            dmodel[min(r["dec_req"], 8)].append(r["dt"])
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
               classes={k: dict(v, s=round(v["s"], 3), s_short=round(v["s_short"], 3), frac=round(v["s"] / span, 4))
                        for k, v in agg.items()},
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
          "| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |",
          "|---|---:|---:|---:|---:|---:|---:|"]
    for k, v in sorted(agg.items(), key=lambda x: -x[1]["s"]):
        md.append(f"| {k} | {v['steps']} | {v['s']:.1f} | {100 * v['s'] / span:.1f}% | {v['pf_tok']} | {v['dec_tok']}"
                  f" | {v['s_short']:.1f} |")
    md += ["", "Decode-only step wall time by decode requests in the step:", "",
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

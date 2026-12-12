#!/usr/bin/env python3
"""Split each request's client TTFT into: client/API overhead, admission queue (with the part where the waiting head
did not fit in free KV pages + overcommit credit), in-flight KV-capacity wait, in-flight prefill-carrying steps,
in-flight other steps, from a run with an extended step trace (HERMES_STEP_TRACE=2).

Usage: ttft_decompose.py RUN_DIR [--ids id1,id2,...] [--extra-pages P] [--json OUT]

Step record (`[hermes] step`): t,dt,pf_tok,pf_req,dec_tok,dec_req,run,wait, then (ext) free,held,partial,outstanding,
credit,need,hit[,3 main-thread timers]. Request record (`[hermes] req`): arrival (wall), s0 (first schedule), ft
(first token), end (monotonic). Wall -> monotonic offset from the 1-token probe request (arrival ~ s0).
--extra-pages P: MODEL what P more pool pages would have removed from each request's KV-capacity waits (each blocked
step needs at most `outstanding` / `need` pages; a step is removable only when P covers that shortfall).
"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--ids", default="")
    ap.add_argument("--extra-pages", type=int, default=0)
    ap.add_argument("--json")
    a = ap.parse_args()
    reqs = [json.loads(x) for x in (a.run / "requests.jsonl").read_text().splitlines() if x.strip()]
    by_len = {r["input_tokens"]: r for r in reqs}
    steps, engine = [], []
    with gzip.open(a.run / "engine_trace.log.gz", "rt") as f:
        for line in f:
            if "[hermes] step " in line:
                v = line.split("[hermes] step ")[1].strip().split(",")
                steps.append([float(x) for x in v])
            elif "[hermes] req " in line:
                engine.append(json.loads(line.split("[hermes] req ")[1]))
    probe = min((e for e in engine if e["prompt"] <= 4), key=lambda e: e["s0"])
    off = probe["arrival"] - probe["s0"]
    want = set(x for x in a.ids.split(",") if x)
    rows = []
    for e in engine:
        r = by_len.get(e["prompt"])
        if r is None or (want and r["id"] not in want):
            continue
        arr = e["arrival"] - off
        q_total = e["s0"] - arr
        q_kv = q_other = 0.0
        q_pf = q_kvpaced = q_dec = q_idle = 0.0
        f_kv = f_pf = f_other = 0.0
        rem_q = rem_f = 0.0
        for s in steps:
            t, dt = s[0], s[1]
            lo, hi = max(t - dt, arr), min(t, e["ft"])
            if hi <= lo:
                continue
            d = hi - lo
            ext = len(s) >= 15
            free, held, partial, outst, credit, need = (int(s[8]), int(s[9]), int(s[10]), int(s[11]), int(s[12]), int(s[13])) if ext else (0,) * 6
            if t <= e["s0"]:                                   # waiting for admission
                if ext and need > 0 and need > free + credit:
                    q_kv += d
                    if a.extra_pages and need <= free + credit + a.extra_pages:
                        rem_q += d
                else:
                    q_other += d
                if s[2] > 0:
                    q_pf += d                                  # someone else's prefill chunk is running
                elif ext and partial >= 1 and free <= 7:
                    q_kvpaced += d                             # decode-only while another admitted prefill waits for pages
                    if a.extra_pages and outst <= free + a.extra_pages:
                        rem_q += d
                elif s[4] > 0:
                    q_dec += d                                 # decode-only by policy / nothing admissible
                else:
                    q_idle += d
            else:                                              # admitted, before its first token
                if ext and partial >= 1 and s[2] == 0 and free <= 7:
                    f_kv += d
                    if a.extra_pages and outst <= free + a.extra_pages:
                        rem_f += d
                elif s[2] > 0:
                    f_pf += d
                else:
                    f_other += d
        eng_ttft = e["ft"] - arr
        row = {"id": r["id"], "in": r["input_tokens"], "client_ttft": r["ttft_s"], "client_overhead": r["ttft_s"] - eng_ttft,
               "queue": q_total, "q_head_no_fit": q_kv, "q_others_prefill": q_pf, "q_kv_paced_decode": q_kvpaced,
               "q_policy_decode": q_dec, "q_idle": q_idle,
               "inflight": e["ft"] - e["s0"], "inflight_kv_capacity": f_kv, "inflight_prefill_steps": f_pf,
               "inflight_other": f_other}
        if a.extra_pages:
            row["model_removable_with_extra_pages"] = rem_q + rem_f
        rows.append(row)
    rows.sort(key=lambda x: -x["client_ttft"])
    cols = list(rows[0])
    print(" ".join(cols))
    for x in rows:
        print(" ".join(str(x[c]) if isinstance(x[c], (str, int)) else f"{x[c]:.2f}" for c in cols))
    if a.json:
        Path(a.json).write_text(json.dumps(rows, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

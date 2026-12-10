#!/usr/bin/env python3
"""Why did each request miss its TTFT / TPOT limit? Client-side classification of every SLO violation of a run
against one single-run reference (2026-12-10, forensics of the v1.3.0 official failure).

Uses only what the client measured plus the arrival trace (loadgen `trace.json`, or the official sample's seeded
Poisson offsets), so it also works on runs without server traces. Server-side causes (KV wait, restore, pacing) are
refined by benchmarks/analysis/critical_path.py on runs that carry HERMES_STEP_TRACE.

TTFT classes
  prefix_in_flight   a follow-up request arrived before the first request of its book had produced a token and waited
                     no longer than that book's own cold prefill (x1.25): it has to wait for that prefill whatever
                     the server does. Under a WARM reference this is a violation no scheduler can avoid; under a cold
                     reference it is harmless.
  prefix_queued      as above, but the book's prefill itself waited behind other work (the wait exceeds the book's
                     own cold prefill): queueing, i.e. load / capacity / order.
  warm_delayed       a follow-up request arrived after its book's prefix was ready and still missed the limit
                     (queueing, eviction + restore, banking, a long step in flight): the server's own doing.
  cold_queued        the first request of a book missed the limit: it waited behind other prefills / decodes.
TPOT classes
  tiny_answer        at most TINY_TOKENS output tokens (candidate or reference; the rule of slo_eval.py, 6 since
                     2026-12-10, was 8): TPOT = (end - first text) / (n - 1) is one or two engine steps
                     divided by a handful of tokens; the reference value depends on how many tokens left in the first
                     SSE chunk (0.3-8 ms on an A100), so the ratio is dominated by chunking, not by speed.
  paced_long         a long answer whose mean TPOT exceeded the limit: decode steps shared with prefill work.
  stalled_short      a short answer (<= SHORT_TOKENS) that is not tiny: a stall between its tokens.

usage: slo_forensics.py CAND_DIR REF_DIR [--factor 10] [--json OUT] [--official-sample]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "evaluation"))
import gates  # noqa: E402
import slo_eval  # noqa: E402

TINY_TOKENS = slo_eval.TINY_TOKENS      # one definition of a tiny answer for the evaluation and the forensics
SHORT_TOKENS = 128


def arrivals(d: Path, reqs: dict, official_sample: bool = False) -> dict | None:
    """Arrival offset (s) per request id: loadgen trace, or the official sample's seeded schedule."""
    t = d / "trace.json"
    if t.exists() and not official_sample:
        return {r["id"]: r["offset"] for r in json.loads(t.read_text())["requests"]}
    tasks = json.loads((d / "tasks.json").read_text())
    stage = tasks["stages"][0]
    if stage.get("type", "poisson") != "poisson" or stage.get("name") != "sample":
        return None
    rng = random.Random(f"{tasks['seed']}:sample:arrival")       # bench.build_requests, RATE_RPS = 0.1
    out, now = {}, 0.0
    for r in sorted(stage["requests"], key=lambda r: r["seq"]):
        now += rng.expovariate(0.1)
        out[r["id"]] = now
    return out


def book_of(rid: str) -> str:
    return rid.split("/")[1] if rid.count("/") >= 2 else rid


def classify(cand: dict, ref: dict, arr: dict | None, factor: float = 10.0) -> dict:
    rr = slo_eval.request_ratios(cand, ref)
    ready = {}                                   # book -> time its first token of any request came out
    if arr:
        for i, c in cand["reqs"].items():
            if c.get("error") or c.get("ttft_ms") is None or i not in arr:
                continue
            b = book_of(i)
            ready[b] = min(ready.get(b, float("inf")), arr[i] + c["ttft_ms"] / 1e3)
    first = {}                                   # book -> id of its first arrival
    if arr:
        for i in sorted(arr, key=arr.get):
            first.setdefault(book_of(i), i)
    rows = []
    for i, x in rr.items():
        c, r = cand["reqs"][i], ref["reqs"].get(i, {})
        row = {"id": i, "kind": c.get("kind"), "output_tokens": c.get("output_tokens"),
               "ttft_s": None if c.get("ttft_ms") is None else round(c["ttft_ms"] / 1e3, 3),
               "ref_ttft_s": None if not r.get("ttft_ms") else round(r["ttft_ms"] / 1e3, 3),
               "ttft_ratio": None if x["ttft"] is None else round(x["ttft"], 2),
               "tpot_ms": c.get("tpot_ms"), "ref_tpot_ms": r.get("tpot_ms"),
               "tpot_ratio": None if x["tpot"] is None else round(x["tpot"], 2), "causes": [], "stall_s": None}
        if x["ttft"] is not None and x["ttft"] > factor:
            b = book_of(i)
            if arr is None or i not in arr:
                row["causes"].append("ttft_unclassified(no arrival trace)")
            elif first.get(b) == i:
                row["causes"].append("cold_queued")
                row["stall_s"] = round(c["ttft_ms"] / 1e3 - (r.get("ttft_ms") or 0) / 1e3, 2)
            elif arr[i] < ready.get(b, float("inf")) - 1e-6:
                wait = ready[b] - arr[i]
                own = (ref["reqs"].get(first.get(b), {}).get("ttft_ms") or 0) / 1e3   # the book's cold prefill
                row["causes"].append("prefix_in_flight" if (own and wait <= 1.25 * own) else "prefix_queued")
                row["stall_s"] = round(wait, 2)
                extra = arr[i] + c["ttft_ms"] / 1e3 - ready[b]
                if extra > factor * (r.get("ttft_ms") or 0) / 1e3:       # late even counted from the prefix
                    row["causes"].append("warm_delayed")
            else:
                row["causes"].append("warm_delayed")
                row["stall_s"] = round(c["ttft_ms"] / 1e3 - (r.get("ttft_ms") or 0) / 1e3, 2)
        if x["tpot"] is not None and x["tpot"] > factor:
            n = c.get("output_tokens") or 0
            row["causes"].append("tiny_answer" if x["tiny"] else
                                 "stalled_short" if n <= SHORT_TOKENS else "paced_long")
        if row["causes"]:
            rows.append(row)
    clusters = collections.Counter(c for row in rows for c in row["causes"])
    n = len(rr)
    return {"candidate": cand["dir"], "reference": ref["dir"], "factor": factor, "num_requests": n,
            "violating_requests": len(rows), "joint_attainment": round(1 - len(rows) / n, 4) if n else 0.0,
            "arrival_trace": arr is not None, "clusters": dict(clusters),
            "unavoidable_under_this_reference": sum(1 for row in rows if row["causes"] == ["prefix_in_flight"]),
            "rows": sorted(rows, key=lambda r: -(max(r["ttft_ratio"] or 0, r["tpot_ratio"] or 0)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cand")
    ap.add_argument("ref")
    ap.add_argument("--factor", type=float, default=10.0)
    ap.add_argument("--official-sample", action="store_true", help="arrivals from the official seed, not trace.json")
    ap.add_argument("--json")
    a = ap.parse_args()
    cand, ref = gates.load_run(a.cand), gates.load_run(a.ref)
    res = classify(cand, ref, arrivals(Path(a.cand), cand["reqs"], a.official_sample), a.factor)
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))
    print(f"{res['violating_requests']} of {res['num_requests']} requests over {a.factor:g}x "
          f"(attainment {100 * res['joint_attainment']:.0f}%) | clusters {res['clusters']} | only prefix_in_flight "
          f"(no scheduler can avoid it under this reference): {res['unavoidable_under_this_reference']}")
    print("| Request | TTFT Ratio | TPOT Ratio | Primary Cause | Critical Stall | Out tokens |\n|---|---:|---:|---|---:|---:|")
    for r in res["rows"]:
        f = lambda v: "-" if v is None else f"{v:.2f}x"   # noqa: E731
        st = "-" if r["stall_s"] is None else f"{r['stall_s']:.1f} s"
        print(f"| {r['id']} | {f(r['ttft_ratio'])} | {f(r['tpot_ratio'])} | {' + '.join(r['causes'])} | {st} | "
              f"{r['output_tokens']} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())

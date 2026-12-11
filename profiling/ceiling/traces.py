#!/usr/bin/env python3
"""Workloads and measured step times from the A100 run directories (CPU only; reads files, measures nothing).

Run directories (all on an A100 80GB PCIe RunPod pod; none on the 40GB evaluator card):
  requests.jsonl   client view per request: input / output tokens, ttft_s, e2e_s, sent_s, done_s (loadgen runs)
  trace.json       loadgen arrival schedule (offset per request, relative to the client's t0)
  server.log       `[hermes] step t,dt,pf_tok,pf_req,dec_tok,dec_req,run,wait,...` (engine monotonic clock, one line per
                   engine step, HERMES_STEP_TRACE) and `[hermes] req {...}` (engine view per request: s0 = first
                   schedule, ft = first token, end, prompt, out, hit_gpu, hit_host) -- only in traced runs
  metrics.prom     vLLM counters

`steps(run)` rebuilds, for every engine step, which request each prefill token belongs to and at which context it was
computed (needed for the causal-pair count), assuming the scheduler fills a step's prefill budget with the running
prefills in the order they were first scheduled (vLLM v1: running requests first, in order). The reconstruction is
checked against the logged per-step token counts and the per-request prompt lengths (`check` in the result).
"""
from __future__ import annotations

import bisect
import collections
import json
import pathlib
import statistics
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "benchmarks" / "analysis"))
import common  # noqa: E402
import critical_path as cp  # noqa: E402  (parse_log, spec_rows_as_decode, reattribute, blocked_reason)

R = "results/a100pod/"
RUNS = {
    # T8: 22 requests, one 71K-209K-token document each, Poisson 0.1 req/s (loadgen t8-overload, seed 777)
    "t8_golden": R + "20261211-rc9-holdout/release-no-reuse",        # v1.3.5 = rc9 (submitted), no step trace
    "t8_ref": R + "20261211-rc9-holdout/release-no-reuse-ref",       # uncapped BF16 stock, each request alone, cold
    "t8_rc11_trace": R + "20261211-s2/nr-cand",                      # hermes:v1.3.2-rc11, step + request trace
    "t8_golden_trace": R + "20261212-core-ab/base-nr-trace",         # golden + step trace (pod of 12-12, pending)
    # T2: the 60 public-sample requests (10 books x 6) sent at once (loadgen t2-burst, seed 777)
    "t2_golden": R + "20261211-rc9-core/release-burst",
    "t2_golden_repeat": R + "20261211-rc9-core/release-burst-repeat",
    "t2_golden_shuffled": R + "20261211-rc9-core/release-burst-shuffled",
    "t2_trace": R + "20261211-mtpw/w03s-base",                       # hermes:v1.3.4-mtpw2 with MTP-W OFF (rc11 base)
    # public sample: official client, Poisson 0.1 req/s, seed 20261201
    "public_golden": R + "20261211-rc9-core/release-official",
    "public_ref": R + "20261211-rc9-core/release-ref",
    "public_trace": R + "20261210/official-next",                    # v1.3.2-era build, request + step trace
}


def run_path(key_or_path: str) -> pathlib.Path:
    p = RUNS.get(key_or_path, key_or_path)
    return common.records_root() / p


def exists(key: str) -> bool:
    return (run_path(key) / "requests.jsonl").exists()


def client_requests(run) -> list[dict]:
    run = run_path(run) if isinstance(run, str) else run
    reqs = [json.loads(l) for l in open(run / "requests.jsonl")]
    try:
        offs = {r["id"]: r for r in json.load(open(run / "trace.json")).get("requests", [])}
    except (OSError, ValueError):
        offs = {}
    for r in reqs:
        o = offs.get(r["id"], {})
        r["offset"] = o.get("offset", r.get("sent_s"))
        r["max_tokens"] = o.get("max_tokens")
    return reqs


def engine_requests(run) -> list[dict]:
    """`[hermes] req` records without the 1-token start-up probe, sorted by first schedule."""
    run = run_path(run) if isinstance(run, str) else run
    _, _, ereqs = cp.parse_log(run / "server.log")
    ereqs = [e for e in ereqs if not (e["prompt"] <= 1 and e.get("max_tokens") == 1)]
    return sorted(ereqs, key=lambda e: e["s0"])


def summary(run) -> dict:
    run = run_path(run) if isinstance(run, str) else run
    d = json.load(open(run / "summary.json"))
    return d.get("overall") or next(iter(d["stages"].values()))


def kv_pool_tokens(run) -> int | None:
    run = run_path(run) if isinstance(run, str) else run
    for line in open(run / "server.log", errors="replace"):
        i = line.find("GPU KV cache size: ")
        if i >= 0:
            return int(line[i + 19:].split(" ")[0].replace(",", ""))
    return None


def makespan_from_first_send(run) -> dict:
    """Client clock: first send -> last completion (loadgen runs carry sent_s / done_s)."""
    reqs = client_requests(run)
    if all("sent_s" in r and r["sent_s"] is not None for r in reqs):
        s0 = min(r["sent_s"] for r in reqs)
        s1 = max(r["done_s"] for r in reqs)
        return {"first_send_s": s0, "last_done_s": s1, "makespan_s": s1 - s0, "n": len(reqs),
                "qps_from_first_send": len(reqs) / (s1 - s0), "client_duration_s": summary(run)["duration_s"],
                "qps_reported": summary(run)["req_throughput"]}
    return {"makespan_s": summary(run)["duration_s"], "n": len(reqs), "qps_reported": summary(run)["req_throughput"],
            "note": "official client: no send timestamps; duration = client start -> last completion"}


# ---------------------------------------------------------------------------------------------------------------
# workloads: per request arrival, prompt tokens, cached prefix, output tokens, cold single-run reference
# ---------------------------------------------------------------------------------------------------------------
def _match_engine(creqs, ereqs):
    """client request id -> engine record, matched by prompt length in arrival order."""
    pool = collections.defaultdict(list)
    for e in sorted(ereqs, key=lambda e: e["arrival"]):
        pool[e["prompt"]].append(e)
    out = {}
    for c in sorted(creqs, key=lambda c: (c["offset"] if c["offset"] is not None else 0)):
        lst = pool.get(c["input_tokens"])
        if lst:
            out[c["id"]] = lst.pop(0)
    return out


def ref_ttft_fit(ref_runs=("t8_ref", "public_ref", R + "20261211-rc9-holdout/release-holdout-ref")) -> dict:
    """Least squares TTFT = a x (n / 100K) + b x (n / 100K)^2 over the cold single-run references (uncapped stock
    BF16, every request alone). Duplicated prompts are averaged first."""
    by_n = collections.defaultdict(list)
    srcs = []
    for k in ref_runs:
        p = run_path(k)
        if not (p / "requests.jsonl").exists():
            continue
        srcs.append(common.rel(p))
        for r in client_requests(p):
            if r.get("error") is None and r.get("ttft_s"):
                by_n[r["input_tokens"]].append(r["ttft_s"])
    n = np.array(sorted(by_n)) / 1e5
    y = np.array([statistics.mean(by_n[k]) for k in sorted(by_n)])
    A = np.stack([n, n * n], 1)
    (a, b), *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ np.array([a, b])
    return {"tag": common.MEASURED + " (fit = MODEL)", "sources": srcs, "prompts": len(n),
            "n_min": int(n.min() * 1e5), "n_max": int(n.max() * 1e5), "a_s_per_100k": float(a),
            "b_s_per_100k_sq": float(b), "max_abs_rel_residual": float(np.max(np.abs(res / y))),
            "formula": "TTFT_ref(n) = a x (n/1e5) + b x (n/1e5)^2"}


def ref_tpot_line() -> dict:
    """The S12 reference TPOT line (uncapped BF16 stock, cold, alone; A100 80GB PCIe 2026-12-10), as baked into the
    production config (HERMES_SLO_REF_DEC0 / _CTX)."""
    return {"tag": common.MEASURED, "source": "configs/production/submission.yaml (HERMES_SLO_REF_DEC0 / "
            "HERMES_SLO_REF_DEC_CTX; measured 2026-12-10, residual <= 0.5% per the config header)",
            "dec0_s": 0.01186, "per_Mtok_s": 0.01986}


def workload(name: str, *, golden: str | None = None, hits_from: str | None = None, ref: str | None = None) -> dict:
    """name in t8 | t2 | public. Prompt / output tokens and arrival offsets from the golden run, prefix hits from the
    traced run of the same prompts (engine records), reference TTFT / TPOT per request from the reference run."""
    golden = golden or {"t8": "t8_golden", "t2": "t2_golden", "public": "public_golden"}[name]
    hits_from = hits_from or {"t8": "t8_rc11_trace", "t2": "t2_trace", "public": "public_trace"}[name]
    ref = ref or {"t8": "t8_ref", "t2": "public_ref", "public": "public_ref"}[name]
    creqs = client_requests(golden)
    hit_map = {}
    if (run_path(hits_from) / "server.log").exists():
        m = _match_engine(client_requests(hits_from), engine_requests(hits_from))
        hit_map = {k: v["hit_gpu"] + v["hit_host"] for k, v in m.items()}
        hit_arrival = {k: v["arrival"] for k, v in m.items()}
    refs = {r["id"]: r for r in client_requests(ref)} if (run_path(ref) / "requests.jsonl").exists() else {}
    # arrival offsets: loadgen schedule; the official client has none -> engine arrival epochs of the traced run
    offs = [r["offset"] for r in creqs]
    if any(o is None for o in offs):
        a0 = min(hit_arrival.values())
        for r in creqs:
            r["offset"] = hit_arrival[r["id"]] - a0
    t0 = min(r["offset"] for r in creqs)
    reqs = []
    for r in sorted(creqs, key=lambda r: r["offset"]):
        rf = refs.get(r["id"], {})
        rt = None
        if rf.get("output_tokens", 0) > 1 and rf.get("e2e_s") and rf.get("ttft_s"):
            rt = (rf["e2e_s"] - rf["ttft_s"]) / (rf["output_tokens"] - 1)
        reqs.append({"id": r["id"], "arrival": round(r["offset"] - t0, 4), "n": r["input_tokens"],
                     "hit": hit_map.get(r["id"], 0), "out": r["output_tokens"], "max_tokens": r.get("max_tokens"),
                     "ref_ttft": rf.get("ttft_s"), "ref_tpot": rt, "ttft": r.get("ttft_s"), "e2e": r.get("e2e_s")})
    n = sum(r["n"] for r in reqs)
    comp = sum(r["n"] - r["hit"] for r in reqs)
    return {"name": name, "golden": common.rel(run_path(golden)), "hits_from": common.rel(run_path(hits_from)),
            "reference": common.rel(run_path(ref)), "requests": reqs, "num_requests": len(reqs),
            "prompt_tokens": n, "computed_prompt_tokens": comp, "reused_tokens": n - comp,
            "output_tokens": sum(r["out"] for r in reqs),
            "causal_pairs_per_layer": sum(_pairs(r["hit"], r["n"]) for r in reqs),
            "arrival_window_s": max(r["arrival"] for r in reqs),
            "measured": makespan_from_first_send(golden)}


def _pairs(start, end):
    return (end * (end + 1) - start * (start + 1)) // 2


# ---------------------------------------------------------------------------------------------------------------
# step trace reconstruction
# ---------------------------------------------------------------------------------------------------------------
def steps(run) -> dict:
    """Every engine step of a traced run with its prefill parts (request, tokens, context), decode rows and their
    context, class (critical_path.py rules) and attributed wall time. Times on the engine monotonic clock and on the
    client clock (anchor = median of client first-token time - engine first-token time over the requests)."""
    run = run_path(run) if isinstance(run, str) else run
    raw, mems, _ = cp.parse_log(run / "server.log")
    m = cp.SPEC.search((run / "server.log").read_text(errors="replace"))
    raw = cp.spec_rows_as_decode(raw, int(m[1]) if m else 0)
    ereqs = engine_requests(run)
    creqs = client_requests(run)
    cmatch = _match_engine(creqs, ereqs)
    # anchor engine clock -> client clock
    offs = []
    for c in creqs:
        e = cmatch.get(c["id"])
        if e and c.get("ttft_s") is not None and c.get("offset") is not None:
            offs.append((c["offset"] + c["ttft_s"]) - e["ft"])
    anchor = statistics.median(offs) if offs else None
    spread = (min(offs) - anchor, max(offs) - anchor) if offs else None
    # first step of the workload: the first step that ends after the first real request was scheduled
    s_first = min(e["s0"] for e in ereqs)
    k0 = next(k for k, v in enumerate(raw) if v[0] > s_first)
    rem = {id(e): e["prompt"] - e["hit_gpu"] - e["hit_host"] for e in ereqs}
    done_tok = {id(e): 0 for e in ereqs}
    gen = {id(e): 0 for e in ereqs}
    rows, mism = [], 0
    for k in range(k0, len(raw)):
        v = raw[k]
        t1, dt, pf, pr, dc, dr, nrun, wait = v[:8]
        t0 = t1 - dt
        if k == k0:                       # its dt includes the idle time before the workload: start at s0
            t0 = max(t0, s_first)
        parts, left = [], int(pf)
        for e in ereqs:                   # running prefills in first-schedule order
            if left <= 0:
                break
            if e["s0"] < t1 + 1e-6 and rem[id(e)] > 0:
                take = min(left, rem[id(e)])
                ctx = e["hit_gpu"] + e["hit_host"] + done_tok[id(e)]
                parts.append((e["id"], take, ctx, take == rem[id(e)]))
                rem[id(e)] -= take
                done_tok[id(e)] += take
                left -= take
        if left:
            mism += 1
        decs = [e for e in ereqs if e["ft"] < t1 - 1e-6 and e["end"] >= t1 - 1e-6 and e["out"] > 1]
        dctx = 0
        for e in decs[: int(dr)] if dr else []:
            gen[id(e)] += 1
            dctx += e["prompt"] + gen[id(e)]
        if pf and not dc:
            cls = "prefill-only"
        elif pf:
            cls = "mixed"
        elif dc:
            cls = "decode-only, nothing waiting" if wait <= 0 else \
                "decode-only, blocked, " + cp.blocked_reason(v, 0.9, None)
        else:
            cls = "empty/idle (waiting>0)" if wait > 0 else "empty/idle"
        mt = v[15:18] if len(v) >= 18 else (None, None, None)
        rows.append({"k": k, "t0": t0, "t1": t1, "dt": t1 - t0, "cls": cls, "pf_tok": int(pf), "pf_req": int(pr),
                     "dec_tok": int(dc), "dec_req": int(dr), "waiting": int(wait), "parts": parts,
                     "pairs": sum(_chunk_pairs(n, c) for _, n, c, _ in parts),
                     "sampled": sum(1 for p in parts if p[3]) + int(dr), "dec_ctx": dctx,
                     "seqs": len(parts) + int(dr), "wait_out": mt[2], "launch": mt[1]})
    cp.reattribute(rows)
    left_over = {e["id"]: r for e in ereqs if (r := rem[id(e)])}
    return {"run": common.rel(run), "rows": rows, "engine_requests": ereqs, "client_requests": creqs,
            "client_match": {k: v["id"] for k, v in cmatch.items()}, "anchor_engine_to_client_s": anchor,
            "anchor_spread_s": spread, "kv_pool_tokens": kv_pool_tokens(run),
            "check": {"steps_with_unassigned_prefill_tokens": mism, "requests_with_prefill_left": left_over,
                      "prefill_tokens_logged": sum(r["pf_tok"] for r in rows),
                      "prefill_tokens_expected": sum(e["prompt"] - e["hit_gpu"] - e["hit_host"] for e in ereqs)}}


def _chunk_pairs(n, ctx):
    return n * ctx + n * (n + 1) // 2


def fit_step_model(st: dict) -> dict:
    """Least squares on the attributed step times of one traced run (MEASURED times, MODEL fit).
    prefill-carrying: dt = c0 + c_tok x prefill tokens + c_pair x pairs per full-attention layer + c_dec x decode rows
    decode-only:      dt = d0 + d_row x (rows - 1) + d_ctx x (decode context, Mtok)"""
    rows = [r for r in st["rows"] if r["dt_attr"] < 3.0]
    pf = [r for r in rows if r["pf_tok"] >= 1024]
    A = np.array([[1.0, r["pf_tok"], r["pairs"], r["dec_req"]] for r in pf])
    y = np.array([r["dt_attr"] for r in pf])
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    rp = y - A @ c
    dec = [r for r in rows if not r["pf_tok"] and r["dec_req"] and r["dt_attr"] < 0.08]
    B = np.array([[1.0, r["dec_req"] - 1, r["dec_ctx"] / 1e6] for r in dec])
    z = np.array([r["dt_attr"] for r in dec])
    d, *_ = np.linalg.lstsq(B, z, rcond=None)
    rd = z - B @ d
    full = [r for r in pf if r["pf_tok"] >= 7000]
    return {"run": st["run"], "tag": common.MEASURED + " step times, MODEL fit",
            "prefill": {"c0_s": float(c[0]), "c_tok_s": float(c[1]), "c_pair_s": float(c[2]), "c_dec_s": float(c[3]),
                        "steps": len(pf), "median_abs_rel_err": float(np.median(np.abs(rp / y))),
                        "sum_measured_s": float(y.sum()), "sum_fit_s": float((A @ c).sum())},
            "decode": {"d0_s": float(d[0]), "d_row_s": float(d[1]), "d_ctx_s_per_Mtok": float(d[2]), "steps": len(dec),
                       "median_abs_rel_err": float(np.median(np.abs(rd / z)))},
            "full_chunks": {"steps": len(full), "median_s": statistics.median(r["dt_attr"] for r in full) if full else None,
                            "tokens_median": statistics.median(r["pf_tok"] for r in full) if full else None}}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="t8_rc11_trace")
    a = ap.parse_args()
    st = steps(a.run)
    print(json.dumps(st["check"], indent=1), st["anchor_engine_to_client_s"], st["anchor_spread_s"])
    print(json.dumps(fit_step_model(st), indent=1))

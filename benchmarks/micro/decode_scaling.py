#!/usr/bin/env python3
"""Controlled serving microbenchmarks against a running HERMES server (profiling plan P01-P05, P08):

  cold  CTXxN    N concurrent requests with distinct random-token prompts of CTX tokens (no shared prefix);
                 P01 cold prefill (N=1), P03 single decode, P04 batched decode (N>1)
  warm  CTX      the prompt of the earlier cold CTXx1 case with a different 64-token tail (P02 prefix reuse)
  share CTXxN    N concurrent requests sharing a CTX-token prefix, distinct 256-token tails (P05, S3 defer)
  reload CTX     the earlier cold CTXx1 prompt again after other cases filled the pool (P08 evict/reload)

Prompts are token-id lists (exact lengths, no tokenizer), seeded; ignore_eos makes every request decode exactly
--max-tokens tokens. This is a synthetic benchmark (not the evaluation workload): outputs are not scored.
Per case the client records wall windows (epoch), TTFT and the per-request inter-token gaps; with --server-log the
engine step lines of each window (HERMES_STEP_TRACE) give the decode-only step time at batch N and the prefill rate.
Usage: decode_scaling.py --base URL --out FILE [--server-log server.log] [--cases ...]"""
import argparse
import json
import random
import statistics
import threading
import time
import urllib.request

DEFAULT = ("cold:8192x1,cold:32768x1,cold:65536x1,cold:131072x1,cold:200000x1,warm:131072,cold:32768x2,"
           "cold:32768x4,cold:32768x8,cold:16384x16,cold:120000x2,share:65536x4,reload:65536")


def prompt_ids(seed, n):
    rng = random.Random(seed)
    return [rng.randrange(1000, 150000) for _ in range(n)]


def stream(base, model, ids, max_tokens, res):
    body = {"model": model, "prompt": ids, "max_tokens": max_tokens, "temperature": 0.0, "ignore_eos": True,
            "stream": True}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    times = []
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            for line in r:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("choices") and d["choices"][0].get("text"):
                    times.append(time.time())
        res.update(ok=True, t0=t0, ttft=(times[0] - t0) if times else None, end=time.time(),
                   gaps=[b - a for a, b in zip(times, times[1:])], chunks=len(times))
    except Exception as e:  # noqa: BLE001
        res.update(ok=False, t0=t0, error=f"{type(e).__name__}: {e}", end=time.time())


def run_case(base, model, prompts, max_tokens):
    res = [{} for _ in prompts]
    th = [threading.Thread(target=stream, args=(base, model, p, max_tokens, r)) for p, r in zip(prompts, res)]
    t0 = time.time()
    for t in th:
        t.start()
    for t in th:
        t.join()
    return t0, time.time(), res


def parse_steps(path):
    steps, off = [], []
    pend = None
    for line in open(path, errors="replace"):
        i = line.find("[hermes] step ")
        if i >= 0:
            try:
                v = [float(x) for x in line[i + 14:].split(",")]
            except ValueError:
                continue
            steps.append(v)
            if pend is not None:
                off.append(pend - v[0])
                pend = None
            continue
        i = line.find("[hermes] memtrace ")
        if i >= 0:
            try:
                pend = json.loads(line[i + 18:])["t"]
            except (ValueError, KeyError):
                pend = None
    return steps, (statistics.median(off) if off else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="submission")
    ap.add_argument("--out", required=True)
    ap.add_argument("--server-log")
    ap.add_argument("--cases", default=DEFAULT)
    ap.add_argument("--max-tokens", type=int, default=160)
    a = ap.parse_args()
    cold = {}
    out = {"cases": []}
    for spec in a.cases.split(","):
        kind, arg = spec.split(":")
        if kind == "cold":
            ctx, n = (int(x) for x in arg.split("x"))
            prompts = [prompt_ids(hash((ctx, n, i)) & 0xffffffff, ctx) for i in range(n)]
            if n == 1:
                cold[ctx] = prompts[0]
        elif kind in ("warm", "reload"):
            ctx, n = int(arg), 1
            base_p = cold.get(ctx) or prompt_ids(ctx, ctx)
            prompts = [base_p[:-64] + prompt_ids(7, 64)] if kind == "warm" else [base_p]
        elif kind == "share":
            ctx, n = (int(x) for x in arg.split("x"))
            pre = prompt_ids(ctx * 31 + n, ctx)
            prompts = [pre + prompt_ids(1000 + i, 256) for i in range(n)]
        else:
            raise SystemExit(f"unknown case {spec}")
        t0, t1, res = run_case(a.base, a.model, prompts, a.max_tokens)
        rec = {"case": spec, "kind": kind, "ctx": ctx, "n": n, "t0": t0, "t1": t1,
               "ok": sum(1 for r in res if r.get("ok")), "ttft_s": [round(r["ttft"], 3) for r in res if r.get("ttft")],
               "tpot_ms_median": [round(1e3 * statistics.median(r["gaps"]), 2) for r in res if r.get("gaps")],
               "last_gaps_ms_median": [round(1e3 * statistics.median(r["gaps"][-48:]), 2) for r in res
                                       if r.get("gaps")],
               "errors": [r["error"] for r in res if not r.get("ok")]}
        out["cases"].append(rec)
        print(json.dumps(rec)[:400], flush=True)
        json.dump(out, open(a.out, "w"), indent=1)
        time.sleep(1.0)
    if a.server_log:
        steps, off = parse_steps(a.server_log)
        for rec in out["cases"]:
            if off is None:
                rec["engine"] = "NOT MEASURED (no memtrace offset)"
                continue
            m0, m1 = rec["t0"] - off, rec["t1"] - off
            win = [s for s in steps if m0 <= s[0] <= m1 + 0.5]
            dec = [s[1] for s in win if s[2] == 0 and s[4] > 0 and int(s[5]) == rec["n"] and s[1] < 1.0]
            pf = [s for s in win if s[2] > 0 and s[4] == 0]
            rec["engine"] = {
                "steps": len(win),
                "decode_only_at_n": len(dec),
                "decode_step_ms_p50": round(1e3 * statistics.median(dec), 3) if dec else None,
                "decode_step_ms_p10": round(1e3 * sorted(dec)[len(dec) // 10], 3) if dec else None,
                "decode_step_ms_p90": round(1e3 * sorted(dec)[9 * len(dec) // 10], 3) if dec else None,
                "prefill_only_steps": len(pf),
                "prefill_only_tok_per_s": round(sum(s[2] for s in pf[1:]) / max(1e-9, sum(s[1] for s in pf[1:])))
                if len(pf) > 1 else None}
        json.dump(out, open(a.out, "w"), indent=1)
    for rec in out["cases"]:
        print(rec["case"], json.dumps(rec.get("engine"))[:300])


if __name__ == "__main__":
    main()

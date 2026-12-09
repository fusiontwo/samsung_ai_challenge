#!/usr/bin/env python3
"""Diagnostic (NOT a benchmark and NOT the official client): first-token logprobs of chosen requests of the seeded
extended workload, sent one at a time with their own prompt, temperature 0 and a 4-token limit.

Purpose: when a multiple-choice answer differs between two runs of the same prompt, tell a near-tie of the model
(top-2 first-token logprobs a few hundredths apart: any change of floating-point summation order can flip it) from a
real change of the computation (a clear margin that a run still gets wrong).

usage: logprob_margin.py --base-url http://127.0.0.1:18000 --tokenizer MODEL_DIR --books heldout:10 --seed 303 \
           --ids en_sum_next/1/0 [--top 10] [--out margin.json]
The raw prompt is never written; the output holds ids, the first two characters of the answer, token strings and logprobs.
"""
import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/stress"))
import loadgen  # noqa: E402  (imports the official, unmodified generator)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="submission")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--books", default="heldout:10")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--out")
    a = ap.parse_args()
    la = argparse.Namespace(books=a.books, seed=a.seed, max_tokens=loadgen.bench.MAX_TOKENS,
                            short_max_tokens=loadgen.bench.SHORT_MAX_TOKENS, next_per_book=loadgen.bench.NEXT_PER_BOOK,
                            blank_per_book=loadgen.bench.BLANK_PER_BOOK, kinds=None, max_input_tokens=262144,
                            order="official", limit=None, arrival="burst", rate=0.1, burst=60)
    tok = loadgen.AutoTokenizer.from_pretrained(a.tokenizer)
    _, reqs = loadgen.build(tok, la)
    keep = a.ids.split(",")
    rows = []
    for rid in keep:
        r = next((x for x in reqs if x["id"] == rid), None)
        if r is None:
            print(f"[margin] {rid}: not in the workload", flush=True)
            continue
        for rep in range(a.repeat):
            body = json.dumps({"model": a.model, "prompt": r["prompt"], "max_tokens": 4, "temperature": 0.0,
                               "logprobs": a.top, "stream": False}).encode()
            req = urllib.request.Request(a.base_url.rstrip("/") + "/v1/completions", data=body,
                                         headers={"Content-Type": "application/json"})
            try:
                d = json.load(urllib.request.urlopen(req, timeout=3600))
            except Exception as e:  # keep the failure in the output
                body = e.read().decode(errors="replace")[:300] if hasattr(e, "read") else ""
                rows.append({"id": rid, "rep": rep, "error": f"{type(e).__name__}: {e} {body}"[:500]})
                print(f"[margin] {rid}: {rows[-1]['error']}", flush=True)
                continue
            ch = d["choices"][0]
            top = (ch.get("logprobs") or {}).get("top_logprobs") or [{}]
            first = sorted(top[0].items(), key=lambda kv: -kv[1])
            row = {"id": rid, "rep": rep, "input_tokens": r["input_tokens"], "gold_first": str(r["gold"])[:2],
                   "text": (ch.get("text") or "")[:2], "first_token_top": [[t, round(lp, 4)] for t, lp in first],
                   "margin_top1_top2": round(first[0][1] - first[1][1], 4) if len(first) > 1 else None}
            rows.append(row)
            print(f"[margin] {rid} rep {rep}: text={row['text']!r} gold={row['gold_first']!r} "
                  f"top={row['first_token_top'][:5]} margin={row['margin_top1_top2']}", flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Characterise the official sample workload without modifying the official client.

Builds the 60 requests with the vendored `bench.build_requests` and records, per request:
input tokens, max_tokens, prompt sha256, arrival offset, and the longest token prefix shared with any
*earlier* request (what a prefix cache could reuse). No prompt text or gold answers are written.

Usage: analyze_official.py --tokenizer MODEL_DIR --out results/workload_analysis/official_sample.json
"""
import argparse
import hashlib
import json
import os
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))


def common_prefix(a, b):
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    import bench  # official, unmodified
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    seed = args.seed if args.seed is not None else bench.SEED
    reqs = bench.build_requests(tok, seed)
    ids = [tok.encode(r["prompt"], add_special_tokens=False) for r in reqs]

    rows = []
    for i, r in enumerate(reqs):
        shared = max((common_prefix(ids[i], ids[j]) for j in range(i)), default=0)
        rows.append({"seq": r["seq"], "id": r["id"], "kind": r["kind"], "ref": r["ref"],
                     "input_tokens": len(ids[i]), "max_tokens": r["max_tokens"],
                     "offset_s": round(r["offset"], 3), "shared_prefix_with_earlier": shared,
                     "prompt_sha256": hashlib.sha256(r["prompt"].encode()).hexdigest()})

    lens = [r["input_tokens"] for r in rows]
    total_in = sum(lens)
    reusable = sum(r["shared_prefix_with_earlier"] for r in rows)
    summary = {
        "seed": seed, "num_requests": len(rows), "rate_rps": bench.RATE_RPS,
        "input_tokens": {"min": min(lens), "median": statistics.median(lens), "max": max(lens), "sum": total_in},
        "over_262144": sum(l > 262144 for l in lens),
        "max_tokens_sum": sum(r["max_tokens"] for r in rows),
        "prefix_reusable_tokens": reusable, "prefix_reusable_fraction": round(reusable / total_in, 4),
        "last_arrival_s": rows[-1]["offset_s"],
        "per_book": {},
    }
    for ref in sorted({r["ref"] for r in rows}):
        b = [r for r in rows if r["ref"] == ref]
        summary["per_book"][str(ref)] = {"requests": len(b), "max_input": max(x["input_tokens"] for x in b),
                                         "shared_prefix": min(x["shared_prefix_with_earlier"] for x in b[1:]) if len(b) > 1 else 0}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"summary": summary, "requests": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

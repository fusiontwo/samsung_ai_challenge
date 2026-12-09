#!/usr/bin/env python3
"""Offline acceptance study of prompt-lookup (n-gram) speculative decoding on recorded greedy outputs.

Greedy decoding with exact target verification emits the same tokens as plain decoding (up to batch-shape numerics), so
the number of target forwards a request would need follows from its recorded output alone: at each step the proposer
looks for the longest suffix n-gram (n in [nmin, nmax]) of prompt+output-so-far earlier in that context and proposes
the k tokens that followed it; the target accepts the matching prefix and adds one token. Reports tokens per target
forward per request kind. Outputs are re-tokenized from text (estimate). Usage:
  ngram_accept.py RUN_DIR [--books official --seed 777]   (RUN_DIR has requests.jsonl of a loadgen run)
"""
import argparse
import collections
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/stress"))
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))


def find_proposal(ctx, nmin, nmax, k, latest=True):
    """Longest suffix n-gram (nmax..nmin) of ctx that occurs earlier in ctx -> the k tokens after that occurrence."""
    L = len(ctx)
    for n in range(min(nmax, L - 1), nmin - 1, -1):
        suf = tuple(ctx[L - n:])
        idx = INDEX[n].get(suf)
        if not idx:
            continue
        # occurrences ending before L (positions are start indices)
        cands = [p for p in idx if p + n < L]
        if not cands:
            continue
        p = cands[-1] if latest else cands[0]
        return ctx[p + n:p + n + k]
    return []


INDEX = {}


def simulate(prompt, out, nmin, nmax, k, latest=True):
    global INDEX
    ctx = list(prompt)
    INDEX = {n: collections.defaultdict(list) for n in range(nmin, nmax + 1)}
    for n in range(nmin, nmax + 1):
        for i in range(len(ctx) - n + 1):
            INDEX[n][tuple(ctx[i:i + n])].append(i)

    def push(tok):
        ctx.append(tok)
        L = len(ctx)
        for n in range(nmin, nmax + 1):
            if L >= n:
                INDEX[n][tuple(ctx[L - n:])].append(L - n)
    steps, t, accepted = 0, 0, 0
    while t < len(out):
        prop = find_proposal(ctx, nmin, nmax, k, latest)
        a = 0
        while a < len(prop) and t + a < len(out) and prop[a] == out[t + a]:
            a += 1
        new = out[t:t + a + 1]
        for tok in new:
            push(tok)
        t += len(new)
        accepted += a
        steps += 1
    return steps, accepted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--books", default="official")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--k", default="1,2,3,4,5")
    ap.add_argument("--n", default="2-4")
    a = ap.parse_args()
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    import loadgen
    tok = AutoTokenizer.from_pretrained(os.path.expanduser("~/models/Qwen3.5-9B"))
    la = loadgen.argparse.Namespace(books=a.books, seed=a.seed, max_tokens=loadgen.bench.MAX_TOKENS,
                                    short_max_tokens=loadgen.bench.SHORT_MAX_TOKENS,
                                    next_per_book=loadgen.bench.NEXT_PER_BOOK, blank_per_book=loadgen.bench.BLANK_PER_BOOK,
                                    kinds=None, max_input_tokens=262144, order="official", limit=None, arrival="burst",
                                    rate=0.1, burst=60)
    _, reqs = loadgen.build(tok, la)
    prompts = {r["id"]: r["prompt"] for r in reqs}
    recs = [json.loads(l) for l in open(Path(a.run_dir, "requests.jsonl"))]
    nmin, nmax = (int(x) for x in a.n.split("-"))
    ks = [int(x) for x in a.k.split(",")]
    res = collections.defaultdict(lambda: collections.Counter())
    for r in recs:
        if r["id"] not in prompts or not r["output"]:
            continue
        p = tok(prompts[r["id"]], add_special_tokens=False)["input_ids"]
        o = tok(r["output"], add_special_tokens=False)["input_ids"]
        kind = "sum" if r["kind"] == "en_sum" else "short"
        for k in ks:
            s, acc = simulate(p, o, nmin, nmax, k)
            c = res[(kind, k)]
            c["tokens"] += len(o)
            c["steps"] += s
            c["accepted"] += acc
            c["proposed_steps"] += 1
    out = {}
    for (kind, k), c in sorted(res.items()):
        tps = c["tokens"] / c["steps"]
        out[f"{kind}/k{k}"] = {"tokens": c["tokens"], "target_forwards": c["steps"], "tokens_per_forward": round(tps, 3)}
        print(f"{kind:5s} k={k} n={a.n}: tokens {c['tokens']:6d} forwards {c['steps']:6d} tokens/forward {tps:.3f}")
    Path(a.run_dir, f"ngram_accept_n{a.n}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

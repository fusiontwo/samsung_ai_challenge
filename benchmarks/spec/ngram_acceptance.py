#!/usr/bin/env python3
"""Offline acceptance of model-free n-gram speculation (prompt lookup) on real greedy outputs.

Rebuilds the official prompts (vendored client, unmodified), tokenizes prompt + the output our server produced in a
run dir (requests.jsonl), and replays decoding: at each step the proposer looks up the longest suffix n-gram
(n_max..n_min) of the tokens so far in (prompt + generated), proposes the k tokens that followed its most recent
earlier occurrence, and greedy verification accepts the matching prefix + 1 bonus token. Output: decode steps
needed vs output tokens per request kind (steps without speculation = output tokens).
"""
import argparse
import collections
import json
import sys

import numpy as np


def build_prompts(tok, client_dir, seed):
    sys.path.insert(0, client_dir)
    import bench  # noqa: E402  (official client, unmodified)
    return {r["id"]: r for r in bench.build_requests(tok, seed)}


def propose(ctx, n_min, n_max, k, index):
    """index: dict n -> dict ngram tuple -> last start position (positions strictly before the current suffix)."""
    L = len(ctx)
    for n in range(n_max, n_min - 1, -1):
        if L < n:
            continue
        key = tuple(ctx[L - n:])
        pos = index[n].get(key)
        if pos is not None:
            s = pos + n
            return ctx[s:s + k]
    return []


def replay(prompt, out, n_min, n_max, k):
    ctx = list(prompt)
    index = {n: {} for n in range(n_min, n_max + 1)}

    def add_upto(upto):  # index n-grams ending before position upto-1 (so the suffix itself is excluded)
        for n in index:
            for st in range(add_upto.done.get(n, 0), upto - n):
                index[n][tuple(ctx[st:st + n])] = st
            add_upto.done[n] = max(add_upto.done.get(n, 0), upto - n)
    add_upto.done = {}
    add_upto(len(ctx))
    i, steps, proposed, accepted = 0, 0, 0, 0
    while i < len(out):
        prop = propose(ctx, n_min, n_max, k, index)
        a = 0
        while a < len(prop) and i + a < len(out) and prop[a] == out[i + a]:
            a += 1
        take = min(a + 1, len(out) - i)
        ctx.extend(out[i:i + take])
        i += take
        steps += 1
        proposed += len(prop)
        accepted += a
        add_upto(len(ctx))
    return steps, proposed, accepted


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--client", default="third_party/official_challenge/2627/client")
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--configs", default="1:3:4,2:4:4,3:5:5,2:4:8,3:8:8")
    ap.add_argument("--json")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    prompts = build_prompts(tok, a.client, a.seed)
    rows = [json.loads(x) for x in open(f"{a.run_dir}/requests.jsonl")]
    res = {}
    enc = {}
    for r in rows:
        p = tok.encode(prompts[r["id"]]["prompt"], add_special_tokens=False)
        o = tok.encode(r["output"], add_special_tokens=False)
        enc[r["id"]] = (r["kind"], np.asarray(p).tolist(), o)
    for cfg in a.configs.split(","):
        n_min, n_max, k = map(int, cfg.split(":"))
        agg = collections.defaultdict(lambda: [0, 0, 0, 0])
        per = {}
        for rid, (kind, p, o) in enc.items():
            if len(o) < 2:
                continue
            s, pr, ac = replay(p, o, n_min, n_max, k)
            g = agg[kind]
            g[0] += len(o); g[1] += s; g[2] += pr; g[3] += ac
            per[rid] = (len(o), s)
        out = {kind: {"tokens": g[0], "steps": g[1], "tok_per_step": round(g[0] / g[1], 3),
                      "acc_rate": round(g[3] / max(g[2], 1), 3)} for kind, g in agg.items()}
        res[cfg] = {"by_kind": out, "per_request": per}
        print(f"n {n_min}-{n_max} k {k}: " + "  ".join(f"{kd} {v['tok_per_step']}x (acc {v['acc_rate']})"
                                                       for kd, v in sorted(out.items())))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

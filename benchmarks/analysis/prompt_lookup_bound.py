"""Replay the pinned vLLM n-gram proposal rule over a completed run.

This offline calculation uses only the observed response as a stand-in for
target verification. It measures opportunity independent of kernel costs,
scheduling, the exact engine tokenization and acceptance under real batching.
No prompt, response or derived lookup table is written.
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))


def propose(history, depth):
    for n in (4, 3, 2):
        if len(history) <= n:
            continue
        suffix = history[-n:]
        # The GPU speculator selects the longest n-gram and the rightmost
        # earlier occurrence with at least one subsequent token available.
        pos = np.flatnonzero(history[:-n] == suffix[0])
        for offset in range(1, n):
            pos = pos[history[pos + offset] == suffix[offset]]
        if len(pos):
            start = int(pos[-1]) + n
            return history[start:start + depth]
    return history[:0]


def replay(prompt, output, depth):
    tokens = np.asarray(prompt + output, dtype=np.int32)
    position = len(prompt) + 1  # prefill emits the first output token
    steps = drafted = accepted = 0
    while position < len(tokens):
        draft = propose(tokens[:position], depth)
        steps += 1
        drafted += len(draft)
        remaining = len(tokens) - position
        matched = 0
        for i, token in enumerate(draft[:remaining]):
            if token != tokens[position + i]:
                break
            matched += 1
        accepted += matched
        position += matched + 1  # the target also emits its bonus or correction token
    return {"serial_forwards": max(0, len(output) - 1), "oracle_verifier_forwards": steps,
            "drafted_tokens": drafted, "accepted_tokens": accepted}


def main():
    import bench
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--depth", type=int, default=3)
    args = ap.parse_args()
    if args.depth < 1:
        ap.error("--depth must be positive")
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    prompts = {r["id"]: r["prompt"] for r in bench.build_requests(tokenizer, bench.SEED)}
    stats = collections.defaultdict(collections.Counter)
    for line in (args.run / "requests.jsonl").read_text().splitlines():
        req = json.loads(line)
        if req.get("error") or req["id"] not in prompts:
            raise ValueError("expected a successful run on the unmodified public sample tasks")
        result = replay(encode(prompts[req["id"]]), encode(req["output"]), args.depth)
        result["requests"] = 1
        stats[req["kind"]].update(result)
        stats["all"].update(result)
    if stats["all"]["requests"] != len(prompts):
        ap.error("the completed run does not cover the full public sample")
    for row in stats.values():
        serial, bound = row["serial_forwards"], row["oracle_verifier_forwards"]
        row["avoided_fraction"] = (serial - bound) / serial if serial else 0.0
    print(json.dumps({"depth": args.depth, "ngram_min": 2, "ngram_max": 4, "by_request_kind": stats}, indent=2))


if __name__ == "__main__":
    main()

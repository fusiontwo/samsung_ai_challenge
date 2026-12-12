"""Replay Golden GPU lookup and adaptive depth against recorded visible completions on CPU."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/stress"))
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))


def proposal(history, n_min=2, n_max=4, vote=False):
    """Mirror the pinned GPU scan and last-sampled-token fallback for eight slots."""
    for n in range(min(n_max, len(history) - 1), n_min - 1, -1):
        hits = np.flatnonzero(history[:-n] == history[-n])
        for j in range(1, n):
            hits = hits[history[hits + j] == history[-n + j]]
        if len(hits):
            start = int(hits[-1]) + n
            if vote:
                # The stock scan stores the rightmost longest match in each 256-token tile.
                rightmost = np.r_[hits[:-1][hits[:-1] // 256 != hits[1:] // 256], hits[-1]]
                next_tokens = history[rightmost + n]
                # Try the four most recent tile winners. Resolve equal frequencies by recency.
                candidates = next_tokens[-4:][::-1]
                chosen = max(candidates, key=lambda t: np.count_nonzero(next_tokens == t))
                start = int(rightmost[np.flatnonzero(next_tokens == chosen)[-1]]) + n
            draft = history[start:start + 8].tolist()
            return n, draft + [int(history[-1])] * (8 - len(draft))
    return 0, [int(history[-1])] * 8


def replay(prompt, output, max_tokens, n_min=2, n_max=4, vote=False):
    stream = np.array(prompt + output, dtype=np.int32)
    # Cache proposals across policies. The proposer only receives the committed prefix.
    cache = {}
    policies = {}
    for policy in (1, 2, 4, 8, "adaptive"):
        counts = Counter()
        match = Counter()
        accepted = Counter()
        mismatches = Counter()
        previous = 0
        pos = 1
        while pos < len(output):
            if pos not in cache:
                cache[pos] = proposal(stream[:len(prompt) + pos], n_min, n_max, vote)
            n, tokens = cache[pos]
            if policy == "adaptive":
                k = 1 if max_tokens <= 128 or pos < 8 else (4 if n >= 3 and previous else int(n >= 2))
            else:
                k = policy
            k = min(k, max(0, max_tokens - pos - 1))
            match[n] += 1
            a = 0
            while a < k and pos + a < len(output) and tokens[a] == output[pos + a]:
                a += 1
            if a < k and pos + a < len(output):
                mismatches[a] += 1
            counts.update(steps=1, proposed=k, accepted=a, committed=min(a + 1, len(output) - pos))
            accepted[a] += 1
            pos += a + 1
            previous = a
        policies[str(policy)] = dict(counts, match_length=dict(match), accepted_streak=dict(accepted),
                                     first_mismatch_after=dict(mismatches))
    return policies


def main():
    from transformers import AutoTokenizer
    import bench
    import loadgen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3.5-9B")
    parser.add_argument("--match", type=int, nargs=2, default=(2, 4))
    parser.add_argument("--vote", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.match[0] <= args.match[1] <= 16:
        parser.error("expected 1 <= minimum <= maximum <= 16")
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    trace = args.run / "trace.json"
    if trace.exists():
        saved = json.loads(trace.read_text())
        _, tasks = loadgen.build(tok, argparse.Namespace(**saved["config"]))
        hashes = {r["id"]: r["prompt_sha256"] for r in saved["requests"]}
        for r in tasks:
            if hashlib.sha256(r["prompt"].encode()).hexdigest() != hashes[r["id"]]:
                raise ValueError("reconstructed prompt hash differs")
    else:
        tasks = bench.build_requests(tok, json.loads((args.run / "tasks.json").read_text())["seed"])
    prompts = {r["id"]: r for r in tasks}
    rows = []
    for line in (args.run / "requests.jsonl").read_text().splitlines():
        r = json.loads(line)
        task = prompts.pop(r["id"])
        p, o = [tok.encode(s, add_special_tokens=False) for s in (task["prompt"], r["output"])]
        if r["error"] or len(p) != r["input_tokens"] or len(o) != r["output_tokens"]:
            raise ValueError(f"token counts or request status differ for {r['id']}")
        rows.append(dict(id=r["id"], kind=r["kind"], tokens=len(o), policies=replay(p, o, task["max_tokens"], *args.match, args.vote)))
    if prompts:
        raise ValueError("incomplete run")
    args.out.write_text(json.dumps(dict(run=str(args.run), match=args.match, vote=args.vote, rows=rows), indent=1) + "\n")


if __name__ == "__main__":
    main()

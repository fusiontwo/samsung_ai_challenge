#!/usr/bin/env python3
"""Extended load generator (NOT the official client; results are labelled `extended`).

Problems are produced by the official `sample_workloads.generate()` (unmodified), but over configurable
book sets, arrival processes and rates, so we can (a) test generalisation on books outside the official
sample, (b) find the maximum sustainable rate, (c) stress memory with concurrent long contexts.

Book sets:  --books official | heldout:N | ids:1,2,3       (heldout = longbook_sum_eng ids not in the official
            sample, chosen deterministically from --seed; the official 10 are never included)
Arrivals:   --arrival poisson --rate R | --arrival burst --burst K --rate R | --arrival closed --concurrency C
Order:      --order official (book-major, as in the sample) | --order interleave (round-robin across books)
            | --order revisit (all first halves, then all second halves: books come back after eviction)
Output files have the official format (+ trace.json with the arrival trace and config).
"""
import argparse
import asyncio
import collections
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))
import aiohttp  # noqa: E402
import bench  # noqa: E402  official, unmodified
import sample_workloads as sw  # noqa: E402  official, unmodified
from transformers import AutoTokenizer  # noqa: E402


def all_book_ids():
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(sw.REPO, sw.DATA_FILE, repo_type="dataset", revision=sw.REVISION)
    ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                ids.append(json.loads(line)["id"])
    return ids


def pick_books(spec, seed):
    if spec == "official":
        return list(bench.BOOK_IDS)
    if spec.startswith("ids:"):
        return [int(x) for x in spec[4:].split(",")]
    if spec.startswith("heldout:"):
        n = int(spec.split(":")[1])
        pool = [i for i in all_book_ids() if i not in set(bench.BOOK_IDS)]
        return sorted(random.Random(f"{seed}:heldout").sample(pool, n))
    raise SystemExit(f"bad --books {spec}")


def build(tok, a):
    books = pick_books(a.books, a.seed)
    tasks = []
    for b in books:  # generate per book so one unusable book doesn't kill the set
        try:
            tasks += sw.generate(tok, random.Random(f"{a.seed}:gen:{b}"), [b], a.max_tokens, a.short_max_tokens,
                                 a.next_per_book, a.blank_per_book)
        except (ValueError, SystemExit) as e:
            print(f"[loadgen] skip book {b}: {e}", flush=True)
    if a.kinds:
        keep = set(a.kinds.split(","))
        tasks = [t for t in tasks if t["kind"] in keep]
    if a.max_input_tokens:
        dropped = [t for t in tasks if t["input_tokens"] + t["max_tokens"] > a.max_input_tokens]
        tasks = [t for t in tasks if t["input_tokens"] + t["max_tokens"] <= a.max_input_tokens]
        if dropped:
            print(f"[loadgen] dropped {len(dropped)} tasks longer than {a.max_input_tokens} (prompt+max_tokens)", flush=True)
    if a.order == "interleave":
        by = collections.defaultdict(list)
        for t in tasks:
            by[t["ref"]].append(t)
        tasks = [t for grp in zip(*by.values()) for t in grp] if by else []
    elif a.order == "revisit":
        # every book's first half (summary + early questions) in book order, then every book's second half:
        # a book is revisited after the others were served (stresses GPU eviction / the host KV tier)
        by = collections.defaultdict(list)
        for t in tasks:
            by[t["ref"]].append(t)
        halves = [(g[: (len(g) + 1) // 2], g[(len(g) + 1) // 2:]) for g in by.values()]
        tasks = [t for h, _ in halves for t in h] + [t for _, h in halves for t in h]
    if a.limit:
        tasks = tasks[: a.limit]
    rng = random.Random(f"{a.seed}:arrival")
    seen, t, reqs = collections.Counter(), 0.0, []
    for seq, task in enumerate(tasks):
        key = (task["kind"], task["ref"])
        if a.arrival == "poisson":
            t += rng.expovariate(a.rate)
        elif a.arrival == "burst":
            if seq % a.burst == 0 and seq:
                t += a.burst / a.rate
        reqs.append({**task, "id": f"{task['kind']}/{task['ref']}/{seen[key]}", "stage": "extended", "seq": seq,
                     "offset": t, "sent": None, "first_token": None, "done": None, "output": "", "error": None,
                     "prompt_sha256": hashlib.sha256(task["prompt"].encode()).hexdigest()})
        seen[key] += 1
    return books, reqs


async def run(a, reqs):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     connector=aiohttp.TCPConnector(limit=0)) as s:
        async with s.get(f"{a.base_url}/v1/models") as resp:
            resp.raise_for_status()
        start = time.perf_counter()
        if a.arrival == "closed":
            q = list(reqs)

            async def worker():
                while q:
                    await bench.send_request(s, a.base_url, a.model, q.pop(0))
            await asyncio.gather(*[worker() for _ in range(a.concurrency)])
        else:
            tasks = []
            for r in reqs:
                await asyncio.sleep(max(0.0, start + r["offset"] - time.perf_counter()))
                tasks.append(asyncio.create_task(bench.send_request(s, a.base_url, a.model, r)))
            await asyncio.gather(*tasks)
    return start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="submission")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--books", default="heldout:10")
    ap.add_argument("--arrival", choices=["poisson", "burst", "closed"], default="poisson")
    ap.add_argument("--rate", type=float, default=0.1)
    ap.add_argument("--burst", type=int, default=6)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--order", choices=["official", "interleave", "revisit"], default="official")
    ap.add_argument("--max-tokens", type=int, default=bench.MAX_TOKENS)
    ap.add_argument("--short-max-tokens", type=int, default=bench.SHORT_MAX_TOKENS)
    ap.add_argument("--next-per-book", type=int, default=bench.NEXT_PER_BOOK)
    ap.add_argument("--blank-per-book", type=int, default=bench.BLANK_PER_BOOK)
    ap.add_argument("--kinds", help="keep only these task kinds: en_sum, en_sum_next, en_sum_blank (comma-separated)")
    ap.add_argument("--max-input-tokens", type=int, default=262144)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="keep only these request ids (comma-separated), after the seeded build")
    ap.add_argument("--id-prefix", help="keep only ids containing this substring per comma item, e.g. /134/")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.base_url = a.base_url.rstrip("/")
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    books, reqs = build(tok, a)
    if a.ids:
        keep = set(a.ids.split(","))
        reqs = [r for r in reqs if r["id"] in keep]
    if a.id_prefix:
        keys = a.id_prefix.split(",")
        reqs = [r for r in reqs if any(k in r["id"] for k in keys)]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    trace = {"config": {k: v for k, v in vars(a).items() if k != "base_url"}, "books": books,
             "requests": [{"seq": r["seq"], "id": r["id"], "offset": round(r["offset"], 3), "input_tokens": r["input_tokens"],
                           "max_tokens": r["max_tokens"], "prompt_sha256": r["prompt_sha256"]} for r in reqs]}
    (out / "trace.json").write_text(json.dumps(trace, indent=1))
    print(f"[loadgen] books={books} requests={len(reqs)} input_tokens_sum={sum(r['input_tokens'] for r in reqs)}", flush=True)
    if a.dry_run:
        return
    start = asyncio.run(run(a, reqs))
    for r in reqs:
        r["output_tokens"] = len(tok.encode(r["output"], add_special_tokens=False))
        r["score"] = None if r["error"] else sw.score(r["kind"], r["output"], r["gold"])
    st = bench.summarize(reqs, start)
    (out / "summary.json").write_text(json.dumps({"seed": a.seed, "mode": "extended", "stages": {"extended": st},
                                                  "overall": st}, indent=2))
    with open(out / "requests.jsonl", "w") as f:
        for r in reqs:
            f.write(json.dumps({"stage": r["stage"], "seq": r["seq"], "id": r["id"], "kind": r["kind"], "ref": r["ref"],
                                "gold": r["gold"], "score": r["score"], "input_tokens": r["input_tokens"],
                                "output_tokens": r["output_tokens"],
                                "ttft_s": None if r["first_token"] is None else round(r["first_token"] - r["sent"], 4),
                                "e2e_s": round(r["done"] - r["sent"], 4), "error": r["error"], "output": r["output"]},
                               ensure_ascii=False) + "\n")
    bench.write_task_log(out / "tasks.log", reqs, st)
    bench.write_task_json(out / "tasks.json", a.seed, reqs, st)
    print(json.dumps(st))


if __name__ == "__main__":
    main()

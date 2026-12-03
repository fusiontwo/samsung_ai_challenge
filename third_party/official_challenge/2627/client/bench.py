#!/usr/bin/env python3
"""
Example usage:
  python client/bench.py --base-url http://127.0.0.1:18000 --tokenizer models/Qwen3.5-9B --out results/my_test
"""
import argparse
import asyncio
import collections
import json
import random
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from sample_workloads import generate, score

SEED = 20261201
STAGE = "sample"
RATE_RPS = 0.1
BOOK_IDS = [5, 14, 32, 39, 43, 48, 86, 114, 134, 147]
MAX_TOKENS = 1200
SHORT_MAX_TOKENS = 128
NEXT_PER_BOOK = 3
BLANK_PER_BOOK = 2

TASK_LOG_COLS = " seq id" + " " * 22 + "  in_tok  out_tok    TTFT s     E2E s  TPOT ms Accuracy"


def build_requests(tokenizer, seed):
    stage_seed = f"{seed}:{STAGE}"
    tasks = generate(tokenizer, random.Random(f"{stage_seed}:en_sum"), BOOK_IDS,
                     MAX_TOKENS, SHORT_MAX_TOKENS, NEXT_PER_BOOK, BLANK_PER_BOOK)
    arrival = random.Random(f"{stage_seed}:arrival")
    seen, t, reqs = collections.Counter(), 0.0, []
    for seq, task in enumerate(tasks):
        key = (task["kind"], task["ref"])
        t += arrival.expovariate(RATE_RPS)
        reqs.append({**task, "id": f"{task['kind']}/{task['ref']}/{seen[key]}", "stage": STAGE, "seq": seq,
                     "offset": t, "sent": None, "first_token": None, "done": None, "output": "", "error": None})
        seen[key] += 1
    return reqs


async def send_request(session, base_url, model, req):
    payload = {"model": model, "prompt": req["prompt"], "max_tokens": req["max_tokens"],
               "temperature": 0.0, "stream": True}
    chunks = []
    req["sent"] = time.perf_counter()
    try:
        async with session.post(f"{base_url}/v1/completions", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
            async for line in resp.content:
                data = line.decode().strip()
                if data.startswith(":"):
                    continue
                data = data.removeprefix("data:").strip()
                if not data or data == "[DONE]":
                    continue
                choices = json.loads(data).get("choices") or []
                text = (choices[0].get("text") or "") if choices else ""
                if text and req["first_token"] is None:
                    req["first_token"] = time.perf_counter()
                chunks.append(text)
    except Exception as e:
        req["error"] = f"{type(e).__name__}: {e}"[:200]
    req["done"] = time.perf_counter()
    req["output"] = "".join(chunks)


async def run(base_url, model, reqs):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        async with session.get(f"{base_url}/v1/models") as resp:
            resp.raise_for_status()
            models = [m["id"] for m in (await resp.json())["data"]]
        print(f"[bench] connected: {base_url}  models={models}", flush=True)
        print(f"[bench] stage '{STAGE}': {len(reqs)} requests", flush=True)
        start = time.perf_counter()
        in_flight = []
        for req in reqs:
            await asyncio.sleep(max(0.0, start + req["offset"] - time.perf_counter()))
            in_flight.append(asyncio.create_task(send_request(session, base_url, model, req)))
        await asyncio.gather(*in_flight)
    return start


def summarize(reqs, start):
    """Stage aggregates. No latency here: per-request TTFT/E2E/TPOT live in tasks.log and tasks.json."""
    ok = [r for r in reqs if r["error"] is None]
    duration = max(r["done"] for r in reqs) - start
    scores = [r["score"] for r in reqs if r["score"] is not None]
    return {
        "num_requests": len(reqs),
        "num_errors": len(reqs) - len(ok),
        "duration_s": round(duration, 2),
        "req_throughput": round(len(ok) / duration, 4),
        "output_tok_throughput": round(sum(r["output_tokens"] for r in ok) / duration, 1),
        "accuracy": round(sum(scores) / len(scores), 4) if scores else None,
    }


def task_records(reqs):
    recs = []
    for r in sorted(reqs, key=lambda r: r["seq"]):
        tpot = ((r["done"] - r["first_token"]) / (r["output_tokens"] - 1)
                if r["error"] is None and r["first_token"] is not None and r["output_tokens"] > 1 else None)
        recs.append({
            "seq": r["seq"], "id": r["id"], "stage": r["stage"], "kind": r["kind"], "ref": r["ref"],
            "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
            "ttft_ms": None if r["first_token"] is None else round(1000 * (r["first_token"] - r["sent"]), 1),
            "e2e_ms": round(1000 * (r["done"] - r["sent"]), 1),
            "tpot_ms": None if tpot is None else round(1000 * tpot, 1),
            "accuracy": None if r["score"] is None else round(r["score"], 4),
            "error": r["error"],
        })
    return recs


def write_task_log(path, reqs, stage_summary):
    err = sum(r["error"] is not None for r in reqs)
    lines = [f"===== stage '{STAGE}' ({len(reqs)} requests, {err} errors)  req/s {stage_summary['req_throughput']} =====",
             TASK_LOG_COLS]
    for t in task_records(reqs):
        lines.append(
            f"{t['seq']:>4} {t['id']:<24}{t['input_tokens']:>8}{t['output_tokens']:>9}"
            f"{'-' if t['ttft_ms'] is None else format(t['ttft_ms'] / 1000, '.2f'):>10}"
            f"{t['e2e_ms'] / 1000:>10.2f}"
            f"{'-' if t['tpot_ms'] is None else format(t['tpot_ms'], '.1f'):>9}"
            f"{'-' if t['accuracy'] is None else format(t['accuracy'], '.3f'):>9}")
    lines.append("")
    path.write_text("\n".join(lines) + "\n")


def write_task_json(path, seed, reqs, stage_summary):
    doc = {
        "seed": seed,
        "units": {"ttft_ms": "ms", "e2e_ms": "ms", "tpot_ms": "ms"},
        "stages": [{"name": STAGE,
                    "type": "poisson",
                    "num_requests": len(reqs),
                    "num_errors": sum(r["error"] is not None for r in reqs),
                    "req_throughput": stage_summary["req_throughput"],
                    "requests": task_records(reqs)}],
    }
    path.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="submission")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    seed = args.seed
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    reqs = build_requests(tokenizer, seed)
    print(f"[bench] seed={seed} requests={len(reqs)}", flush=True)

    start = asyncio.run(run(args.base_url.rstrip("/"), args.model, reqs))

    for r in reqs:
        r["output_tokens"] = len(tokenizer.encode(r["output"], add_special_tokens=False))
        r["score"] = None if r["error"] else score(r["kind"], r["output"], r["gold"])

    stage_summary = summarize(reqs, start)
    summary = {"seed": seed, "base_url": args.base_url,
               "stages": {STAGE: stage_summary}, "overall": summarize(reqs, start)}

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    with open(out / "requests.jsonl", "w") as f:
        for r in reqs:
            f.write(json.dumps({
                "stage": r["stage"], "seq": r["seq"], "id": r["id"],
                "kind": r["kind"], "ref": r["ref"], "gold": r["gold"],
                "score": None if r["score"] is None else round(r["score"], 4),
                "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
                "ttft_s": None if r["first_token"] is None else round(r["first_token"] - r["sent"], 4),
                "e2e_s": round(r["done"] - r["sent"], 4), "error": r["error"], "output": r["output"],
            }, ensure_ascii=False) + "\n")
    write_task_log(out / "tasks.log", reqs, stage_summary)
    write_task_json(out / "tasks.json", seed, reqs, stage_summary)

    rows = [(STAGE, stage_summary), ("OVERALL", summary["overall"])]
    print(f"\n{'stage':<12}{'reqs':>6}{'err':>5}{'req/s':>8}{'out tok/s':>11}{'acc':>7}")
    for name, s in rows:
        acc = "-" if s["accuracy"] is None else format(s["accuracy"], ".3f")
        print(f"{name:<12}{s['num_requests']:>6}{s['num_errors']:>5}{s['req_throughput']:>8.2f}"
              f"{s['output_tok_throughput']:>11.0f}{acc:>7}")
    print(f"\n[bench] results -> {out}/summary.json, {out}/requests.jsonl, {out}/tasks.log, {out}/tasks.json")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Single Run: the official sample requests sent one at a time (no interference), reusing the official
client's own functions (build_requests, send_request, score, writers) unmodified.

Used as (a) the local proxy for the SLO reference ("offline Single Run"), and (b) when served by a
BF16-weights + BF16-KV configuration, the local accuracy reference. Output files have the official format.
Extra options (not part of the official client): --limit N (first N requests), --ids id1,id2.
"""
import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))
import aiohttp  # noqa: E402
import bench  # noqa: E402  official, unmodified
from transformers import AutoTokenizer  # noqa: E402


def _record(r, tok):
    if "output_tokens" not in r:
        r["output_tokens"] = len(tok.encode(r["output"], add_special_tokens=False))
        r["score"] = None if r["error"] else bench.score(r["kind"], r["output"], r["gold"])
    return {"stage": r["stage"], "seq": r["seq"], "id": r["id"], "kind": r["kind"], "ref": r["ref"],
            "gold": r["gold"], "score": None if r["score"] is None else round(r["score"], 4),
            "input_tokens": r["input_tokens"], "output_tokens": r["output_tokens"],
            "ttft_s": None if r["first_token"] is None else round(r["first_token"] - r["sent"], 4),
            "e2e_s": round(r["done"] - r["sent"], 4), "error": r["error"], "output": r["output"]}


async def run_sequential(base_url, model, reqs, on_done=None):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     connector=aiohttp.TCPConnector(limit=0)) as session:
        async with session.get(f"{base_url}/v1/models") as resp:
            resp.raise_for_status()
        import time
        start = time.perf_counter()
        for i, req in enumerate(reqs):
            await bench.send_request(session, base_url, model, req)
            print(f"[single] {i+1}/{len(reqs)} {req['id']} in={req['input_tokens']} "
                  f"ttft={None if req['first_token'] is None else round(req['first_token']-req['sent'], 2)}s "
                  f"e2e={round(req['done']-req['sent'], 2)}s err={req['error']}", flush=True)
            if on_done:
                on_done(req)
    return start


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="submission")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=bench.SEED)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids")
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    reqs = bench.build_requests(tok, a.seed)
    if a.ids:
        keep = set(a.ids.split(","))
        reqs = [r for r in reqs if r["id"] in keep]
    if a.limit:
        reqs = reqs[: a.limit]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fingerprints = [{"id": r["id"], "input_tokens": r["input_tokens"], "max_tokens": r["max_tokens"],
                     "prompt_sha256": hashlib.sha256(r["prompt"].encode()).hexdigest()} for r in reqs]
    (out / "trace.json").write_text(json.dumps({"seed": a.seed, "requests": fingerprints}, indent=2) + "\n")
    # Every finished request is written at once (requests.partial.jsonl): a reference run that is cut short (a pod
    # that is terminated or vanishes; 2026-12-10 22:47 KST: 25 of 60 done, nothing but the log left) keeps its
    # per-request TTFT / TPOT. The complete files below are written only when every request ran.
    partial = open(out / "requests.partial.jsonl", "w")

    def on_done(r):
        partial.write(json.dumps(_record(r, tok), ensure_ascii=False) + "\n")
        partial.flush()

    start = asyncio.run(run_sequential(a.base_url.rstrip("/"), a.model, reqs, on_done))
    partial.close()
    for r in reqs:
        _record(r, tok)
    st = bench.summarize(reqs, start)
    (out / "summary.json").write_text(json.dumps({"seed": a.seed, "base_url": a.base_url, "mode": "single_run",
                                                  "stages": {bench.STAGE: st}, "overall": st}, indent=2))
    with open(out / "requests.jsonl", "w") as f:
        for r in reqs:
            f.write(json.dumps(_record(r, tok), ensure_ascii=False) + "\n")
    bench.write_task_log(out / "tasks.log", reqs, st)
    bench.write_task_json(out / "tasks.json", a.seed, reqs, st)
    print(json.dumps(st))


if __name__ == "__main__":
    main()

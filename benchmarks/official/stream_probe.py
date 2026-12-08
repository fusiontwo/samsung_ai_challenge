#!/usr/bin/env python3
"""SSE timing probe: official requests (payload identical to the official client) sent one at a time, recording the
arrival time and text of every SSE data line. Explains the client's TPOT on short answers: TPOT = (done - first text)
/ (n - 1), and the BF16 single run shows ~2 ms spans for 4-6 token answers (A100, 2026-12-08) although a decode step
takes ~10 ms, i.e. the text arrives in a burst; the probe shows how the server splits it into chunks.
Usage: stream_probe.py --base-url URL --tokenizer DIR --out DIR --ids id1,id2,..."""
import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))
import aiohttp  # noqa: E402
import bench  # noqa: E402  official, unmodified
from transformers import AutoTokenizer  # noqa: E402


async def probe(base_url, model, reqs):
    out = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        for r in reqs:
            payload = {"model": model, "prompt": r["prompt"], "max_tokens": r["max_tokens"], "temperature": 0.0,
                       "stream": True}
            t0 = time.perf_counter()
            lines = []
            async with s.post(f"{base_url}/v1/completions", json=payload) as resp:
                async for line in resp.content:
                    t = time.perf_counter() - t0
                    d = line.decode().strip()
                    if not d or d.startswith(":"):
                        continue
                    d = d.removeprefix("data:").strip()
                    if d == "[DONE]":
                        lines.append([round(t * 1000, 2), "[DONE]", None])
                        continue
                    j = json.loads(d)
                    ch = (j.get("choices") or [{}])[0]
                    lines.append([round(t * 1000, 2), ch.get("text"), ch.get("finish_reason")])
            out.append({"id": r["id"], "input_tokens": r["input_tokens"], "lines": lines})
            txt = [x for x in lines if x[1] not in (None, "", "[DONE]")]
            print(f"[probe] {r['id']} chunks={len(lines)} text_chunks={len(txt)} first_text_ms="
                  f"{txt[0][0] if txt else None} done_ms={lines[-1][0] if lines else None}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="submission")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", required=True)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    keep = a.ids.split(",")
    reqs = {r["id"]: r for r in bench.build_requests(tok, bench.SEED)}
    res = asyncio.run(probe(a.base_url.rstrip("/"), a.model, [reqs[i] for i in keep]))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "stream_probe.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

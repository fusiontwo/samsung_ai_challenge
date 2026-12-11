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


async def drain(s, base_url, model, r):
    """A long answer in the background (the concurrent decode of --with-summary)."""
    payload = {"model": model, "prompt": r["prompt"], "max_tokens": r["max_tokens"], "temperature": 0.0, "stream": True}
    async with s.post(f"{base_url}/v1/completions", json=payload) as resp:
        async for line in resp.content:
            if b'"text"' in line:
                r.setdefault("started", asyncio.Event()).set()


async def probe(base_url, model, reqs, tokenizer, label="alone", background=None):
    out = []
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as s:
        bg = None
        if background is not None:
            background["started"] = asyncio.Event()
            bg = asyncio.create_task(drain(s, base_url, model, background))
            await background["started"].wait()
        for r in reqs:
            payload = {"model": model, "prompt": r["prompt"], "max_tokens": r["max_tokens"], "temperature": 0.0,
                       "stream": True}
            t0 = time.perf_counter()
            lines = []
            response_id = None
            first_text_ms = None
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
                    if response_id is None:
                        response_id = j.get("id")
                    ch = (j.get("choices") or [{}])[0]
                    if ch.get("text") and first_text_ms is None:
                        first_text_ms = (time.perf_counter() - t0) * 1000
                    lines.append([round(t * 1000, 2), ch.get("text"), ch.get("finish_reason")])
            done_ms = (time.perf_counter() - t0) * 1000
            # t0_ms: CLOCK_MONOTONIC, as the server's stream trace (HERMES_STREAM_TRACE): absolute = t0_ms + line time
            txt = [x for x in lines if x[1] not in (None, "", "[DONE]")]
            n_client = len(tokenizer.encode("".join(line[1] for line in txt), add_special_tokens=False))
            out.append({"id": r["id"], "response_id": response_id, "label": label,
                        "input_tokens": r["input_tokens"], "t0_ms": round(1000 * t0, 2),
                        "client_output_tokens": n_client,
                        "first_text_ms": first_text_ms, "done_ms": done_ms,
                        "background_running": bool(bg) and not bg.done(), "lines": lines})
            print(f"[probe] {label} {r['id']} chunks={len(lines)} text_chunks={len(txt)} first_text_ms="
                  f"{txt[0][0] if txt else None} done_ms={lines[-1][0] if lines else None}", flush=True)
        if bg is not None:
            await bg
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", default="submission")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", required=True, help="short requests, probed one at a time, in this order")
    ap.add_argument("--prime", default="", help="requests sent first (fill the prefix cache; recorded as label prime)")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--with-summary", default="", help="then once more while this request decodes")
    ap.add_argument("--with-ids", default="", help="the requests of that phase (default: --ids)")
    a = ap.parse_args()
    if "=" in a.ids:        # one-argument form for the pod runner: "prime=A,B;repeat=2;with=SUM;with_ids=C;ids=D,E"
        kv = dict(x.split("=", 1) for x in a.ids.split(";"))
        a.ids, a.prime, a.repeat = kv["ids"], kv.get("prime", a.prime), int(kv.get("repeat", a.repeat))
        a.with_summary, a.with_ids = kv.get("with", a.with_summary), kv.get("with_ids", a.with_ids)
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    keep = a.ids.split(",")
    reqs = {r["id"]: r for r in bench.build_requests(tok, bench.SEED)}
    base = a.base_url.rstrip("/")

    async def all_phases():
        res = []
        if a.prime:
            res += await probe(base, a.model, [reqs[i] for i in a.prime.split(",")], tok, "prime")
        for _ in range(a.repeat):
            res += await probe(base, a.model, [reqs[i] for i in keep], tok, "alone")
        if a.with_summary:
            res += await probe(base, a.model, [reqs[i] for i in (a.with_ids.split(",") if a.with_ids else keep)],
                               tok, "with-summary", reqs[a.with_summary])
        return res
    res = asyncio.run(all_phases())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "stream_probe.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

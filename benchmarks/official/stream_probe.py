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
        resp.raise_for_status()
        async for line in resp.content:
            if b'"text"' in line and (json.loads(line.decode().strip().removeprefix("data:"))
                                      .get("choices") or [{}])[0].get("text"):
                r.setdefault("started", asyncio.Event()).set()


async def capture(session, base_url, model, request, tokenizer, label):
    payload = {"model": model, "prompt": request["prompt"], "max_tokens": request["max_tokens"],
               "temperature": 0.0, "stream": True}
    t0 = time.monotonic_ns()
    lines, line_ns = [], []
    first_ns = response_id = None
    async with session.post(f"{base_url}/v1/completions", json=payload) as response:
        response.raise_for_status()
        headers_ns = time.monotonic_ns()
        async for line in response.content:
            arrived = time.monotonic_ns()
            data = line.decode().strip()
            if not data or data.startswith(":"):
                continue
            data = data.removeprefix("data:").strip()
            line_ns.append(arrived)
            ms = round((arrived - t0) / 1e6, 2)
            if data == "[DONE]":
                lines.append([ms, "[DONE]", None])
                continue
            message = json.loads(data)
            response_id = response_id or message.get("id")
            choice = (message.get("choices") or [{}])[0]
            if choice.get("text") and first_ns is None:
                first_ns = time.monotonic_ns()
            lines.append([ms, choice.get("text"), choice.get("finish_reason")])
        eof_ns = time.monotonic_ns()
    done_ns = time.monotonic_ns()
    txt = "".join(line[1] for line in lines if line[1] not in (None, "", "[DONE]"))
    ids = tokenizer.encode(txt, add_special_tokens=False)
    print(f"[probe] {label} {request['id']} chunks={len(lines)} tokens={len(ids)}", flush=True)
    return {"id": request["id"], "response_id": response_id, "label": label,
            "input_tokens": request["input_tokens"], "t0_ms": t0 / 1e6, "sent_ns": t0,
            "headers_ns": headers_ns, "line_ns": line_ns, "first_text_ns": first_ns,
            "eof_ns": eof_ns, "done_ns": done_ns, "client_output_tokens": len(ids),
            "client_output_token_ids": ids, "first_text_ms": None if first_ns is None else (first_ns - t0) / 1e6,
            "done_ms": (done_ns - t0) / 1e6, "lines": lines}


async def probe(base_url, model, reqs, tokenizer, label="alone", background=None, paced=False):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600)) as session:
        bg = None
        if background is not None:
            background["started"] = asyncio.Event()
            bg = asyncio.create_task(drain(session, base_url, model, background))
            started = asyncio.create_task(background["started"].wait())
            done, _ = await asyncio.wait((bg, started), return_when=asyncio.FIRST_COMPLETED)
            if started not in done:
                started.cancel()
                await bg
                raise RuntimeError("background completion ended before emitting text")

        async def one(request):
            item = await capture(session, base_url, model, request, tokenizer, label)
            item["background_running"] = bool(bg) and not bg.done()
            return item

        if paced:
            start = time.monotonic()
            origin = min(r["offset"] for r in reqs)
            async def at_offset(request):
                await asyncio.sleep(max(0, start + request["offset"] - origin - time.monotonic()))
                return await one(request)
            out = await asyncio.gather(*(at_offset(r) for r in reqs))
        else:
            out = [await one(request) for request in reqs]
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
    ap.add_argument("--paced", default="", help="replay these requests at their original relative arrival times")
    a = ap.parse_args()
    if "=" in a.ids:        # one-argument form for the pod runner: "prime=A,B;repeat=2;with=SUM;with_ids=C;ids=D,E"
        kv = dict(x.split("=", 1) for x in a.ids.split(";"))
        a.ids, a.prime, a.repeat = kv["ids"], kv.get("prime", a.prime), int(kv.get("repeat", a.repeat))
        a.with_summary, a.with_ids = kv.get("with", a.with_summary), kv.get("with_ids", a.with_ids)
        a.paced = kv.get("paced", a.paced)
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
        if a.paced:
            res += await probe(base, a.model, [reqs[i] for i in a.paced.split(",")], tok, "paced", paced=True)
        return res
    res = asyncio.run(all_phases())
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "stream_probe.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

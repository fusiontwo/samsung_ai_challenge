#!/usr/bin/env python3
"""Dev smoke load for configs with a short max_model_len (CUDA-graph mode on the 16 GB dev GPU).

Builds `--docs` documents of ~`--doc-tokens` tokens from a book (official sample loader), each followed by
`--per-doc` requests sharing the document prefix (first one long, the rest short), sends them with Poisson arrivals
over SSE exactly like the official client, and reports errors, TTFT/TPOT and determinism of repeated prompts.
Used to exercise the S6 controller + async scheduling + CUDA graphs (+ host KV tier) under concurrency.
"""
import argparse
import asyncio
import json
import random
import sys
import time
from pathlib import Path

import aiohttp

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))


async def one(session, url, prompt, max_tokens, rec):
    payload = {"model": "submission", "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "stream": True}
    rec["sent"] = time.perf_counter()
    text = []
    try:
        async with session.post(f"{url}/v1/completions", json=payload) as resp:
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {(await resp.text())[:200]}")
            async for line in resp.content:
                d = line.decode().strip().removeprefix("data:").strip()
                if not d or d == "[DONE]" or d.startswith(":"):
                    continue
                ch = json.loads(d).get("choices") or []
                t = (ch[0].get("text") or "") if ch else ""
                if ch and ch[0].get("finish_reason"):
                    rec["finish"] = ch[0]["finish_reason"]
                if t and rec.get("first") is None:
                    rec["first"] = time.perf_counter()
                text.append(t)
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"[:200]
    rec["done"] = time.perf_counter()
    rec["output"] = "".join(text)


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--docs", type=int, default=4)
    ap.add_argument("--doc-tokens", type=int, default=20000)
    ap.add_argument("--per-doc", type=int, default=6)
    ap.add_argument("--rate", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--order", choices=["doc", "interleave"], default="doc",
                    help="doc: the requests of a document back to back (as the official sample); interleave: "
                         "round-robin across documents (every request follows another document: prefix restore / "
                         "eviction path)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    import sample_workloads as sw
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    rows = sw.load_books([5, 32, 134, 48, 86, 14][: a.docs])
    rng = random.Random(a.seed)
    reqs = []
    for d, row in enumerate(rows):
        ids = tok.encode(row["context"], add_special_tokens=False)[: a.doc_tokens]
        ctx = tok.decode(ids)
        qs = ["Summarize the passage above.", "Who is the main character?", "Where does the story take place?",
              "Name one other character.", "What happens first?", "What is the mood of the passage?"]
        for k in range(a.per_doc):
            user = f"{ctx}\n\nQuestion: {qs[k % len(qs)]}"
            prompt = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                             add_generation_prompt=True, enable_thinking=False)
            reqs.append({"doc": d, "k": k, "prompt": prompt, "max_tokens": 400 if k == 0 else 48})
    first_short = reqs[1]
    if a.order == "interleave":
        reqs.sort(key=lambda r: (r["k"], r["doc"]))
    # the last request repeats the first short prompt of doc 0: determinism check on an identical prompt
    reqs.append({**first_short, "k": "repeat"})
    t, offs = 0.0, []
    for _ in reqs:
        t += rng.expovariate(a.rate)
        offs.append(t)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600),
                                     connector=aiohttp.TCPConnector(limit=0)) as s:
        start = time.perf_counter()
        tasks = []
        for r, o in zip(reqs, offs):
            await asyncio.sleep(max(0.0, start + o - time.perf_counter()))
            tasks.append(asyncio.create_task(one(s, a.url, r["prompt"], r["max_tokens"], r)))
        await asyncio.gather(*tasks)
    out = []
    for r in reqs:
        n = len(tok.encode(r.get("output", ""), add_special_tokens=False))
        ttft = None if r.get("first") is None else r["first"] - r["sent"]
        tpot = (r["done"] - r["first"]) / (n - 1) if r.get("first") and n > 1 else None
        import hashlib
        out.append({"doc": r["doc"], "k": r["k"], "tokens": n, "ttft_s": ttft, "tpot_ms": None if tpot is None else 1000 * tpot,
                    "error": r.get("error"), "max_tokens": r["max_tokens"], "finish": r.get("finish"),
                    "output_sha1": hashlib.sha1(r.get("output", "").encode()).hexdigest()[:16]})
    errors = sum(1 for r in reqs if r.get("error"))
    same = reqs[-1].get("output") == first_short.get("output")
    # An answer that stops long before max_tokens is not an error for the server, but on these passages (continue /
    # summarise a 12-28K-token text) every healthy run so far ran to the limit. EXP-075 run 4: wrong tokens under
    # speculative decoding ended all 7 answers after 2-29 tokens and the run still said "0 errors, repeat identical".
    early = sum(1 for o in out if not o["error"] and o["tokens"] < 0.5 * o["max_tokens"])
    summ = {"requests": len(reqs), "errors": errors, "repeat_identical": same, "ended_before_half_max_tokens": early,
            "finish_reasons": {f: sum(1 for o in out if str(o["finish"]) == f) for f in sorted({str(o["finish"]) for o in out})},
            "max_tpot_ms": max((o["tpot_ms"] for o in out if o["tpot_ms"]), default=None),
            "max_ttft_s": max((o["ttft_s"] for o in out if o["ttft_s"]), default=None)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    json.dump({"summary": summ, "requests": out}, open(Path(a.out) / "smoke.json", "w"), indent=1)
    print(json.dumps(summ))
    sys.exit(1 if errors else 0)       # `ended_before_half_max_tokens` is reported, not judged here


if __name__ == "__main__":
    asyncio.run(main())

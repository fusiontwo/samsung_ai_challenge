import json, sys, time, urllib.request, concurrent.futures as cf
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("/model")
URL = "http://127.0.0.1:8000/v1/completions"
def tmpl(q):
    return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
def call(prompt, mt, stream):
    body = json.dumps({"model": "submission", "prompt": prompt, "max_tokens": mt, "temperature": 0.0, "stream": stream}).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    t0 = time.time(); chunks = []; first = None
    with urllib.request.urlopen(req, timeout=600) as r:
        if not stream:
            return json.load(r)["choices"][0]["text"], [], 0, time.time() - t0
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            d = json.loads(line[6:]); txt = d["choices"][0].get("text", "")
            if txt:
                if first is None: first = time.time() - t0
                chunks.append(txt)
    return "".join(chunks), chunks, first, time.time() - t0
cases = [("Write a short paragraph about the sea.", 60), ("Name the capital of France in one word.", 8),
         ("Count from one to twenty in words, separated by commas.", 4), ("Hello", 1),
         ("Repeat exactly: the quick brown fox jumps over the lazy dog, the quick brown fox jumps over the lazy dog.", 40),
         ("Explain what a hash table is.", 120)]
res = []; bad = 0
for q, mt in cases:
    p = tmpl(q)
    s_text, chunks, ttft, e2e = call(p, mt, True)
    f_text, _, _, _ = call(p, mt, False)
    n = len(tok.encode(s_text, add_special_tokens=False))
    first_n = len(tok.encode(chunks[0], add_special_tokens=False)) if chunks else 0
    ok_eq = s_text == f_text
    ok_open = (first_n == n) if n < 7 else (6 <= first_n <= 9)   # token re-encoding of a text piece can shift by one
    bad += (not ok_eq) + (not ok_open)
    res.append(dict(q=q[:40], max_tokens=mt, tokens=n, text_chunks=len(chunks), first_chunk_tokens=first_n,
                    stream_eq_nonstream=ok_eq, opening_ok=ok_open, ttft_s=round(ttft or -1, 3), e2e_s=round(e2e, 3)))
# concurrency: 4 parallel streams, each must still equal its non-stream text
with cf.ThreadPoolExecutor(4) as ex:
    outs = list(ex.map(lambda c: call(tmpl(c[0]), c[1], True), cases[:4]))
for (q, mt), o in zip(cases[:4], outs):
    eq = o[0] == call(tmpl(q), mt, False)[0]; bad += not eq
    res.append(dict(q="parallel:" + q[:30], stream_eq_nonstream=eq, text_chunks=len(o[1])))
print(json.dumps(res, indent=1)); print("RESULT", "PASS" if not bad else f"FAIL {bad}")

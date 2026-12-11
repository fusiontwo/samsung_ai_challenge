"""CPU probe: how long does each API-process operation of a long request keep the asyncio event loop from running?
A ticker task wakes every 0.5 ms; the largest gap between two wake-ups while an operation runs = the time every
stream in the API process would have waited. Image code and the model's tokenizer; no GPU, no engine."""
import asyncio, os, sys, time, json
from concurrent.futures import ThreadPoolExecutor


async def lag_during(coro_fn):
    gaps = []
    stop = False
    async def ticker():
        last = time.perf_counter()
        while not stop:
            await asyncio.sleep(0.0005)
            now = time.perf_counter(); gaps.append(now - last); last = now
    t = asyncio.create_task(ticker())
    await asyncio.sleep(0.02)
    gaps.clear()
    t0 = time.perf_counter()
    await coro_fn()
    dur = time.perf_counter() - t0
    await asyncio.sleep(0.005)
    stop = True
    await t
    return round(dur * 1e3, 2), round(max(gaps) * 1e3, 2)


async def main():
    from vllm.tokenizers import get_tokenizer
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
    import msgspec
    tok = get_tokenizer("/model")
    text = open(os.environ.get("PROSE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "prose.txt"))).read()
    n_tok = int(os.environ.get("PROMPT_TOKENS", "120720"))
    ids1 = tok.encode(text)
    reps = n_tok // len(ids1) + 1
    prompt = ("\n\n".join([text] * reps))
    ids = tok.encode(prompt)[:n_tok]
    prompt = tok.decode(ids)
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(4)
    res = {}
    body = json.dumps({"model": "submission", "prompt": prompt, "max_tokens": 128, "temperature": 0.0, "stream": True})
    async def op_json():
        json.loads(body)
    res["json.loads of the request body (on the loop)"] = await lag_during(op_json)
    async def op_tok_thread():
        await loop.run_in_executor(pool, lambda: tok(prompt))
    res["tokenizer(prompt) in a worker thread (stock renderer path)"] = await lag_during(op_tok_thread)
    try:
        from hermes.engine import fe_tok
        fn = getattr(fe_tok, "encode_exact", None) or getattr(fe_tok, "fast_encode", None) or getattr(fe_tok, "tokenize", None)
        names = [n for n in dir(fe_tok) if not n.startswith("__")]
        res["fe_tok names"] = names[:30]
    except Exception as e:  # noqa: BLE001
        res["fe_tok import"] = repr(e)
    async def op_encode_batch():
        k = 8; n = len(prompt) // k
        parts = [prompt[i * n:(i + 1) * n] for i in range(k)]
        await loop.run_in_executor(pool, lambda: tok._tokenizer.encode_batch(parts, add_special_tokens=False))
    res["encode_batch of 8 pieces in a worker thread (FE-TOK's call)"] = await lag_during(op_encode_batch)
    sp = SamplingParams(max_tokens=128, temperature=0.0, output_kind=RequestOutputKind.DELTA)
    r = EngineCoreRequest(request_id="a", prompt_token_ids=ids, mm_features=None, sampling_params=sp, pooling_params=None,
                          arrival_time=time.time(), lora_request=None, cache_salt=None, data_parallel_rank=None,
                          external_req_id="a")
    enc = msgspec.msgpack.Encoder()
    async def op_msgpack():
        enc.encode(r)
    res["msgpack encode of the EngineCoreRequest (IPC to the engine, on the loop)"] = await lag_during(op_msgpack)
    op = OutputProcessor(tok, log_stats=False)
    async def op_add():
        op.add_request(r, None, None, 0, RequestOutputCollector(RequestOutputKind.DELTA, "a"))
    res["OutputProcessor.add_request: DecodeStream(ids=prompt) (on the loop)"] = await lag_during(op_add)
    st = op.request_states["a"]
    out_ids = tok.encode(" The answer is B because")
    async def op_first():
        st.detokenizer.update([out_ids[0]], False)
    res["first detokenizer step (decodes the prompt twice, on the loop)"] = await lag_during(op_first)
    async def op_next():
        st.detokenizer.update([out_ids[1]], False)
    res["second detokenizer step (on the loop)"] = await lag_during(op_next)
    async def op_first_thread():
        op.add_request(msgspec.structs.replace(r, request_id="b", external_req_id="b"), None, None, 0,
                       RequestOutputCollector(RequestOutputKind.DELTA, "b"))
        sb = op.request_states["b"]
        await loop.run_in_executor(pool, lambda: sb.detokenizer.update([out_ids[0]], False))
    res["first detokenizer step in a worker thread (does the Rust call release the GIL?)"] = await lag_during(op_first_thread)
    async def op_del():
        op.request_states.pop("a", None); op.request_states.pop("b", None)
    res["dropping two finished request states (on the loop)"] = await lag_during(op_del)
    print(f"prompt tokens {len(ids)}, chars {len(prompt)}")
    for k, v in res.items():
        if isinstance(v, tuple):
            print(f"  {k:82s} duration {v[0]:8.2f} ms   longest event-loop gap {v[1]:8.2f} ms")
        else:
            print(f"  {k}: {v}")

asyncio.run(main())

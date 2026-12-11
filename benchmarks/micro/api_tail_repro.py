"""CPU-only reproduction of the API-process stall behind the short-answer TPOT failure (rc6 T2 shuffled, book 147).

REAL: vLLM's AsyncLLM output handler loop, AsyncMPClient.get_output_async, OutputProcessor, RequestOutputCollector and
the tokenizers DecodeStream of the image, the model's tokenizer, prompts of the failing requests' token counts.
MODEL: the engine. A feeder PROCESS sends the per-step outputs over a socket at the times of a schedule (13.5 ms per
decode step, the A100 pace); no GPU, no HTTP. So this measures the API process only: when each request's deltas reach
its stream consumer."""
import asyncio, json, multiprocessing as mp, os, socket, sys, time, types

STEP = float(os.environ.get("STEP_MS", "13.5")) / 1e3


def feeder(sock, schedule, t0):
    for t, outs in schedule:
        d = t0 + t - time.perf_counter()
        if d > 0:
            time.sleep(d)
        sock.sendall((json.dumps(outs) + "\n").encode())
    sock.close()


def scenario(name, n_prompt):
    """-> (requests {rid: (prompt_tokens, n_out)}, schedule [(t, [[rid, last]])])"""
    P = n_prompt
    def run(first_step, n, rid, sprint=True):
        return [(first_step + i, rid, i == n - 1) for i in range(n)]
    ev, reqs = [], {}
    def add(rid, p, n, first):
        reqs[rid] = (p, n)
        ev.extend(run(first, n, rid))
    if name == "short_alone":
        add("blank0", P, 5, 0)
    elif name == "short+summary":
        add("sum", P, 60, 0); add("blank0", P, 5, 0)
    elif name == "2short+summary":
        add("sum", P, 60, 0); add("blank0", P, 5, 0); add("blank1", P, 4, 0)
    elif name.startswith("observed"):                 # book 147: next/0,1 get their first token K steps later
        k = int(name.split("@")[1]) if "@" in name else 5
        add("sum", P, 60, 0); add("blank0", P, 5, 0); add("blank1", P, 4, 0)
        add("next1", P, 15, k); add("next0", P, 19, k)
    elif name.startswith("otherdoc"):                 # the later first token belongs to ANOTHER document (cold prefill end)
        k = int(name.split("@")[1]) if "@" in name else 3
        add("sum", P, 60, 0); add("blank0", P, 5, 0); add("blank1", P, 4, 0)
        add("cold_other", 208000, 40, k)
    elif name.startswith("alone_then_other"):         # one short answer, another document's first token K steps later
        k = int(name.split("@")[1]) if "@" in name else 2
        add("blank0", P, 5, 0); add("cold_other", 144436, 40, k)
    else:
        raise SystemExit(name)
    by = {}
    for s, rid, last in ev:
        by.setdefault(s, []).append([rid, last])
    return reqs, [(s * STEP, by[s]) for s in sorted(by)]


async def one(name, tok, ids_pool, out_ids, fix, n_prompt):
    from vllm.sampling_params import RequestOutputKind, SamplingParams
    from vllm.v1.engine import EngineCoreOutput, EngineCoreOutputs, EngineCoreRequest, FinishReason
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core_client import AsyncMPClient
    from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector

    reqs, schedule = scenario(name, n_prompt)
    op = OutputProcessor(tok, log_stats=False)
    blocks = []
    orig_po = op.process_outputs
    def timed(*a, **k):
        t = time.perf_counter(); r = orig_po(*a, **k); d = time.perf_counter() - t
        if d > 0.002:
            blocks.append((t, d, [o.request_id for o in a[0]]))
        return r
    op.process_outputs = timed

    class Core(AsyncMPClient):                       # the image's get_output_async (and whatever patches it)
        def __init__(self):
            self.outputs_queue = asyncio.Queue()
        def _ensure_output_queue_task(self):
            pass
        async def abort_requests_async(self, ids):
            pass
    core = Core()
    cols, t_add = {}, {}
    for rid, (p, n) in reqs.items():
        sp = SamplingParams(max_tokens=128 if n < 100 else 1200, temperature=0.0, output_kind=RequestOutputKind.DELTA)
        r = EngineCoreRequest(request_id=rid, prompt_token_ids=ids_pool[:p], mm_features=None, sampling_params=sp,
                              pooling_params=None, arrival_time=time.time(), lora_request=None, cache_salt=None,
                              data_parallel_rank=None, external_req_id=rid)
        q = RequestOutputCollector(RequestOutputKind.DELTA, rid)
        t = time.perf_counter(); op.add_request(r, None, None, 0, q); t_add[rid] = time.perf_counter() - t
        cols[rid] = q
    fake = types.SimpleNamespace(output_handler=None, engine_core=core, output_processor=op, log_stats=False,
                                 logger_manager=None,
                                 renderer=types.SimpleNamespace(mm_processor_cache=None, stat_mm_cache=lambda: None))
    AsyncLLM._run_output_handler(fake)

    a, b = socket.socketpair()
    reader, _ = await asyncio.open_connection(sock=a)
    count = {rid: 0 for rid in reqs}
    async def sock_task():                           # like process_outputs_socket: drain what is there, then wait
        while True:
            line = await reader.readline()
            if not line:
                return
            outs = []
            for rid, last in json.loads(line):
                tid = out_ids[count[rid] % len(out_ids)]; count[rid] += 1
                outs.append(EngineCoreOutput(request_id=rid, new_token_ids=[tid],
                                             finish_reason=FinishReason.STOP if last else None))
            core.outputs_queue.put_nowait(EngineCoreOutputs(outputs=outs, timestamp=time.monotonic()))
    res = {}
    async def consume(rid):
        q = cols[rid]; first = None; n = 0; chunks = 0
        while True:
            out = q.get_nowait() or await q.get()
            now = time.perf_counter()
            k = len(out.outputs[0].token_ids); n += k; chunks += 1
            if first is None:
                first = now; nfirst = k
            if out.finished:
                res[rid] = (first, now, n, chunks, nfirst)
                return
    t0 = time.perf_counter() + 0.25
    p = mp.get_context("fork").Process(target=feeder, args=(b, schedule, t0)); p.start(); b.close()
    st = asyncio.create_task(sock_task())
    await asyncio.gather(*(consume(r) for r in reqs))
    st.cancel(); fake.output_handler.cancel(); p.join()
    eng = {}
    for t, outs in schedule:
        for rid, last in outs:
            eng.setdefault(rid, [t, t]); eng[rid][1] = t
    rows = []
    for rid, (p_, n_) in reqs.items():
        f, d, n, ch, nf = res[rid]
        rows.append(dict(scenario=name, fix=fix, rid=rid, prompt=p_, n=n,
                         engine_first_ms=round(eng[rid][0] * 1e3, 1), engine_done_ms=round(eng[rid][1] * 1e3, 1),
                         first_text_ms=round((f - t0) * 1e3, 1), done_ms=round((d - t0) * 1e3, 1),
                         gap_ms=round((d - f) * 1e3, 2), tpot_ms=round((d - f) * 1e3 / max(n - 1, 1), 2),
                         chunks=ch, tokens_in_first_chunk=nf, add_request_ms=round(t_add[rid] * 1e3, 2)))
    blk = [dict(at_ms=round((t - t0) * 1e3, 1), ms=round(d * 1e3, 1), first_tokens_of=ids) for t, d, ids in blocks]
    return rows, blk


def main():
    fix = os.environ.get("FIX", "none")
    if fix == "proto":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import flush_proto
        from vllm.v1.engine.core_client import AsyncMPClient
        flush_proto.install(AsyncMPClient)
    elif fix == "plugin":
        from hermes.engine import api_flush
        api_flush.install()
    from vllm.tokenizers import get_tokenizer
    tok = get_tokenizer("/model")
    text = open(os.environ.get("PROSE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "prose.txt"))).read()
    ids = tok.encode(text)
    pool = (ids * (210000 // len(ids) + 1))[:210000]
    out_ids = tok.encode(" The answer is B because the story says so and nothing else was asked of us here today")
    n_prompt = int(os.environ.get("PROMPT_TOKENS", "120720"))
    names = sys.argv[1:] or ["short_alone", "short+summary", "2short+summary", "observed@5", "observed@1", "observed@3",
                             "otherdoc@3", "alone_then_other@2"]
    allr = []
    for name in names:
        for rep in range(int(os.environ.get("REPS", "3"))):
            rows, blk = asyncio.run(one(name, tok, pool, out_ids, fix, n_prompt))
            for r in rows:
                r["rep"] = rep; allr.append(r)
            short = [r for r in rows if r["n"] <= 8]
            print(f"{name:20s} fix={fix:6s} rep={rep} " + " | ".join(
                f"{r['rid']} n={r['n']} first={r['first_text_ms']:.1f} done={r['done_ms']:.1f} gap={r['gap_ms']:.2f}ms "
                f"tpot={r['tpot_ms']:.2f}" for r in short) + "  blocks=" + json.dumps(blk), flush=True)
    out = os.environ.get("OUT")
    if out:
        json.dump(allr, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()

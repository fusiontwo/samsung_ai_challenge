"""A discrete-event model of vLLM 0.34's API-server output path, for the short-answer TPOT failures (CPU only, no vLLM).

What it reproduces (docs/research/hx_1211/final_validation_1211.md 6.2, the image's vllm/v1/engine/{core_client,
async_llm,output_processor}.py; benchmarks/micro/api_tail_repro.py on cand/hx-flush-1211 ran the real classes, which are
not importable here):
  - zmq reader task: when it runs, it moves every engine output batch that has arrived into `outputs_queue` without
    yielding (an awaited socket that already has data does not suspend);
  - output handler task: `await client.get_output_async()` (= `outputs_queue.get()`, which does not yield while the queue
    is non-empty), then per output a detokenizer step, then `collector.put()`; it yields only when the queue is empty.
    A request's FIRST detokenizer step is O(prompt) (the DecodeStream is primed with the prompt ids) and blocks the event
    loop; later steps are cheap;
  - RequestOutputCollector: `put` merges into the undelivered output and sets an event; the request's stream task
    writes what it gets (client time) and yields once for the HTTP send.
Time is virtual: CPU work on the event loop (detokenizer steps) advances it; when every task waits, it jumps to the next
engine output. The engine side is a list of (engine time, outputs) given by the test. `Client` classes are fresh per run
so hermes.engine.api_flush can be installed on one and not on another.
"""
from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import types

from hermes.engine import api_flush


def out(rid, n=1, fin=False):
    return types.SimpleNamespace(request_id=rid, new_token_ids=[7] * n, finish_reason="stop" if fin else None)


@dataclasses.dataclass
class Stream:
    first: float | None = None
    done: float | None = None
    tokens: int = 0
    writes: int = 0


class _Collector:
    def __init__(self):
        self.output, self.ready = None, asyncio.Event()

    def put(self, o):
        if self.output is None:
            self.output = [o]
            self.ready.set()
        else:
            self.output.append(o)                     # merged with the undelivered output

    async def get(self):
        while self.output is None:
            await self.ready.wait()
        o, self.output = self.output, None
        self.ready.clear()
        return o


def client_class():
    class AsyncMPClient:
        def __init__(self):
            self.outputs_queue = asyncio.Queue()
            self.waiting = False

        async def get_output_async(self):
            self.waiting = True
            try:
                return await self.outputs_queue.get()
            finally:
                self.waiting = False
    return AsyncMPClient


@contextlib.contextmanager
def flush_state():
    """api_flush keeps module-global state (installed guard, started ids): fresh for one run, restored after."""
    saved = dict(api_flush.STATE)
    api_flush.STATE.clear()
    api_flush.STATE.update({"dirty": False, "started": set(), "flushes": 0, "batches": 0, "disabled": False,
                            "installed": False})
    try:
        yield api_flush.STATE
    finally:
        api_flush.STATE.clear()
        api_flush.STATE.update(saved)


def run(engine, prime_s: dict, flush: bool, tok_s: float = 3e-5) -> tuple[dict, dict]:
    """engine: [(engine time s, [out(...), ...]), ...] sorted by time. prime_s: request id -> CPU seconds of its first
    detokenizer step (others: tok_s). Returns ({request id: Stream}, api_flush state of the run)."""
    with flush_state() as st:
        cls = client_class()
        if flush:
            api_flush.install(cls=cls)
        res = asyncio.run(_serve(cls(), engine, prime_s, tok_s))
        return res, dict(st)


async def _serve(client, engine, prime_s, tok_s):
    clock = [0.0]
    rids = sorted({o.request_id for _, outs in engine for o in outs})
    coll = {r: _Collector() for r in rids}
    streams = {r: Stream() for r in rids}
    finished = {r for _, outs in engine for o in outs if o.finish_reason for r in [o.request_id]}
    q = client.outputs_queue

    async def reader():
        i = 0
        while i < len(engine):
            await asyncio.sleep(0)
            moved = False
            while i < len(engine) and engine[i][0] <= clock[0] + 1e-12:
                q.put_nowait(types.SimpleNamespace(outputs=engine[i][1]))
                i, moved = i + 1, True
            if moved or not (client.waiting and q.empty()):
                continue
            for _ in range(6):                    # let every task that is ready at this instant run first
                await asyncio.sleep(0)
            if client.waiting and q.empty():
                clock[0] = max(clock[0], engine[i][0])

    async def handler():
        primed, left = set(), set(finished)
        while left:
            batch = await client.get_output_async()
            for o in batch.outputs:
                if o.request_id not in primed and o.new_token_ids:
                    primed.add(o.request_id)
                    clock[0] += prime_s.get(o.request_id, tok_s)
                else:
                    clock[0] += tok_s
                coll[o.request_id].put(o)
                if o.finish_reason:
                    left.discard(o.request_id)

    async def stream(rid):
        s = streams[rid]
        while True:
            outs = await coll[rid].get()
            s.tokens += sum(len(o.new_token_ids) for o in outs)
            s.writes += 1
            if s.first is None and s.tokens:
                s.first = clock[0]
            if any(o.finish_reason for o in outs):
                s.done = clock[0]
                return
            await asyncio.sleep(0)                # the HTTP send

    tasks = [asyncio.create_task(stream(r)) for r in rids if r in finished]
    rd = asyncio.create_task(reader())
    await handler()
    await asyncio.gather(*tasks)
    rd.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await rd
    return streams


def official_tpot_ms(s: Stream, n: int) -> float:
    """Official client: (completion - first non-empty text) / (output tokens - 1), at 0.1 ms resolution."""
    return round((s.done - s.first) * 1e4) / 10 / (n - 1)

"""API-FLUSH: deliver tokens that are already in the API server before another request's first detokenizer step
(flag HERMES_API_FLUSH=1). API server process only; nothing reaches the engine, no token, text or finish reason changes.

Problem (A100, rc6, T2 shuffled, 2026-12-11: en_sum_blank/147/0 and /1, 5 and 4 tokens, TPOT 26.2 / 35.7 ms per token
against 0.6 / 0.7 ms in the reference = 44x / 51x; reproduced on a CPU with the image's own API code,
docs/research/hx_1211/short_output_api_stall.md): vLLM v0.34 primes each request's DecodeStream with the whole
prompt, so the FIRST detokenizer step of a request decodes its prompt twice (22-25 ms for 120K tokens on the dev CPU,
46-52 ms on the pod). The output handler runs on the API event loop and, while batches of engine outputs are queued,
goes from one batch to the next without yielding. A short answer whose first text has been sent and whose remaining
tokens are already queued therefore waits behind the first step of every request that starts in a later queued batch
(2 x ~52 ms for the two follow-ups of book 147), although the GPU produced those tokens long before.

Method: `AsyncMPClient.get_output_async` yields to the event loop (asyncio.sleep(0), N_YIELD times) before it hands
out a batch that carries the first token of some request, when outputs handed out since the handler last waited may
still sit in the per-request collectors. The stream tasks then write what they have, and only then the handler starts
the O(prompt) step. Nothing is held back: no timer, no reordering, the batch that follows is the one the engine sent.
A request alone never triggers it (the handler waits on an empty queue after its own first step, as in stock vLLM).
Any error in this code disables it for the rest of the process (stock behaviour) and is logged once."""
from __future__ import annotations

import asyncio
import os

N_YIELD = int(os.environ.get("HERMES_API_FLUSH_YIELDS", "3"))
STATE = {"dirty": False, "started": set(), "flushes": 0, "batches": 0, "disabled": False, "installed": False}
_LOG_AT = {1, 16, 256, 4096, 65536}


def needs_flush(st: dict, outputs, natural: bool) -> bool:
    """Bookkeeping for one batch; True when the caller should yield before handing it out."""
    if natural:
        st["dirty"] = False
    outs = getattr(outputs, "outputs", None) or ()
    started = st["started"]
    first = False
    for o in outs:
        rid = o.request_id
        if rid not in started and o.new_token_ids:
            first = True
            started.add(rid)
        if o.finish_reason is not None:
            started.discard(rid)
    if len(started) > 8192:                     # ids of requests aborted by their client never finish here
        started.clear()
    flush = first and st["dirty"]
    if flush:
        st["dirty"] = False
    if outs:
        st["dirty"] = True
        st["batches"] += 1
    return flush


def install(log=None, cls=None) -> bool:
    if STATE["installed"]:
        return True
    if cls is None:
        from vllm.v1.engine.core_client import AsyncMPClient as cls
    orig = cls.get_output_async
    st = STATE

    async def get_output_async(self):
        if st["disabled"]:
            return await orig(self)
        q = getattr(self, "outputs_queue", None)
        natural = q is None or q.empty()            # an empty queue: the handler waits, the stream tasks run
        outputs = await orig(self)
        try:
            flush = needs_flush(st, outputs, natural)
        except Exception as e:  # noqa: BLE001
            st["disabled"] = True
            if log:
                log("api_flush: disabled after an error (%s: %s); stock behaviour from here on", type(e).__name__, e)
            return outputs
        if flush:
            for _ in range(N_YIELD):
                await asyncio.sleep(0)
            st["flushes"] += 1
            if log and st["flushes"] in _LOG_AT:
                log("api_flush: flushes=%d batches=%d", st["flushes"], st["batches"])
        return outputs

    cls.get_output_async = get_output_async
    st["installed"] = True
    if log:
        log("api_flush: installed (yields=%d, %s.get_output_async)", N_YIELD, cls.__name__)
    return True

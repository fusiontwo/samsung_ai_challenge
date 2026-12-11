"""API-FLUSH (src/hermes/engine/api_flush.py): the output handler yields before a queued batch that starts a new
stream, so tokens already handed out are written first; alone / on an empty queue nothing changes."""
import asyncio
import types

from hermes.engine import api_flush


def _out(rid, fin=None, toks=(1,)):
    return types.SimpleNamespace(request_id=rid, new_token_ids=list(toks), finish_reason=fin)


def _batch(*outs):
    return types.SimpleNamespace(outputs=list(outs))


def _fresh():
    return {"dirty": False, "started": set(), "flushes": 0, "batches": 0, "disabled": False, "installed": False}


def test_bookkeeping_flushes_only_before_a_new_stream_behind_undelivered_outputs():
    st = _fresh()
    assert not api_flush.needs_flush(st, _batch(_out("a"), _out("b")), natural=True)     # first batch: nothing pending
    assert not api_flush.needs_flush(st, _batch(_out("b")), natural=False)               # tail of b, no new stream
    assert not api_flush.needs_flush(st, _batch(_out("b", fin="stop")), natural=False)
    assert api_flush.needs_flush(st, _batch(_out("a"), _out("c"), _out("d")), natural=False)   # c, d start: flush first
    assert not api_flush.needs_flush(st, _batch(_out("c")), natural=False)
    assert not api_flush.needs_flush(st, _batch(_out("e")), natural=True)                # the handler waited: delivered
    assert st["started"] == {"a", "c", "d", "e"}


def test_a_request_alone_never_flushes():
    st = _fresh()
    assert not api_flush.needs_flush(st, _batch(_out("a")), natural=True)
    for _ in range(3):
        assert not api_flush.needs_flush(st, _batch(_out("a")), natural=False)
    assert not api_flush.needs_flush(st, _batch(_out("a", fin="stop")), natural=False)
    assert st["started"] == set()


def test_empty_and_tokenless_batches_do_not_start_streams():
    st = _fresh()
    assert not api_flush.needs_flush(st, _batch(), natural=False)
    assert not st["dirty"]
    assert not api_flush.needs_flush(st, _batch(_out("a", toks=())), natural=False)
    assert "a" not in st["started"]


def _client(order, st):
    class Client:
        def __init__(self):
            self.outputs_queue = asyncio.Queue()

        async def get_output_async(self):
            return await self.outputs_queue.get()
    saved = dict(api_flush.STATE)
    api_flush.STATE.clear(); api_flush.STATE.update(st)
    api_flush.install(cls=Client)
    return Client, saved


def test_wrapper_lets_stream_tasks_run_before_the_batch_that_starts_new_streams():
    async def main():
        Client, saved = _client([], _fresh())
        try:
            c = Client()
            order = []
            ready = asyncio.Event()

            async def stream():                       # a stream task woken by the collector
                await ready.wait()
                order.append("stream wrote the tail")

            t = asyncio.create_task(stream())
            c.outputs_queue.put_nowait(_batch(_out("b")))                 # first token of b
            c.outputs_queue.put_nowait(_batch(_out("b", fin="stop")))     # its tail, already queued
            c.outputs_queue.put_nowait(_batch(_out("c"), _out("d")))      # two new streams (O(prompt) first steps)
            await c.get_output_async(); order.append("batch 1")
            await c.get_output_async(); order.append("batch 2"); ready.set()   # collector.put() wakes the stream
            await c.get_output_async(); order.append("batch 3 (first steps)")
            await t
            assert order == ["batch 1", "batch 2", "stream wrote the tail", "batch 3 (first steps)"]
            assert api_flush.STATE["flushes"] == 1
        finally:
            api_flush.STATE.clear(); api_flush.STATE.update(saved)
    asyncio.run(main())


def test_wrapper_error_disables_itself_and_keeps_the_stream():
    async def main():
        Client, saved = _client([], _fresh())
        try:
            c = Client()
            bad = types.SimpleNamespace(outputs=[object()])              # no request_id: bookkeeping raises
            c.outputs_queue.put_nowait(bad)
            c.outputs_queue.put_nowait(_batch(_out("a")))
            assert await c.get_output_async() is bad
            assert api_flush.STATE["disabled"]
            assert (await c.get_output_async()).outputs[0].request_id == "a"
        finally:
            api_flush.STATE.clear(); api_flush.STATE.update(saved)
    asyncio.run(main())

"""EMB-SO (stream-ordered CPU embedding gather): exactness and stream ordering.
  CPU part:  docker run --rm -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 hermes:v1.2.2 \
                 -m pytest -q tests/correctness/test_emb_so.py
  GPU part:  same with --gpus all
Checks: (1) the library gather equals torch.index_select bit for bit (int32 / int64 ids, single-thread and pool
sizes); (2) out-of-range ids are counted; (3) the stream-ordered gather equals table[ids] bit for bit, including
when the ids are produced by GPU work still queued behind a long kernel (the host function must see them);
(4) the CPU call does not wait for the GPU; (5) slot reuse over many calls; (6) refused during graph capture."""
import time

import pytest

torch = pytest.importorskip("torch")

from hermes.engine import emb_so  # noqa: E402

V, H = 5003, 4096


def _table(pinned=False):
    g = torch.Generator().manual_seed(0)
    t = torch.randn(V, H, generator=g).to(torch.bfloat16)
    return t.pin_memory() if pinned else t


def _same(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("n", [1, 63, 64, 65, 1023, 1024, 3001])
def test_sync_gather_exact(dtype, n):
    t = _table()
    ids = torch.randint(0, V, (n,), dtype=dtype, generator=torch.Generator().manual_seed(n))
    ids[0] = V - 1
    assert _same(emb_so.gather_sync(t, ids), torch.index_select(t, 0, ids.long()))


def test_out_of_range_counted():
    t = _table()
    e0 = emb_so.stats()["errors"]
    out = emb_so.gather_sync(t, torch.tensor([3, V, -1, 7], dtype=torch.int64))
    assert emb_so.stats()["errors"] == e0 + 2
    assert _same(out[0], t[3]) and _same(out[3], t[7]) and _same(out[1], t[0]) and _same(out[2], t[0])


gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


@gpu
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_async_exact_behind_queued_work(dtype):
    t = _table(pinned=True)
    g = emb_so.Gatherer(t)
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for n in (1, 64, 2048, 5000):
            ids_src = torch.randint(0, V, (n,), dtype=dtype, device="cuda")
            ids = torch.zeros_like(ids_src)
            torch.cuda._sleep(50_000_000)          # long kernel: the ids below are written only after it
            ids.copy_(ids_src)                       # GPU work producing the ids (like the sampler)
            out = g(ids)
            ref = t[ids_src.cpu().long()].cuda()
            s.synchronize()
            assert _same(out, ref), n


@gpu
def test_call_does_not_wait_for_gpu():
    t = _table(pinned=True)
    g = emb_so.Gatherer(t)
    ids = torch.randint(0, V, (32,), dtype=torch.int32, device="cuda")
    g(ids)
    torch.cuda.synchronize()
    torch.cuda._sleep(400_000_000)                   # ~0.2-0.4 s of GPU time queued
    t0 = time.perf_counter()
    out = g(ids)
    dt = time.perf_counter() - t0
    torch.cuda.synchronize()
    assert dt < 0.05, dt
    assert _same(out, t[ids.cpu().long()].cuda())


@gpu
def test_slot_reuse_many_calls():
    t = _table(pinned=True)
    g = emb_so.Gatherer(t, slots=2, init_tokens=16)
    outs, refs = [], []
    for k in range(40):
        n = 1 + (k * 37) % 700
        ids = torch.randint(0, V, (n,), dtype=torch.int64, device="cuda")
        outs.append(g(ids))
        refs.append(ids.cpu())
    torch.cuda.synchronize()
    for o, r in zip(outs, refs):
        assert _same(o, t[r].cuda())


@gpu
def test_refused_during_capture():
    t = _table(pinned=True)
    g = emb_so.Gatherer(t)
    ids = torch.zeros(4, dtype=torch.int32, device="cuda")
    graph = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        with pytest.raises(RuntimeError, match="capture"):
            with torch.cuda.graph(graph, stream=s):
                g(ids)


@gpu
def test_cpu_ids_fall_back_to_plain_lookup():
    t = _table(pinned=True)
    g = emb_so.Gatherer(t)
    ids = torch.tensor([5, 0, V - 1], dtype=torch.int64)
    assert _same(g(ids), t[ids])


@gpu
def test_slot_fenced_when_a_call_fails_midway():
    """A raise after the host function was queued (e.g. GPU OOM on the output) still fences the slot, so a later call
    never regrows or rewrites its pinned buffers under the orphaned host function; later calls stay exact."""
    t = _table(pinned=True)
    g = emb_so.Gatherer(t, slots=2, init_tokens=16)
    orig = g._to_device

    def boom(*a, **k):
        raise RuntimeError("injected failure after the enqueue")

    torch.cuda._sleep(50_000_000)                # keep the stream busy: the orphaned work is still queued below
    g._to_device = boom
    with pytest.raises(RuntimeError, match="injected"):
        g(torch.randint(0, V, (500,), dtype=torch.int64, device="cuda"))
    assert g.events[0] is not None              # fenced behind the queued D2H + host function
    g._to_device = orig
    outs, refs = [], []
    for k in range(6):                           # cycles through slot 0 again, with growth (n > 16)
        ids = torch.randint(0, V, (100 + 300 * k,), dtype=torch.int32, device="cuda")
        outs.append(g(ids))
        refs.append(ids.cpu().long())
    torch.cuda.synchronize()
    for o, r in zip(outs, refs):
        assert _same(o, t[r].cuda())


@gpu
def test_plugin_falls_back_to_sync_gather_on_runtime_error():
    """vllm_plugin's embed_input_ids: an EMB-SO failure at run time serves the step (and the rest of the process) with
    the synchronous gather, exactly; no exception reaches vLLM (zero-error rule)."""
    from hermes.engine import host_embeddings, vllm_plugin

    class Model:
        def load_weights(self, weights):
            return set()

        def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
            raise AssertionError("the GPU embedding path must not be used in copy mode")

    host_embeddings._patch_embed_class(Model, "copy", vllm_plugin._log)
    m = Model()
    t = _table(pinned=True)
    m._hermes_embed_cpu = t
    g = emb_so.Gatherer(t, slots=2, init_tokens=16)
    m._hermes_emb_so = g
    ids = torch.randint(0, V, (777,), dtype=torch.int32, device="cuda")
    ref = t[ids.cpu().long()]
    assert _same(m.embed_input_ids(ids).cpu(), ref)          # EMB-SO path
    g._to_device = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected"))
    out = m.embed_input_ids(ids)                              # fails inside EMB-SO -> synchronous gather
    assert out.device.type == "cuda" and _same(out.cpu(), ref)
    assert m._hermes_emb_so is None and m._hermes_emb_so_failed is g
    assert _same(m.embed_input_ids(ids).cpu(), ref)          # stays on the synchronous path

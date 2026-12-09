"""EMB-SO: stream-ordered CPU embedding gather (exact) for `embed_on_cpu: copy`, flag HERMES_EMB_SO=1.

The synchronous path (vllm_plugin `_patch_embed_class` embed_input_ids) runs `input_ids.to("cpu")` before every
forward. vLLM v0.34 calls it right before the graph replay (`model_states/default.py` prepare_inputs_embeds,
`model_runner.py` execute_model), so the CPU thread that launches the step blocks until the GPU drains and then
launches the H2D copy, the input copies, the rope-position kernel and the graph replay one by one onto an idle GPU
(A100 prof-prod trace, profiler on: ~0.8 ms GPU idle per decode-only step in a chain of 50-230 us gaps; prefill
chunks add the single-thread gather, up to ~8 ms for 7616 rows). Here the gather is stream-ordered:
    async D2H of the ids -> host function (C++, no CUDA calls) copies the rows into a pinned staging buffer
    -> async H2D of the staging buffer
so the CPU thread returns at once and async scheduling keeps its one-step lead. Big gathers use a small private
thread pool (src/hermes/csrc/emb_gather.cpp).

Exactness: the rows are byte copies of the rows torch.index_select reads. Out-of-range ids (vLLM validates prompt ids
and the sampler stays below the vocabulary, so this should never happen) are replaced by row 0 in the host function,
counted, and raise at a later call (the count is read before that call's host function has run).
Failure handling: any exception leaves the slot fenced by an event recorded after everything already queued on it;
the plugin (vllm_plugin `_patch_embed_class`) then drains the queued work and serves the step and the rest of the
process with the synchronous gather (zero-error rule).
Compliance: as `copy` (docs/compliance_matrix.md row 9): the table is reached only by the CPU and by explicit
cudaMemcpyAsync DMA of pinned staging buffers; no GPU kernel dereferences host memory (no UVA), no managed memory.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import threading

import torch

LIB_PATH = os.environ.get("HERMES_EMB_LIB", "/opt/hermes/lib/libembso.so")
SRC = pathlib.Path(__file__).resolve().parents[1] / "csrc" / "emb_gather.cpp"
_LIB = None
_LOCK = threading.Lock()


def build(out: str) -> str:
    cmd = ["g++", "-O3", "-fPIC", "-shared", "-std=c++17", "-I/usr/local/cuda/include", str(SRC),
           "-L/usr/local/cuda/lib64", "-lcudart", "-lpthread", "-o", out]
    subprocess.run(cmd, check=True)
    return out


def lib():
    global _LIB
    with _LOCK:
        if _LIB is None:
            path = LIB_PATH
            if not os.path.exists(path):
                path = build(os.environ.get("HERMES_EMB_LIB_BUILD", "/tmp/libembso.so"))
            L = ctypes.CDLL(path)
            P, I, I64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
            L.emb_init.argtypes = [I, I, I64]
            L.emb_gather.argtypes = [P, I64, I64, P, I, P, I64]
            L.emb_enqueue.argtypes = [P, P, I64, I64, P, I, P, I64]
            for f in ("emb_errors", "emb_jobs", "emb_rows", "emb_busy_ns"):
                getattr(L, f).restype = I64
            n = int(os.environ.get("HERMES_EMB_THREADS", "0")) or max(1, min(8, (os.cpu_count() or 2) - 2))
            L.emb_init(n, int(os.environ.get("HERMES_EMB_SPIN_US", "30")),
                       int(os.environ.get("HERMES_EMB_PAR_MIN", "1024")))
            L._hermes_threads = n
            _LIB = L
    return _LIB


def stats() -> dict:
    L = lib()
    return {"jobs": L.emb_jobs(), "rows": L.emb_rows(), "busy_s": L.emb_busy_ns() / 1e9, "errors": L.emb_errors(),
            "threads": L._hermes_threads}


def gather_sync(table: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
    """Synchronous library gather (tests): table [V, H] CPU contiguous, ids CPU int32/int64 1-D."""
    L = lib()
    assert table.device.type == "cpu" and table.is_contiguous() and table.dim() == 2
    ids = ids.reshape(-1).contiguous()
    assert ids.device.type == "cpu" and ids.dtype in (torch.int32, torch.int64)
    out = torch.empty(ids.shape[0], table.shape[1], dtype=table.dtype)
    rc = L.emb_gather(table.data_ptr(), table.shape[0], table.shape[1] * table.element_size(), ids.data_ptr(),
                      1 if ids.dtype == torch.int64 else 0, out.data_ptr(), ids.shape[0])
    if rc != 0:
        raise RuntimeError("emb_gather failed")
    return out


class Gatherer:
    """Stream-ordered gather from a pinned host table. A slot (pinned ids + staging buffers) is reused only after the
    H2D copy that read it completed (event), so an in-flight host function or copy never sees its buffers change."""

    def __init__(self, table: torch.Tensor, slots: int = 4, init_tokens: int = 8192):
        assert table.device.type == "cpu" and table.is_contiguous() and table.dim() == 2
        assert table.is_pinned(), "EMB-SO needs a pinned host table (DMA source)"
        self.L = lib()
        self.table = table
        self.vocab, self.hidden = table.shape
        self.row_bytes = self.hidden * table.element_size()
        self.slots = slots
        self.ids = [None] * slots
        self.out = [torch.empty(init_tokens, self.hidden, dtype=table.dtype, pin_memory=True) for _ in range(slots)]
        self.events = [None] * slots
        self.i = 0
        self.errors_seen = self.L.emb_errors()

    def __call__(self, input_ids: torch.Tensor) -> torch.Tensor:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("EMB-SO: embed_input_ids during CUDA graph capture (embeddings must stay outside graphs)")
        ids = input_ids.reshape(-1)
        if ids.device.type != "cuda":      # not expected from vLLM's runner; keep the plain CPU lookup
            return torch.index_select(self.table, 0, ids.long())
        if ids.dtype not in (torch.int32, torch.int64):
            ids = ids.long()
        n = ids.shape[0]
        i = self.i
        self.i = (i + 1) % self.slots
        if self.events[i] is not None:
            self.events[i].synchronize()   # the copy that read this slot finished (normally steps ago)
        buf = self.ids[i]
        if buf is None or buf.dtype != ids.dtype or buf.shape[0] < n:
            self.ids[i] = buf = torch.empty(max(n, 8192), dtype=ids.dtype, pin_memory=True)
        if self.out[i].shape[0] < n:
            self.out[i] = torch.empty(max(n, 2 * self.out[i].shape[0]), self.hidden, dtype=self.table.dtype,
                                      pin_memory=True)
        ids_h, out_h = buf[:n], self.out[i][:n]
        stream = torch.cuda.current_stream(ids.device)
        try:
            ids_h.copy_(ids, non_blocking=True)                          # D2H, stream-ordered
            rc = self.L.emb_enqueue(ctypes.c_void_p(stream.cuda_stream), self.table.data_ptr(), self.vocab,
                                    self.row_bytes, ids_h.data_ptr(), 1 if ids.dtype == torch.int64 else 0,
                                    out_h.data_ptr(), n)                 # host function after the D2H
            if rc != 0:
                raise RuntimeError(f"EMB-SO: cudaLaunchHostFunc failed ({rc})")
            out = self._to_device(out_h, n, ids.device)                 # H2D after the host function
        finally:
            # Always fence the slot behind everything queued on it so far (D2H, host function, H2D), also when a
            # step above raised: a later call reuses or regrows this slot's pinned buffers only after that work.
            ev = torch.cuda.Event()
            ev.record(stream)
            self.events[i] = ev
        e = self.L.emb_errors()    # counted by host functions of earlier steps
        if e != self.errors_seen:
            self.errors_seen = e
            raise RuntimeError(f"EMB-SO: out-of-range token id gathered (library error count {e})")
        return out

    def _to_device(self, out_h: torch.Tensor, n: int, device) -> torch.Tensor:
        out = torch.empty((n, self.hidden), dtype=self.table.dtype, device=device)
        out.copy_(out_h, non_blocking=True)
        return out

    def drain(self) -> None:
        """Wait for every slot's queued work (host functions write into this object's pinned buffers)."""
        for ev in self.events:
            if ev is not None:
                ev.synchronize()

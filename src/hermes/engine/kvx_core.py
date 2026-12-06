"""KVX core: native CPU attention library, pinned host block pool, exact LSE merge (no vLLM imports here).

Used by src/hermes/engine/kvx.py (K3-exact). See src/hermes/csrc/kvx_cpu_attn.cpp for the kernel.
Compliance (docs/compliance_matrix.md row 7 / 5a-exact): host memory is reached only by explicit cudaMemcpyAsync
DMA copies of pinned buffers; no GPU kernel dereferences host memory, no UVA mapping, no managed memory.
"""
from __future__ import annotations

import ctypes
import os
import pathlib
import subprocess
import threading

import torch

HQ, HKV, D = 16, 4, 256
LIB_PATH = os.environ.get("HERMES_KVX_LIB", "/opt/hermes/lib/libkvx.so")
SRC = pathlib.Path(__file__).resolve().parents[1] / "csrc" / "kvx_cpu_attn.cpp"
_LIB = None
_LOCK = threading.Lock()


def build(out: str) -> str:
    cmd = ["g++", "-O3", "-mavx2", "-mfma", "-mf16c", "-fPIC", "-shared", "-std=c++17",
           "-I/usr/local/cuda/include", str(SRC), "-L/usr/local/cuda/lib64", "-lcudart", "-lpthread", "-o", out]
    subprocess.run(cmd, check=True)
    return out


def lib(nthreads: int | None = None, spin_us: int = 50):
    global _LIB
    with _LOCK:
        if _LIB is None:
            path = LIB_PATH
            if not os.path.exists(path):
                path = build(os.environ.get("HERMES_KVX_LIB_BUILD", "/tmp/libkvx.so"))
            L = ctypes.CDLL(path)
            P, I, F = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
            L.kvx_init.argtypes = [I, I]
            L.kvx_attn.argtypes = [P, P, P, P, P, P, P, I, I, F, F, F]
            L.kvx_enqueue.argtypes = [P, P, P, P, P, P, P, P, I, I, F, F, F]
            for f in ("kvx_errors", "kvx_jobs", "kvx_busy_ns"):
                getattr(L, f).restype = ctypes.c_int64
            n = nthreads or int(os.environ.get("HERMES_KVX_THREADS", "0")) or max(1, (os.cpu_count() or 2) - 2)
            L.kvx_init(n, spin_us)
            L._hermes_threads = n
            _LIB = L
    return _LIB


def _row_arrays(rows, qrows):
    k = torch.tensor([r[0] for r in rows], dtype=torch.int64)
    v = torch.tensor([r[1] for r in rows], dtype=torch.int64)
    n = torch.tensor([r[2] for r in rows], dtype=torch.int64)
    qr = torch.tensor(list(qrows), dtype=torch.int64)
    return k, v, n, qr


def cpu_attn(q: torch.Tensor, rows, page: int, sm_scale: float, k_scale: float = 1.0, v_scale: float = 1.0,
             qrows=None):
    """Synchronous. q: [B, HQ, D] fp32 CPU contiguous. rows: list of (k_ptr, v_ptr, n_tok) host addresses of
    [n_pages, HKV, page, D] uint8 e4m3 arrays. Returns o [B, HQ, D] fp32, lse [B, HQ] (natural log)."""
    L = lib()
    q = q.contiguous()
    o = torch.empty_like(q)
    lse = torch.empty(q.shape[0], HQ, dtype=torch.float32)
    k, v, n, qr = _row_arrays(rows, qrows if qrows is not None else range(len(rows)))
    rc = L.kvx_attn(q.data_ptr(), o.data_ptr(), lse.data_ptr(), k.data_ptr(), v.data_ptr(), n.data_ptr(),
                    qr.data_ptr(), len(rows), page, sm_scale, k_scale, v_scale)
    if rc != 0:
        raise RuntimeError("kvx_attn failed")
    return o, lse


def merge_(o_gpu: torch.Tensor, lse_gpu: torch.Tensor, o_cpu: torch.Tensor, lse_cpu: torch.Tensor,
           lse_gpu_base2: bool) -> None:
    """In place: o_gpu[i] <- exact softmax merge of two disjoint key sets. o_gpu [n, HQ, D] (bf16),
    lse_gpu [n, HQ] (FlashInfer: base 2 if lse_gpu_base2), o_cpu fp32, lse_cpu natural log (device tensors)."""
    lg = lse_gpu.float() * (0.6931471805599453 if lse_gpu_base2 else 1.0)
    m = torch.maximum(lg, lse_cpu)
    w1 = torch.exp(lg - m)
    w2 = torch.exp(lse_cpu - m)
    den = (w1 + w2).unsqueeze(-1)
    o_gpu.copy_((o_gpu.float() * w1.unsqueeze(-1) + o_cpu * w2.unsqueeze(-1)) / den)


class HostPool:
    """Preallocated pinned host buffer (pinning at run time would stall the engine thread) with a first-fit range
    allocator. Size: HERMES_KVX_HOST_GIB."""

    def __init__(self, nbytes: int, align: int = 4096):
        self.buf = torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
        self.base = self.buf.data_ptr()
        self.align = align
        self.free = [(0, nbytes)]        # sorted (offset, size)
        self.lock = threading.Lock()

    def alloc(self, n: int):
        n = (n + self.align - 1) // self.align * self.align
        with self.lock:
            for i, (off, sz) in enumerate(self.free):
                if sz >= n:
                    if sz == n:
                        self.free.pop(i)
                    else:
                        self.free[i] = (off + n, sz - n)
                    return off, n
        return None

    def release(self, off: int, n: int):
        with self.lock:
            self.free.append((off, n))
            self.free.sort()
            merged = []
            for o, s in self.free:
                if merged and merged[-1][0] + merged[-1][1] == o:
                    merged[-1] = (merged[-1][0], merged[-1][1] + s)
                else:
                    merged.append((o, s))
            self.free = merged

    def view(self, off: int, n: int) -> torch.Tensor:
        return self.buf[off:off + n]

    def free_bytes(self) -> int:
        with self.lock:
            return sum(s for _, s in self.free)


def selfcheck(page: int = 64, n_tok: int = 65536, min_gbps: float = 0.0):
    """Startup check on the serving host: correctness vs a float64 reference on a small case, then bandwidth of
    one 64K-token layer. Returns (ok, gbps, msg)."""
    import time
    g = torch.Generator().manual_seed(0)
    n_pages = (n_tok + page - 1) // page
    kv = torch.randint(0, 256, (2, n_pages, HKV, page, D), dtype=torch.uint8, generator=g)
    kv[(kv & 0x7F) == 0x7F] ^= 1                  # no NaN encodings
    kv = kv & 0xBF                                  # |x| <= 2 (exponent < 8): no overflow worries
    k, v = kv[0].contiguous(), kv[1].contiguous()
    q = torch.randn(1, HQ, D, generator=g)
    # correctness on the first 1000 tokens
    nt = 1000
    o, lse = cpu_attn(q, [(k.data_ptr(), v.data_ptr(), nt)], page, D ** -0.5, 0.9, 1.1)
    kf = k.view(torch.float8_e4m3fn).float().permute(0, 2, 1, 3).reshape(-1, HKV, D)[:nt].double() * 0.9
    vf = v.view(torch.float8_e4m3fn).float().permute(0, 2, 1, 3).reshape(-1, HKV, D)[:nt].double() * 1.1
    qd = q[0].double().view(HKV, HQ // HKV, D)
    s = torch.einsum("hgd,thd->hgt", qd, kf) * D ** -0.5
    ref_lse = torch.logsumexp(s, -1).reshape(HQ)
    ref = torch.einsum("hgt,thd->hgd", torch.softmax(s, -1), vf).reshape(HQ, D)
    err = (o[0].double() - ref).abs().max().item()
    lerr = (lse[0].double() - ref_lse).abs().max().item()
    if not (err < 1e-3 and lerr < 1e-3):
        return False, 0.0, f"selfcheck mismatch: max |o| err {err:.2e}, lse err {lerr:.2e}"
    rows = [(k.data_ptr(), v.data_ptr(), n_tok)]
    cpu_attn(q, rows, page, D ** -0.5)
    t0 = time.perf_counter()
    reps = 5
    for _ in range(reps):
        cpu_attn(q, rows, page, D ** -0.5)
    dt = (time.perf_counter() - t0) / reps
    gbps = 2 * n_tok * HKV * D / dt / 1e9
    ok = gbps >= min_gbps
    return ok, gbps, f"selfcheck: err {err:.1e}, {gbps:.1f} GB/s ({lib()._hermes_threads} threads, {dt*1e3:.1f} ms " \
                     f"per {n_tok}-token layer)"

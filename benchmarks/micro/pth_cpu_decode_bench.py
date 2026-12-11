"""Screen CPU-resident INT8 attention before integrating any serving offload."""
from __future__ import annotations

import argparse
import ctypes
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from hermes.engine import kvx_core


def compare(kernel, length, repeats, check):
    page, h_kv, h_q, dim = 1088, kvx_core.HKV, kvx_core.HQ, kvx_core.D
    pages = (length + page - 1) // page
    k, v = torch.randint(-128, 128, (2, pages, h_kv, page, dim), dtype=torch.int8)
    ks, vs = torch.rand((2, pages, page, h_kv)).mul_(0.01).add_(0.005)
    q = torch.randn((1, h_q, dim), dtype=torch.bfloat16).float()
    out = torch.empty_like(q)
    lse = torch.empty((1, h_q))
    arrays = [torch.tensor([x.data_ptr()], dtype=torch.int64) for x in (k, v, ks, vs)]
    arrays.extend((torch.tensor([length], dtype=torch.int64), torch.zeros(1, dtype=torch.int64)))
    ptrs = [x.data_ptr() for x in (q, out, lse, *arrays)]

    def call():
        if kernel(*ptrs, 1, page, dim ** -0.5):
            raise RuntimeError("CPU split attention failed")

    call()
    elapsed = []
    for _ in range(repeats):
        start = perf_counter()
        call()
        elapsed.append(perf_counter() - start)
    seconds = median(elapsed)
    bytes_read = 2 * length * h_kv * (dim + 4)
    result = {"context": length, "layer_ms": seconds * 1e3, "logical_kv_bytes": bytes_read,
              "logical_kv_GBps": bytes_read / seconds / 1e9}
    if check:
        def unpack(values, scale):
            raw = values.permute(0, 2, 1, 3).reshape(-1, h_kv, dim)[:length].double()
            return raw * scale.reshape(-1, h_kv, 1)[:length]

        q_grouped = q.double().reshape(h_kv, h_q // h_kv, dim)
        logits = torch.einsum("hgd,thd->hgt", q_grouped, unpack(k, ks)) * dim ** -0.5
        expected = torch.einsum("hgt,thd->hgd", logits.softmax(-1), unpack(v, vs)).reshape_as(out)
        result["output_error"] = float((expected - out).abs().max())
        result["lse_error"] = float((logits.logsumexp(-1).reshape_as(lse) - lse).abs().max())
        if max(result["output_error"], result["lse_error"]) > 1e-4:
            raise RuntimeError(f"CPU numerics exceed tolerance: {result}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(147)
    library = kvx_core.lib(args.threads, spin_us=0)
    kernel = library.kvx_pth_attn
    kernel.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_int, ctypes.c_int, ctypes.c_float]
    kernel.restype = ctypes.c_int
    shapes = [compare(kernel, n, args.repeats, check) for n, check in ((4313, True), (65536, False), (195840, False))]
    report = {"scope": "isolated CPU kernel, one request and one attention layer",
              "threads": args.threads, "repeats": args.repeats, "shapes": shapes}
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

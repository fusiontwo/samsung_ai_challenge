#!/usr/bin/env python3
"""Sustained hardware ceilings for the roofline (Part III-9 of the profiling plan), measured on the GPU it runs on:

  hbm      read-only (sum) and copy (read+write) bandwidth over 2 GiB tensors
  gemm     BF16 GEMM throughput at the prefill shapes of Qwen3.5-9B (M = chunk tokens; weights as vLLM merges them)
  gemv     decode GEMMs (M = 1..16 rows) per weight shape: achieved weight-read bandwidth, CUDA-graph replay of a
           rotation of weight copies larger than L2 (so repeated calls cannot be served from the 40 MB L2)
  pcie     H2D / D2H pinned and pageable copies (256 MiB)

All timings are CUDA-event based, after warmup; the GEMV rows are what one decode step pays for the weights at batch M.
Writes JSON to --out. Usage: hw_ceiling.py --out FILE [--quick]"""
import argparse
import json
import time

import torch

GiB = 1 << 30
# Qwen3.5-9B decode/prefill GEMMs as vLLM runs them (merged projections), [N, K] and how many per forward
SHAPES = {
    "mlp.gate_up [24576,4096] x32": (24576, 4096, 32),
    "mlp.down [4096,12288] x32": (4096, 12288, 32),
    "gdn.in_proj_qkvz [12288,4096] x24": (12288, 4096, 24),
    "gdn.out_proj [4096,4096] x24": (4096, 4096, 24),
    "attn.qkv [10240,4096] x8": (10240, 4096, 8),
    "attn.o_proj [4096,4096] x8": (4096, 4096, 8),
    "lm_head [248320,4096] x1": (248320, 4096, 1),
}


def ev_time(fn, iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    fn()
    torch.cuda.synchronize()
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters / 1e3


def hbm():
    x = torch.empty(GiB, dtype=torch.bfloat16, device="cuda").normal_()       # 2 GiB
    y = torch.empty_like(x)
    t_read = ev_time(lambda: x.sum(dtype=torch.float32), 10)
    t_copy = ev_time(lambda: y.copy_(x), 10)
    out = {"read_GBps": round(x.numel() * 2 / t_read / 1e9, 1), "copy_GBps": round(2 * x.numel() * 2 / t_copy / 1e9, 1)}
    del x, y
    torch.cuda.empty_cache()
    return out


def gemm(quick):
    out = {}
    for m in ([7616, 1088] if quick else [7616, 4352, 3264, 2176, 1088, 512]):
        for name, (n, k, _) in SHAPES.items():
            if n > 100000:
                continue
            a = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            w = torch.randn(n, k, dtype=torch.bfloat16, device="cuda")
            t = ev_time(lambda: torch.nn.functional.linear(a, w), 10)
            out[f"M={m} {name}"] = {"ms": round(t * 1e3, 3), "TFLOPS": round(2 * m * n * k / t / 1e12, 1)}
            del a, w
    torch.cuda.empty_cache()
    return out


def gemv(quick):
    out = {}
    l2 = 40 << 20
    for name, (n, k, per_fwd) in SHAPES.items():
        wbytes = n * k * 2
        copies = max(2, min(16, -(-4 * l2 // wbytes)))            # rotation >= 4x L2 so no copy stays in L2
        ws = [torch.randn(n, k, dtype=torch.bfloat16, device="cuda") * 0.02 for _ in range(copies)]
        for m in ([1, 2, 4] if quick else [1, 2, 3, 4, 8, 16]):
            xs = torch.randn(m, k, dtype=torch.bfloat16, device="cuda")
            ys = [torch.empty(m, n, dtype=torch.bfloat16, device="cuda") for _ in range(copies)]

            def body():
                for w, y in zip(ws, ys):
                    torch.matmul(xs, w.t(), out=y)
            body()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                body()
            t = ev_time(g.replay, 20) / copies
            out[f"M={m} {name}"] = {"us": round(t * 1e6, 1), "GBps": round(wbytes / t / 1e9, 1),
                                    "ms_per_forward": round(t * per_fwd * 1e3, 3)}
            del g, ys, xs
        del ws
        torch.cuda.empty_cache()
    for m in ([1, 2, 4] if quick else [1, 2, 3, 4, 8, 16]):
        tot = sum(v["ms_per_forward"] for kk, v in out.items() if kk.startswith(f"M={m} "))
        byt = sum(n * k * 2 * c for n, k, c in SHAPES.values())
        out[f"M={m} all decode GEMMs per forward"] = {"ms": round(tot, 3), "GB": round(byt / 1e9, 2),
                                                       "GBps": round(byt / (tot / 1e3) / 1e9, 1)}
    return out


def pcie():
    out = {}
    n = 256 << 20
    d = torch.empty(n, dtype=torch.uint8, device="cuda")
    for pinned in (True, False):
        h = torch.empty(n, dtype=torch.uint8, pin_memory=pinned)
        h.fill_(1)
        t_h2d = ev_time(lambda: d.copy_(h, non_blocking=pinned), 5)
        t_d2h = ev_time(lambda: h.copy_(d, non_blocking=pinned), 5)
        out["pinned" if pinned else "pageable"] = {"h2d_GBps": round(n / t_h2d / 1e9, 2),
                                                    "d2h_GBps": round(n / t_d2h / 1e9, 2)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    p = torch.cuda.get_device_properties(0)
    res = {"device": p.name, "sms": p.multi_processor_count, "mem_GiB": round(p.total_memory / GiB, 2),
           "torch": torch.__version__, "cuda": torch.version.cuda, "t": time.time()}
    for k, f in (("hbm", hbm), ("pcie", pcie), ("gemv", lambda: gemv(a.quick)), ("gemm", lambda: gemm(a.quick))):
        t0 = time.time()
        try:
            res[k] = f()
        except Exception as e:  # noqa: BLE001 -- one failed section must not cost the others (pod time)
            res[k] = {"error": f"{type(e).__name__}: {e}"}
            torch.cuda.empty_cache()
        res[k + "_s"] = round(time.time() - t0, 1)
        json.dump(res, open(a.out, "w"), indent=1)
        print(k, json.dumps(res[k])[:2000], flush=True)


if __name__ == "__main__":
    main()

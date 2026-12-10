"""Prefill attention of one layer on the production path (int8 per-token-head KV, SEG-FA2): time against the KV segment
size. Question: K and V of a 16,384-token segment are 67 MB in BF16 and do not fit into the A100's L2 (40 MB); do
smaller segments, which are then read from L2 by every query block, pay for their extra launches and merges?

Every variant computes the same attention (log-sum-exp merge of the segment partials; only the summation order differs).
Prints ms per layer call and TFLOP/s (4 x rows x keys x heads x dim) and the largest difference from the 16K output."""
import argparse
import json
from pathlib import Path

import torch

from hermes.kernels.seg_fa2 import SegFA2

HQ, HKV, D, PAGE = 16, 4, 256, 1088


def make(total, dev):
    g = torch.Generator(device=dev).manual_seed(0)
    n = -(-total // PAGE) + 1
    kv = torch.randint(-127, 128, (n, HKV, PAGE, 2 * D), device=dev, dtype=torch.int8, generator=g)
    k, v = kv.split(D, dim=-1)
    sc = torch.rand(2, n, PAGE, HKV, device=dev, dtype=torch.float32, generator=g) * 0.01 + 0.005
    return k, v, sc[0], sc[1], torch.randperm(n, device=dev, generator=g).to(torch.int32)


def ms(f, n):
    for _ in range(2):
        f()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        f()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seg", type=int, nargs="+", default=[16384, 4096, 6144, 8192, 12288, 24576, 32768, 16384])
    ap.add_argument("--ctx", type=int, nargs="+", default=[65280, 130560, 195840])
    ap.add_argument("--chunk", type=int, nargs="+", default=[7616])
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev, rows = torch.device("cuda"), []
    for P in a.ctx:
        for C in a.chunk:
            k, v, ks, vs, pages = make(P + C, dev)
            q = torch.randn(C, HQ, D, device=dev, dtype=torch.bfloat16)
            acc = torch.empty(C, HQ, D, device=dev, dtype=torch.float32)
            lse = torch.empty(HQ, C, device=dev, dtype=torch.float32)
            so, out, ref = torch.empty_like(q), torch.empty_like(q), None
            for i, s in enumerate(a.seg):
                seg = SegFA2(HKV, D, seg_tokens=s, max_chunk=8192, device=dev, q_chunk=8192)
                t = ms(lambda: seg.run_one(q, k, v, pages, P, C, D ** -0.5, ks, vs, out, acc, lse, so), a.n)
                if ref is None:
                    ref = out.clone()
                fl = 4.0 * C * (P + C / 2) * HQ * D
                r = {"ctx": P, "chunk": C, "seg": s, "repeat": i > 0 and s == a.seg[0], "ms": round(t, 3),
                     "tflops": round(fl / t / 1e9, 1), "max_diff_vs_first": round((out - ref).abs().max().item(), 5)}
                rows.append(r)
                print(json.dumps(r), flush=True)
                del seg
            del k, v, ks, vs
            torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

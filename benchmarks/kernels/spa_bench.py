#!/usr/bin/env python3
"""SPA kernel microbenchmark: one prefill chunk of one attention layer, dense SEG-FA2 vs SPA (as the patch runs it:
sparse head rows + dense 1024-row tail), per context length and keep fraction. Labels the GPU; numbers from a
non-A100 GPU are relative evidence only.
  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 hermes:v5spa \
      benchmarks/kernels/spa_bench.py --out results/<gpu>/spa_bench.json
"""
import argparse
import importlib
import json
import os

import torch

HQ, HKV, D, PAGE = 16, 4, 256, 64


def timeit(fn, it=5):
    fn()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(it):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / it


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="32768,65536,131072,196608")
    ap.add_argument("--chunk", type=int, default=7616)
    ap.add_argument("--rho", default="0.1,0.2,0.4")
    ap.add_argument("--tail", type=int, default=1024)
    ap.add_argument("--out")
    a = ap.parse_args()
    from hermes.kernels.seg_fa2 import SegFA2
    dev = torch.device("cuda")
    seg = SegFA2(HKV, D, seg_tokens=16384, max_chunk=8192, device=dev, q_chunk=8192)
    res = {"gpu": torch.cuda.get_device_name(), "chunk": a.chunk, "tail": a.tail, "rows": []}
    c = a.chunk
    out = torch.empty(c, HQ, D, device=dev, dtype=torch.bfloat16)
    acc = torch.empty(c, HQ, D, device=dev)
    lse = torch.empty(HQ, c, device=dev)
    so = torch.empty(c, HQ, D, device=dev, dtype=torch.bfloat16)
    for P in map(int, a.ctx.split(",")):
        npg = (P + c) // PAGE + 2
        kv = (torch.randn(npg, HKV, PAGE, 2 * D, device=dev) * 0.5).to(torch.float8_e4m3fn)
        k, v = kv.split(D, dim=-1)
        pages = torch.randperm(npg, device=dev).to(torch.int32)
        q = torch.randn(c, HQ, D, device=dev, dtype=torch.bfloat16)
        sc = D ** -0.5
        t_dense = timeit(lambda: seg.run_one(q, k, v, pages, P, c, sc, 1.0, 1.0, out, acc=acc, lse_acc=lse,
                                             seg_out=so))
        row = {"ctx": P, "dense_ms": t_dense}
        for rho in map(float, a.rho.split(",")):
            os.environ.update(HERMES_SPA_TAU="1.1", HERMES_SPA_RHO_MIN=str(rho), HERMES_SPA_RHO_MAX=str(rho))
            import hermes.kernels.spa as spa
            spa = importlib.reload(spa)
            sp = spa.SPA(HQ, HKV, D, dev)
            cs = c - a.tail

            def run():
                sp.run_rows(seg, q[:cs], k, v, pages, P, sc, 1.0, 1.0, out[:cs], acc[:cs], lse[:, :cs], so[:cs])
                seg.run_one(q[cs:], k, v, pages, P, c, sc, 1.0, 1.0, out[cs:], acc=acc[cs:], lse_acc=lse[:, cs:],
                            seg_out=so[cs:])
            t = timeit(run)
            t_sel = timeit(lambda: sp.select(q[:cs], k, pages, P, sc, 1.0))
            row[f"spa_r{rho}_ms"] = t
            row[f"sel_r{rho}_ms"] = t_sel
            row[f"speedup_r{rho}"] = t_dense / t
        res["rows"].append(row)
        print(json.dumps(row))
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

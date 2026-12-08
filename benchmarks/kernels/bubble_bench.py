#!/usr/bin/env python3
"""Where are the GPU bubbles? Kernel-level observation of the pieces of one Qwen3.5-9B prefill step, without the dev
box's weight offload: for each piece, wall time (CUDA events) vs GPU busy time (union of kernel intervals from the
torch profiler), kernel count, mean kernel length, achieved TFLOP/s and the top kernels. Labels the GPU: numbers from a
non-A100 GPU are relative evidence only (SM count, clocks and bandwidth differ).

  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 hermes:v5spa \
      benchmarks/kernels/bubble_bench.py --out results/<gpu>/bubble_bench.json

Pieces (shapes of the real model: hidden 4096, MLP 12288, GDN 32 heads x 128/128, attention 16q/4kv x 256):
  gemm-mlp      one decoder layer's MLP GEMMs for c tokens (gate_up + down)
  gdn           FLA chunk_gated_delta_rule, one layer, one sequence of c tokens
  attn-dense    SEG-FA2 (production attention) for a chunk of c rows at context P
  attn-spa      SPA r20 (with / without Delta) for the same chunk
  attn-qtail    SEG-FA2 for a SHORT suffix (question on a cached book): c = 256 rows at context P
"""
import argparse
import importlib
import json
import os

import torch
from torch.profiler import ProfilerActivity, profile

HQ, HKV, D, PAGE = 16, 4, 256, 64


def busy_union(events):
    iv = sorted((e[0], e[0] + e[1]) for e in events)
    tot, cur_s, cur_e = 0.0, None, None
    for s, e in iv:
        if cur_e is None or s > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot


def observe(name, fn, flops, it=3):
    fn()
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(it):
            fn()
        e1.record()
        torch.cuda.synchronize()
    wall_us = e0.elapsed_time(e1) * 1e3 / it
    kern = [(e.time_range.start, e.time_range.elapsed_us(), e.name) for e in prof.events()
            if e.device_type == torch.autograd.DeviceType.CUDA and e.time_range.elapsed_us() > 0]
    kern = [k for k in kern if not k[2].startswith("Memset") or True]
    busy = busy_union([(s, d) for s, d, _ in kern]) / it
    n = len(kern) / it
    by = {}
    for _, d, nm in kern:
        key = nm[:60]
        by[key] = by.get(key, 0.0) + d / it
    syncs = sum(1 for e in prof.events() if e.name in ("cudaStreamSynchronize", "cudaDeviceSynchronize",
                                                       "aten::item", "aten::_local_scalar_dense")) / it
    top = sorted(by.items(), key=lambda x: -x[1])[:6]
    r = {"piece": name, "wall_ms": wall_us / 1e3, "busy_ms": busy / 1e3, "idle_frac": max(0.0, 1 - busy / wall_us),
         "kernels": n, "mean_kernel_us": busy / max(n, 1), "host_syncs": syncs,
         "tflops": flops / (wall_us * 1e-6) / 1e12 if flops else None,
         "top": [(k, round(v / 1e3, 3)) for k, v in top]}
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k != "top"}),
          flush=True)
    print("   top:", "; ".join("%s %.3f ms" % (k, v) for k, v in r["top"]), flush=True)
    return r


def kv_cache(P, c, dev):
    npg = (P + c) // PAGE + 2
    kv = (torch.randn(npg, HKV, PAGE, 2 * D, device=dev) * 0.5).to(torch.float8_e4m3fn)
    k, v = kv.split(D, dim=-1)
    return k, v, torch.randperm(npg, device=dev).to(torch.int32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", default="65536,196608")
    ap.add_argument("--chunk", type=int, default=7616)
    ap.add_argument("--out")
    a = ap.parse_args()
    dev = torch.device("cuda")
    c = a.chunk
    res = {"gpu": torch.cuda.get_device_name(), "sms": torch.cuda.get_device_properties(0).multi_processor_count,
           "chunk": c, "rows": []}
    print("gpu:", res["gpu"], "SMs", res["sms"], flush=True)

    # ---- MLP GEMMs (bf16), c tokens
    x = torch.randn(c, 4096, device=dev, dtype=torch.bfloat16)
    w1 = torch.randn(2 * 12288, 4096, device=dev, dtype=torch.bfloat16) * 0.01
    w2 = torch.randn(4096, 12288, device=dev, dtype=torch.bfloat16) * 0.01

    def mlp(m=c):
        h = torch.nn.functional.linear(x[:m], w1)
        g, u = h.chunk(2, -1)
        return torch.nn.functional.linear(torch.nn.functional.silu(g) * u, w2)
    res["rows"].append(observe("gemm-mlp c=%d" % c, mlp, 2 * c * 4096 * 12288 * 3))
    res["rows"].append(observe("gemm-mlp c=256", lambda: mlp(256), 2 * 256 * 4096 * 12288 * 3))
    res["rows"].append(observe("gemm-mlp c=8 (decode)", lambda: mlp(8), 2 * 8 * 4096 * 12288 * 3))
    del w1, w2

    # ---- GDN (FLA chunked), one layer, one sequence
    try:
        from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule
        Hv, K, V = 32, 128, 128
        for T in (c, 1024):
            q = torch.nn.functional.normalize(torch.randn(1, T, Hv, K, device=dev), dim=-1).to(torch.bfloat16)
            k = torch.nn.functional.normalize(torch.randn(1, T, Hv, K, device=dev), dim=-1).to(torch.bfloat16)
            v = torch.randn(1, T, Hv, V, device=dev, dtype=torch.bfloat16)
            g = -torch.rand(1, T, Hv, device=dev) * 0.1
            beta = torch.rand(1, T, Hv, device=dev).to(torch.bfloat16)
            st = torch.zeros(1, Hv, V, K, device=dev)
            cu = torch.tensor([0, T], device=dev, dtype=torch.int32)
            fl = 2 * T * Hv * K * V * 6   # rough: ~6 K x V products per token and head (state update + output)
            res["rows"].append(observe("gdn T=%d" % T, lambda: chunk_gated_delta_rule(
                q, k, v, g, beta, scale=K ** -0.5, initial_state=st, output_final_state=True, cu_seqlens=cu), fl))
            try:   # FlashInfer's GDN prefill (SM80 fused kernel on an A100), through vLLM's wrapper (g as exp(g))
                from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import fi_chunk_gated_delta_rule
                eg = torch.exp(g)
                st0 = torch.zeros(1, Hv, V, K, device=dev)
                res["rows"].append(observe("gdn-flashinfer T=%d" % T, lambda: fi_chunk_gated_delta_rule(
                    q=q, k=k, v=v, g=eg, beta=beta, initial_state=st0, output_final_state=True, cu_seqlens=cu,
                    use_qk_l2norm_in_kernel=False), fl))
            except Exception as e:  # noqa: BLE001
                print("gdn-flashinfer skipped:", type(e).__name__, str(e)[:200])
    except Exception as e:  # noqa: BLE001
        print("gdn skipped:", type(e).__name__, e)

    # ---- attention
    from hermes.kernels.seg_fa2 import SegFA2
    seg = SegFA2(HKV, D, seg_tokens=16384, max_chunk=8192, device=dev, q_chunk=8192)
    out = torch.empty(c, HQ, D, device=dev, dtype=torch.bfloat16)
    acc = torch.empty(c, HQ, D, device=dev)
    lse = torch.empty(HQ, c, device=dev)
    so = torch.empty(c, HQ, D, device=dev, dtype=torch.bfloat16)
    sc = D ** -0.5
    for P in map(int, a.ctx.split(",")):
        k, v, pages = kv_cache(P, c, dev)
        q = torch.randn(c, HQ, D, device=dev, dtype=torch.bfloat16)
        fl = 4 * c * (P + c / 2) * D * HQ
        res["rows"].append(observe("attn-dense c=%d P=%d" % (c, P), lambda: seg.run_one(
            q, k, v, pages, P, c, sc, 1.0, 1.0, out, acc=acc, lse_acc=lse, seg_out=so), fl))
        for qt in (256, 1024):
            flq = 4 * qt * (P + qt / 2) * D * HQ
            res["rows"].append(observe("attn-qtail c=%d P=%d" % (qt, P), lambda: seg.run_one(
                q[:qt], k, v, pages, P, qt, sc, 1.0, 1.0, out[:qt], acc=acc[:qt], lse_acc=lse[:, :qt],
                seg_out=so[:qt]), flq))
        os.environ.update(HERMES_SPA_TAU="1.1", HERMES_SPA_RHO_MIN="0.2", HERMES_SPA_RHO_MAX="0.2")
        import hermes.kernels.spa as spa
        spa = importlib.reload(spa)
        cs = c - 1024
        for ng, dl in ((1, False), (1, True), (8, True)):
            sp = spa.SPA(HQ, HKV, D, dev, groups=ng)
            res["rows"].append(observe("attn-spa r20 G%d%s c=%d P=%d" % (ng, " delta" if dl else "", cs, P),
                                       lambda: sp.run_rows(seg, q[:cs], k, v, pages, P, sc, 1.0, 1.0, out[:cs],
                                                           acc[:cs], lse[:, :cs], so[:cs], delta=dl), None))
        del k, v
        torch.cuda.empty_cache()
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

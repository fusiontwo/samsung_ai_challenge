#!/usr/bin/env python3
"""Correctness + speed of SEG-FA2 vs the v1.0.2 path (FlashInfer paged prefill over FP8 KV), HND layout as in vLLM.

Correctness reference: fp32 attention over the *dequantized* FP8 K/V (what both kernels are meant to compute).
Run inside the vLLM image (needs PYTHONPATH=src):
  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 vllm/vllm-openai:v0.34.0 \
      benchmarks/kernels/seg_fa2_bench.py --json results/<gpu>/seg_fa2_bench.json
"""
import argparse
import json
import pathlib

import torch

from hermes.kernels.seg_fa2 import SegFA2

HQ, HKV, D, PAGE = 16, 4, 256, 64


def make(total, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    n_pages = (total + PAGE - 1) // PAGE + 3
    kv = (torch.randn(n_pages, HKV, PAGE, 2 * D, device="cuda", generator=g) * 0.6).to(torch.float8_e4m3fn)
    k, v = kv.split(D, dim=-1)                                     # HND views, like vLLM's kv_cache_tuple
    pages = torch.randperm(n_pages, device="cuda", generator=g)[: (total + PAGE - 1) // PAGE].to(torch.int32)
    return kv, k, v, pages


def ref_attention(q, k, v, pages, P, C, scale, ks, vs):
    """fp32 reference, one KV head group at a time (memory-light)."""
    L = P + C
    kk = k[pages.long()].permute(0, 2, 1, 3).reshape(-1, HKV, D)[:L].float() * ks
    vv = v[pages.long()].permute(0, 2, 1, 3).reshape(-1, HKV, D)[:L].float() * vs
    out = torch.empty(C, HQ, D, device="cuda", dtype=torch.float32)
    qpos = torch.arange(P, L, device="cuda")
    kpos = torch.arange(L, device="cuda")
    mask = kpos[None, :] <= qpos[:, None]
    for h in range(HQ):
        kh = kk[:, h // (HQ // HKV)]
        vh = vv[:, h // (HQ // HKV)]
        for s in range(0, C, 2048):
            qh = q[s:s + 2048, h].float()
            att = (qh @ kh.T) * scale
            att = att.masked_fill(~mask[s:s + 2048], float("-inf")).softmax(-1)
            out[s:s + 2048, h] = att @ vh
    return out


def fi_run(q, k, v, pages, P, C, scale, ks, vs):
    import flashinfer
    L = P + C
    ws = torch.empty(512 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "HND")
    npg = (L + PAGE - 1) // PAGE
    w.plan(torch.tensor([0, C], dtype=torch.int32), torch.tensor([0, npg], dtype=torch.int32), pages[:npg],
           torch.tensor([L - (npg - 1) * PAGE], dtype=torch.int32), HQ, HKV, D, PAGE, causal=True,
           sm_scale=scale, q_data_type=torch.bfloat16, kv_data_type=k.dtype, o_data_type=torch.bfloat16)
    out = torch.empty(C, HQ, D, device="cuda", dtype=torch.bfloat16)
    return (lambda: w.run(q, (k, v), k_scale=ks, v_scale=vs, out=out)), out


def timeit(fn, iters=5):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    torch.cuda.synchronize()
    return s.elapsed_time(e) / iters


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json")
    ap.add_argument("--seg", type=int, nargs="+", default=[16384, 32768])
    ap.add_argument("--chunks", type=int, nargs="+", default=[8192])
    ap.add_argument("--prefix", type=int, nargs="+", default=[0, 32768, 65536, 131072, 196608])
    ap.add_argument("--skip-correctness", action="store_true")
    ap.add_argument("--qchunk", type=int, nargs="+", default=[0])
    a = ap.parse_args()
    gpu = torch.cuda.get_device_name()
    print(f"GPU {gpu} (non-A100: relative evidence only)")
    scale = D ** -0.5
    ks, vs = 0.9, 1.1
    rows = []
    # correctness: small/odd shapes incl. unaligned context and chunk lengths
    for P, C in ([] if a.skip_correctness else [(0, 1000), (777, 1500), (40000, 3001), (70001, 8192)]):
        kv, k, v, pages = make(P + C, seed=P + C)
        q = torch.randn(C, HQ, D, device="cuda", dtype=torch.bfloat16)
        ref = ref_attention(q, k, v, pages, P, C, scale, ks, vs)
        fn, out_fi = fi_run(q, k, v, pages, P, C, scale, ks, vs)
        fn()
        seg = SegFA2(HKV, D, seg_tokens=16384, q_chunk=2048)     # exercises the query sub-chunk path
        out_seg = torch.empty(C, HQ, D, device="cuda", dtype=torch.bfloat16)
        seg.run_one(q, k, v, pages, P, C, scale, ks, vs, out_seg)
        torch.cuda.synchronize()
        e_fi = (out_fi.float() - ref).abs().max().item()
        e_seg = (out_seg.float() - ref).abs().max().item()
        e_x = (out_seg.float() - out_fi.float()).abs().max().item()
        print(f"correctness P={P:6d} C={C:5d}: max|FI-ref| {e_fi:.2e}  max|SEG-ref| {e_seg:.2e}  max|SEG-FI| {e_x:.2e}")
        rows.append({"kind": "correctness", "P": P, "C": C, "fi_err": e_fi, "seg_err": e_seg, "seg_vs_fi": e_x})
        del kv, k, v
        torch.cuda.empty_cache()
    # speed
    for P, C in [(p, c) for c in a.chunks for p in a.prefix]:
        kv, k, v, pages = make(P + C)
        q = torch.randn(C, HQ, D, device="cuda", dtype=torch.bfloat16)
        fn, _ = fi_run(q, k, v, pages, P, C, scale, ks, vs)
        t_fi = timeit(fn)
        row = {"kind": "speed", "gpu": gpu, "P": P, "C": C, "fi_fp8_ms": t_fi}
        for S, QC in [(S, QC) for S in a.seg for QC in a.qchunk]:
            seg = SegFA2(HKV, D, seg_tokens=S, q_chunk=QC)
            out = torch.empty(C, HQ, D, device="cuda", dtype=torch.bfloat16)
            acc = torch.empty(C, HQ, D, device="cuda", dtype=torch.float32)
            lse = torch.empty(HQ, C, device="cuda", dtype=torch.float32)
            row[f"seg{S // 1024}k_q{QC}_ms"] = timeit(lambda: seg.run_one(q, k, v, pages, P, C, scale, ks, vs, out, acc, lse))
        rows.append(row)
        print("speed P=%6d C=%d: FI-FP8 %.1f ms  " % (P, C, t_fi) +
              "  ".join(f"{kk} {vv:.1f} ms ({t_fi / vv:.2f}x)" for kk, vv in row.items() if kk.startswith("seg")))
        del kv, k, v
        torch.cuda.empty_cache()
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(rows, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

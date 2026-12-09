#!/usr/bin/env python3
"""Per-step kernel composition from a torch-profiler trace (vLLM `--profiler-config`, Kineto JSON .pt.trace.json.gz).

Steps are the GPU-side `execute_context_<P>(<ptok>)_generation_<D>(<dtok>)` annotations; kernels are assigned to the
annotation whose GPU range contains their start. Reports, for decode-only steps (P == 0) and prefill-bearing steps
separately: kernel span and busy time per step, kernels per step, time by category and the top kernels with
grid/block. Kernels inside a CUDA graph replay are listed individually by CUPTI, so graph-mode decode is covered.

Caveat (measured 2026-12-09): with the profiler active, v1.2.2 decode-only steps took 34 ms of GPU span vs 15.5 ms
in the step trace without it (prof-v122): use a trace's ABSOLUTE times only when its step span matches the
unprofiled step time; category SHARES and kernel counts are more robust.

Usage: trace_step_kernels.py TRACE.pt.trace.json.gz --out-csv OUT.csv [--out-json OUT.json]"""
import argparse
import bisect
import collections
import csv
import gzip
import json
import re
import statistics

ANN = re.compile(r"execute_context_(\d+)\((\d+)\)_generation_(\d+)\((\d+)\)")


def category(name: str) -> str:
    n = name.lower()
    if any(k in n for k in ("gemm", "gemv", "splitkreduce", "dot_kernel", "reduce_1block")):
        return "gemm/gemv"
    if any(k in n for k in ("flash_fwd", "flashinfer::batch", "pth_decode", "unified_attention", "_merge_kernel",
                            "mergestates", "gather_dequant", "seg_fa", "paged")):
        return "attention"
    if any(k in n for k in ("gated_delta", "gdn", "causal_conv", "recurrent", "merge_16x16", "chunk_fwd",
                            "chunk_scaled_dot", "solve_tril", "l2norm")):
        return "gdn"
    if any(k in n for k in ("norm", "act_and_mul", "silu", "rotary", "rope", "sigmoid")):
        return "norm/act/rope"
    if any(k in n for k in ("memcpy", "memset", "copy", "fill", "cat", "index", "reshape_and_cache", "gather_block")):
        return "copy/cache"
    if any(k in n for k in ("argmax", "softmax", "sampl", "topk", "logit")):
        return "sampling/logits"
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace")
    ap.add_argument("--out-csv", required=True)
    ap.add_argument("--out-json")
    a = ap.parse_args()
    ev = json.load(gzip.open(a.trace) if a.trace.endswith(".gz") else open(a.trace))["traceEvents"]
    kern = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") == "kernel"), key=lambda e: e["ts"])
    ts = [k["ts"] for k in kern]
    ann = sorted((e for e in ev if e.get("ph") == "X" and e.get("cat") == "gpu_user_annotation"
                  and ANN.match(str(e.get("name", "")))), key=lambda e: e["ts"])
    groups = {"decode-only": [], "prefill-bearing": []}
    for e in ann:
        m = ANN.match(e["name"])
        i, j = bisect.bisect_left(ts, e["ts"]), bisect.bisect_left(ts, e["ts"] + e["dur"])
        if j > i:
            groups["decode-only" if m.group(1) == "0" else "prefill-bearing"].append(kern[i:j])
    rows, summary = [], {}
    for g, steps in groups.items():
        if not steps:
            continue
        n = len(steps)
        cat_t, cat_n = collections.Counter(), collections.Counter()
        per = collections.defaultdict(list)
        spans, busy = [], []
        for ks in steps:
            spans.append(max(k["ts"] + k["dur"] for k in ks) - ks[0]["ts"])
            busy.append(sum(k["dur"] for k in ks))
            for k in ks:
                c = category(k["name"])
                cat_t[c] += k["dur"]
                cat_n[c] += 1
                per[k["name"]].append(k)
        summary[g] = {"steps": n, "span_ms_median": round(statistics.median(spans) / 1e3, 3),
                      "busy_ms_median": round(statistics.median(busy) / 1e3, 3),
                      "kernels_per_step": round(sum(len(s) for s in steps) / n, 1),
                      "category_ms_per_step": {c: round(v / n / 1e3, 3) for c, v in cat_t.most_common()},
                      "category_kernels_per_step": {c: round(v / n, 1) for c, v in cat_n.most_common()}}
        for name, ks in sorted(per.items(), key=lambda x: -sum(k["dur"] for k in x[1]))[:25]:
            d = [k["dur"] for k in ks]
            rows.append({"group": g, "kernel": name[:140], "category": category(name),
                         "ms_per_step": round(sum(d) / n / 1e3, 4), "calls_per_step": round(len(d) / n, 2),
                         "mean_us": round(statistics.mean(d), 2), "grid": ks[0].get("args", {}).get("grid"),
                         "block": ks[0].get("args", {}).get("block")})
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    if a.out_json:
        json.dump(summary, open(a.out_json, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

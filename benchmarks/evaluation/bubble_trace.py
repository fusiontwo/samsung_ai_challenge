#!/usr/bin/env python3
"""GPU-bubble analysis of a vLLM torch-profiler trace (scripts/run_bench.sh client `profile:`; dir with *.json[.gz]).

Reports, over the profiled window of the engine worker:
  - GPU busy (union of kernel / memcpy / memset intervals) vs idle, idle gaps by size class;
  - what the CPU was doing during the large gaps (innermost CPU op / CUDA runtime call active at the gap's midpoint,
    on any thread of the worker), and which kernel preceded / followed them;
  - kernel time by category (GEMM, attention, SEG-FA2 helpers, SPA, GDN, norms/activations, sampling, copies, other);
  - per engine step (user annotations): wall, GPU busy, idle, kernel count, for steps with and without prefill.

  benchmarks/evaluation/bubble_trace.py results/dev-rtx5080/exp050-profile-mixed/prof [--json OUT]
"""
from __future__ import annotations

import argparse
import bisect
import collections
import gzip
import json
import re
from pathlib import Path

CATS = [
    ("gemm", r"gemm|cutlass|xmma|cublas|gemv|sm80_|sm90_|sm100_|sm120_|ampere_|Gemm|matmul"),
    ("attn-fa2", r"flash_fwd|flash::|FlashAttn"),
    ("attn-flashinfer", r"flashinfer|BatchPrefill|BatchDecode|Persistent|xqa|XQA"),
    ("seg-fa2 helpers", r"_gather_dequant|_merge_kernel"),
    ("spa", r"_score_kernel|_gather_sel|_far_dense|_reduce_splits|_add_rows|topk|sort|argsort"),
    ("gdn", r"chunk_|solve_tril|recompute_w_u|fused_recurrent|gated_delta|causal_conv1d|l2norm|fused_gdn|"
            r"merge_16x16|chunk_scaled_dot|wy_fast|kkt|_fwd_h|fused_sigmoid"),
    ("norm/act", r"rms|norm|silu|act_and_mul|gelu|sigmoid|rotary|rope"),
    ("sampling/logits", r"sample|softmax|argmax|top_k|top_p|logits|penalt"),
    ("copy/cache", r"reshape_and_cache|copy|Memcpy|Memset|cat_|index|gather|scatter|fill"),
]
CAT_RE = [(n, re.compile(p)) for n, p in CATS]


def cat_of(name):
    for n, r in CAT_RE:
        if r.search(name):
            return n
    return "other"


def load(d: Path):
    evs = []
    files = sorted(list(d.rglob("*.json.gz")) + list(d.rglob("*.json")))
    for f in files:
        op = gzip.open if f.suffix == ".gz" else open
        with op(f, "rt") as fh:
            try:
                t = json.load(fh)
            except json.JSONDecodeError:
                continue
        evs.extend(t.get("traceEvents", []) if isinstance(t, dict) else t)
    return evs, files


def union(iv):
    iv.sort()
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace_dir")
    ap.add_argument("--json")
    ap.add_argument("--gap-us", type=float, default=100.0)
    a = ap.parse_args()
    evs, files = load(Path(a.trace_dir))
    xs = [e for e in evs if e.get("ph") == "X" and "dur" in e]
    gpu = [e for e in xs if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")]
    if not gpu:
        raise SystemExit("no GPU events in %s (files: %s)" % (a.trace_dir, [f.name for f in files]))
    # the worker process = the pid that launched most kernels (correlation via cuda_runtime events)
    cpu = [e for e in xs if e.get("cat") in ("cpu_op", "cuda_runtime", "user_annotation", "python_function",
                                              "cuda_driver")]
    busy = union([[e["ts"], e["ts"] + e["dur"]] for e in gpu])
    t0, t1 = busy[0][0], busy[-1][1]
    busy_us = sum(e - s for s, e in busy)
    gaps = [(busy[i][1], busy[i + 1][0]) for i in range(len(busy) - 1)]
    classes = collections.OrderedDict((k, [0, 0.0]) for k in ("<10us", "10-100us", "0.1-1ms", "1-10ms", ">=10ms"))
    for s, e in gaps:
        g = e - s
        k = ("<10us" if g < 10 else "10-100us" if g < 100 else "0.1-1ms" if g < 1000 else "1-10ms" if g < 1e4
             else ">=10ms")
        classes[k][0] += 1
        classes[k][1] += g
    # attribution of large gaps: innermost CPU event covering the gap midpoint (cuda_runtime preferred)
    cpu_sorted = sorted(cpu, key=lambda e: e["ts"])
    starts = [e["ts"] for e in cpu_sorted]
    big = [(s, e) for s, e in gaps if e - s >= a.gap_us]
    attrib = collections.Counter()
    attrib_n = collections.Counter()
    gstarts = [e["ts"] for e in gpu]
    gpu_sorted = sorted(gpu, key=lambda e: e["ts"])
    gstarts = [e["ts"] for e in gpu_sorted]
    after = collections.Counter()
    for s, e in big:
        mid = (s + e) / 2
        i = bisect.bisect_right(starts, mid)
        best = None
        for j in range(max(0, i - 4000), i):
            ev = cpu_sorted[j]
            if ev["ts"] <= mid <= ev["ts"] + ev["dur"]:
                rt = ev.get("cat") == "cuda_runtime"
                key = (rt, ev["ts"])          # prefer runtime calls, then the innermost (latest start)
                if best is None or key > best[0]:
                    best = (key, ev)
        name = best[1]["name"] if best else "(no CPU event: idle CPU / other thread)"
        attrib[name[:70]] += e - s
        attrib_n[name[:70]] += 1
        k = bisect.bisect_left(gstarts, e)
        if k < len(gpu_sorted):
            after[cat_of(gpu_sorted[k]["name"])] += e - s
    by_cat = collections.Counter()
    by_kernel = collections.Counter()
    n_cat = collections.Counter()
    for e in gpu:
        c = cat_of(e["name"])
        by_cat[c] += e["dur"]
        n_cat[c] += 1
        by_kernel[e["name"][:80]] += e["dur"]
    # steps: user annotations that look like engine steps
    ann = [e for e in xs if e.get("cat") == "user_annotation"]
    names = collections.Counter(e["name"].split("(")[0][:40] for e in ann)
    step_re = re.compile(r"execute_|_step|model_runner|execute_model")
    steps = [e for e in ann if step_re.search(e["name"])]
    rows = []
    for st in steps:
        s, e = st["ts"], st["ts"] + st["dur"]
        lo = bisect.bisect_left(gstarts, s)
        hi = bisect.bisect_left(gstarts, e + 2e4)     # kernels launched in the step may finish a little later
        ks = [g for g in gpu_sorted[lo:hi] if g["ts"] < e + 2e4]
        if not ks:
            continue
        b = union([[g["ts"], g["ts"] + g["dur"]] for g in ks])
        span = b[-1][1] - b[0][0]
        rows.append({"name": st["name"][:80], "cpu_ms": st["dur"] / 1e3, "gpu_span_ms": span / 1e3,
                     "gpu_busy_ms": sum(y - x for x, y in b) / 1e3, "kernels": len(ks),
                     "prefill": bool(re.search(r"context_[1-9]|prefill", st["name"]))})
    res = {
        "files": [f.name for f in files], "window_ms": (t1 - t0) / 1e3, "gpu_busy_ms": busy_us / 1e3,
        "gpu_idle_frac": 1 - busy_us / (t1 - t0), "gpu_events": len(gpu),
        "gap_classes": {k: {"n": v[0], "ms": v[1] / 1e3} for k, v in classes.items()},
        "large_gap_cpu_attribution_ms": {k: round(v / 1e3, 2) for k, v in attrib.most_common(15)},
        "large_gap_counts": dict(attrib_n.most_common(15)),
        "large_gap_next_kernel_category_ms": {k: round(v / 1e3, 2) for k, v in after.most_common()},
        "kernel_time_by_category_ms": {k: round(v / 1e3, 2) for k, v in by_cat.most_common()},
        "kernel_count_by_category": dict(n_cat.most_common()),
        "top_kernels_ms": {k: round(v / 1e3, 2) for k, v in by_kernel.most_common(20)},
        "annotation_names": dict(names.most_common(25)),
        "steps": len(rows),
    }
    if rows:
        for kind in (True, False):
            r = [x for x in rows if x["prefill"] == kind]
            if r:
                tot_span = sum(x["gpu_span_ms"] for x in r)
                res["steps_prefill" if kind else "steps_decode_only"] = {
                    "n": len(r), "gpu_span_ms_mean": tot_span / len(r),
                    "gpu_idle_frac_within_steps": 1 - sum(x["gpu_busy_ms"] for x in r) / max(tot_span, 1e-9),
                    "kernels_mean": sum(x["kernels"] for x in r) / len(r),
                    "cpu_ms_mean": sum(x["cpu_ms"] for x in r) / len(r)}
    print(json.dumps(res, indent=1))
    if a.json:
        Path(a.json).write_text(json.dumps({**res, "step_rows": rows}, indent=1))


if __name__ == "__main__":
    main()

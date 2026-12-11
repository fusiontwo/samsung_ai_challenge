"""Attribute a full Kineto burst trace to GPU activity and engine step type.

The interval sweep counts each nanosecond once. Mixed-step time is measured
separately from single-purpose steps. A mixed GEMM has no intrinsic division
between its prefill and decode rows, so the report preserves that category.
"""
import argparse
import bisect
import collections
import gzip
import json
from pathlib import Path

if __package__:
    from .stepprof_report import family
    from .trace_step_kernels import ANN
else:
    from stepprof_report import family
    from trace_step_kernels import ANN


def gpu_family(name):
    n = name.lower()
    if any(k in n for k in ("_gather_dequant", "dequantize")):
        return "KV dequantization"
    if any(k in n for k in ("_merge_kernel", "mergestates", "_pack", "qtail")):
        return "attention merge/pack"
    if any(k in n for k in ("reshape_and_cache", "_kv_write", "quant_to_cache")):
        return "KV quantization/write"
    if any(k in n for k in ("copy_blocks", "state_copy", "initial_state", "checkpoint", "copy_state")):
        return "state/checkpoint copy"
    if any(k in n for k in ("gated_delta", "delta_rule", "chunk_fwd", "causal_conv", "chunk_scaled_dot",
                            "chunk_local_cumsum", "solve_tril", "recompute_w", "kkt", "l2norm",
                            "gdn", "fused_post_conv_prep", "gated_rms_norm")):
        return "Gated DeltaNet"
    f = family(name)
    return {"attention prefill (FA2)": "Full attention prefill",
            "attention decode": "Full attention decode", "GEMM (cuBLAS/cutlass)": "Dense GEMM",
            "KV write": "other quantization", "GDN recurrence": "Gated DeltaNet"}.get(f, f)


def step_class(match):
    prefill, decode = int(match[1]), int(match[3])
    return "mixed" if prefill and decode else ("prefill-only" if prefill else "decode-only")


def steps_from_correlations(events):
    """Fall back to the CPU step annotation containing each CUDA launch."""
    threads = collections.defaultdict(list)
    for e in events:
        if (e.get("cat") == "user_annotation" and e.get("ph") == "X" and e.get("dur")
                and (match := ANN.match(e.get("name", "")))):
            threads[e.get("pid"), e.get("tid")].append((e["ts"], e["ts"] + e["dur"], step_class(match)))
    indexed = {}
    for thread, spans in threads.items():
        spans.sort()
        indexed[thread] = ([s for s, _, _ in spans], spans)
    correlations = {}
    for e in events:
        info = indexed.get((e.get("pid"), e.get("tid")))
        if info is None or e.get("cat") not in ("cuda_runtime", "cuda_driver"):
            continue
        starts, spans = info
        pos = bisect.bisect_right(starts, e["ts"]) - 1
        corr = e.get("args", {}).get("correlation")
        if pos >= 0 and corr is not None and e["ts"] < spans[pos][1]:
            correlations[corr] = (spans[pos][0], spans[pos][2])
    step_spans = {}
    for e in events:
        if e.get("cat") not in ("kernel", "gpu_memcpy", "gpu_memset") or not e.get("dur"):
            continue
        step = correlations.get(e.get("args", {}).get("correlation"))
        if step is None:
            continue
        start, end = round(e["ts"] * 1000), round((e["ts"] + e["dur"]) * 1000)
        old = step_spans.get(step)
        step_spans[step] = (start, end) if old is None else (min(start, old[0]), max(end, old[1]))
    return step_spans


def buckets(events):
    marks = []
    transfers = collections.Counter()
    top = collections.Counter()
    steps = collections.Counter()
    for e in events:
        dur = e.get("dur")
        if e.get("ph") != "X" or not dur or dur <= 0:
            continue
        cat, name = e.get("cat", ""), e.get("name", "")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            domain = "gpu"
            label = gpu_family(name) if cat == "kernel" else cat
            top[(label, name)] += dur
            if cat == "gpu_memcpy":
                transfers[name] += e.get("args", {}).get("bytes", 0)
        elif cat == "gpu_user_annotation" and (match := ANN.match(name)):
            domain = "step"
            label = step_class(match)
            steps[label] += 1
        elif cat in ("cuda_runtime", "cuda_driver"):
            domain, label = "cuda_api", "synchronization" if "synchroniz" in name.lower() else "CUDA API other"
        elif cat == "cpu_op":
            domain, label = "cpu", "PyTorch CPU operations"
        else:
            continue
        start = round(e["ts"] * 1000)
        marks.append((start, domain, label, 1))
        marks.append((start + round(dur * 1000), domain, label, -1))
    if not steps:
        for (_, label), (start, end) in steps_from_correlations(events).items():
            steps[label] += 1
            marks.extend(((start, "step", label, 1), (end, "step", label, -1)))
    return marks, transfers, top, steps


def attribute(marks, steps):
    active = collections.defaultdict(collections.Counter)
    gpu, host, gaps = collections.Counter(), collections.Counter(), collections.Counter()
    previous = marks[0][0]
    start = min(t for t, d, _, _ in marks if d == "gpu")
    end = max(t for t, d, _, _ in marks if d == "gpu")
    for t, domain, label, delta in sorted(marks):
        interval = min(t, end) - max(previous, start)
        if interval > 0:
            step_kinds = active["step"]
            group = next(iter(step_kinds)) if len(step_kinds) == 1 else "unannotated"
            gpu_kinds = active["gpu"]
            if gpu_kinds:
                key = next(iter(gpu_kinds)) if len(gpu_kinds) == 1 else "concurrent different GPU families"
                gpu[group, key] += interval
            else:
                gaps[group] += interval
            for host_domain in ("cpu", "cuda_api"):
                for host_label in active[host_domain]:
                    host[host_label, "overlaps GPU" if gpu_kinds else "GPU idle"] += interval
        active[domain][label] += delta
        if not active[domain][label]:
            del active[domain][label]
        previous = t
    return {
        "gpu_span_s": (end - start) / 1e9,
        "gpu_active_s": sum(gpu.values()) / 1e9,
        "gpu_idle_s": sum(gaps.values()) / 1e9,
        "gpu_exclusive_s": {f"{g} | {k}": v / 1e9 for (g, k), v in gpu.most_common()},
        "gpu_idle_by_step_s": {g: v / 1e9 for g, v in gaps.most_common()},
        "host_union_s": {f"{k} | {g}": v / 1e9 for (k, g), v in host.most_common()},
        "annotated_steps": steps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("trace", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    with (gzip.open(args.trace) if args.trace.suffix == ".gz" else args.trace.open("rb")) as f:
        events = json.load(f)["traceEvents"]
    direct_steps = any(e.get("cat") == "gpu_user_annotation" and e.get("ph") == "X" and e.get("dur")
                       and ANN.match(e.get("name", "")) for e in events)
    marks, transfers, top, steps = buckets(events)
    del events
    if not any(domain == "gpu" for _, domain, _, _ in marks):
        ap.error("no recorded GPU activities")
    result = attribute(marks, steps)
    result["step_attribution"] = ("GPU annotations" if direct_steps else
                                  "CUDA launch correlation" if steps else "no step attribution")
    result["trace_memcpy_bytes"] = dict(transfers)
    result["top_kernels_inclusive_s"] = [
        {"family": fam, "kernel": name, "s": dur / 1e6} for (fam, name), dur in top.most_common(30)]
    result["hbm_bytes"] = None
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()

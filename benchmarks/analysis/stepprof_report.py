"""Kernel-level bubble report of real engine steps (read-only): reads the `stepprof {json}` lines that
HERMES_STEP_PROF writes into server.log (src/hermes/engine/step_prof.py) and prints, per step class, the wall time,
GPU busy time, idle time (B04 launch + B05 synchronization bubbles), kernel count and the busy time by kernel family.

usage: python benchmarks/analysis/stepprof_report.py <run dir | server.log | stepprof.jsonl> [--md out.md]
Profiled steps are slower than normal ones (profiler overhead): shares and idle fractions are the evidence, not QPS.
"""
import argparse
import collections
import json
import pathlib
import statistics as st

FAMILIES = (   # first match wins (lower-case substring of the kernel name)
    ("GDN convolution", ("conv1d", "causal_conv")),
    ("GDN norm / preparation", ("gated_rms_norm", "fused_post_conv_prep", "l2norm")),
    ("GDN recurrence", ("flashinfergd", "gated_delta", "delta_rule", "chunk_fwd_o", "kkt", "solve_tril",
                        "recompute_w", "chunk_local_cumsum", "chunk_gated")),
    ("GDN checkpoints", ("get_aligned_state", "gather_initial_states", "scatter_states", "checkpoint")),
    ("norm / activation / elementwise", ("flashinfernorm", "rms_norm", "act_and_mul", "elementwise", "rope", "silu")),
    ("attention prefill (FA2)", ("flash_fwd", "flash::")),
    ("GEMM (cuBLAS/cutlass)", ("cutlass::kernel", "cublas", "gemm", "gemv", "splitkreduce")),
    ("context dequantization", ("gather_dequant",)),
    ("attention merge / pack", ("_merge_kernel", "_pack", "qtail")),
    ("attention decode", ("pth_decode", "unified_attention", "kernel_unified", "reduce_segments")),
    ("KV write", ("reshape_and_cache", "kv_write", "quant")),
    ("memcpy / memset", ("memcpy", "memset")),
    ("concurrent GPU activities", ("(concurrent gpu activities)",)),
)


def family(name):
    n = name.lower()
    for fam, keys in FAMILIES:
        if any(k in n for k in keys):
            return fam
    return "other"


def load(path):
    p = pathlib.Path(path)
    if p.is_dir():
        p = p / "stepprof.jsonl" if (p / "stepprof.jsonl").exists() else p / "server.log"
    rows = []
    for line in open(p, errors="replace"):
        i = line.find("stepprof {")
        if i >= 0:
            line = line[i + 9:]
        line = line.strip()
        if line.startswith("{") and '"cls"' in line:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--md")
    a = ap.parse_args()
    rows = load(a.path)
    by = collections.defaultdict(list)
    for r in rows:
        by[r["cls"]].append(r)
    out = ["| step class | n | prefill tok (median) | decode rows | wall ms | GPU busy ms | idle ms | idle % | kernels | gaps >100us (n / ms) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    fams = collections.defaultdict(dict)
    med = lambda R, k: st.median(r[k] for r in R)
    for cls in ("decode", "mixed-small", "mixed-large", "prefill-small", "prefill-large"):
        R = by.get(cls)
        if not R:
            continue
        out.append(f"| {cls} | {len(R)} | {med(R, 'pf_tok'):.0f} | {med(R, 'n_dec'):.0f} | {med(R, 'wall_ms'):.1f} | "
                   f"{med(R, 'busy_ms'):.1f} | {med(R, 'idle_ms'):.1f} | {100 * med(R, 'idle_frac'):.0f} | {med(R, 'kernels'):.0f} | "
                   f"{st.median(r['gaps']['n'] for r in R):.0f} / {st.median(r['gaps']['ms'] for r in R):.1f} |")
        for r in R:
            f = collections.Counter()
            if "exclusive_ms" in r:
                for name, ms in r["exclusive_ms"].items():
                    f[family(name)] += ms
            else:
                for name, ms, _n in r["top"]:
                    f[family(name)] += ms
                f["(not in top list)"] = max(r["busy_ms"] - sum(ms for _, ms, _ in r["top"]), 0.0)
            for k, v in f.items():
                fams[cls].setdefault(k, []).append(v)
    exclusive = all("exclusive_ms" in r for r in rows)
    basis = ("overlaps counted once" if exclusive else "older traces include only top kernels and may double-count overlaps")
    out += ["", f"GPU busy time by kernel family (mean ms per step, {basis}):", ""]
    classes = [c for c in ("decode", "mixed-small", "mixed-large", "prefill-small", "prefill-large") if c in by]
    out.append("| kernel family | " + " | ".join(classes) + " |")
    out.append("|---|" + "---:|" * len(classes))
    names = sorted({k for c in classes for k in fams[c]}, key=lambda k: -max(st.median(fams[c].get(k, [0])) for c in classes))
    for k in names:
        out.append(f"| {k} | " + " | ".join(
            f"{(sum(fams[c].get(k, [])) / len(by[c])):.2f}" for c in classes) + " |")
    out += ["", "Largest idle gaps (ms, kernel before -> kernel after), worst step of each class:", ""]
    for c in classes:
        w = max(by[c], key=lambda r: r["gaps"]["ms"])
        out.append(f"- {c}: " + "; ".join(f"{g[0]} ms {g[1]} -> {g[2]}" for g in w["gaps"]["largest"]))
    txt = "\n".join(out)
    print(txt)
    if a.md:
        pathlib.Path(a.md).write_text(txt + "\n")


if __name__ == "__main__":
    main()

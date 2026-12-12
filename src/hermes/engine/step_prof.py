"""Kernel-level observation of REAL engine steps (diagnostic; flag HERMES_STEP_PROF=N, never in a release config).

Why: the scheduler-level step trace shows that a mixed step (prefill chunk + decode rows) costs a fixed ~35-70 ms
on top of its prefill tokens while a decode-only step costs ~14-17 ms (A100 80GB PCIe, 2026-12-10, controller fit
`mix[0]`). The trace cannot say whether that is GPU work that does not scale with the chunk (context-linear
dequantization, attention tails), or GPU idle time between kernels (launch / synchronization bubbles: eager Python
between ~10^3 kernels, host syncs). This hook answers it on the real workload: for a few steps of each class it wraps
execute_model .. sample_tokens in the torch profiler (CUDA activities) and logs one JSON line per step:

  wall_ms     synchronized wall time of the step (CPU input preparation included)
  busy_ms     union of the GPU kernel / memcpy intervals        -> idle = wall - busy   (B04 launch + B05 sync)
  kernels     number of GPU activities, top kernels by time     -> where the busy time goes (B07)
  gaps        idle gaps > 100 us: count, total, the 3 largest with the kernels around them

Classes: decode (no prefill tokens), mixed-small (< 2048 prefill tokens + decode rows), mixed-large, prefill-small,
prefill-large. Profiled steps are slower than normal ones (profiler overhead, two extra device syncs): a run with this
flag is an observation, never a throughput or gate number.
"""
from __future__ import annotations

import collections
import json
import os
import time

N = int(os.environ.get("HERMES_STEP_PROF", "0") or 0)                 # total number of steps to profile (0 = off)
EVERY = int(os.environ.get("HERMES_STEP_PROF_EVERY", "25"))           # at least this many steps between two profiles
SKIP = int(os.environ.get("HERMES_STEP_PROF_SKIP", "20"))             # first steps of the process (JIT, warmup)
CPU = os.environ.get("HERMES_STEP_PROF_CPU", "0") == "1"              # also record CPU ops (host syncs; more overhead)
STACK = os.environ.get("HERMES_STEP_PROF_STACK", "0") == "1"          # + Python stacks: source of syncs / generic kernels
SMALL = 2048
CLASSES = ("decode", "mixed-small", "mixed-large", "prefill-small", "prefill-large")


def classify(num_scheduled_tokens) -> tuple[str, dict]:
    """Step class and shape from SchedulerOutput.num_scheduled_tokens (request id -> tokens in this step)."""
    toks = list(num_scheduled_tokens.values())
    pf = [n for n in toks if n > 1]
    nd = len(toks) - len(pf)
    p = sum(pf)
    if p == 0:
        cls = "decode"
    elif nd:
        cls = "mixed-small" if p < SMALL else "mixed-large"
    else:
        cls = "prefill-small" if p < SMALL else "prefill-large"
    return cls, {"pf_tok": p, "pf_req": len(pf), "n_dec": nd}


def busy_union(iv):
    """Total length of the union of (start, end) intervals, and the idle gaps between them: [(gap, index_before)]."""
    order = sorted(range(len(iv)), key=lambda i: iv[i][0])
    tot, gaps, cur_s, cur_e, last = 0.0, [], None, None, None
    for i in order:
        s, e = iv[i]
        if cur_e is None:
            cur_s, cur_e, last = s, e, i
        elif s > cur_e:
            tot += cur_e - cur_s
            gaps.append((s - cur_e, last, i))
            cur_s, cur_e, last = s, e, i
        elif e > cur_e:
            cur_e, last = e, i
    if cur_e is not None:
        tot += cur_e - cur_s
    return tot, gaps


def summarize(kern, wall_us, top=12, gap_us=100.0) -> dict:
    """kern: [(start_us, dur_us, name)] of one step."""
    busy, gaps = busy_union([(s, s + d) for s, d, _ in kern])
    by, cnt = collections.Counter(), collections.Counter()
    for _, d, nm in kern:
        by[nm[:56]] += d
        cnt[nm[:56]] += 1
    boundaries = sorted([(s, 1, name[:56]) for s, _, name in kern]
                        + [(s + d, -1, name[:56]) for s, d, name in kern])
    exclusive, active = collections.Counter(), collections.Counter()
    previous = boundaries[0][0] if boundaries else 0.0
    for t, sign, name in boundaries:
        if active and t > previous:
            label = next(iter(active)) if len(active) == 1 else "(concurrent GPU activities)"
            exclusive[label] += t - previous
        active[name] += sign
        if not active[name]:
            del active[name]
        previous = t
    big = [g for g in gaps if g[0] > gap_us]
    span = (max(s + d for s, d, _ in kern) - min(s for s, _, _ in kern)) if kern else 0.0
    return {
        "wall_ms": round(wall_us / 1e3, 3), "busy_ms": round(busy / 1e3, 3),
        "idle_ms": round(max(wall_us - busy, 0.0) / 1e3, 3), "idle_frac": round(max(0.0, 1 - busy / wall_us), 4),
        # idle before the first / after the last kernel = CPU input preparation and output handling
        "gpu_span_ms": round(span / 1e3, 3), "kernels": len(kern),
        "mean_kernel_us": round(busy / max(len(kern), 1), 1),
        "gaps": {"n": len(big), "ms": round(sum(g[0] for g in big) / 1e3, 3),
                 "all_ms": round(sum(g[0] for g in gaps) / 1e3, 3),
                 "largest": [[round(g[0] / 1e3, 3), kern[g[1]][2][:40], kern[g[2]][2][:40]]
                             for g in sorted(big, reverse=True)[:3]]},
        "top": [[k, round(v / 1e3, 3), cnt[k]] for k, v in by.most_common(top)],
        "exclusive_ms": {k: round(v / 1e3, 4) for k, v in exclusive.most_common()},
    }


SYNC_OPS = ("aten::item", "aten::_local_scalar_dense", "cudaStreamSynchronize", "cudaDeviceSynchronize",
            "cudaEventSynchronize", "aten::nonzero", "aten::to", "aten::copy_")
GENERIC_KERNELS = ("elementwise_kernel", "index_elementwise", "vectorized_elementwise", "reduce_kernel", "CatArrayBatched",
                   "Memcpy", "Memset", "fill_kernel", "copy_kernel")


_PYFRAME = __import__("re").compile(r"\.py\(\d+\): ")
_SKIP = ("torch/", "module.py(", "<built-in", "step_prof", "profiler", "contextlib", "threading.py", "_contextlib")


def _frames(e, n=6):
    """Python frames above a profiler CPU event (torch >= 2.x with_stack records them as parent events named
    'file.py(def line): function'), innermost first, without torch-internal frames."""
    out, p = [], getattr(e, "cpu_parent", None)
    while p is not None and len(out) < n:
        nm = p.name
        if _PYFRAME.search(nm) and not any(x in nm for x in _SKIP):
            out.append(nm[-90:])
        p = p.cpu_parent
    return out


def stack_summary(prof, top=14) -> dict:
    """Source attribution from a with_stack profile: (1) CPU ops that synchronize with the device, by stack, with
    count and CPU time; (2) generic (non-library) GPU kernels by the stack of the CPU op that launched them, with GPU
    time. Grouping is by the innermost 6 Python frames (function granularity: the profiler names a frame by its def line)."""
    syncs, kern = {}, {}
    for e in prof.events():
        if e.device_type == __import__("torch").autograd.DeviceType.CUDA:
            continue
        if e.name not in SYNC_OPS and not (getattr(e, "kernels", None)):
            continue
        st = tuple(_frames(e))
        if e.name in SYNC_OPS and st:
            k = (e.name,) + st
            c = syncs.setdefault(k, [0, 0.0])
            c[0] += 1
            c[1] += e.time_range.elapsed_us() / 1e3
        for kv in getattr(e, "kernels", []) or []:
            if any(g in kv.name for g in GENERIC_KERNELS) and st:
                k = (e.name, kv.name[:60]) + st
                c = kern.setdefault(k, [0, 0.0])
                c[0] += 1
                c[1] += kv.duration / 1e3
    rs = sorted(syncs.items(), key=lambda x: -x[1][1])[:top]
    rk = sorted(kern.items(), key=lambda x: -x[1][1])[:top]
    return {"syncs": [{"op": k[0], "n": v[0], "cpu_ms": round(v[1], 3), "stack": list(k[1:])} for k, v in rs],
            "generic_kernels": [{"op": k[0], "kernel": k[1], "n": v[0], "gpu_ms": round(v[1], 3), "stack": list(k[2:])}
                                for k, v in rk]}


def install(log=print) -> None:
    if N <= 0:
        return
    import torch
    from torch.profiler import ProfilerActivity, profile
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_hermes_step_prof", False):
        return
    orig_exec, orig_sample = GPUModelRunner.execute_model, GPUModelRunner.sample_tokens
    st = {"k": 0, "last": -10 ** 9, "done": collections.Counter(), "cur": None, "total": 0}
    per_class = max(2, N // len(CLASSES))
    acts = [ProfilerActivity.CUDA] + ([ProfilerActivity.CPU] if CPU or STACK else [])

    def finish():
        cur, st["cur"] = st["cur"], None
        if cur is None:
            return
        prof, cls, meta, t0, k = cur
        try:
            torch.cuda.synchronize()
            wall_us = (time.perf_counter() - t0) * 1e6
            prof.__exit__(None, None, None)
            ev = prof.events()
            kern = [(e.time_range.start, e.time_range.elapsed_us(), e.name) for e in ev
                    if e.device_type == torch.autograd.DeviceType.CUDA and e.time_range.elapsed_us() > 0]
            r = {"step": k, "cls": cls, **meta, **summarize(kern, wall_us)}
            if CPU:
                r["host_syncs"] = sum(1 for e in ev if e.name in ("cudaStreamSynchronize", "cudaDeviceSynchronize",
                                                                    "aten::item", "aten::_local_scalar_dense"))
                # the line above counts one .item() up to three times (item, _local_scalar_dense, the stream sync)
                r["stream_syncs"] = sum(1 for e in ev if e.name in ("cudaStreamSynchronize", "cudaDeviceSynchronize",
                                                                      "cudaEventSynchronize"))
            if STACK:
                r["stacks"] = stack_summary(prof)
            log("stepprof " + json.dumps(r))
        except Exception as e:  # noqa: BLE001
            log("stepprof error (ignored): %s: %s" % (type(e).__name__, e))

    def execute_model(self, scheduler_output, *a, **kw):
        if st["cur"] is not None:            # a step without sample_tokens (should not happen): close it
            finish()
        st["k"] += 1
        k = st["k"]
        try:
            toks = getattr(scheduler_output, "num_scheduled_tokens", None) or {}
            if toks and st["total"] < N and k > SKIP and k - st["last"] >= EVERY:
                cls, meta = classify(toks)
                if st["done"][cls] < per_class:
                    torch.cuda.synchronize()
                    prof = profile(activities=acts, with_stack=STACK, record_shapes=False)
                    prof.__enter__()
                    st["done"][cls] += 1
                    st["total"] += 1
                    st["last"] = k
                    st["cur"] = (prof, cls, meta, time.perf_counter(), k)
        except Exception as e:  # noqa: BLE001
            st["cur"] = None
            log("stepprof error (ignored): %s: %s" % (type(e).__name__, e))
        return orig_exec(self, scheduler_output, *a, **kw)

    def sample_tokens(self, *a, **kw):
        res = orig_sample(self, *a, **kw)
        if st["cur"] is not None:
            finish()
        return res

    GPUModelRunner.execute_model = execute_model
    GPUModelRunner.sample_tokens = sample_tokens
    GPUModelRunner._hermes_step_prof = True
    log("stepprof: installed (N=%d, every %d steps, %d per class, cpu ops %s, stacks %s): OBSERVATION RUN, not a gate "
        "number" % (N, EVERY, per_class, CPU, STACK))

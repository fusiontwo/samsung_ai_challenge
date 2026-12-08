#!/usr/bin/env python3
"""Sample GPU memory with NVML while a benchmark runs; write the peak to <out>/gpu_mem.json.

Records both device-level used memory (what an external enforcer most likely sees) and the sum of
per-process usage, plus utilisation. `baseline_used` is sampled before the server starts so that
memory held by other tenants of a shared dev GPU (e.g. Xorg) can be subtracted explicitly.
Usage: nvml_sampler.py --out DIR [--interval 0.05] [--baseline-used-mib N] -- (runs until SIGTERM/SIGINT)
"""
import argparse
import json
import signal
import time
from pathlib import Path

import pynvml

GiB = 1 << 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.05)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--baseline-used-mib", type=float, default=None,
                    help="device memory used by other processes before the server started")
    ap.add_argument("--pid-filter", default="", help="comma separated pids to sum (default: all compute procs)")
    a = ap.parse_args()

    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(a.device)
    base = a.baseline_used_mib * (1 << 20) if a.baseline_used_mib is not None else None
    stop = False

    def _stop(*_):
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)
    peak_dev, peak_proc, samples, util_sum, t0 = 0, 0, 0, 0, time.time()
    timeline = []
    gaps = []          # (t, used, used - process sum) per sample: memory no visible process accounts for
    while not stop:
        mem = pynvml.nvmlDeviceGetMemoryInfo(h)
        try:
            procs = pynvml.nvmlDeviceGetComputeRunningProcesses(h)
            proc_used = sum((p.usedGpuMemory or 0) for p in procs)
        except pynvml.NVMLError:
            proc_used = 0
        util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
        peak_dev, peak_proc = max(peak_dev, mem.used), max(peak_proc, proc_used)
        if proc_used:
            gaps.append((round(time.time() - t0, 2), mem.used, mem.used - proc_used))
        samples += 1
        util_sum += util
        if samples % max(1, int(1 / a.interval)) == 0:
            timeline.append([round(time.time() - t0, 2), round(mem.used / GiB, 3), util, round(proc_used / GiB, 3)])
        time.sleep(a.interval)
    # Foreign memory: device used that no visible process accounts for, above its run median by > 0.2 GiB (found on
    # a RunPod SECURE A100, 2026-12-09: +0.40 GiB for ~2.7 s every 15 min at :00/:15/:30/:45 + 5 s while the
    # server's own usage was flat; a host-side probe in another container). Reported, never subtracted from the
    # gated peak: peak_used_GiB stays the device number.
    foreign, peak_excl = [], 0
    if gaps:
        med = sorted(g[2] for g in gaps)[len(gaps) // 2]
        for t, used, gap in gaps:
            if gap > med + 0.2 * GiB:
                if not foreign or t - foreign[-1][1] > 1.0:
                    foreign.append([t, t, round((gap - med) / GiB, 3)])
                else:
                    foreign[-1][1] = t
            else:
                peak_excl = max(peak_excl, used)
    res = {
        "device": pynvml.nvmlDeviceGetName(h),
        "total_GiB": round(pynvml.nvmlDeviceGetMemoryInfo(h).total / GiB, 3),
        "peak_device_used_GiB": round(peak_dev / GiB, 3),
        "peak_process_sum_GiB": round(peak_proc / GiB, 3),
        "baseline_used_GiB": None if base is None else round(base / GiB, 3),
        # The number gated against the cap: device used minus what other tenants held before start.
        "peak_used_GiB": round((peak_dev - (base or 0)) / GiB, 3),
        "mean_util_pct": round(util_sum / max(samples, 1), 1),
        "foreign_events": foreign[:50],
        "peak_device_used_excl_foreign_GiB": round(peak_excl / GiB, 3) if gaps else None,
        "samples": samples, "duration_s": round(time.time() - t0, 1), "timeline_1hz": timeline,
    }
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "gpu_mem.json").write_text(json.dumps(res))
    print(json.dumps({k: v for k, v in res.items() if k != "timeline_1hz"}))


if __name__ == "__main__":
    main()

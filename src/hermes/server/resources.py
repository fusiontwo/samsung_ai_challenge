"""Memory resources of the launcher: vLLM's gpu_memory_utilization under the GPU memory cap (from the device's
free memory at start), the size of the host KV tier (from the container's memory) and the NVML / cgroup probes behind
them."""
from __future__ import annotations

import math
import os

GiB = 1 << 30


def memory_plan(cfg: dict) -> dict:
    """Return the gpu_memory_utilization to pass to vLLM and the numbers behind it."""
    h = cfg.get("hermes", {})
    cap_gib = h.get("memory_cap_gib", 24)
    cap = math.inf if cap_gib is None else float(cap_gib) * GiB
    margin = float(h.get("memory_margin_gib", 1.0)) * GiB
    import torch  # local import: only needed when actually launching

    free, total = torch.cuda.mem_get_info()
    # The CUDA context created by this probe is released when the launcher execs vLLM.
    extra = 0
    # vLLM v0.34's extensible KV cache sizes itself AFTER kernel warmup (measure_kv_cache_bytes: non_kv_used =
    # init_free - free_after_warmup - committed), and the SEG-FA2 / SPA scratch is allocated during that warmup, so
    # vLLM already counts it. Subtracting it here as well double-counted it (A100 log 2026-12-08: "scratch allocated
    # (352 MiB)" precedes "Memory after warmup"; docs/research/qps_deepdive3/A_memory_kv_capacity.md 1.1).
    # scratch_after_profile: true restores the old subtraction (profile-based sizing).
    if h.get("seg_fa2") and h.get("scratch_after_profile", False):
        # SEG-FA2 scratch is allocated after vLLM's memory profile: reserve it here
        from hermes.engine.seg_fa2_patch import scratch_bytes
        extra = scratch_bytes()
        if h.get("spa"):
            # SPA selection buffers (+ the dense side buffer of shadow mode), also allocated after the profile
            from hermes.kernels.spa_budget import spa_scratch_bytes
            extra += spa_scratch_bytes(str(h.get("spa")).lower() == "shadow")
    # Driver-reserved memory: NVML's device total minus the total CUDA reports (0.75 GiB on an A100-SXM4-80GB pod,
    # present with no process running). An nvidia-smi/NVML "used" reading includes it, cudaMemGetInfo and vLLM's
    # accounting do not, so with count_driver_reserved the cap holds under the strictest reading (NVML used incl.
    # the reservation): budget -= reserved, and memory_margin_gib only has to cover our own CUDA context + safety.
    reserved = 0
    if h.get("count_driver_reserved", False):
        nt = nvml_total_bytes()
        if nt is not None and nt > total:
            reserved = nt - total
    budget = min(cap - margin, free - margin) - extra - reserved
    util = budget / total
    max_util = float(h.get("max_gpu_memory_utilization", 0.95))
    util = max(0.05, min(util, max_util))
    return {"free_GiB": free / GiB, "total_GiB": total / GiB, "cap_GiB": None if cap_gib is None else cap / GiB,
            "margin_GiB": margin / GiB,
            "budget_GiB": budget / GiB, "driver_reserved_GiB": reserved / GiB,
            "gpu_memory_utilization": round(util - 0.0005, 3)}


def _read_int(path: str) -> int | None:
    try:
        v = open(path).read().strip().split()[0]
        return None if v in ("max", "") else int(v)
    except (OSError, ValueError, IndexError):
        return None


def host_memory_bytes(cgroup_root: str = "/sys/fs/cgroup", meminfo: str = "/proc/meminfo",
                      shm_path: str = "/dev/shm") -> dict:
    """Memory this container may still use: min(cgroup limit - cgroup usage, MemAvailable). None = unknown."""
    lim = _read_int(f"{cgroup_root}/memory.max") or _read_int(f"{cgroup_root}/memory/memory.limit_in_bytes")
    use = _read_int(f"{cgroup_root}/memory.current") or _read_int(f"{cgroup_root}/memory/memory.usage_in_bytes") or 0
    if lim is not None and lim >= 1 << 60:      # cgroup v1 "unlimited"
        lim = None
    avail = None
    try:
        for line in open(meminfo):
            if line.startswith("MemAvailable:"):
                avail = int(line.split()[1]) * 1024
    except OSError:
        pass
    cands = [x for x in (None if lim is None else lim - use, avail) if x is not None]
    shm_free = None
    try:
        import shutil
        shm_free = shutil.disk_usage(shm_path).free
    except OSError:
        pass
    return {"cgroup_limit": lim, "cgroup_usage": use, "mem_available": avail, "usable": min(cands) if cands else None,
            "shm_free": shm_free}


def host_kv_plan(cfg: dict, mem: dict | None = None) -> dict:
    """Size of the host (CPU) KV tier: the configured GiB, but never more than half of what the container may
    still use minus a reserve (the container limit is not published; OOM-kill would be an error)."""
    h = cfg.get("hermes", {}) or {}
    want = float(h.get("host_kv_gib", 0) or 0)
    if want <= 0:
        return {"enabled": False, "reason": "not configured"}
    mem = host_memory_bytes() if mem is None else mem
    usable = mem.get("usable")
    reserve = float(h.get("host_kv_reserve_gib", 16))
    if usable is None:
        return {"enabled": False, "reason": "host memory unknown", **mem}
    allowed = 0.5 * usable / GiB - reserve
    # vLLM 0.34 backs the CPU tier with an mmap file in /dev/shm and refuses to start if it does not fit
    # (docker's default /dev/shm is 64 MiB): never ask for more than 90 % of the free /dev/shm space.
    if not h.get("host_kv_private", True):
        shm_free = mem.get("shm_free")
        if shm_free is None:
            return {"enabled": False, "reason": "/dev/shm unavailable", **mem}
        allowed = min(allowed, 0.9 * shm_free / GiB - 0.5)
    size = int(min(want, allowed))
    if size < int(h.get("host_kv_min_gib", 4)):
        return {"enabled": False, "reason": f"only {allowed:.1f} GiB allowed", "allowed_GiB": allowed, **mem}
    return {"enabled": True, "size_GiB": size, "allowed_GiB": round(allowed, 1), **mem}


def nvml_total_bytes() -> int | None:
    """Device memory total as NVML reports it (includes the driver reservation CUDA does not expose)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("HERMES_NVML_INDEX", "0")))
            return int(pynvml.nvmlDeviceGetMemoryInfo(h).total)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None


def device_used_before_us() -> int | None:
    """NVML device-used bytes, read BEFORE this process creates a CUDA context: memory that is not ours (other
    processes, if any). torch.cuda.mem_get_info() would include our own launcher context (~0.4 GiB on an A100) and
    loosen the device cap guard by that much; NVML process lists do not help inside a container (host PIDs)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("HERMES_NVML_INDEX", "0")))
            # No other compute process -> nothing is foreign (an idle driver reservation, if NVML shows one, would
            # count against us in an nvidia-smi reading, so it stays inside our cap).
            if not pynvml.nvmlDeviceGetComputeRunningProcesses(h):
                return 0
            return int(pynvml.nvmlDeviceGetMemoryInfo(h).used)
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        return None

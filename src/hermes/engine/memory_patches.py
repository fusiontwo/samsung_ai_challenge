"""Process-memory settings of the plugin: torch allocator expandable segments (HERMES_EXPANDABLE_SEGMENTS), the
device-level cap guard on torch's reservation (HERMES_DEVICE_CAP_GIB) and the host KV tier in a private pinned
tensor instead of a /dev/shm region (HERMES_HOSTKV_PRIVATE)."""
from __future__ import annotations

import os

from hermes.engine.plugin_log import _log


def _enable_expandable_segments() -> None:
    """torch allocator expandable_segments in this process (before its first CUDA allocation): one growable VMM
    segment per stream instead of fixed-size blocks, so vLLM's post-warmup "transient" reserve (max(peak, reserved
    growth); 1.79 GiB on the A100 vs 0.98 GiB allocated peak) shrinks toward the real peak and the difference becomes
    KV cache (docs/research/qps_deepdive3/A_memory_kv_capacity.md #2, GMLake ASPLOS'24 idea). This is an allocator
    setting of ordinary device memory: no UVM / managed memory, nothing hidden; the KV cache itself is vLLM's own
    cuMem mapping, untouched. Not set through PYTORCH_CUDA_ALLOC_CONF because vLLM rejects that env var whenever a KV
    connector is configured (it protects NIC-registered pages; our host tier only copies device <-> pinned host)."""
    try:
        import torch
        from vllm.device_allocator.alloc_conf import current_alloc_conf, with_conf_flag
        conf = with_conf_flag(current_alloc_conf(), "expandable_segments", True)
        torch._C._accelerator_setAllocatorSettings(conf)
        _log("plugin: torch allocator %s", conf)
    except Exception as e:  # noqa: BLE001
        _log("plugin: expandable_segments not set (%s: %s)", type(e).__name__, e)


def _patch_device_cap_torch_limit() -> None:
    """Hard guard for the 24 GiB rule at DEVICE level (what nvidia-smi shows), after the KV cache got its final size.

    vLLM v0.34 caps torch's caching allocator at `reserved + free device memory - 0.5 GiB` after sizing the KV cache
    (extensible_kv_cache.measure_kv_cache_blocks). On a 40/80 GB card that cap is far above our budget, so nothing
    stops torch's reservation from growing past the plan: A100 burst run 2026-12-08 (sample-burst-fix) reached
    24.18 GiB device-used (process 23.35 GiB) with a 22.46 GiB budget. Here the cap becomes
        reserved_now + (HERMES_DEVICE_CAP_GIB - our device-used now) - HERMES_NONTORCH_RESERVE_GIB
    (our device-used = total - free - memory other processes held when the launcher started). At the cap the
    allocator first releases cached, unused segments (no effect on results), and only fails if live tensors would
    really exceed it, which would break the rule anyway. Only ever lowers vLLM's own cap."""
    try:
        from vllm.v1.worker import gpu_worker as gw
        orig = gw.Worker.extend_kv_cache
        if getattr(orig, "_hermes", False):
            return

        def extend_kv_cache(self, num_blocks):
            res = orig(self, num_blocks)
            try:
                import torch
                GiB = 1 << 30
                cap = float(os.environ["HERMES_DEVICE_CAP_GIB"]) * GiB
                reserve = float(os.environ.get("HERMES_NONTORCH_RESERVE_GIB", "0.5")) * GiB
                pre = int(os.environ.get("HERMES_PREEXISTING_USED_BYTES", "0"))
                kv = self.model_runner.extensible_kv_cache
                dev = kv.buffer.device if kv is not None else torch.device("cuda")
                free, total = torch.cuda.mem_get_info(dev)
                ours = total - free - pre
                reserved = torch.cuda.memory_reserved(dev)
                limit = int(reserved + max(cap - ours - reserve, 0))
                old = getattr(kv, "torch_memory_limit", None) if kv is not None else None
                if old is not None and old <= limit:
                    _log("plugin: device cap guard: vLLM torch cap %.2f GiB already <= ours %.2f GiB", old / GiB,
                         limit / GiB)
                    return res
                if kv is not None:
                    kv.set_torch_memory_limit(limit)
                else:
                    torch.cuda.set_per_process_memory_fraction(min(limit / total, 1.0), dev)
                _log("plugin: device cap guard: device-used (ours) %.2f GiB, torch reserved %.2f GiB -> torch may "
                     "reserve up to %.2f GiB (device cap %.2f GiB, non-torch reserve %.2f GiB)", ours / GiB,
                     reserved / GiB, limit / GiB, cap / GiB, reserve / GiB)
            except Exception as e:  # noqa: BLE001
                _log("plugin: device cap guard not applied (%s: %s)", type(e).__name__, e)
            return res
        extend_kv_cache._hermes = True
        gw.Worker.extend_kv_cache = extend_kv_cache
    except Exception as e:  # noqa: BLE001
        _log("plugin: device cap guard not installed (%s: %s)", type(e).__name__, e)


def _patch_hostkv_private() -> None:
    """Host KV tier without /dev/shm: vLLM 0.34's CPU offload backs its buffer with an mmap file in /dev/shm on CUDA
    (shared between workers for multi-GPU dedup) and refuses to start when /dev/shm is small (docker default 64 MiB,
    the evaluator's flags are unpublished). With one GPU there is nothing to share, so use vLLM's own per-rank tensor
    path (pinned host tensor, explicit DMA copies) instead."""
    try:
        from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
    except Exception as e:  # noqa: BLE001
        _log("hostkv_private: vLLM CPU offload spec not found (%s); not patched", e)
        return
    CPUOffloadingSpec._uses_shared_region = lambda self: False
    _log("plugin: host KV tier uses a private pinned tensor (no /dev/shm region)")

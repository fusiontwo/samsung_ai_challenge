"""Diagnostic CPU ranges and iteration shapes for Nsight Systems."""
from __future__ import annotations

from collections import deque
from functools import wraps
import json
import time


def install(log):
    import torch
    from vllm.renderers.base import BaseRenderer
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    nvtx = torch.cuda.nvtx

    def wrap(owner, method, label):
        original = getattr(owner, method)

        @wraps(original)
        def traced(self, *args, **kwargs):
            with nvtx.range(label):
                return original(self, *args, **kwargs)

        setattr(owner, method, traced)

    for owner, method, label in (
        (BaseRenderer, "tokenize_prompts", "CPU_TOKENIZE"),
        (KVCacheManager, "get_computed_blocks", "CACHE_LOOKUP"),
        (KVCacheManager, "get_computed_blocks_for_connector", "CACHE_LOOKUP_EXTERNAL"),
        (GPUModelRunner, "prepare_inputs", "CPU_METADATA_INPUTS"),
        (GPUModelRunner, "prepare_attn", "CPU_METADATA_ATTENTION"),
        (GPUModelRunner, "execute_model", "MODEL_FORWARD"),
        (GPUModelRunner, "sample", "TARGET_SAMPLING"),
        (OutputProcessor, "process_outputs", "ENGINE_OUTPUT_API"),
    ):
        wrap(owner, method, label)

    original_schedule = Scheduler.schedule
    original_output = Scheduler.update_from_output
    pending = deque(maxlen=16)
    last_update = 0.0
    iteration = 0

    @wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        nonlocal iteration
        start = time.monotonic()
        with nvtx.range("CPU_SCHEDULE"):
            out = original_schedule(self, *args, **kwargs)
        if not out.total_num_scheduled_tokens:
            return out
        iteration += 1
        rows = []
        prefill = decode = 0
        for rid, n in out.num_scheduled_tokens.items():
            request = self.requests.get(rid)
            if request is None:
                continue
            ctx = request.num_computed_tokens - n
            cached = getattr(request, "prefill_stats", None)
            hit = (cached.num_local_cached_tokens + cached.num_external_cached_tokens) if cached else None
            rows.append([rid, n, ctx, hit, len(out.scheduled_spec_decode_tokens.get(rid, ()))])
            new_prompt = max(0, min(n, request.num_prompt_tokens - ctx))
            prefill += new_prompt
            decode += n - new_prompt
        state = getattr(self, "_hermes_slo_state", None)
        estimate = state.pending[-1][3] if state and state.pending and state.pending[-1][0] is out else None
        pool = self.kv_cache_manager.block_pool
        meta = {"iteration_id": iteration, "rows_id_tokens_context_cached_draft": rows,
                "prefill_tokens": prefill, "decode_tokens": decode, "active_sequence_count": len(rows),
                "kv_pages_used": pool.num_gpu_blocks - pool.get_num_free_blocks(),
                "predicted_iteration_time_s": estimate}
        nvtx.mark("ITER_PLAN " + json.dumps(meta, separators=(",", ":")))
        pending.append((out, iteration, start))
        return out

    @wraps(original_output)
    def update_from_output(self, scheduler_output, model_runner_output):
        nonlocal last_update
        with nvtx.range("ENGINE_OUTPUT"):
            result = original_output(self, scheduler_output, model_runner_output)
        now = time.monotonic()
        for index, (out, iteration_id, start) in enumerate(pending):
            if out is scheduler_output:
                tokens = model_runner_output.sampled_token_ids
                nvtx.mark("ITER_DONE " + json.dumps({"iteration_id": iteration_id,
                                                     "engine_output_interval_s": now - max(start, last_update),
                                                     "sampled_ids": sum(map(len, tokens)) if tokens else 0}))
                del pending[index]
                break
        last_update = now
        return result

    Scheduler.schedule = schedule
    Scheduler.update_from_output = update_from_output
    log("plugin: Nsight diagnostics active")

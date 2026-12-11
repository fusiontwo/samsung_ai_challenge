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
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager
    from vllm.v1.engine.output_processor import OutputProcessor
    from vllm.v1.worker.gpu import model_runner

    nvtx = torch.cuda.nvtx
    GPUModelRunner = model_runner.GPUModelRunner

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
        (GPUModelRunner, "sample", "TARGET_SAMPLING"),
        (OutputProcessor, "process_outputs", "ENGINE_OUTPUT_API"),
    ):
        wrap(owner, method, label)

    original_schedule = Scheduler.schedule
    original_output = Scheduler.update_from_output
    original_execute = GPUModelRunner.execute_model
    original_dispatch = model_runner.dispatch_cg_and_sync_dp
    pending = deque(maxlen=16)
    last_update = 0.0
    iteration = 0
    worker_iteration = None

    @wraps(original_execute)
    def execute_model(self, scheduler_output, *args, **kwargs):
        nonlocal worker_iteration
        worker_iteration = getattr(scheduler_output, "_hermes_nvtx_iteration_id", None)
        label = "MODEL_FORWARD" if worker_iteration is None else f"MODEL_FORWARD|{worker_iteration}"
        try:
            with nvtx.range(label):
                return original_execute(self, scheduler_output, *args, **kwargs)
        finally:
            worker_iteration = None

    @wraps(original_dispatch)
    def dispatch(*args, **kwargs):
        result = original_dispatch(*args, **kwargs)
        if worker_iteration is not None:
            descriptor = result[0]
            nvtx.mark("ITER_GPU " + json.dumps({
                "iteration_id": worker_iteration, "cuda_graph_mode": descriptor.cg_mode.name,
                "padded_token_count": descriptor.num_tokens,
            }, separators=(",", ":")))
        return result

    @wraps(original_schedule)
    def schedule(self, *args, **kwargs):
        nonlocal iteration
        start = time.monotonic()
        with nvtx.range("CPU_SCHEDULE"):
            out = original_schedule(self, *args, **kwargs)
        if not out.total_num_scheduled_tokens:
            return out
        iteration += 1
        out._hermes_nvtx_iteration_id = iteration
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
        managers = self.kv_cache_manager.coordinator.single_type_managers
        gdn_slots = sum(len({b.block_id for blocks in manager.req_to_blocks.values()
                            for b in blocks if not b.is_null})
                        for manager in managers if isinstance(manager, MambaManager))
        meta = {"iteration_id": iteration, "rows_id_tokens_context_cached_draft": rows,
                "prefill_tokens": prefill, "decode_tokens": decode, "active_sequence_count": len(rows),
                "kv_pages_used": pool.num_gpu_blocks - pool.get_num_free_blocks(),
                "gdn_slots_used": gdn_slots, "speculation_depth": max((row[-1] for row in rows), default=0),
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
                committed = sum(len(request.new_token_ids) for group in result.values() for request in group.outputs)
                nvtx.mark("ITER_DONE " + json.dumps({"iteration_id": iteration_id,
                                                     "scheduled_to_output_s": now - start,
                                                     "engine_output_interval_s": now - max(start, last_update),
                                                     "committed_tokens": committed,
                                                     "sampled_ids": sum(map(len, tokens)) if tokens else 0}))
                del pending[index]
                break
        last_update = now
        return result

    Scheduler.schedule = schedule
    Scheduler.update_from_output = update_from_output
    GPUModelRunner.execute_model = execute_model
    model_runner.dispatch_cg_and_sync_dp = dispatch
    log("plugin: Nsight diagnostics active")

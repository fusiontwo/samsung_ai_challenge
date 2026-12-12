"""HERMES vLLM general plugin (entry point `vllm.general_plugins: hermes`).

Loaded by vLLM in every process (API server, engine core, workers) before the model is built.
Every patch is behind an environment flag set by the launcher from the YAML config, and is a no-op
unless enabled, so the same image can run the plain baseline and each feature in isolation.

Features
- HERMES_EMBED_ON_CPU=copy  Keep the 248320x4096 BF16 input-embedding table (1.9 GiB) in pinned host memory.
    Lookup = CPU index_select into a pinned staging buffer + one explicit async H2D copy. Requires
    `--enable-prompt-embeds --language-model-only` so the runner computes embeddings outside the CUDA graph.
    Cost: one D2H copy of the step's token ids (a stream sync) per step.
- HERMES_GDN_BV8=1          vLLM PR #68576 backport: SM80 + FP32 GDN state -> packed decode value tile 8 (bit-identical).
- HERMES_GDN_LIFETIME=1     research: release GDN prefill intermediates early (C1/C2/C4); exact, lowers the transient peak.
- HERMES_EMB_SO=1           (with HERMES_EMBED_ON_CPU=copy) EMB-SO: the same gather made stream-ordered (async D2H ids
    -> host function copying the rows, src/hermes/csrc/emb_gather.cpp -> async H2D): no CPU wait per step. Exact.
- HERMES_EMBED_ON_CPU=uva   Same table, but the GPU reads the rows in place through a UVA view of pinned memory
    (zero-copy, inside CUDA graphs, no sync). Compliance UNCLEAR (docs/compliance_matrix.md row 9): dev/experiments only.
- HERMES_KVC=1              (needs HERMES_SEG_FA2) decode-time KV block selection for long-output requests,
    SnapKV-style block scores from the final prompt chunk (src/hermes/engine/kv_compress.py). Accuracy-gated.
- HERMES_LLDCE=1            (needs HERMES_SEG_FA2) exact final-layer dead-compute elimination: layer 31's prefill
    attention is computed only for the rows vLLM samples (src/hermes/engine/last_layer_dce.py).
- HERMES_SPA=1|shadow      (needs HERMES_SEG_FA2) GRAY, dev/candidate only: sparse prefill attention for chunks with a
    long cached context (block selection per chunk and KV head, dense tail rows), src/hermes/engine/spa_patch.py.
- HERMES_PTH_SEG=1          I-14: per-token-head (int8) KV on the Triton backend with SEG-FA2 prefill rows
    (src/hermes/engine/pth_seg_patch.py). Decode rows and pure-decode CUDA graphs: stock Triton kernel.
- HERMES_KVC=1 + HERMES_PTH_SEG=1   K3-I14: K3 on the I-14 path (kv_compress.install_triton: persistent, CUDA-graph
    safe decode view; scores from the pth_seg prefill rows). Accuracy-gated.
- HERMES_SEG_FA2=1          FP8 KV storage, BF16 prefill attention: dequantize cached context per segment and run
    FlashAttention-2's non-paged kernel, exact LSE merge (src/hermes/engine/seg_fa2_patch.py). Decode unchanged.
"""
from __future__ import annotations

import logging
import os
import sys

logger = logging.getLogger("hermes")
_REGISTERED = False


def _log(msg: str, *args) -> None:
    # vLLM reconfigures logging after plugins load (existing loggers may be disabled): write to stderr directly.
    import sys
    print(f"[hermes] (pid {os.getpid()}) " + (msg % args if args else msg), file=sys.stderr, flush=True)


def register() -> None:
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    if os.environ.get("HERMES_EXPANDABLE_SEGMENTS", "0") == "1":
        _enable_expandable_segments()
    if os.environ.get("HERMES_DEVICE_CAP_GIB"):
        _patch_device_cap_torch_limit()
    if os.environ.get("HERMES_GDN_FI_SM80", "0") == "1":
        _patch_gdn_flashinfer_sm80()
    if int(os.environ.get("HERMES_GDN_TUNE_T", "0") or 0) > 0:
        _patch_gdn_tune_t(int(os.environ["HERMES_GDN_TUNE_T"]))
    if float(os.environ.get("HERMES_MEM_TRACE_S", "0") or 0) > 0:
        _patch_mem_trace(float(os.environ["HERMES_MEM_TRACE_S"]))
    if os.environ.get("HERMES_STEP_TRACE", "0") in ("1", "2"):
        _patch_step_trace()
    if os.environ.get("HERMES_STREAM_TRACE") == "1":
        _patch_stream_trace()
    if int(os.environ.get("HERMES_STEP_PROF", "0") or 0) > 0:
        # kernel-level observation of real steps (diagnostic runs only; refused by the launcher in release configs)
        from hermes.engine import step_prof
        step_prof.install(lambda m: _log("%s", m))
    if os.environ.get("HERMES_JIT_PREWARM") == "1":
        _patch_jit_prewarm_exit()
    if os.environ.get("HERMES_KV_K_SCALES"):
        _patch_kv_k_scales(os.environ["HERMES_KV_K_SCALES"])
    if os.environ.get("HERMES_KV_FAKEQUANT"):
        _patch_kv_fakequant(os.environ["HERMES_KV_FAKEQUANT"])
    mode = os.environ.get("HERMES_EMBED_ON_CPU", "0").lower()
    if mode in ("1", "copy"):
        _patch_embed_on_cpu("copy")
    elif mode == "uva":
        _patch_embed_on_cpu("uva")
    if os.environ.get("HERMES_GDN_BV8", "0") == "1":
        from hermes.engine import gdn_bv8
        gdn_bv8.install(log=_log)
    if os.environ.get("HERMES_GDN_LIFETIME", "0") == "1":
        from hermes.engine import gdn_lifetime
        gdn_lifetime.install(log=_log)
    if os.environ.get("HERMES_SIZING_SNAPSHOT"):
        from hermes.engine import gdn_lifetime as _gls
        _gls.install_sizing_snapshot(os.environ["HERMES_SIZING_SNAPSHOT"], log=_log)
    if os.environ.get("HERMES_GDN_LIFETIME_M2", "0") == "1":
        from hermes.engine import gdn_lifetime as _gl
        _gl.install_m2(log=_log)
    if os.environ.get("HERMES_FE_TOK", "0") == "1":
        # FE-TOK: exact parallel tokenization of long prompts in the API server (src/hermes/engine/fe_tok.py)
        try:
            from hermes.engine import fe_tok
            fe_tok.install(log=_log)
        except Exception as e:  # noqa: BLE001
            _log("plugin: fe_tok NOT installed (%s: %s)", type(e).__name__, e)
    if os.environ.get("HERMES_INITIAL_CHUNK", "0") == "1":
        # OPEN-CHUNK: the opening SSE chunk carries the first 7-8 generated tokens (official Q&A 2026-12-12)
        try:
            from hermes.engine import initial_chunk
            initial_chunk.install(log=_log)
        except Exception as e:  # noqa: BLE001
            _log("plugin: initial_chunk NOT installed (%s: %s)", type(e).__name__, e)
    if os.environ.get("HERMES_API_FLUSH", "0") == "1":
        # API-FLUSH: queued tokens leave before another request's first detokenizer step (src/hermes/engine/api_flush.py)
        try:
            from hermes.engine import api_flush
            api_flush.install(log=_log)
        except Exception as e:  # noqa: BLE001
            _log("plugin: api_flush NOT installed (%s: %s)", type(e).__name__, e)
    if os.environ.get("HERMES_PREFIX_DEFER", "0") == "1":
        from hermes.scheduler import prefix_defer
        prefix_defer.install()
        _log("plugin: prefix_defer installed (min_blocks=%d, max_hold=%.0fs)",
             prefix_defer.MIN_SHARED_BLOCKS, prefix_defer.MAX_HOLD_S)
    if os.environ.get("HERMES_READY_RESERVE", "0") == "1" and os.environ.get("HERMES_SLO", "0") != "1":
        from hermes.scheduler import ready_reserve
        ready_reserve.install()
    if os.environ.get("HERMES_HOSTKV_PRIVATE", "0") == "1":
        _patch_hostkv_private()
    if os.environ.get("HERMES_PTH_SEG", "0") == "1":
        try:
            from hermes.engine import pth_seg_patch
            pth_seg_patch.install(log=_log)
        except Exception as e:  # noqa: BLE001
            _log("plugin: pth_seg NOT installed (%s: %s)", type(e).__name__, e)
    if os.environ.get("HERMES_PTH_SEG", "0") == "1" and os.environ.get("HERMES_PTH_LLDCE", "0") == "1":
        # LL-DCE on the I-14 path: last layer's prefill attention only for the sampled rows (exact)
        try:
            from hermes.engine import last_layer_dce, pth_seg_patch
            last_layer_dce.STATE["enabled"] = True
            last_layer_dce.install(log=_log)            # prompt-logprob guard (+ an unused FlashInfer wrapper)
            pth_seg_patch._LLDCE = last_layer_dce
            if os.environ.get("HERMES_FINAL_LAYER_ROWS") == "1":
                from hermes.engine import final_layer_rows
                final_layer_rows.install(log=_log)
        except Exception as e:  # noqa: BLE001
            _log("plugin: pth LL-DCE NOT installed (%s: %s)", type(e).__name__, e)
    if os.environ.get("HERMES_PTH_SEG", "0") == "1" and (int(os.environ.get("HERMES_MTP_W", "0") or 0) > 0
                                                         or int(os.environ.get("HERMES_MTP_VOCAB", "0") or 0) > 0):
        # MTP-W: the native MTP head drafts from the end of the prompt (the target verifies every token; before the model
        # is built: LL-DCE decides there whether the speculator allows it)
        try:
            from hermes.engine import mtp_window, pth_seg_patch
            mtp_window.install(log=_log)
            if mtp_window.W > 0:
                pth_seg_patch._MTPW = mtp_window
        except Exception as e:  # noqa: BLE001
            _log("plugin: mtp_window NOT installed (%s: %s)", type(e).__name__, e)
    if os.environ.get("HERMES_PTH_SEG", "0") == "1" and os.environ.get("HERMES_KVC", "0") == "1":
        # K3-I14: decode-time KV block selection for long-output requests on the I-14 path (after pth_seg: its build
        # wrapper must receive the K3 decode view). Accuracy-gated (compliance row 5a).
        try:
            from hermes.engine import kv_compress, pth_seg_patch
            kv_compress.install_triton(log=_log)
            pth_seg_patch._KVC = kv_compress
        except Exception as e:  # noqa: BLE001
            _log("plugin: K3-I14 NOT installed (%s: %s)", type(e).__name__, e)
    if os.environ.get("HERMES_SEG_FA2", "0") == "1":
        from hermes.engine import seg_fa2_patch
        seg_fa2_patch.install(log=_log)
        if os.environ.get("HERMES_KVC", "0") == "1":
            # K3 decode-time KV block selection (scores come from the SEG-FA2 prefill path)
            from hermes.engine import kv_compress
            from hermes.kernels.seg_fa2 import gather_dequant
            kv_compress.install(log=_log)
            seg_fa2_patch._KVC, seg_fa2_patch._gather_dequant = kv_compress, gather_dequant
            if os.environ.get("HERMES_KVX", "0") == "1":
                # K3-exact: the released blocks are attended exactly on the CPU (src/hermes/engine/kvx.py)
                from hermes.engine import kvx
                kvx.install(log=_log)
        if os.environ.get("HERMES_LLDCE", "0") == "1":
            # LL-DCE: last layer's prefill attention only for sampled rows (exact; runs on the SEG-FA2 path)
            from hermes.engine import last_layer_dce
            last_layer_dce.install(log=_log)
            seg_fa2_patch._LLDCE = last_layer_dce
        if os.environ.get("HERMES_SPA", "0").lower() in ("1", "on", "shadow"):
            # SPA (GRAY, compliance row 13b): sparse prefill attention for deep chunks, on the SEG-FA2 path
            from hermes.engine import spa_patch
            spa_patch.install(log=_log)
            seg_fa2_patch._SPA = spa_patch
    if os.environ.get("HERMES_SLO", "0") == "1":
        # S6 includes S5's reservation (inside the TPOT allowance), so S5 is not installed separately.
        from hermes.scheduler import slo_controller
        slo_controller.install()
    if int(os.environ.get("HERMES_SCHED_PROF", "0") or 0) > 0:
        # engine main-thread timers: schedule() (outermost wrapper: installed after every scheduler patch above),
        # execute_model + sample_tokens, wait for the step output; mode 2 adds cProfile of schedule()
        from hermes.engine import sched_prof
        sched_prof.install(lambda m: _log("%s", m))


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


def _patch_mem_trace(every_s: float) -> None:
    """Memory timeline (directive 7.1/13): every `every_s` seconds the engine core (scheduler and worker share the
    process with one GPU) logs one JSON line `[hermes] memtrace {...}`: torch live bytes now and the PEAK live bytes
    since the previous line (torch.cuda.max_memory_allocated, reset each line, so short transients are not missed by
    a 1 Hz NVML poll), torch reserved now / peak, device used (cudaMemGetInfo, includes non-torch and the KV cache's
    own VMM mapping), KV blocks used / total, running and waiting requests. Read-only; ~20 us per line."""
    try:
        import json
        import sys
        import time
        import torch
        from vllm.v1.core.sched.scheduler import Scheduler
        orig = Scheduler.update_from_output
        if getattr(orig, "_hermes_mem", False):
            return
        st = {"t": 0.0}
        G = float(1 << 30)

        def update_from_output(self, scheduler_output, model_runner_output):
            res = orig(self, scheduler_output, model_runner_output)
            now = time.monotonic()
            if now - st["t"] >= every_s:
                st["t"] = now
                try:
                    free, total = torch.cuda.mem_get_info()
                    bp = self.kv_cache_manager.block_pool
                    nb = bp.num_gpu_blocks
                    rec = {"t": round(time.time(), 3),
                           "live": round(torch.cuda.memory_allocated() / G, 3),
                           "live_peak": round(torch.cuda.max_memory_allocated() / G, 3),
                           "reserved": round(torch.cuda.memory_reserved() / G, 3),
                           "reserved_peak": round(torch.cuda.max_memory_reserved() / G, 3),
                           "device_used": round((total - free) / G, 3),
                           "kv_used_blocks": nb - bp.get_num_free_blocks(), "kv_blocks": nb,
                           "running": len(self.running), "waiting": len(self.waiting)}
                    torch.cuda.reset_peak_memory_stats()
                    print("[hermes] memtrace " + json.dumps(rec), file=sys.stderr, flush=True)
                except Exception as e:  # noqa: BLE001
                    _log("plugin: memtrace error (%s)", e)
            return res
        update_from_output._hermes_mem = True
        Scheduler.update_from_output = update_from_output
        _log("plugin: memory trace every %.2f s", every_s)
    except Exception as e:  # noqa: BLE001
        _log("plugin: memory trace not installed (%s: %s)", type(e).__name__, e)


def fakequant(x, mode: str):
    """Quantize-dequantize a [tokens, heads, dim] tensor in place of a KV format (research emulation only)."""
    import torch
    if mode == "fp8":
        return x.to(torch.float8_e4m3fn).to(x.dtype)            # vLLM fp8_e4m3 KV with k/v scale 1.0
    if mode == "int8tok":
        s = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 127.0    # per token, per head
        return (torch.round(x.float() / s).clamp(-127, 127) * s).to(x.dtype)
    if mode == "fp8tok":
        s = x.float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-8) / 448.0
        return ((x.float() / s).to(torch.float8_e4m3fn).float() * s).to(x.dtype)
    if mode == "none":
        return x
    if mode == "fp8pt":
        s = x.float().abs().amax().clamp_min(1e-8) / 448.0                 # one scale per tensor (per layer, per call)
        return ((x.float() / s).to(torch.float8_e4m3fn).float() * s).to(x.dtype)
    raise ValueError(mode)


def _patch_jit_prewarm_exit() -> None:
    """Prewarm start (launch.py, `jit_prewarm`): run vLLM's memory profiling once so every kernel it compiles lands in
    the on-disk JIT caches, then exit the engine process. A100 2026-12-09: with empty Triton caches the profiling pass
    of the same build reports ~2.2 GiB more consumed memory (17.2-17.5 vs 15.0-15.3 GiB) and the 262144-token KV
    requirement no longer fits (v1.0.5 and v1.2.0 alike); the next start with filled caches is normal."""
    try:
        from vllm.v1.worker import gpu_worker
    except Exception as e:  # noqa: BLE001
        _log("jit prewarm: worker not patched (%s)" % e)
        return
    orig = gpu_worker.Worker.determine_available_memory

    def determine_available_memory(self):
        rc = 0
        try:
            orig(self)
        except Exception as e:  # noqa: BLE001
            rc = 3
            _log("jit prewarm: profiling raised %s: %s" % (type(e).__name__, e))
        marker = os.environ.get("HERMES_JIT_PREWARM_MARKER")
        if rc == 0 and marker:
            try:
                os.makedirs(os.path.dirname(marker), exist_ok=True)
                with open(marker, "w") as f:
                    f.write("profiling pass completed\n")
            except OSError as e:
                _log("jit prewarm: marker not written (%s)" % e)
        _log("jit prewarm: profiling pass done, JIT caches written; engine exits (rc %d)" % rc)
        sys.stdout.flush()
        sys.stderr.flush()
        # the launcher started the prewarm in its own session (process group): end the API server with us
        # instead of letting it wait for an engine that is gone
        import signal
        os.killpg(os.getpgrp(), signal.SIGKILL)
        os._exit(rc)
    gpu_worker.Worker.determine_available_memory = determine_available_memory
    _log("jit prewarm: engine will exit after the memory profiling pass")


def _patch_stream_trace() -> None:
    """Read-only timing of short streamed answers in the API process (TPOT study): for requests with max_tokens <= 128,
    one line at finish with, for every engine output batch, [engine timestamp, arrival in the API process, end of
    processing, tokens, detokenizer ms] and, for every hand-off to the stream generator, [time, tokens]. All times are
    CLOCK_MONOTONIC milliseconds (the engine process and a client on the same host use the same clock:
    benchmarks/official/stream_probe.py). The first detokenizer step primes the DecodeStream with the whole prompt on
    the event loop. Nothing is delayed, merged or reordered by the trace.
    `[hermes] stream rid=.. prompt=.. batches=[[..], ..] handoffs=[[..], ..]`"""
    import json
    import time
    try:
        from vllm.v1.engine import detokenizer as dtk
        from vllm.v1.engine import output_processor as op
        D = dtk.FastIncrementalDetokenizer
        orig_dn = D.decode_next

        def decode_next(self, next_token_id):
            t = time.monotonic()
            r = orig_dn(self, next_token_id)
            self._hermes_dt = getattr(self, "_hermes_dt", 0.0) + (time.monotonic() - t)
            return r
        D.decode_next = decode_next
        P = op.OutputProcessor
        orig_po = P.process_outputs
        log: dict = {}

        def ms(t):
            return round(1000 * t, 2)

        def process_outputs(self, engine_core_outputs, engine_core_timestamp=None, *a, **kw):
            now = time.monotonic()
            pre = []
            for eco in engine_core_outputs:
                st = self.request_states.get(eco.request_id)
                mt = getattr(st, "max_tokens_param", None) if st is not None else None
                if mt is not None and mt <= 128 and eco.new_token_ids:
                    det = getattr(st, "detokenizer", None)
                    pre.append((eco, st, det, getattr(det, "_hermes_dt", 0.0)))
                    if st.queue is not None:
                        st.queue._hermes_rec = log.setdefault(
                            eco.request_id, {"b": [], "h": [], "prompt": len(st.prompt_token_ids or [])})
            res = orig_po(self, engine_core_outputs, engine_core_timestamp, *a, **kw)
            end = time.monotonic()
            for eco, st, det, d0 in pre:
                rec = log.get(eco.request_id)
                if rec is not None:
                    rec["b"].append([ms(engine_core_timestamp or 0.0), ms(now), ms(end), len(eco.new_token_ids),
                                     ms(getattr(det, "_hermes_dt", 0.0) - d0)])
                    if eco.finish_reason is not None:
                        rec["rid"] = eco.request_id[-12:]
                        log.pop(eco.request_id)
            return res
        P.process_outputs = process_outputs
        C = op.RequestOutputCollector
        orig_get, orig_nowait = C.get, C.get_nowait

        def note(self, out):
            rec = getattr(self, "_hermes_rec", None)
            if rec is not None and out is not None and getattr(out, "outputs", None):
                rec["h"].append([ms(time.monotonic()), sum(len(o.token_ids) for o in out.outputs)])
                if out.finished:
                    _log("stream rid=%s prompt=%d batches=%s handoffs=%s", rec.get("rid"), rec["prompt"],
                         json.dumps(rec["b"]), json.dumps(rec["h"]))
            return out

        async def get(self):
            return note(self, await orig_get(self))

        def get_nowait(self):
            return note(self, orig_nowait(self))
        C.get, C.get_nowait = get, get_nowait
        from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
        orig_stream = OpenAIServingCompletion.completion_stream_generator

        async def completion_stream(self, request, engine_inputs, result_generator, request_id, *a, **kw):
            stream = orig_stream(self, request, engine_inputs, result_generator, request_id, *a, **kw)
            if request.max_tokens is None or request.max_tokens > 128:
                async for frame in stream:
                    yield frame
                return
            frames = []
            async for frame in stream:
                # Starlette awaits ASGI send before asking this generator for the next frame.
                yielded = ms(time.monotonic())
                yield frame
                frames.append([yielded, ms(time.monotonic()), frame.strip() == "data: [DONE]"])
            _log("sse trace response=%s frames=%s", request_id, json.dumps(frames))

        OpenAIServingCompletion.completion_stream_generator = completion_stream
        _log("plugin: stream trace installed (short answers, API process)")
    except Exception as e:  # noqa: BLE001
        _log("plugin: stream trace NOT installed (%s: %s)", type(e).__name__, e)


def parse_k_scales(spec: str) -> dict[int, float]:
    """"3:0.0625,7:0.125" -> {3: 0.0625, 7: 0.125}"""
    out = {}
    for item in spec.split(","):
        if item.strip():
            k, v = item.split(":")
            out[int(k)] = float(v)
            if not (0 < out[int(k)] <= 1e3):
                raise ValueError(item)
    return out


def apply_k_scales(model, scales: dict[int, float]) -> list[str]:
    """Per-layer static FP8 K-cache scale (stored = K / s): layers whose keys are small lose precision in e4m3 with
    vLLM's default scale 1.0 (values below 2^-6 are subnormal). Sets the device tensor used by the cache write and the
    host copies used by FlashInfer / SEG-FA2, before any forward / CUDA-graph capture."""
    import re
    import torch
    done = []
    for name, mod in model.named_modules():
        if not hasattr(mod, "_k_scale") or not hasattr(mod, "_k_scale_float"):
            continue
        m = re.search(r"layers\.(\d+)\.", name + ".")
        if not m or int(m.group(1)) not in scales:
            continue
        sc = scales[int(m.group(1))]
        mod._k_scale.fill_(sc)
        mod._k_scale_float = sc
        if hasattr(mod, "_k_scale_cpu"):
            mod._k_scale_cpu = torch.tensor(sc, dtype=torch.float32)
        done.append(f"{name}={sc}")
    return done


def _patch_kv_k_scales(spec: str) -> None:
    try:
        scales = parse_k_scales(spec)
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner
        orig = GPUModelRunner.load_model

        def load_model(self, *args, **kwargs):
            res = orig(self, *args, **kwargs)
            done = apply_k_scales(self.model, scales)
            _log("plugin: FP8 K-cache scales %s", ", ".join(done) or "NONE MATCHED")
            if not done:
                raise RuntimeError("HERMES_KV_K_SCALES matched no attention layer")
            return res
        GPUModelRunner.load_model = load_model
        _log("plugin: FP8 K-cache scale hook installed (%s)", spec)
    except Exception as e:  # noqa: BLE001
        _log("plugin: FP8 K-cache scale hook NOT installed (%s: %s)", type(e).__name__, e)
        raise


_FQ_STATS: dict = {}


def _fq_stats(name, key, value):
    """Print once per layer: magnitude profile of the K/V written to the cache (e4m3 normal range starts at 2^-6)."""
    import torch
    if name in _FQ_STATS or key.shape[0] < 1024:
        return
    _FQ_STATS[name] = True
    out = []
    for tag, x in (("k", key), ("v", value)):
        a = x.float().abs()
        out.append(f"{tag}: amax {a.max().item():.4g} p50 {a.median().item():.4g} "
                   f"frac<2^-6 {(a < 2 ** -6).float().mean().item():.3f} frac<2^-9 {(a < 2 ** -9).float().mean().item():.3f} "
                   f"frac>448 {(a > 448).float().mean().item():.2e}")
    _log("fq stats %s tokens=%d %s", name, key.shape[0], " | ".join(out))


_FQ_MAX: dict = {}


def _fq_maxstats(name, key, value):
    """Running per-layer max |K|, |V| over every cache write (dev only; syncs). Logs when a max grows by > 2 %, plus
    the running count of K values above the e4m3 range of the candidate static scales (448 * s)."""
    import torch
    if key.shape[0] == 0 or torch.cuda.is_current_stream_capturing():
        return  # no host sync inside CUDA-graph capture (fq-kmax failed there on A100)
    k = key.float().abs()
    km, vm = k.max().item(), value.float().abs().max().item()
    over = [(k > 448 * s).sum().item() for s in (0.03, 0.045, 0.0625)]
    d = _FQ_MAX.setdefault(name, {"k": 0.0, "v": 0.0, "n": 0, "over": [0, 0, 0]})
    d["n"] += key.shape[0]
    d["over"] = [a + b for a, b in zip(d["over"], over)]
    if km > 1.02 * d["k"] or vm > 1.02 * d["v"] or any(over):
        d["k"], d["v"] = max(d["k"], km), max(d["v"], vm)
        _log("fq max %s tokens=%d kmax %.4g vmax %.4g k>448s(0.03,0.045,0.0625) %s", name, d["n"], d["k"], d["v"],
             d["over"])


def _patch_kv_fakequant(spec: str) -> None:
    """RESEARCH ONLY (never in a submission config): KV-precision sensitivity on a BF16 KV cache (FLASH_ATTN backend).
    spec = "<target>:<format>", target k | v | kv, format fp8 | int8tok | fp8tok: the written K and/or V values are
    replaced by their quantize-dequantize image before the cache write, so every later read (prefill chunks and
    decode) sees the emulated storage precision while the rest of the computation stays BF16.
    HERMES_KV_FAKEQUANT_LAYERS = comma-separated decoder layer indices to emulate (default: every attention layer)."""
    import re
    try:
        target, fmt = spec.split(":")
        layers = {int(x) for x in os.environ.get("HERMES_KV_FAKEQUANT_LAYERS", "").split(",") if x.strip()}
        from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl
        orig = FlashAttentionImpl.do_kv_cache_update

        def do_kv_cache_update(self, layer, key, value, kv_cache, slot_mapping):
            if layers:
                m = re.search(r"layers\.(\d+)\.", getattr(layer, "layer_name", "") or "")
                if not m or int(m.group(1)) not in layers:
                    return orig(self, layer, key, value, kv_cache, slot_mapping)
            n = slot_mapping.shape[0]
            st = os.environ.get("HERMES_KV_FAKEQUANT_STATS")
            if st == "1":
                _fq_stats(getattr(layer, "layer_name", "?"), key[:n], value[:n])
            elif st == "max":
                _fq_maxstats(getattr(layer, "layer_name", "?"), key[:n], value[:n])
            if "k" in target:
                key = key.clone()
                key[:n] = fakequant(key[:n], fmt)
            if "v" in target:
                value = value.clone()
                value[:n] = fakequant(value[:n], fmt)
            return orig(self, layer, key, value, kv_cache, slot_mapping)
        FlashAttentionImpl.do_kv_cache_update = do_kv_cache_update
        _log("plugin: KV fake-quant %s layers=%s (research emulation on the BF16 cache)", spec, sorted(layers) or "all")
    except Exception as e:  # noqa: BLE001
        _log("plugin: KV fake-quant NOT installed (%s: %s)", type(e).__name__, e)
        raise


def _step_trace_ext(sched, out, now, pf_t, st) -> str:
    """HERMES_STEP_TRACE=2 fields after the 8 base fields (read-only, cheap; -1 = not computed):
    free blocks, waiting requests held by S3 (prefix_defer), running requests still in their prompt (partial
    prefill) and the blocks they still need for the whole prompt, the I-13 overcommit credit, and -- only on steps
    with waiting requests but no prefill -- the whole-prompt block need and the expected prefix hit (tokens) of the
    first waiting request that is not held (cached per request for 1 s). The analysis
    (benchmarks/analysis/critical_path.py) classifies a blocked step as held / kv-admission / kv-paced / policy."""
    kvm = sched.kv_cache_manager
    free = kvm.block_pool.get_num_free_blocks()
    held = sum(1 for r in sched.waiting if getattr(r, "_hermes_hold_t0", None) is not None)
    from hermes.scheduler import slo_controller as sc
    part = [r for r in sched.running if r.num_computed_tokens < r.num_prompt_tokens]
    try:
        pf_out = sum(sc._outstanding_blocks(sched, r) for r in part)
    except Exception:  # noqa: BLE001
        pf_out = -1
    try:
        credit = sc.overcommit_credit(sched)
    except Exception:  # noqa: BLE001
        credit = -1
    need = hit = -1
    if pf_t == 0 and len(sched.waiting):
        head = next((r for r in sched.waiting if getattr(r, "_hermes_hold_t0", None) is None), None)
        if head is not None:
            rid, t, n0, h0 = st["head"]
            if rid == head.request_id and now - t < 1.0:
                need, hit = n0, h0
            else:
                try:
                    hit = sc.expected_hit(sched, head)
                    bs = max(1, int(getattr(sched, "block_size", 0) or sched.cache_config.block_size))
                    need = max(0, sc._need_blocks(sched, head) - hit // bs)
                except Exception:  # noqa: BLE001
                    need = hit = -1
                st["head"] = (head.request_id, now, need, hit)
    return ",%d,%d,%d,%d,%d,%d,%d" % (free, held, len(part), pf_out, credit, need, hit)


def _patch_request_trace(Scheduler) -> None:
    """HERMES_STEP_TRACE=2: one `[hermes] req {json}` line per finished request: arrival (epoch), first scheduled /
    first token / finish (monotonic, same clock as the step lines), prompt and output tokens, prefix-cache hit at the
    first schedule (local GPU, external = host tier), preemptions."""
    import json
    import sys
    import time
    orig_sched = Scheduler.schedule
    orig_free = Scheduler._free_request
    orig_upd = Scheduler.update_from_output

    def schedule(self, *a, **k):
        out = orig_sched(self, *a, **k)
        try:
            now = time.monotonic()
            for nr in out.scheduled_new_reqs:
                r = self.requests.get(nr.req_id)
                if r is None or getattr(r, "_h_s0", None) is not None:
                    continue
                r._h_s0 = now
                ps = getattr(r, "prefill_stats", None)
                r._h_hit = (int(getattr(ps, "num_local_cached_tokens", -1)), int(getattr(ps, "num_external_cached_tokens",
                                                                                         -1))) if ps else (-1, -1)
        except Exception:  # noqa: BLE001
            pass
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        res = orig_upd(self, scheduler_output, model_runner_output)
        try:
            now = time.monotonic()
            for rid in scheduler_output.num_scheduled_tokens:
                r = self.requests.get(rid)
                if r is not None and r.num_output_tokens > 0 and getattr(r, "_h_ft", None) is None:
                    r._h_ft = now
        except Exception:  # noqa: BLE001
            pass
        return res

    def _free_request(self, request, *a, **k):
        try:
            now = time.monotonic()
            hit = getattr(request, "_h_hit", (-1, -1))
            rec = {"id": request.request_id, "arrival": round(float(request.arrival_time), 4),
                   "s0": getattr(request, "_h_s0", None), "ft": getattr(request, "_h_ft", None) or now, "end": now,
                   "prompt": request.num_prompt_tokens, "out": request.num_output_tokens, "hit_gpu": hit[0],
                   "hit_host": hit[1], "preempt": request.num_preemptions,
                   "max_tokens": getattr(getattr(request, "sampling_params", None), "max_tokens", None)}
            print("[hermes] req " + json.dumps(rec), file=sys.stderr)
        except Exception:  # noqa: BLE001
            pass
        return orig_free(self, request, *a, **k)

    update_from_output._hermes_mem = getattr(orig_upd, "_hermes_mem", False)
    Scheduler.schedule = schedule
    Scheduler._free_request = _free_request
    Scheduler.update_from_output = update_from_output


def _patch_step_trace() -> None:
    """Per engine step (read-only): one stderr line `[hermes] step t,dt,pf_tok,pf_req,dec_tok,dec_req,run,wait` with
    t = monotonic end of the step's output processing, dt = time since the previous step's output was processed.
    NOTE: the engine thread launches step k+1 before it waits for step k, so dt of step k contains the launch of
    step k+1 (hermes.engine.sched_prof; benchmarks/analysis/critical_path.py re-attributes it). Then: prefill tokens /
    requests (scheduled > 1 token or still in the prompt), decode tokens /
    requests, running and waiting queue lengths. benchmarks/evaluation/steptrace.py splits the run's wall time into
    prefill-only / mixed / decode-only steps and gaps, and the token rates of each."""
    try:
        import sys
        import time
        from vllm.v1.core.sched.scheduler import Scheduler
        if getattr(Scheduler.update_from_output, "_hermes_step", False):
            return
        st = {"t": None, "head": (None, 0.0, -1, -1)}
        ext = os.environ.get("HERMES_STEP_TRACE") == "2"
        if ext and int(os.environ.get("HERMES_SCHED_PROF", "0") or 0) > 0:
            from hermes.engine import sched_prof
            st["take"] = sched_prof.take          # None until the timers are installed (end of register())
        if ext:
            _patch_request_trace(Scheduler)      # wraps update_from_output first: the step line wraps that wrapper
        orig = Scheduler.update_from_output

        def update_from_output(self, scheduler_output, model_runner_output):
            res = orig(self, scheduler_output, model_runner_output)
            if st.get("off"):
                return res
            try:
                now = time.monotonic()
                pf_t = pf_r = dc_t = dc_r = 0
                for rid, n in scheduler_output.num_scheduled_tokens.items():
                    r = self.requests.get(rid)
                    if n > 1 or (r is not None and r.num_output_tokens == 0):
                        pf_t += n
                        pf_r += 1
                    else:
                        dc_t += n
                        dc_r += 1
                dt = 0.0 if st["t"] is None else now - st["t"]
                st["t"] = now
                tail = ""
                if ext:
                    tail = _step_trace_ext(self, scheduler_output, now, pf_t, st)
                    mt = st["take"]() if st.get("take") else None
                    if mt is not None:
                        # main-thread split of this dt (HERMES_SCHED_PROF): schedule + launch of the NEXT step, then
                        # the wait for THIS step's output (~0 = this step's end was not observed)
                        tail += ",%.4f,%.4f,%.4f" % mt
                print("[hermes] step %.4f,%.4f,%d,%d,%d,%d,%d,%d%s" % (now, dt, pf_t, pf_r, dc_t, dc_r, len(self.running),
                                                                      len(self.waiting), tail), file=sys.stderr)
            except Exception as e:  # noqa: BLE001
                st["off"] = True
                _log("plugin: step trace error, trace stopped (%s: %s)", type(e).__name__, e)
            return res
        update_from_output._hermes_step = True
        update_from_output._hermes_mem = getattr(orig, "_hermes_mem", False)
        Scheduler.update_from_output = update_from_output
        _log("plugin: step trace installed")
    except Exception as e:  # noqa: BLE001
        _log("plugin: step trace not installed (%s: %s)", type(e).__name__, e)


def _patch_gdn_tune_t(T: int) -> None:
    """Autotune vLLM's GDN prefill Triton kernels (FLA chunk_gated_delta_rule chain) at the real prefill chunk length.
    vLLM v0.34 warms them up once with T = 64 (one chunk) and the autotune keys are (H, K, V, BT) without T, so the
    configs picked for a single chunk are reused for 7616-token chunks; chunk_fwd_h runs sequentially over T/64 chunks
    with only H x V/BV CTAs, where a different BV / num_warps can win (vLLM #66223/#62909, AMD evidence;
    docs/research/qps_deepdive4/per_token_prefill.md #1). Implementation: the warmup method's source with
    `T = FLA_CHUNK_SIZE` replaced by T. Same kernels and math; only launch configs (and so summation order for split
    reductions) can change. Fails safe: any mismatch leaves vLLM's warmup untouched."""
    try:
        import inspect
        import textwrap
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as m
        cls = next(c for c in vars(m).values() if isinstance(c, type) and "_warmup_prefill_kernels" in vars(c))
        src = textwrap.dedent(inspect.getsource(cls._warmup_prefill_kernels))
        if src.count("T = FLA_CHUNK_SIZE") != 1:
            _log("plugin: gdn tune-T not applied (warmup source changed)")
            return
        src = src.replace("T = FLA_CHUNK_SIZE", "T = %d" % int(T))
        ns = {}
        exec(compile(src, "<hermes gdn warmup T=%d>" % T, "exec"), m.__dict__, ns)
        cls._warmup_prefill_kernels = ns["_warmup_prefill_kernels"]
        _log("plugin: GDN prefill kernels autotuned at T=%d (%s)", T, cls.__name__)
    except Exception as e:  # noqa: BLE001
        _log("plugin: gdn tune-T not applied (%s: %s)", type(e).__name__, e)


def _patch_gdn_flashinfer_sm80() -> None:
    """GDN (Gated DeltaNet) prefill on FlashInfer's fused SM80 kernel (chunk_gated_delta_rule_sm80, CuTe DSL, tuned on
    CC 8.0, fp32 state) instead of vLLM's 6-kernel FLA Triton chain. vLLM v0.34 only picks FlashInfer on SM90/SM10x/
    SM12x; FlashInfer itself dispatches CC 8.x to the SM80 kernel. Same algorithm (summation order differs). Track B
    action 2 (docs/research/qps_deepdive3/B_sm80_kernels.md). Applies only on CC 8.x with head_k_dim 128."""
    try:
        import torch
        from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as m
        orig = m._resolve_gdn_prefill_backend
        if getattr(orig, "_hermes", False):
            return

        def resolve(vllm_config):
            backend, active = orig(vllm_config)
            try:
                hk = getattr(vllm_config.model_config.hf_text_config, "linear_key_head_dim", None)
                cc = torch.cuda.get_device_capability()
                if active == "triton" and backend in ("auto", "flashinfer") and cc[0] == 8 and hk == 128:
                    _log("plugin: GDN prefill -> FlashInfer SM80 fused kernel (cc %d.%d)", *cc)
                    return backend, "flashinfer"
            except Exception as e:  # noqa: BLE001
                _log("plugin: GDN SM80 check failed (%s), keeping %s", e, active)
            return backend, active
        resolve._hermes = True
        m._resolve_gdn_prefill_backend = resolve
    except Exception as e:  # noqa: BLE001
        _log("plugin: GDN FlashInfer SM80 patch not installed (%s: %s)", type(e).__name__, e)


class _PinnedRing:
    """Ring of pinned staging buffers. A slot is reused only after the H2D copy that read it completed,
    so the CPU never overwrites a buffer an in-flight copy is still reading (async scheduling safe)."""

    def __init__(self, hidden: int, dtype, slots: int = 4, init_tokens: int = 8192):
        import torch
        self.torch, self.hidden, self.dtype = torch, hidden, dtype
        self.bufs = [torch.empty(init_tokens, hidden, dtype=dtype, pin_memory=True) for _ in range(slots)]
        self.events = [None] * slots
        self.i = 0

    def get(self, n: int):
        torch = self.torch
        i = self.i
        self.i = (self.i + 1) % len(self.bufs)
        if self.events[i] is not None:
            self.events[i].synchronize()
        if self.bufs[i].shape[0] < n:
            self.bufs[i] = torch.empty(max(n, 2 * self.bufs[i].shape[0]), self.hidden, dtype=self.dtype, pin_memory=True)
        return i, self.bufs[i][:n]

    def mark(self, i: int):
        ev = self.torch.cuda.Event()
        ev.record()
        self.events[i] = ev


# vLLM 0.34 resolves Qwen3.5 to a platform-specific implementation (vllm/models/qwen3_5/nvidia/model.py) on
# CUDA; the generic one stays for other platforms. Patch every implementation that exists.
QWEN35_IMPLS = ("vllm.models.qwen3_5.nvidia.model", "vllm.model_executor.models.qwen3_5")


QWEN35_MTP_IMPLS = ("vllm.models.qwen3_5.nvidia.mtp",)
_HOST_EMBED: dict = {}      # "cpu": the pinned host table (set by the target's load_weights hook), "so": MTP gatherer


def _patch_embed_on_cpu(mode: str) -> None:
    import importlib

    for modname in QWEN35_IMPLS:
        try:
            mod = importlib.import_module(modname)
        except Exception as e:  # pragma: no cover - depends on the vLLM build
            _log("skip %s (%s)", modname, type(e).__name__)
            continue
        _patch_embed_class(mod.Qwen3_5ForConditionalGeneration, mode)
    if mode == "copy":
        _patch_mtp_embed_on_cpu()


def _patch_mtp_embed_on_cpu() -> None:
    """Native MTP head (speculative_config method mtp) with the embedding table in host memory. vLLM lets the draft
    model share the TARGET's embed_tokens module (maybe_share_target_embed), whose GPU storage the load hook below
    releases; so the draft's lookups read the same pinned host table (same BF16 rows: exact). A host gather cannot
    be recorded in a CUDA graph, so the draft model's own graphs are off (it is one decoder layer; the target model's
    graphs are unchanged: its embeddings are computed outside the graph already). No effect without a speculator."""
    import importlib

    import torch

    for modname in QWEN35_MTP_IMPLS:
        try:
            cls = importlib.import_module(modname).Qwen3_5MultiTokenPredictor
        except Exception as e:  # pragma: no cover - depends on the vLLM build
            _log("skip %s (%s)", modname, type(e).__name__)
            continue
        orig = cls.embed_input_ids

        def embed_input_ids(self, input_ids, _orig=orig):
            cpu = _HOST_EMBED.get("cpu")
            if cpu is None or self.embed_tokens.weight.shape[0] != 0:
                return _orig(self, input_ids)
            shape = tuple(input_ids.shape)
            ids = input_ids.reshape(-1)
            so = _HOST_EMBED.get("so")
            if so is None and "so" not in _HOST_EMBED and os.environ.get("HERMES_EMB_SO", "0") == "1":
                try:
                    from hermes.engine import emb_so
                    # its own slots: target and draft lookups of two steps in flight never wait for each other
                    so = _HOST_EMBED["so"] = emb_so.Gatherer(cpu, slots=8)
                    _log("plugin: MTP draft embeddings from the host table, EMB-SO stream-ordered gather active")
                except Exception as e:  # noqa: BLE001
                    _HOST_EMBED["so"] = None
                    _log("plugin: MTP draft embeddings from the host table, synchronous gather (%s: %s)",
                         type(e).__name__, e)
            if so is not None:
                try:
                    return so(ids).view(*shape, cpu.shape[1])
                except Exception as e:  # noqa: BLE001
                    if torch.cuda.is_current_stream_capturing():
                        raise
                    _HOST_EMBED["so"] = None        # zero-error rule: same rows through the synchronous gather
                    _HOST_EMBED["so_failed"] = so
                    try:
                        so.drain()
                        torch.cuda.current_stream().synchronize()
                    except Exception as e2:  # noqa: BLE001
                        _log("plugin: MTP EMB-SO drain after failure: %s: %s", type(e2).__name__, e2)
                    _log("plugin: MTP EMB-SO disabled after a runtime error, synchronous gather from now on (%s: %s)",
                         type(e).__name__, e)
            rows = torch.index_select(cpu, 0, ids.to("cpu").long())
            return rows.to(input_ids.device).view(*shape, cpu.shape[1])

        cls.embed_input_ids = embed_input_ids
        _log("plugin: embed_on_cpu=copy patch installed on %s.%s", cls.__module__, cls.__name__)
    try:
        from vllm.config.compilation import CUDAGraphMode
        from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator as spec
    except Exception as e:  # pragma: no cover - depends on the vLLM build
        _log("skip draft-graph patch (%s)", type(e).__name__)
        return
    orig_init = spec.init_cudagraph_manager

    def init_cudagraph_manager(self, cudagraph_mode):
        if cudagraph_mode != CUDAGraphMode.NONE:    # installed only with HERMES_EMBED_ON_CPU=copy
            _log("plugin: draft model CUDA graphs off (%s -> NONE): its embeddings are gathered from host memory",
                 cudagraph_mode.name)
            cudagraph_mode = CUDAGraphMode.NONE
        return orig_init(self, cudagraph_mode)

    spec.init_cudagraph_manager = init_cudagraph_manager


def _patch_embed_class(cls, mode: str) -> None:
    import torch

    orig_load = cls.load_weights
    orig_embed = cls.embed_input_ids

    def load_weights(self, weights):
        loaded = orig_load(self, weights)
        emb = self.language_model.model.embed_tokens
        w = emb.weight
        _log("load_weights hook: embed_tokens %s on %s", tuple(w.shape), w.device)
        if w.device.type != "cuda":
            return loaded
        cpu = torch.empty(w.shape, dtype=w.dtype, pin_memory=True)
        cpu.copy_(w.detach())
        self._hermes_embed_cpu = cpu
        if mode == "copy":
            _HOST_EMBED["cpu"] = cpu
        if mode == "uva":
            from vllm.utils.torch_utils import get_accelerator_view_from_cpu_tensor
            w.data = get_accelerator_view_from_cpu_tensor(cpu)
        else:
            # Keep a parameter object (some code paths introspect it) but release its GPU storage.
            w.data = torch.empty((0, w.shape[1]), dtype=w.dtype, device=w.device)
            if os.environ.get("HERMES_EMB_SO", "0") == "1":
                # EMB-SO: stream-ordered gather (no CPU wait before the graph replay); exact, same rows
                try:
                    from hermes.engine import emb_so
                    self._hermes_emb_so = emb_so.Gatherer(cpu)
                    _log("plugin: EMB-SO stream-ordered embedding gather active (%d pool threads)",
                         emb_so.lib()._hermes_threads)
                except Exception as e:  # noqa: BLE001
                    _log("plugin: EMB-SO NOT active, synchronous gather kept (%s: %s)", type(e).__name__, e)
            if getattr(self, "_hermes_emb_so", None) is None:
                self._hermes_ring = _PinnedRing(w.shape[1], w.dtype)
        torch.cuda.empty_cache()
        _log("embed_tokens moved to pinned host memory (%.2f GiB, mode=%s)",
                       cpu.numel() * cpu.element_size() / 2**30, mode)
        return loaded

    def embed_input_ids(self, input_ids, multimodal_embeddings=None, *, is_multimodal=None):
        cpu = getattr(self, "_hermes_embed_cpu", None)
        if cpu is None or mode == "uva" or (multimodal_embeddings is not None and len(multimodal_embeddings) > 0):
            return orig_embed(self, input_ids, multimodal_embeddings, is_multimodal=is_multimodal)
        so = getattr(self, "_hermes_emb_so", None)
        if so is not None:
            try:
                return so(input_ids)
            except Exception as e:  # noqa: BLE001
                if torch.cuda.is_current_stream_capturing():
                    raise    # unchanged under capture (never reached: copy mode embeds outside the graph, see launch)
                # Zero-error rule: EMB-SO never fails a step. Let the work it already queued finish (its host
                # functions write into its pinned buffers; keep the object alive too), then serve this step and the
                # rest of the process with the synchronous gather below (same rows).
                self._hermes_emb_so = None
                self._hermes_emb_so_failed = so
                try:
                    so.drain()
                    torch.cuda.current_stream().synchronize()
                except Exception as e2:  # noqa: BLE001
                    _log("plugin: EMB-SO drain after failure: %s: %s", type(e2).__name__, e2)
                _log("plugin: EMB-SO disabled after a runtime error, synchronous gather from now on (%s: %s)",
                     type(e).__name__, e)
        n = input_ids.shape[0]
        ids = input_ids.to("cpu", non_blocking=False).long()  # D2H + implicit stream sync
        ring = getattr(self, "_hermes_ring", None)
        if ring is None:
            # EMB-SO was active (no pinned ring allocated): pageable staging, synchronous H2D (exact, slower)
            return torch.index_select(cpu, 0, ids).to(input_ids.device)
        slot, stage = ring.get(n)
        torch.index_select(cpu, 0, ids, out=stage)
        out = torch.empty((n, cpu.shape[1]), dtype=cpu.dtype, device=input_ids.device)
        out.copy_(stage, non_blocking=True)
        ring.mark(slot)
        return out

    cls.load_weights = load_weights
    cls.embed_input_ids = embed_input_ids
    _log("plugin: embed_on_cpu=%s patch installed on %s.%s", mode, cls.__module__, cls.__name__)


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

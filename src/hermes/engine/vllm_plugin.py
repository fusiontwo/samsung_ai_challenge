"""Register HERMES patches with vLLM before it constructs the engine.

Install hooks in order so diagnostics wrap the intended runtime patches and
attention hooks see the right backend. The launcher supplies the feature flags.
"""
from __future__ import annotations

import os
import sys


_REGISTERED = False


def _log(msg: str, *args) -> None:
    # vLLM reconfigures logging after plugins load (existing loggers may be disabled): write to stderr directly.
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
        from hermes.engine.trace import install_memory_trace
        install_memory_trace(float(os.environ["HERMES_MEM_TRACE_S"]), _log)
    if os.environ.get("HERMES_STEP_TRACE", "0") in ("1", "2"):
        from hermes.engine.trace import install_step_trace
        install_step_trace(_log)
    if os.environ.get("HERMES_STREAM_TRACE") == "1":
        from hermes.engine.trace import install_stream_trace
        install_stream_trace(_log)
    if int(os.environ.get("HERMES_STEP_PROF", "0") or 0) > 0:
        # kernel-level observation of real steps (diagnostic runs only; refused by the launcher in release configs)
        from hermes.engine import step_prof
        step_prof.install(_log)
    if os.environ.get("HERMES_JIT_PREWARM") == "1":
        _patch_jit_prewarm_exit()
    if os.environ.get("HERMES_KV_K_SCALES"):
        from hermes.engine.kv_precision import install_k_scales
        install_k_scales(os.environ["HERMES_KV_K_SCALES"], _log)
    if os.environ.get("HERMES_KV_FAKEQUANT"):
        from hermes.engine.kv_precision import install_fakequant
        install_fakequant(os.environ["HERMES_KV_FAKEQUANT"], _log)
    mode = os.environ.get("HERMES_EMBED_ON_CPU", "0").lower()
    if mode in ("1", "copy", "uva"):
        from hermes.engine import host_embeddings
        host_embeddings.install("copy" if mode == "1" else mode, _log)
    if os.environ.get("HERMES_GDN_BV8", "0") == "1":
        from hermes.engine import gdn_bv8
        gdn_bv8.install(log=_log)
    if os.environ.get("HERMES_FE_TOK", "0") == "1":
        # FE-TOK: exact parallel tokenization of long prompts in the API server (src/hermes/engine/fe_tok.py)
        try:
            from hermes.engine import fe_tok
            fe_tok.install(log=_log)
        except Exception as e:  # noqa: BLE001
            _log("plugin: fe_tok NOT installed (%s: %s)", type(e).__name__, e)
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
        sched_prof.install(_log)
    if os.environ.get("HERMES_NVTX") == "1":
        from hermes.engine import nvtx_profile
        nvtx_profile.install(_log)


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

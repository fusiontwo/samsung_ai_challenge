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

# The plugin's patches live in modules by responsibility; register() below decides which are installed. Every
# name stays importable from here (tests and tools import hermes.engine.vllm_plugin).
from hermes.engine.gdn_patches import _patch_gdn_flashinfer_sm80, _patch_gdn_tune_t  # noqa: F401
from hermes.engine.host_embeddings import (_HOST_EMBED, _patch_embed_class, _patch_embed_on_cpu,  # noqa: F401
                                           _patch_mtp_embed_on_cpu, _PinnedRing, QWEN35_IMPLS,
                                           QWEN35_MTP_IMPLS)
from hermes.engine.kv_precision import (apply_k_scales, fakequant, _FQ_MAX, _fq_maxstats, _FQ_STATS,  # noqa: F401
                                        _fq_stats, parse_k_scales, _patch_kv_fakequant,
                                        _patch_kv_k_scales)
from hermes.engine.memory_patches import (_enable_expandable_segments, _patch_device_cap_torch_limit,  # noqa: F401
                                          _patch_hostkv_private)
from hermes.engine.plugin_log import _log  # noqa: F401
from hermes.engine.prewarm_exit import _patch_jit_prewarm_exit  # noqa: F401
from hermes.engine.trace import (_patch_mem_trace, _patch_request_trace, _patch_step_trace,  # noqa: F401
                                 _patch_stream_trace, _step_trace_ext)

logger = logging.getLogger("hermes")
_REGISTERED = False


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
    if os.environ.get("HERMES_FE_TOK", "0") == "1":
        # FE-TOK: exact parallel tokenization of long prompts in the API server (src/hermes/engine/fe_tok.py)
        try:
            from hermes.engine import fe_tok
            fe_tok.install(log=_log)
        except Exception as e:  # noqa: BLE001
            _log("plugin: fe_tok NOT installed (%s: %s)", type(e).__name__, e)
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

# HERMES component map (golden v1.3.5)

This document lists every module under `src/hermes/` and `src/hermes/csrc/`. For each one it gives:

- what the module does;
- its public entry points;
- the flag that activates it, and whether that flag is on in golden;
- the process where it acts;
- the vLLM attributes it replaces;
- the tests that cover it.

Conventions follow `ARCHITECTURE.md` section 0. Golden flag states come from `docs/architecture/feature_flags.json`.
The patch order is pinned by `tests/characterization/fixtures/plugin_inventory.json`. Test files were found with
`grep` over `tests/`.

## Column key

- **Golden**:
  - **on**: active in golden.
  - **inert**: installed, but no golden object uses it.
  - **const**: imported in golden only for constants or helpers.
  - **off**: the gate is false in golden.
- **Process**:
  - **L**: the launcher (before `execvpe`), plus the prewarm child launcher.
  - **API**: the vLLM API server process.
  - **EC**: the EngineCore process, which also hosts the Worker and GPUModelRunner; executor `uni`.
  - **both**: installed in API and EC.
- **Tests**: `characterization/*` means the module appears only through the characterisation harnesses. The
  harnesses pin the install trace or the launcher output; they do not exercise the module's logic.

## 1. Launcher (`src/hermes/server/`), process L, no vLLM import

| Module | Responsibility | Entry points | Flag / config key (golden) | Golden | Tests |
|---|---|---|---|---|---|
| `launch.py` | CLI. Sequence: config → compliance → JIT prewarm → memory and host KV plans → argv/env → `os.execvpe`. Re-exports every name of the five modules below (`:19-29`). | `main:32`, `python -m hermes.server.launch` | `HERMES_CONFIG`, `--config`, `--dry-run` | on | `characterization/launcher_snapshot.py`, `compliance/test_configs.py`, `unit/test_launch_config_merge.py`, `unit/test_jit_prewarm.py`, `unit/test_slo_controller.py` (`host_kv_plan` / `build_argv`), `unit/test_ready_reserve.py` |
| `config.py` | YAML load with `extends` merge | `load_config:10`, `_deep_merge:18` | `extends` (unused in golden) | on | via `launch` (`unit/test_launch_config_merge.py`) |
| `compliance.py` | Refuses forbidden engine options; exit 2 | `check_compliance:50`, `check_speculative:26`, `FORBIDDEN_ALWAYS:6`, `SPEC_METHODS_ALLOWED:17`, `FORBIDDEN_PRODUCTION:44` | always | on | via `launch` (`compliance/test_configs.py`) |
| `engine_args.py` | `vllm serve` argv; `HERMES_*` environment | `build_argv:9`, `feature_env:37` | `vllm_args`, `hermes.*`, `hermes.env` | on | via `launch` (`characterization/launcher_snapshot.py`, `characterization/feature_flags.py`) |
| `resources.py` | GPU memory plan (24 GiB cap) and host KV tier size; NVML/cgroup/meminfo reads | `memory_plan:12`, `host_kv_plan:88`, `host_memory_bytes:63`, `device_used_before_us:128`, `nvml_total_bytes:114` | `memory_cap_gib 24`, `memory_margin_gib 1.7`, `count_driver_reserved`, `host_kv_gib 32` | on | via `launch` (snapshots run with stubbed torch/NVML/cgroup) |
| `prewarm.py` | JIT prewarm: profile pass (on), serve pass (`full` mode, off) | `_jit_prewarm:43`, `_jit_prewarm_marker:25`, `_jit_caches_empty:15`, `_jit_prewarm_serve:124` | `jit_prewarm: true`, `jit_prewarm_mode` default `profile` | on (`_jit_prewarm_serve` off) | `unit/test_jit_prewarm.py` |

## 2. vLLM plugin and engine patches (`src/hermes/engine/`)

`vllm_plugin.register` is the entry point `vllm.general_plugins: hermes` (`pyproject.toml:12-13`). It runs once per
process (`_REGISTERED:52`) and installs the modules below according to environment flags. The import of `vllm_plugin`
re-exports the private helpers that moved out of it, so names like `vllm_plugin._patch_embed_class` keep working.

| Module | Responsibility | Entry points | Flag (golden) | Golden | Process | Patches in vLLM | Tests |
|---|---|---|---|---|---|---|---|
| `vllm_plugin.py` | Feature-flagged install of every patch, in a fixed order (`ARCHITECTURE.md` 3.4) | `register:55` | entry point | on | both | none itself | `characterization/plugin_inventory.py`, `correctness/test_emb_so.py`, `correctness/test_k_scales.py`, `unit/test_image_overlay.py`, `unit/test_step_trace.py` |
| `plugin_log.py` | `[hermes] (pid N)` stderr logger | `_log:8` | none | on | both | none | `characterization/*` |
| `memory_patches.py` | Allocator expandable segments; host KV private pinned tensor; device cap guard | `_enable_expandable_segments:11`, `_patch_hostkv_private:81`, `_patch_device_cap_torch_limit:29` | `HERMES_EXPANDABLE_SEGMENTS=1`, `HERMES_HOSTKV_PRIVATE=1`, `HERMES_DEVICE_CAP_GIB` unset | on / on / off | EC (allocations) | allocator settings via `torch._C._accelerator_setAllocatorSettings`; `CPUOffloadingSpec._uses_shared_region`; (off) `Worker.extend_kv_cache` | `characterization/*` |
| `prewarm_exit.py` | Prewarm child: exit after memory profiling, write marker, kill process group | `_patch_jit_prewarm_exit:11` | `HERMES_JIT_PREWARM=1` (prewarm child only) | on in the prewarm child | EC | `Worker.determine_available_memory` | `characterization/*` (trace `production_prewarm_child`) |
| `host_embeddings.py` | EMBED-CPU: embedding table in pinned host memory; gathers outside CUDA graphs; EMB-SO dispatch and fallback | `_patch_embed_on_cpu:48`, `_patch_embed_class:135`, `_patch_mtp_embed_on_cpu:62`, `_PinnedRing:12` | `HERMES_EMBED_ON_CPU=copy` | on (MTP parts inert) | EC | `Qwen3_5ForConditionalGeneration.load_weights`, `.embed_input_ids` (nvidia and generic modules); `Qwen3_5MultiTokenPredictor.embed_input_ids`; `TargetDependentARSpeculator.init_cudagraph_manager` | `correctness/test_emb_so.py`, `unit/test_feature_check.py` |
| `emb_so.py` | EMB-SO: stream-ordered host gather (CUDA host function + pinned staging + event fence); loads or builds `libembso.so` | `Gatherer:88`, `lib:46`, `build:39`, `gather_sync:74` | `HERMES_EMB_SO=1` | on | EC | none (called by `host_embeddings`) | `correctness/test_emb_so.py` |
| `fe_tok.py` | FE-TOK: exact parallel tokenization of prompts of 65536+ characters | `install:165`, `fast_tokenize:135`, `supported:57`, `split_points:104`, `encode_ids:118` | `HERMES_FE_TOK=1` | on | API | `BaseRenderer._tokenize_prompt` | `unit/test_fe_tok.py`, `fuzz/fe_tok_fuzz.py` |
| `api_flush.py` | API-FLUSH: yield before a batch that carries a request's first token | `install:54`, `needs_flush:29` | `HERMES_API_FLUSH=1` | on | API | `AsyncMPClient.get_output_async` | `unit/test_api_flush.py` |
| `gdn_bv8.py` | GDN-BV8: source-level backport (BV 32 → 8, SM80, fp32 state) of the packed GDN decode | `install:46`, `patched_source:37` | `HERMES_GDN_BV8=1` | installed; kernel not reached with n-gram (`ARCHITECTURE.md` stage 10) [inferred] | EC | `fused_recurrent_gated_delta_rule_packed_decode` redefined by `exec`; every module reference rebound (no attribute patch event) | `correctness/test_gdn_bv8.py` |
| `pth_seg_patch.py` | I-14 attention: SEG-FA2 prefill rows over int8 per-token-head KV; split-KV / multi-query / ragged decode; LL-DCE rows; online check; kernel warm-up hook | `install:83` (inner `impl_init:177`, `forward:227`, `_split_forward:394`, `_spec_decode:331`, `_ragged_decode:353`, `qwen_triton_warmup:485`), `spec_pseudo_rows:66`, `ragged_rows:78` | `HERMES_PTH_SEG=1`, `HERMES_PTH_DEC=1`, `_SPEC=2`, `_RAGGED=1`, `HERMES_KERNEL_WARM=1` | on | EC | `TritonAttentionMetadataBuilder.reorder_batch_threshold`, `.__init__`, `.build`; `TritonAttentionImpl.__init__`, `.forward`; `kernel_warmup.qwen_triton_warmup` | `correctness/test_pth_decode.py`, `unit/test_ragged_rows.py`, `unit/test_spec_pseudo_rows.py`, `correctness/test_pth_seg.py` |
| `kernel_warm.py` | Start-up compile of the GDN norm variants, SEG-FA2 and PthDecode shapes; agreement of SEG-FA2 against stock `unified_attention` | `run:101`, `_attention:56`, `_gdn_norm:17`, `_kv:35` | `HERMES_KERNEL_WARM=1` | on | EC | none (called from the `pth_seg_patch` wrapper) | `correctness/test_kernel_warm.py` |
| `last_layer_dce.py` | LL-DCE state, prompt-logprob guard, FlashInfer-path wrapper | `install:46`, `STATE:27`, `PLP_REQS:29`, `disable:38`, `active:34` | `HERMES_PTH_LLDCE=1` (sets `STATE["enabled"]`); `HERMES_LLDCE=0` | on (guard); FlashInfer wrapper inert | EC | `PromptLogprobsWorker.add_request`, `.remove_request`; `FlashInferImpl.__init__`, `.forward` (inert under TRITON_ATTN) | `correctness/test_last_layer_dce.py` |
| `seg_fa2_patch.py` | SEG-FA2 on the FP8 FlashInfer path; also the source of the `SEG_TOKENS`, `Q_CHUNK` and `MAX_CHUNK` constants used by I-14 | `install:55`, `scratch_bytes:36`, constants `:19-32` | `HERMES_SEG_FA2=0` | const | EC | (off) `flashinfer.BatchPrefillWithPagedKVCacheWrapper` replaced (`:391`) | `correctness/test_seg_fa2_patch.py`, `correctness/test_last_layer_dce.py`, `correctness/test_spa.py` |
| `final_layer_rows.py` | Last layer's o_proj/MLP over sampled rows only | `install:5` | `HERMES_FINAL_LAYER_ROWS` unset | off | EC | `Qwen3_5DecoderLayer.__init__` (per-instance `o_proj.forward`, `mlp.forward`) | `characterization/*` (trace `final_layer_rows`) |
| `mtp_window.py` | MTP-W: native MTP draft head on a window at the end of the prompt, own KV ring | `install:229`, `Windows:41`, `W`/`VOCAB`/`MAX_BLOCKS:35-37` | `HERMES_MTP_W`, `HERMES_MTP_VOCAB` unset (guarded, compliance row 4c) | off | EC | `MTPSpeculator.propose`, `.add_request`, `._run_model`, `.sample_draft`; `GPUModelRunner.get_kv_cache_spec`, `.prepare_inputs` | `unit/test_mtp_window.py`, `correctness/test_mtp_window_attend.py`, `correctness/test_kernel_warm.py`, `compliance/test_configs.py` |
| `kv_compress.py` | K3: decode-time KV block selection (SnapKV-style scores) | `install:645`, `install_triton:671`, `_install_model_state:568` | `HERMES_KVC=0` | off | EC | `FlashInferMetadataBuilder.build`; `TritonAttentionMetadataBuilder.build`; `MambaHybridModelState.add_request`, `.prepare_attn` | `correctness/test_kv_compress.py` |
| `kvx.py` | KVX: exact CPU attention over the released K3 blocks | `install:222` | `HERMES_KVX=0` | off | EC | `FlashInferImpl.forward`; `BatchDecodeWithPagedKVCacheWrapper`; `MambaHybridModelState.remove_request` | `correctness/test_kvx.py` |
| `kvx_core.py` | ctypes binding of `libkvx.so` | `lib:31` | via KVX | off | EC | none | `correctness/test_kvx.py` |
| `spa_patch.py` | SPA (GRAY): sparse prefill attention on the SEG-FA2 path | `install:97` | `HERMES_SPA=0` (guarded, compliance row 13b/23) | off | EC | `FlashInferImpl.__init__`, `.forward` | `correctness/test_spa.py` |
| `gdn_patches.py` | FlashInfer GDN prefill on SM80; GDN prefill warm-up tune | `_patch_gdn_flashinfer_sm80:35`, `_patch_gdn_tune_t:9` | `HERMES_GDN_FI_SM80=0`, `HERMES_GDN_TUNE_T` unset | off | EC | `qwen_gdn_linear_attn._resolve_gdn_prefill_backend` (module function); `_warmup_prefill_kernels` of the class in `qwen_gdn_linear_attn` that defines it (`:13`, `:21`) | `characterization/*` (`correctness/test_gdn_fi_sm80.py` tests the FlashInfer kernel directly, without a hermes import) |
| `kv_precision.py` | Research: fixed K scales; KV fake-quantisation | `_patch_kv_k_scales:63`, `_patch_kv_fakequant:122` | `HERMES_KV_K_SCALES`, `HERMES_KV_FAKEQUANT` unset (fake-quant guarded `dev_only`) | off | EC | `GPUModelRunner.load_model`; `FlashAttentionImpl.do_kv_cache_update` | `correctness/test_k_scales.py` |
| `trace.py` | Observation: memory, step, request and stream traces | `_patch_mem_trace:11`, `_patch_stream_trace:58`, `_patch_step_trace:249`, `_patch_request_trace:190`, `_step_trace_ext:152` | `HERMES_MEM_TRACE_S`, `HERMES_STEP_TRACE`, `HERMES_STREAM_TRACE` unset | off | EC / API (stream) | `Scheduler.schedule`, `.update_from_output`, `._free_request`; `FastIncrementalDetokenizer.decode_next`; `OutputProcessor.process_outputs`; `RequestOutputCollector.get`, `.get_nowait`; `OpenAIServingCompletion.completion_stream_generator` | `unit/test_step_trace.py` |
| `sched_prof.py` | Observation: engine main-thread timers, optional cProfile of `schedule()` | `install:124`, `install_timers:99` | `HERMES_SCHED_PROF` unset (mode 2 guarded) | off | EC | `UniProcExecutor.execute_model`, `.sample_tokens`; `EngineCore`/`EngineCoreProc._wait_for_output`; `Scheduler.schedule` (outermost) | `unit/test_sched_prof.py` |
| `step_prof.py` | Observation: kernel-level profile of real steps | `install:104` | `HERMES_STEP_PROF` unset (guarded) | off | EC | `GPUModelRunner.execute_model`, `.sample_tokens` | `unit/test_step_prof.py` |

## 3. Scheduler (`src/hermes/scheduler/`), process EC

| Module | Responsibility | Entry points | Flag (golden) | Golden | Patches in vLLM | Tests |
|---|---|---|---|---|---|---|
| `prefix_defer.py` | S3: hold a fresh request behind an in-flight prefill of its shared prefix; set the junction. I-16: pin the hit pages when the hold is released. | `install:169` (`_handle_blocked_waiting_request:176`, `schedule:217`), `find_inflight_owner:60`, `pin_hit:86`, `pin_released:111`, `unpin_due:127` | `HERMES_PREFIX_DEFER=1`, `HERMES_PREFIX_PIN=1` | on | `Scheduler._handle_blocked_waiting_request`; `Scheduler.schedule` (inner wrapper) | `unit/test_prefix_defer.py`, `characterization/decision_trace.py`, `unit/test_ctrl_sim.py`, `unit/test_slo_controller.py` |
| `slo_controller.py` | S6 controller with options S7-S14, I-12, I-13, I-17 to I-19: step budget, decode pacing, EDF, settle, sibling reserve, overcommit (see `SLO_CONTROLLER_DECOMPOSITION.md`) | `install:1233` (`schedule:1247`, `update_from_output:1382`), `plan_step:1053`, `edf_reorder:594`, `install_overcommit:919`, `StepModel:242`, `_State:375` | `HERMES_SLO=1` + `HERMES_SLO_*` | on | `Scheduler.schedule` (outermost); `Scheduler.update_from_output`; per-instance `kv_cache_manager.allocate_slots` (lazy) and `block_pool.get_num_free_blocks` (shadowed per call) | `unit/test_slo_controller.py`, `unit/test_ctrl_sim.py`, `characterization/decision_trace.py` |
| `ready_reserve.py` | S5: budget reserve for ready waiting requests | `install:64` | `HERMES_READY_RESERVE=0`; also skipped when `HERMES_SLO=1` (`vllm_plugin.py:111`) | off | `Scheduler.schedule` | `unit/test_ready_reserve.py` |

## 4. Kernels (`src/hermes/kernels/`), process EC

| Module | Responsibility | Entry points | Used by (golden) | Golden | Tests |
|---|---|---|---|---|---|
| `seg_fa2.py` | Segmented BF16 prefill over a quantised paged KV: gather-dequantise per segment, FA2 varlen call, exact LSE merge, KV packing for short chunks | `SegFA2:144` (`run_one:211`, `_scratch:205`, `_pack_factor:168`), `gather_dequant:69`, `_gather_dequant_kernel:30`, `_merge_kernel:97` | `pth_seg_patch`, `kernel_warm` | on | `correctness/test_pth_seg.py`, `test_seg_fa2_pack.py`, `test_seg_fa2_patch.py`, `test_kernel_warm.py`, `test_fp8util.py`, `test_kv_compress.py`, `test_last_layer_dce.py`, `test_spa.py` |
| `pth_decode.py` | Split-KV decode (FlashDecoding) over int8/FP8 per-token-head KV; multi-query variant for 1+k rows; merge | `PthDecode:258` (`__call__:291`, `mq:316`, `splits:282`), `_pth_decode_split:23`, `_pth_decode_split_mq:138` | `pth_seg_patch`, `kernel_warm` | on | `correctness/test_pth_decode.py`, `test_kernel_warm.py`, `test_mtp_window_attend.py` |
| `fp8util.py` | Bit views of the KV dtypes and in-kernel loads to fp32 (`as_bits:48`, `e4m3_to_f32:15`, `load_f32:36`, `load_f32_masked:43`) | module functions | `seg_fa2`, `pth_decode` | on | `correctness/test_fp8util.py` |
| `spa.py` | SPA block selection kernels | module functions | `spa_patch` | off | `correctness/test_spa.py` |
| `spa_budget.py` | SPA scratch sizing | `spa_scratch_bytes` | `resources.memory_plan` only with `seg_fa2` + `scratch_after_profile` + `spa` | off | none |

## 5. Native libraries (`src/hermes/csrc/`)

`pyproject` ships `csrc/*.cpp` as package data.

| File | Responsibility | Built to | Loaded by | Golden | Process | Tests |
|---|---|---|---|---|---|---|
| `emb_gather.cpp` | EMB-SO host functions: row memcpy from the pinned table into staging, a small thread pool, error counter | `/opt/hermes/lib/libembso.so` (`docker/hermes/Dockerfile:17-18`); otherwise built at run time to `/tmp/libembso.so` (`emb_so.py:52`) | `emb_so.lib:46` (ctypes) | on | EC | `correctness/test_emb_so.py` (`gather_sync`, `Gatherer`) |
| `kvx_cpu_attn.cpp` | KVX exact CPU attention (AVX2/FMA/F16C) | `/opt/hermes/lib/libkvx.so` (`Dockerfile:13-15`) | `kvx_core.lib:31` | off (built into the image anyway) | EC | `correctness/test_kvx.py` |

## 6. Other packages

| Path | Content | Golden |
|---|---|---|
| `src/hermes/memory/budget.py` | Analytic Qwen3.5 memory model (`Qwen35Text:18`, `kv_bytes_per_token:90`, `gdn_state_bytes:94`, `kv_capacity_tokens:102`, `report:113`) | not imported by any `src/` module; used by `benchmarks/analysis/prefill_work.py`, `benchmarks/analysis/w03_bound_audit.py`, `tests/unit/test_budget.py` |
| `src/hermes/__init__.py`, `engine/`, `kernels/`, `memory/`, `scheduler/`, `server/` `__init__.py` | package markers | |

### 6.1 Empty placeholder packages

These are tracked in git and contain only an empty `__init__.py`. Nothing imports them.

- `src/hermes/cache/`
- `src/hermes/controller/`
- `src/hermes/fallback/`
- `src/hermes/profiler/`


### 6.2 Modules not reachable from the production config

These modules are not executed by golden. They are imported only behind a gate that is false in golden.

- **Engine:**
  - `final_layer_rows.py`, `mtp_window.py`, `kv_compress.py`, `kvx.py`, `kvx_core.py`, `spa_patch.py`
  - `gdn_patches.py` (both functions)
  - `kv_precision.py` (both patches, `_patch_kv_k_scales` and `_patch_kv_fakequant`, and their helpers)
  - `trace.py`, `sched_prof.py`, `step_prof.py`
  - `memory_patches._patch_device_cap_torch_limit`
- **Kernels:** `kernels/spa.py`, `kernels/spa_budget.py`.
- **Scheduler:** `scheduler/ready_reserve.py`.
- **Launcher:** `server/prewarm._jit_prewarm_serve`.
- **Memory model:** `memory/budget.py`, which `src/` never imports.
- **Imported, but only for constants:** `engine/seg_fa2_patch.py`. Its `install` is off; `pth_seg_patch.install:87`
  imports `SEG_TOKENS`, `Q_CHUNK` and `MAX_CHUNK` from it.
- **Installed, but with no golden object to act on:**
  - `last_layer_dce`'s FlashInfer wrapper;
  - the generic `Qwen3_5ForConditionalGeneration` patch, the MTP embedding patch and the
    `TargetDependentARSpeculator` patch from `host_embeddings`;
  - GDN-BV8's kernel [inferred, `ARCHITECTURE.md` stage 10].

## 7. Files outside `src/` that are coupled to these modules

| File | Coupling | Kind |
|---|---|---|
| `benchmarks/sim/ctrl_sim.py` | Imports `prefix_defer` and `slo_controller` (`:74-75`) and drives them against a modelled scheduler. `env_option_map:563` parses `slo_controller.py` **source lines** with a regex (`:567`, `NAME = ...os.environ.get("HERMES_...", "...")...`), so a reformatted option line silently drops out of the map. `policy_from_config:576` uses `launch.load_config` / `feature_env`. Installs `prefix_defer` then the SLO controller, "same order as hermes.engine.vllm_plugin" (`:1256`). | simulator, characterisation input |
| `benchmarks/evaluation/feature_check.py` | Log-line contract per flag (`FEATURES:31`, e.g. `GDN-BV8 installed` at `:36`, `slo: installed` at `:73`). It reads the last `[hermes] features {json}` line (`:100-102`) and the echoed SLO values (`:141`). Changing a log string in `src/` breaks it. | release gate |
| `tests/characterization/launcher_snapshot.py`, `fixtures/launcher_snapshots.json` | Runs `launch` with stubbed torch, NVML, cgroup and `execvpe`; pins argv, env, memory plan, host KV plan and prewarm command for simulated hosts | characterisation |
| `tests/characterization/plugin_inventory.py`, `fixtures/plugin_inventory.json` | Runs `vllm_plugin.register` against stub vLLM classes; pins the ordered patch and log trace per config and extra flag sets | characterisation |
| `tests/characterization/decision_trace.py` | Uses `ctrl_sim` to pin the SLO controller and `prefix_defer` decisions on 23 cases | characterisation |
| `tests/characterization/feature_flags.py`, `docs/architecture/feature_flags.json` | Inventory of every `HERMES_*` read in `src/`, with golden values | characterisation, generated doc |
| `tests/characterization/test_characterization.py` | Pytest wrapper of the four harnesses; lists what they do not cover (`:19-26`) | characterisation |
| `scripts/validate_image.sh` | Checks the image: entry point present (`:30`), installed package equal to `src/hermes` by sha256 (`:33-35`), non-root imports of `flashinfer`, the Qwen3.5 module and `vllm_plugin` (`:40-41`), `[hermes] memory plan` logged (`:69`) | release gate |
| `scripts/dev/refactor_equiv.py` | AST equivalence of every definition under `src/hermes` against `golden/v1.3.5` (`--base`, `:334`) | refactor guard |
| `scripts/release/overlay_equivalence_proof.sh`, `scripts/release/image_overlay.py`, `scripts/runpod/{image_overlay_apply,pod_bench,pod_campaign6,startup_probe}.sh` | Run `hermes.server.launch` (several with `--dry-run`) or overlay `src/hermes` onto an image | release / pod tooling |
| `benchmarks/analysis/prefill_work.py`, `benchmarks/analysis/w03_bound_audit.py`, `benchmarks/analysis/ref_line.py` | `memory.budget` (first two); `server.launch` (`ref_line.py`) | analysis |
| `benchmarks/kernels/*` (e.g. `spa_bench.py`, `bubble_bench.py`) | Import kernel modules directly | micro-benchmarks |
| `docker/hermes/Dockerfile`, `docker/hermes/entrypoint.sh` | Install the package, assert the entry point, build both `.so` files, run `python3 -m hermes.server.launch` | image |

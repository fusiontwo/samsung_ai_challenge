# HERMES golden (v1.3.5): architecture of one request

This document describes what the released build does, stage by stage, from container start to the last SSE chunk of
one request. It describes the code as it is. Intentions and future work appear only in the "Risks" field of each
stage.

## 0. Conventions and sources

- **Golden** means git tag `golden/v1.3.5` (commit 35de7ca), which runs `configs/production/submission.yaml`
  (`name: v1.3.5-rc9-flush`). Code references point to branch `hx/clean-1212`. That branch has the same behaviour as
  golden; it only splits `server/launch.py` and `engine/vllm_plugin.py` into modules. A reference has the form
  `src/hermes/<file>:<function>:<line>`, with the line number taken on this branch.
- vLLM references have the form `vllm/<path>:<line>`, inside the vLLM v0.34.0 source tree.
- Every statement was read from code unless it carries one of these labels:
  - **[inferred]**: deduced from code that was read, but not read directly.
  - **[comment]**: taken from a HERMES comment, docstring or config header, such as a measurement or a rationale,
    and not re-verified.
  - **[computed]**: arithmetic on defaults that were read.
- The data comes from these files:
  - Flag states: `docs/architecture/feature_flags.json`.
  - Patch order: `tests/characterization/fixtures/plugin_inventory.json`. The key
    `register.configs["configs/production/submission.yaml"]` gives trace `9b96e0d340d6`, which holds 23 patches and
    13 log lines.
  - argv and environment: `tests/characterization/fixtures/launcher_snapshots.json` → `production.a100_40.exec`
    (simulated A100 40GB host).
- Companion documents:
  - `COMPONENT_MAP.md`: module table.
  - `SLO_CONTROLLER_DECOMPOSITION.md`: controller internals.
  - `OPTIMIZATION_INVENTORY.md`: every optimisation ID.

## 1. Golden at a glance

### 1.1 `vllm serve` argv (snapshot `production.a100_40.exec.argv`)

```
vllm serve /model --served-model-name submission --host 0.0.0.0 --port 8000 --dtype bfloat16
  --language-model-only --enable-prompt-embeds --enable-prefix-caching --kv-cache-dtype int8_per_token_head
  --attention-backend TRITON_ATTN --max-model-len 262144 --max-num-seqs 16
  --compilation-config '{"cudagraph_capture_sizes": [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]}'
  --max-num-batched-tokens 8192 --generation-config vllm --max-logprobs 0 --renderer-num-workers 4
  --cache-aware-admission-window 64 --cache-aware-admission-threshold 0.0
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 1, "prompt_lookup_min": 2, "prompt_lookup_max": 4}'
  --kv-offloading-backend native --kv-offloading-size 32 --gpu-memory-utilization 0.551
```

These three arguments are not in the YAML. The launcher adds them:

- `--kv-offloading-backend native` and `--kv-offloading-size 32` come from the host KV plan
  (`src/hermes/server/engine_args.py:build_argv:11-13`).
- `--gpu-memory-utilization 0.551` comes from the memory plan (`engine_args.py:build_argv:18-19`).

On the simulated 80 GB host the plan gives 0.271 (snapshot `production.a100_80`).

### 1.2 Environment exported by the launcher (`src/hermes/server/engine_args.py:feature_env:37`)

- **Derived from `hermes:` keys:**
  - `HERMES_EMBED_ON_CPU=copy`, `HERMES_PREFIX_DEFER=1`, `HERMES_SLO=1`, `HERMES_HOSTKV_PRIVATE=1`
  - `HERMES_PTH_SEG=1`, `HERMES_PTH_LLDCE=1`, `HERMES_EXPANDABLE_SEGMENTS=1`
  - `HERMES_SEG_FA2=0`, `HERMES_KVC=0`, `HERMES_LLDCE=0`, `HERMES_KVX=0`, `HERMES_SPA=0`, `HERMES_READY_RESERVE=0`,
    `HERMES_GDN_FI_SM80=0`
  - `HERMES_METRICS=1`, `HERMES_CONFIG_NAME=v1.3.5-rc9-flush`, `HERMES_JIT_PREWARM_MODE=profile`
  - `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75`
- **Copied verbatim from `hermes.env`** (`engine_args.py:feature_env:68-69`):
  - SLO controller options (S7 to S14, I-12, I-13, I-16 to I-19)
  - `HERMES_KERNEL_WARM=1`
  - `HERMES_PTH_DEC=1`, with `TILE 64`, `WARPS 4`, `STAGES 2`, `WAVES 8`, `SPEC 2`, `RAGGED 1`
  - `HERMES_PTH_SEG_CHECKS=2`
  - `HERMES_API_FLUSH=1`, `HERMES_FE_TOK=1`, `HERMES_EMB_SO=1`, `HERMES_GDN_BV8=1`
  - `HERMES_SEG_FA2_PACK_ROWS=2048`
- **Offline defaults** (`src/hermes/server/launch.py:main:90-93`): `HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`,
  `VLLM_NO_USAGE_STATS`, `DO_NOT_TRACK` are set to 1.
- **Read by nothing in `src/`:** `HERMES_METRICS`, `HERMES_CONFIG_NAME` and `HERMES_JIT_PREWARM_MODE`. Their
  `reads` lists in feature_flags.json are empty. They only appear in the `[hermes] features` log line that
  `benchmarks/evaluation/feature_check.py` parses.

### 1.3 Optimisation IDs and their state in golden (source: feature_flags.json)

| ID | On in golden | Stage (section 4) | What |
|---|---|---|---|
| HTTP-KEEPALIVE | on | 1 HTTP | uvicorn keep-alive 75 s |
| FE-TOK | on | 2 tokenization | parallel tokenization of one long prompt; 4 renderer workers |
| S3, I-16 | on | 3 admission / 5 prefix cache | in-flight prefix hold + junction checkpoint; junction pin |
| cache-aware-admission | on (window 64, threshold 0.0) | 3 admission | vLLM: deepest cached prefix first |
| S6, S7, S7-A3/S13, S8, S10, S11, S12, S13, S14, I-12, I-13, I-17, I-18, I-19 | on | 3 admission / 4 SLO | SLO controller and its options |
| S5, S9, I-15 | off | (4) | ready reserve, late binding, KV-pressure kappa |
| prefix-cache | on | 5 | vLLM prefix caching incl. GDN state checkpoints |
| I-14 | on | 6 memory / 9 attention | int8_per_token_head KV; SEG-FA2 prefill rows; split-KV decode kernel; kernel warm-up |
| HOST-KV | on (32 GiB) | 6 | vLLM native CPU offload in a private pinned tensor |
| ALLOC-EXPANDABLE | on | 6 | torch allocator expandable segments |
| DEVICE-CAP | off | 6 | torch reservation cap from the 24 GiB rule |
| EMBED-CPU, EMB-SO | on | 7 model runner | BF16 embedding table in pinned host memory; stream-ordered gather |
| LL-DCE | on (`HERMES_PTH_LLDCE=1`) | 9 attention | last layer's prefill attention for the last 2 rows only |
| GDN-BV8 | on (installed; kernel not reached with n-gram, see stage 10) | 10 GDN | packed GDN decode value tile 32 → 8 on SM80 |
| SPEC-NGRAM | on (k = 1) | 11 speculation | vLLM prompt lookup |
| MTP-W | off | 11 | windowed native MTP draft head |
| API-FLUSH | on | 13 output | yield before a batch that carries a request's first token |
| JIT-PREWARM | on (profile mode) | start-up | profiling pass in a fresh container |
| SEG-FA2 (FP8 path), K3, KVX, SPA, GDN-research, KV-precision-research, observation | off | section 6 | |

## 2. Processes

```
container
└─ /opt/hermes/entrypoint.sh (bash)                       docker/hermes/entrypoint.sh
   └─ exec python3 -m hermes.server.launch --config $HERMES_CONFIG        [launcher, no vLLM import]
      │
      ├─ (fresh Triton cache only) prewarm child, own session            src/hermes/server/prewarm.py:_jit_prewarm:57
      │    python3 -m hermes.server.launch  (env HERMES_JIT_PREWARM=1, HERMES_JIT_PREWARM_MARKER=<cache>/.hermes_prewarm_<key>)
      │    └─ os.execvpe vllm serve ...  → API server ─spawns→ EngineCore
      │         EngineCore exits after determine_available_memory and SIGKILLs its process group
      │
      └─ os.execvpe("vllm", argv, env)        src/hermes/server/launch.py:main:105   (same PID)
         │
         ├─ API server process  [inferred: the `vllm serve` CLI process itself]
         │    uvicorn + FastAPI OpenAI routes, AsyncLLM, renderer thread pool (renderer_num_workers=4),
         │    OutputProcessor (detokenizer), AsyncMPClient (ZMQ)
         │    HERMES register(): effective here: FE-TOK, API-FLUSH (+ allocator setting)
         │         │  EngineCoreRequest (ZMQ)                       ▲ EngineCoreOutputs (ZMQ)
         │         ▼                                                │
         └─ EngineCore process (EngineCoreProc). world_size 1 → executor "uni" (vllm/config/parallel.py:1191-1192),
              so the Worker and GPUModelRunner run in this same process
              Scheduler (+ prefix_defer, SLO controller), KVCacheManager + BlockPool,
              OffloadingConnector (host KV tier), GPUModelRunner (CUDA graphs, attention, GDN, sampler, n-gram speculator)
              HERMES register(): effective here: every other patch
```

- **Where vLLM loads the plugin.** `vllm/plugins/__init__.py:load_general_plugins:77` loads entry point
  `vllm.general_plugins: hermes = hermes.engine.vllm_plugin:register` (`pyproject.toml:12-13`). It is called:
  - in the API server from `vllm/engine/arg_utils.py:938` and `:3293`;
  - in the engine core from `vllm/v1/engine/core.py:149`;
  - in the worker from `vllm/v1/worker/worker_base.py:305`. This is the same process as the engine core, and the
    vLLM-global `plugins_loaded` guard (`plugins/__init__.py:83-85`) makes this call a no-op.
- **HERMES's own guard.** `src/hermes/engine/vllm_plugin.py:_REGISTERED:52` and `register:56-59` stop a second run.
- **Every patch is installed in both processes.** `register()` reads the same environment in both. A patch only has
  an effect in the process that uses the patched class (section 3.4 says which).

## 3. Start-up

### 3.1 Entrypoint (`docker/hermes/entrypoint.sh`)

1. Sets `MODEL_PATH=/model`, `SERVED_MODEL_NAME=submission` and `PORT=8000` if unset (line 4).
2. Replaces a `HOME` that is not a writable directory with `/tmp` (line 8). The image audit found that a uid without
   a passwd entry breaks FlashInfer and Qwen3.5 imports [comment line 6-7].
3. Points `XDG_CACHE_HOME`, `VLLM_CACHE_ROOT` and `TRITON_CACHE_DIR` under `/tmp/.cache` (lines 9-10).
4. Runs `exec python3 -m hermes.server.launch --config "${HERMES_CONFIG}"` (line 11).

The image sets `HERMES_CONFIG=/opt/hermes/configs/production/submission.yaml` (`docker/hermes/Dockerfile:25-27`). The
image also contains:

- `/opt/hermes/lib/libembso.so`, used by EMB-SO (`Dockerfile:17-18`);
- `/opt/hermes/lib/libkvx.so`, used by KVX, which is off (`Dockerfile:13-15`).

### 3.2 Launcher (`src/hermes/server/launch.py:main:32`)

The launcher runs in one process and never imports vLLM.

1. **Load the config.** `src/hermes/server/config.py:load_config:10` reads the YAML (`extends` chains are merged by
   `_deep_merge:18`; golden has none).
2. **Compliance guard.** `src/hermes/server/compliance.py:check_compliance:50` runs; any error → exit code 2
   (`launch.py:39-42`). For golden it checks:
   - dtype must be `bfloat16` or `auto` (`:54`);
   - `quantization`, `speculative_model`, `num_speculative_tokens` and `load_format` are forbidden
     (`FORBIDDEN_ALWAYS:6`);
   - `speculative_config` goes through `check_speculative:26`: the method must be in `SPEC_METHODS_ALLOWED:17`
     (ngram passes), and no foreign `model` is allowed;
   - `embed_on_cpu: copy` requires `enable_prompt_embeds` and `language_model_only` (`:66-67`);
   - MTP-W flags require `dev_only` or `gray_ack` (`:71-74`);
   - `cpu_offload_gb` and `enforce_eager` are refused in non-dev configs (`FORBIDDEN_PRODUCTION:44`).
3. **JIT prewarm decision** (`launch.py:45-56`). The prewarm runs when all of these hold:
   - `hermes.jit_prewarm` is true;
   - this is not a `--dry-run`;
   - `HERMES_JIT_PREWARM` is unset;
   - the Triton cache is empty (`src/hermes/server/prewarm.py:_jit_caches_empty:15`), or this build's marker is
     missing (`prewarm.py:_jit_prewarm_marker:25`). The marker key is the sha1 of the config JSON plus the
     installed hermes, vllm and triton versions.

   Mode `profile` (the default of `jit_prewarm_mode`) runs only `_jit_prewarm:43` (section 3.3). Mode `full`, which
   adds a private serving pass (`_jit_prewarm_serve:124`), is not used by golden.
4. **NVML probe.** `src/hermes/server/resources.py:device_used_before_us:128` reads NVML device-used before this
   process creates a CUDA context. It returns 0 when no compute process exists.
5. **Memory plan.** `resources.py:memory_plan:12` runs `torch.cuda.mem_get_info()` (`:20`), which creates a CUDA
   context in the launcher; `os.execvpe` replaces the process and so releases it [comment `:21`].
   - `budget = min(cap - margin, free - margin) - extra - driver_reserved` (`:45`), with cap 24 GiB, margin
     1.7 GiB and `extra = 0` (seg_fa2 is off).
   - `driver_reserved` is NVML total minus CUDA total, because `count_driver_reserved` is true (`:41-44`).
   - `util = clamp(budget / total, 0.05, 0.95) - 0.0005`, rounded to 3 decimals (`:46-52`).
   - On the simulated 40 GB host: free 39.25, total 39.5, reserved 0.5 → budget 21.8 GiB → util 0.551.
6. **Host KV plan.** `resources.py:host_kv_plan:88` computes `size = int(min(32, 0.5 × usable/GiB − 16))` (`:100`,
   `:108`). `usable = min(cgroup limit − usage, MemAvailable)` (`host_memory_bytes:63`). The tier is disabled below
   4 GiB (`:109`) or when host memory is unknown (`:98-99`). With `host_kv_private` true (the default), `/dev/shm`
   size is not checked (`:103-107`).
7. **Build the command.** `build_argv:9` (section 1.1) and `feature_env:37` (section 1.2) build argv and env. The
   device cap guard variables are not set, because `hermes.device_cap_guard` is absent (`launch.py:81-88`).
8. **Log and exec.** The launcher prints the `[hermes] config=`, `memory plan`, `host kv tier`, `exec` and
   `features` lines (`launch.py:96-102`), then runs `os.execvpe(cmd[0], cmd, env)` (`:105`).

### 3.3 JIT prewarm, profile mode (fresh container only)

- **Launcher side** (`src/hermes/server/prewarm.py:_jit_prewarm:43`):
  1. Starts the same launcher as a subprocess, in a new session, with `HERMES_JIT_PREWARM=1` and the marker path
     (`:57`, `launch.py:55`).
  2. Waits up to `jit_prewarm_timeout_s`, which defaults to 900 s (`launch.py:56`).
  3. Runs `killpg(SIGKILL)` on the child's process group (`:63`).
  4. Polls NVML for up to 30 s, until the device shows no compute process (`:67-70`).

  The child skips the prewarm (`HERMES_JIT_PREWARM` is set), plans memory, and execs `vllm serve` with the same argv.
- **Engine side** (`src/hermes/engine/prewarm_exit.py:_patch_jit_prewarm_exit:11`, installed by
  `vllm_plugin.py:register:78-79`): it wraps `vllm.v1.worker.gpu_worker.Worker.determine_available_memory`
  (`vllm/v1/worker/gpu_worker.py:673`). After the original memory-profiling run, the wrapper:
  1. writes the marker (`prewarm_exit.py:30-35`) if the run raised nothing;
  2. logs;
  3. runs `os.killpg(os.getpgrp(), SIGKILL)` and `os._exit(rc)` (`:44-45`).

  This ends the prewarm's API server too. The extra fixture trace `extra/production_prewarm_child` holds exactly the
  production trace plus this patch and its log line.
- **What the profile pass compiles** [inferred, from `vllm/v1/engine/core.py:338` vs `:407`]: only what vLLM's
  profiling forward compiles. The engine exits before `compile_or_warm_up_model` (`core.py:407`), so HERMES's
  `kernel_warm` and CUDA-graph capture do not run in the prewarm.

### 3.4 What `register()` installs for golden, in order

Source: `vllm_plugin.py:register:55`, plugin_inventory trace `9b96e0d340d6`.

"API" means the patch only matters in the API server. "EC" means it only matters in the engine core. "inert" means
installed, but no object of the class is used in golden.

| # | Patched attribute (vLLM) | HERMES function | Gate in `register` | Effective in |
|---|---|---|---|---|
| 1 | torch allocator settings via `vllm.device_allocator.alloc_conf.with_conf_flag` (log only; no attribute patch) | `memory_patches.py:_enable_expandable_segments:11` | `:60` | both (allocations: EC) |
| 2-3 | `vllm.models.qwen3_5.nvidia.model.Qwen3_5ForConditionalGeneration.load_weights`, `.embed_input_ids` | `host_embeddings.py:_patch_embed_class:135` | `:84-86` | EC |
| 4-5 | `vllm.model_executor.models.qwen3_5.Qwen3_5ForConditionalGeneration.load_weights`, `.embed_input_ids` | same | same | inert on CUDA [comment `host_embeddings.py:39-40`] |
| 6 | `vllm.models.qwen3_5.nvidia.mtp.Qwen3_5MultiTokenPredictor.embed_input_ids` | `host_embeddings.py:_patch_mtp_embed_on_cpu:62` | same | inert (no MTP) |
| 7 | `vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator.TargetDependentARSpeculator.init_cudagraph_manager` | same | same | inert (n-gram speculator is `NgramGPUSpeculator(BaseSpeculator)`, `vllm/v1/worker/gpu/spec_decode/ngram/speculator.py:151`) |
| - | `vllm.third_party.flash_linear_attention.ops.fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode` redefined by `exec` + every module reference rebound (log only, no patch event) | `gdn_bv8.py:install:46` | `:89-91` | EC |
| 8 | `vllm.renderers.base.BaseRenderer._tokenize_prompt` | `fe_tok.py:install:165` | `:92-98` | API |
| 9 | `vllm.v1.engine.core_client.AsyncMPClient.get_output_async` | `api_flush.py:install:54` | `:99-105` | API |
| 10 | `vllm.v1.core.sched.scheduler.Scheduler._handle_blocked_waiting_request` | `scheduler/prefix_defer.py:install:169` | `:106-110` | EC |
| 11 | `Scheduler.schedule` (junction-pin wrapper: stock call + `unpin_due`) | same (`:214-226`, `PIN` true) | same | EC |
| 12 | `vllm.v1.kv_offload.cpu.spec.CPUOffloadingSpec._uses_shared_region` → `lambda self: False` | `memory_patches.py:_patch_hostkv_private:81` | `:114-115` | EC |
| 13 | `vllm.v1.attention.backends.triton_attn.TritonAttentionMetadataBuilder.reorder_batch_threshold = 1` | `pth_seg_patch.py:install:83` (`:94`) | `:116-121` | EC |
| 14-15 | `TritonAttentionMetadataBuilder.__init__`, `.build` | same (`:99`, `:130`) | same | EC |
| 16-17 | `TritonAttentionImpl.__init__`, `.forward` | same (`:177`, `:227`) | same | EC |
| 18 | `vllm.model_executor.warmup.kernel_warmup.qwen_triton_warmup` | same (`:481-502`, `HERMES_KERNEL_WARM=1`) | same | EC |
| 19-20 | `vllm.v1.attention.backends.flashinfer.FlashInferImpl.__init__`, `.forward` | `last_layer_dce.py:install:46` | `:122-133` | inert (backend is TRITON_ATTN; comment `vllm_plugin.py:127`) |
| 21-22 | `vllm.v1.worker.gpu.sample.prompt_logprob.PromptLogprobsWorker.add_request`, `.remove_request` | same (`:88-99`) | same | EC |
| 23 | `Scheduler.schedule` (SLO wrapper, outermost) | `scheduler/slo_controller.py:install:1233` | `:177-180` | EC |
| 24 | `Scheduler.update_from_output` | same | same | EC |

Rows 2-24 are the fixture's 23 patch events, in its order. Row 1 and the GDN-BV8 row appear in the fixture only as log
lines; the fixture's 13 log lines interleave with the patches in the same order.

Further patches run lazily, after `register()`:

- `pth_seg_patch._LLDCE = last_layer_dce` (`vllm_plugin.py:128`) and `last_layer_dce.STATE["enabled"] = True`
  (`:126`).
- At the first `schedule()` of the SLO wrapper, `install_overcommit` (`slo_controller.py:919`) wraps the instance
  method `scheduler.kv_cache_manager.allocate_slots` (`:1326-1329`).
- At model build and load, see section 3.5.

### 3.5 Engine-core initialisation: where HERMES code runs

The order is vLLM's (`vllm/v1/engine/core.py:_initialize_kv_caches:273`).

1. **Model build.** `TritonAttentionImpl.__init__` runs once per full-attention layer, wrapped by
   `pth_seg_patch.py:impl_init:177`.
   - It reads `num_speculative_tokens`, giving `spec_k = 1` (`:179-189`).
   - It checks LL-DCE: number of layers, last layer = full attention, and speculator method. LL-DCE is kept with
     ngram (`:190-215`).
   - On the first per-token-head layer, `_setup:141` allocates the GPU scratch (`:216-222`). The comment at `:216`
     says this is so the scratch is allocated before vLLM sizes the KV cache. The scratch is:
     - `SegFA2(HKV=4, HEAD=256, seg_tokens=16384, max_chunk=8192, q_chunk=8192)` (`:143`) with its K/V scratch
       (64 MiB);
     - fp32 accumulator 128 MiB, LSE 0.5 MiB, `seg_out` 64 MiB (`:146-148`);
     - `PthDecode(max_seqs=64, max_qt=2)` partial buffers, 16 MiB (`:149-157`, `src/hermes/kernels/pth_decode.py:
       PthDecode.__init__:261`).

     All sizes are [computed] from the defaults. Of these, `PthDecode`'s 16 MiB holds because `HERMES_PTH_DEC_SPEC=2`
     and `k=1` give `max_qt=2`.
   - `TritonAttentionMetadataBuilder.__init__` (wrapped by `init_builder:99`) sets `reorder_batch_threshold` to 1+k
     (`:104`). It also replaces vLLM's softmax-segment buffers with 64-segment ones and sets
     `max_seqs_64_segments = 8` (`HERMES_PTH_SEG64_MAXSEQS`), so the stock kernel uses 64 segments while a batch has
     ≤ 8 requests (`:111-123`).
2. **Weights load.** The wrapper of `Qwen3_5ForConditionalGeneration.load_weights`
   (`host_embeddings.py:load_weights:141`):
   1. copies `embed_tokens.weight` into a pinned host tensor, 248320 × 4096 BF16 = 1.89 GiB [computed] (`:148-149`);
   2. publishes it in `_HOST_EMBED["cpu"]` (`:152`);
   3. replaces the GPU storage with a `(0, 4096)` tensor (`:158`);
   4. builds an EMB-SO `Gatherer` (`:163`), which loads `/opt/hermes/lib/libembso.so` through
      `src/hermes/engine/emb_so.py:lib:46`; on failure it builds a `_PinnedRing` instead (`:169`);
   5. calls `torch.cuda.empty_cache()`.
3. **Memory profiling.** `Worker.determine_available_memory` runs (`core.py:338`). In the prewarm the engine exits here
   (section 3.3).
4. **Compile and warm up** (`core.py:407`). `gpu_worker.py:1070 kernel_warmup` calls `kernel_warmup.py:309
   qwen_triton_warmup`, which is wrapped by `pth_seg_patch.py:qwen_triton_warmup:485`. The wrapper then calls
   `src/hermes/engine/kernel_warm.py:run:101`:
   - It compiles every `fused_gdn_gated_rms_norm` row-block variant (`_gdn_norm:17`).
   - It runs SEG-FA2 on synthetic int8 per-token-head KV with a context of two segments, for chunk lengths
     {min(8192, 7 × page), 1001, 70, 2}. It compares each against the stock `unified_attention` and requires rel-L2 <
     `HERMES_PTH_SEG_MAX_REL`, default 0.02 (`_attention:56-81`).
   - It calls `PthDecode` and `PthDecode.mq` once per distinct (splits, share) shape for n = 1..64, with block-table
     widths 16 and 5 (`:82-97`).

   On success it sets `shared["checked"] = CHECK_CALLS`, so no agreement check runs inside requests (`:494-495`). On
   disagreement it sets `shared["broken"] = True` (`:496-498`). The comment at `gpu_worker.py:1068-1069` places
   CUDA-graph capture after `kernel_warmup`.
5. **KV allocation.** `finalize_extensible_kv_cache` and `Worker.extend_kv_cache` run (`core.py:409-418`). Under the
   extensible KV cache, the KV connector (host tier) is created in `extend_kv_cache` [vLLM comment `core.py:419-420`].

### 3.6 Start-up risks

- **Readiness window.** The prewarm timeout of 900 s (`launch.py:56`) equals the evaluator's 15-minute readiness
  window [comment `launch.py:59`]. A hung profiling pass consumes the whole window.
- **Prewarm result ignored.** The prewarm's return code is printed, not checked (`prewarm.py:71`). If profiling
  raised (rc 3, no marker), the real start proceeds with a partly filled cache. That is the condition the prewarm
  exists to prevent [comment `prewarm.py:44-50`].
- **Prewarm cost.** Every fresh container pays one model load plus a profiling pass, about 1.7 min on the pod
  [comment `prewarm.py:49-50`]. Nothing is baked into the image (`Dockerfile`: no Triton cache).
- **Kernel warm-up failure.** If `kernel_warm.run` raises, it logs `kernel_warm: NOT done` (`pth_seg_patch.py:499-500`)
  and the kernels compile on first use inside requests: a multi-second stall [comment `kernel_warm.py:3-7`]. The
  first 2 long prefill calls then also run the stock kernel for comparison (`pth_seg_patch.py:302-317`).

## 4. Request path

Stages follow the order in which a request meets them. "Activation" gives the flag and its golden value; "IDs" gives
the optimisation IDs.

### Stage 1: HTTP ingress (API server)

- **Files:**
  - vLLM: `vllm/entrypoints/launchers/api_server/entry.py:152` (`timeout_keep_alive=envs.VLLM_HTTP_TIMEOUT_KEEP_ALIVE`)
    and `vllm/envs.py:1197-1198` (default 5 s).
  - HERMES: `src/hermes/server/engine_args.py:feature_env:67`.
- **Functions:**
  - The OpenAI completions route is served by `OpenAIServingCompletion`
    (`vllm/entrypoints/openai/completion/serving.py`).
  - That the evaluator uses `/v1/completions` is [inferred]: the prewarm requests use it (`prewarm.py:100`), and the
    stream trace patches `OpenAIServingCompletion.completion_stream_generator`.
- **Inputs → outputs:** HTTP POST (templated prompt, `max_tokens`, `temperature`, stream) → a request handed to the
  renderer (stage 2).
- **State:** uvicorn connections, in the API server.
- **Activation:**
  - `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75`, from `hermes.http_keep_alive_s`, default 75; golden does not set the key.
  - `--served-model-name submission`, `--max-logprobs 0`, `--generation-config vllm`.
- **IDs:** HTTP-KEEPALIVE.
- **Risks:**
  - The keep-alive must outlive the client's 15 s idle timeout, or a request sent on a closing connection fails with
    `ServerDisconnectedError` [comment `engine_args.py:63-66`].
  - With `--max-logprobs 0`, a request asking for `logprobs > 0` fails validation (`vllm/sampling_params.py:935`).
  - `--generation-config vllm` ignores the checkpoint's `generation_config.json` defaults [inferred from the flag].

### Stage 2: Tokenization (API server, FE-TOK + renderer workers)

- **Files:**
  - HERMES: `src/hermes/engine/fe_tok.py`.
  - vLLM: `vllm/renderers/base.py:143-157` (thread pool of `renderer_num_workers` and
    `_tokenize_prompt_async = make_async(self._tokenize_prompt, executor)`), `base.py:_tokenize_prompt:667`.
- **HERMES functions:**
  - `fe_tok.install:165`. It refuses unless the vLLM source contains `tokenizer(prompt["prompt"], **kwargs)` and
    `_build_tokens_prompt` (`:177-179`). Otherwise it replaces `BaseRenderer._tokenize_prompt` (`:193`) with the
    wrapper `_tokenize_prompt:181`.
  - `fast_tokenize:135`.
  - `supported:57`: checks the tokenizer JSON (NFC, Split regex + ByteLevel, added tokens); the result is cached per
    backend object.
  - `split_points:104` at `_SAFE` newlines (`:44`).
  - `encode_ids:118`: one `backend.encode_batch` call over up to 8 pieces.
- **Calls:** `AsyncLLM` → `renderer._tokenize_prompt_async`, which runs on 1 of 4 pool threads → the HERMES wrapper.
  The wrapper takes the fast path or calls the original `_tokenize_prompt`.
- **Inputs → outputs:** a str prompt → a `TokensPrompt` from `self._build_tokens_prompt(ids, prompt)`. The ids equal
  `tokenizer(prompt)` by construction [comment `fe_tok.py:10-27`; tests `tests/unit/test_fe_tok.py`,
  `tests/fuzz/fe_tok_fuzz.py`].
- **Fast-path condition:** all of these must hold, or the stock call runs:
  - the prompt has at least `MIN_CHARS = 65536` characters;
  - no offsets are wanted;
  - the encode kwargs are a subset of {truncation, max_length, add_special_tokens};
  - the backend has `encode_batch`, no padding and `encode_special_tokens = False`;
  - truncation would not cut (`:135-162`).
- **State:** module-level `STATS` and `_CHECKED`, in the API server only. No cross-request cache.
- **Activation:** `HERMES_FE_TOK=1` (`vllm_plugin.py:92`); MIN_CHARS 65536 and PIECES 8 are defaults;
  `--renderer-num-workers 4`.
- **IDs:** FE-TOK (compliance 13f).
- **Risks:**
  - Any exception in the fast path falls back to the stock call for that request (`:188-191`). A tokenizer that
    fails `supported` disables the fast path, logged once.
  - Exactness rests on the pre-tokenizer argument in the docstring. A split that is not exact would change ids, which
    is an accuracy failure, not an error.
  - The renderer binds `self._tokenize_prompt` when it is constructed. The class patch is in place earlier because
    `register()` runs during argument parsing (`arg_utils.py:938`) [inferred ordering].

### Stage 3: Admission (engine core)

- **Files:**
  - vLLM, in `vllm/v1/core/sched/scheduler.py`:
    - `schedule:716`;
    - the waiting loop (`:1065-1121`), which calls `_reorder_waiting_by_cached_prefix:2790` at `:1067-1068` and
      `_handle_blocked_waiting_request:3668` at `:1118`;
    - `allocate_slots(..., full_sequence_must_fit=self.scheduler_reserve_full_isl)` (`:1511`). The default is True
      (`vllm/config/scheduler.py:202`).
  - HERMES: `src/hermes/scheduler/prefix_defer.py`, and in `src/hermes/scheduler/slo_controller.py`:
    - `settle_note:407`, `settle_hold:419`;
    - `edf_reorder:594`, `shed_order:528`;
    - `install_overcommit:919`, `overcommit_credit:838`.
- **Order inside one `schedule()` in golden:**
  1. The SLO wrapper (`slo_controller.py:schedule:1247`) runs:
     - S14 settle check (`:1252-1293`; a held step runs the inner schedule with budget 0 and returns there);
     - `edf_reorder` (`:1297`);
     - `plan_step` (`:1309`);
     - `sibling_step` (`:1317`);
     - overcommit pacing (`:1325-1354`).
  2. It calls the prefix_defer wrapper, which calls the stock `Scheduler.schedule`:
     1. running requests first;
     2. then the waiting loop: cache-aware reorder (window 64, threshold 0.0) → `_handle_blocked_waiting_request` per
        waiting request (the S3 hold) → `allocate_slots` (the I-13 wrapper).
  3. The prefix_defer wrapper then runs `unpin_due` (`prefix_defer.py:217-223`).
- **S3 hold** (`prefix_defer.py:_handle_blocked_waiting_request:176`):
  - It applies to a fresh, never-preempted request whose stock check passed.
  - `find_inflight_owner:60` looks for a running request R that is still prefilling and shares at least 2 hash blocks
    of the prefix.
  - If R exists, the request is skipped this step (`return False`, `:211`). The junction is the shared prefix
    floored to a block (`find_inflight_owner:70`). R's `shared_prefix_boundary` is set to it (`:202-207`), so R's
    chunk stops there and the GDN state is cached at the junction (stage 5).
  - The hold ends when R passes the junction, R leaves the running set, or after `MAX_HOLD_S = 600` s (`:195-200`).
    After a timeout the request is never held again.
- **Cache-aware admission (vLLM):**
  - Among plain WAITING, not-yet-computed requests in the first 64 of the queue, the deepest cached prefix goes first;
    ties keep their position (`scheduler.py:2804-2825`).
  - The threshold 0.0 means "always" (`:2801`).
  - This runs after HERMES's EDF order, so cold documents keep EDF order and cached follow-ups move ahead
    [comment `slo_controller.py:599-601`].
- **I-13 overcommit:**
  - The wrapper retries a whole-ISL admission that failed on the free pool. For that one check it adds a credit:
    blocks of decoding requests that can be freed, minus outstanding blocks of prefills, minus 2 blocks per running
    request, minus the sibling reserve (`overcommit_credit:838-852`).
  - It does this by temporarily shadowing `block_pool.get_num_free_blocks` for the first call (`:938-948`).
- **S14 settle:**
  - It applies when the engine is idle and a cold request with ≥ 32768 uncached tokens waits.
  - The step is empty (`max_num_scheduled_tokens = 0`) until no new request has appeared for 0.3 s, and at most
    2.5 s.
  - The empty step is produced by the stock schedule with budget 0 (`:1272-1293`).
- **Inputs → outputs:** the waiting queue → requests moved to running, with KV and GDN blocks allocated.
- **State** (all CPU, engine core):
  - On vLLM `Request` objects: `_hermes_hold_t0`, `_hermes_hold_expired`, and `shared_prefix_boundary` (a vLLM field).
  - Module dicts `_PINS`, `_HELD` and `STATS` in prefix_defer.
  - `Scheduler._hermes_slo_state` (`_State:375`) and `Scheduler._hermes_oc`.
- **Activation:**
  - `HERMES_PREFIX_DEFER=1` (min blocks 2, max hold 600 s) and `HERMES_PREFIX_PIN=1` (30 s, 15 % of the pool).
  - `HERMES_SLO=1`, `HERMES_SLO_OVERCOMMIT=1`, `HERMES_SLO_SIB_RESERVE=1`, EDF on (default), `EDF_FACTOR 10`,
    `EDF_SHED 1`, `SHED_SLACK 0.03`, `SETTLE_QUIET_S 0.3`, `SETTLE_MAX_S 2.5`, `SETTLE_MIN_TOKENS 32768`.
- **IDs:** S3, I-16, cache-aware-admission, S6 (EDF), S11, S13, S14, I-13, I-17.
- **Risks:**
  - A hold never rejects a request. It can last up to 600 s, far beyond any TTFT bound, if the owner's prefill stalls
    without leaving the running set [inferred from `MAX_HOLD_S`].
  - The overcommit wrapper does not check `st.failed` (`slo_controller.py:925-953`). If the controller has disabled
    itself, admissions stay overcommitted while the pacing that goes with them (`:1325`, gated by `not st.failed`)
    is off. vLLM then resolves a full pool by preemption and recomputation [inferred].
  - EDF and cache-aware reordering only look at the first 64 waiting requests.
  - S14 adds up to 2.5 s before the first prefill of a burst that arrives at an idle engine [comment
    `slo_controller.py:218-226`].

### Stage 4: Scheduler / SLO controller (engine core)

Internals: `SLO_CONTROLLER_DECOMPOSITION.md`. This section gives only the contract.

- **Files:** `src/hermes/scheduler/slo_controller.py`:
  - `install:1233`, wrapper `schedule:1247`, wrapper `update_from_output:1382`;
  - `plan_step:1053`, `StepModel:242`, `decode_allowance:1024`;
  - `sibling_step:761`, `pace_prefill:879`, `oc_must_pace:855`, `ref_ratio:184`.
- **vLLM functions wrapped:**
  - `Scheduler.schedule`. The SLO wrapper is outermost; the prefix_defer pin wrapper is inside it.
  - `Scheduler.update_from_output`.
- **Scheduler class and step overlap** [read in vLLM, not run]: the launcher passes no `--async-scheduling` flag, and
  vLLM turns async scheduling on when the executor supports it (`vllm/config/vllm.py:1610-1637`; the uniproc
  executor does, `vllm/v1/executor/uniproc_executor.py:157`). Golden therefore runs `AsyncScheduler`
  (`vllm/v1/core/sched/async_scheduler.py:10`), a subclass that inherits the wrapped `schedule` /
  `update_from_output`, and the engine core uses a batch queue of 2 (`vllm/config/vllm.py:560-566`,
  `vllm/v1/engine/core.py:222-255`): `schedule()` of step k+1 runs before `update_from_output()` of step k. The
  controller matches its pending entries by identity for this reason; `ctrl_sim` models the same overlap
  (`benchmarks/sim/ctrl_sim.py:1275`).
- **What changes per step:**
  - The token budget (`self.max_num_scheduled_tokens`) and `scheduler_config.long_prefill_token_threshold`, for one
    call only; both are restored in `finally` (`:1355-1371`).
  - The running order: decodes first, then prefills by shortest remaining (`plan_step:1056-1069`).
  - The waiting order (EDF / S11).
  - The sibling skip, through `request.next_decode_eligible_step = current_step + 2` (`:1365`).
  - Empty steps: S14 settle, and the I-18 idle wait inside overcommit pacing.
  - The decode budget per row is `1 + num_spec_tokens = 2` (`_DEC_TOK`, `:1250`; `dec_budget:179`).
- **Model:**
  - Step time is fitted by an online ridge regression on the step's shape.
  - TPOT target = κ × the reference TPOT line, `0.01186 + 0.01986 × context [Mtok]` s (S12), carried to the running
    GPU by the own-step calibration `0.01344 + 0.0126 × Mtok` (`ref_ratio:184-188`).
  - κ ∈ [3.0, 6.0], set by margin parity (S8).
  - TTFT deadline = arrival + 10 × 1.08 × the predicted own cold prefill (`edf_reorder:611-612`).
- **`update_from_output`:**
  - Feeds the observed step time (`now − max(t_sched, last_update)`) to `StepModel.observe` (`:1402`).
  - Records each request's first-token time in `st.first`.
- **State:** `Scheduler._hermes_slo_state` (`_State`: StepModel, pending steps, first-token times, κ, settle and
  overcommit timers) and module `STATS`. CPU, engine core.
- **Activation and IDs:**
  - On: S6, S7, S7-A3/S13 (step cap 1.5 s), S8, S10, S11, S12, S13, S14, I-12 (sprint 128 tokens / 2.5 s), I-13, I-17,
    I-18, I-19 (values in the plugin log line, event 36 of the trace).
  - Off: S5 (`ready_reserve` is not installed when `HERMES_SLO=1`, `vllm_plugin.py:111`), S9 (`DEFER_S 0`), I-15,
    backfill, uniform.
- **Risks:**
  - **Error handling differs by part.** The module docstring says an exception "falls back to stock scheduling for
    that step" (`:33`). The code instead sets `st.failed = True` on errors in `plan_step`, step-shape accounting and
    `update_from_output` (`:1291`, `:1311`, `:1378`, `:1415`), which turns the controller off for the rest of the
    process. Errors in settle, EDF, backfill, sibling and overcommit pacing are ignored per step.
  - **Calibration source.** The reference line and own-step calibration were measured on an A100 80GB PCIe pod
    [comment `configs/production/submission.yaml` header]. On another GPU the own-step line is carried only by the
    online fit.
  - **Outputs unchanged.** This is pure scheduling: prompts, tokens and sampling are untouched.

### Stage 5: Prefix cache (engine core)

- **Files:**
  - vLLM:
    - `vllm/config/cache.py:314-321` (`mamba_cache_mode`);
    - `vllm/model_executor/models/config.py:1094-1096`: `enable_prefix_caching` → `mamba_cache_mode = "align"`;
    - `vllm/v1/core/sched/scheduler.py:649-660`: a chunk stops at `request.shared_prefix_boundary` (at the junction
      itself when `mamba_shared_prefix_checkpoint` holds and the junction is inside the prompt, else block-floored;
      the HERMES junction is block-aligned either way);
    - KVCacheManager / BlockPool.
  - HERMES: `src/hermes/scheduler/prefix_defer.py` (`pin_hit:86`, `pin_released:111`, `unpin_due:127`).
- **How it works:**
  - vLLM caches full-attention KV blocks by block hash.
  - In "align" mode, vLLM caches the GDN state at the last token of a scheduler step when that token sits on a block
    boundary (`cache.py:318-320`).
  - S3 (stage 3) makes the junction a step end, so the state exists where siblings resume.
  - I-16 pin: when a held request is released, `pin_hit` takes one reference (`BlockPool.touch`, `:105`) on every
    page of its current GPU hit in all groups. `unpin_due` frees the pin once the request is scheduled, has left, or
    after 30 s (`:141`). Pages that were evictable may make up at most 15 % of the pool (`:100-104`).
  - Host KV tier: the `OffloadingConnector` (`vllm/config/vllm.py:1088-1096`) with `CPUOffloadingSpec`
    (`vllm/v1/kv_offload/cpu/spec.py:46`) stores and restores blocks to and from pinned host memory (stage 6).
    Restored requests pass through `WAITING_FOR_REMOTE_KVS` in `_handle_blocked_waiting_request`
    (`scheduler.py:3671-3684`) [inferred: that the offloading connector uses this state].
- **Inputs → outputs:** a request's block hashes → a number of computed (cached) tokens and the blocks of the hit.
- **State:** the GPU block pool (vLLM) and the pinned host tier (vLLM), in the engine core. The pin bookkeeping is in
  `_PINS` (HERMES, CPU).
- **Activation:** `--enable-prefix-caching`, `HERMES_PREFIX_DEFER=1`, `HERMES_PREFIX_PIN=1`,
  `--kv-offloading-size 32`.
- **IDs:** prefix-cache (6), S3, I-16, HOST-KV (7).
- **Risks:**
  - A hybrid hit needs a GDN state at the hit's end. Without one, the hit collapses to a host fetch or a full
    re-prefill [comment `prefix_defer.py:26-34`].
  - Pins add pressure on the pool, bounded at 15 %.
  - The cache is empty at start (compliance row 6).
  - The page size of 1088 tokens appears in HERMES comments and defaults (`slo_controller.py:196`,
    `kv_compress.py:56`). It is not re-derived here.

### Stage 6: KV / GDN memory and the 24 GiB plan (engine core)

- **Files:**
  - HERMES: `src/hermes/server/resources.py` (memory and host KV plans, section 3.2), `src/hermes/engine/memory_patches.py`.
  - vLLM: `vllm/v1/worker/gpu_worker.py:determine_available_memory:673`, `vllm/v1/engine/core.py:407-418`
    (extensible KV sized after warm-up), `vllm/v1/kv_offload/cpu/spec.py:_uses_shared_region:175`,
    `vllm/v1/kv_offload/cpu/gpu_worker.py:CPUOffloadingWorker.__init__` (`pin_memory = PIN_MEMORY` at `:794`; the
    private tensor path `torch.zeros(..., pin_memory=pin_memory)` at `:820-827`).
- **KV format (I-14):**
  - `--kv-cache-dtype int8_per_token_head`: int8 values plus one fp32 scale per token and KV head, 16.25 KiB per
    token [comment `pth_seg_patch.py:5`].
  - The KV write is vLLM's `TritonAttentionImpl.do_kv_cache_update` (`vllm/v1/attention/backends/triton_attn.py:804`,
    per-token-head at `:821`), separate from `forward` (`TritonAttentionBackend.forward_includes_kv_cache_update =
    False`, `:348`). HERMES does not patch it.
- **GDN state:** 24 linear layers per sequence, about 48 MiB fp32 recurrent + 1.1 MiB conv [computed from
  `src/hermes/memory/budget.py:Qwen35Text.gdn_state_bytes`]. It lives in vLLM's Mamba group of the same pool.
- **Expandable segments** (`memory_patches.py:_enable_expandable_segments:11`):
  - It sets `expandable_segments` through `torch._C._accelerator_setAllocatorSettings`, not through
    `PYTORCH_CUDA_ALLOC_CONF`. vLLM rejects that variable when a KV connector is configured [comment `:17-18`].
  - The comment at `:12-15` says the plain allocator's transient reserve shrinks toward the real peak, and the
    difference becomes KV.
- **Host KV tier:** `_patch_hostkv_private:81` sets `CPUOffloadingSpec._uses_shared_region = lambda self: False`.
  vLLM then allocates per-rank pinned host tensors instead of an mmap region in `/dev/shm`, whose docker default is
  64 MiB. The size is 32 GiB from the plan.
- **Memory ownership:**

| Memory | Owner (allocation site) | Where / when |
|---|---|---|
| BF16 weights minus embedding table | vLLM model loader | GPU, model load |
| Embedding table 1.89 GiB [computed] | HERMES `host_embeddings.py:load_weights:148` | pinned host, model load |
| EMB-SO staging: 4 slots × 8192 × 4096 BF16 = 256 MiB initially, doubled on demand [computed] | `emb_so.py:Gatherer.__init__:92`, `__call__:120-124` | pinned host |
| SEG-FA2 scratch, accumulator, `seg_out`, PthDecode partials (≈ 272 MiB [computed]); packed query/output buffers 2 × 16 MiB allocated on first packed call (`src/hermes/kernels/seg_fa2.py:276-277`) | HERMES `pth_seg_patch.py:_setup:141` | GPU, model build (before KV sizing) |
| 64-segment softmax buffers of the Triton builder | HERMES `pth_seg_patch.py:init_builder:111-123` (replaces vLLM's) | GPU, builder init |
| KV + GDN block pool | vLLM extensible KV cache | GPU, after warm-up (`core.py:409-418`) |
| CUDA graphs (sizes 1-64) | vLLM | GPU, after `kernel_warmup` |
| Host KV tier 32 GiB | vLLM `CPUOffloadingWorker` (path chosen by HERMES patch) | pinned host, `extend_kv_cache` |
| kernel warm-up tensors | HERMES `kernel_warm.py` | GPU, temporary; `empty_cache()` at `:109` |

- **Activation:** `HERMES_EXPANDABLE_SEGMENTS=1`, `HERMES_HOSTKV_PRIVATE=1`. `HERMES_DEVICE_CAP_GIB` is unset, so the
  device cap guard (`memory_patches.py:_patch_device_cap_torch_limit:29`) is not installed.
- **IDs:** I-14 (5, 13d), HOST-KV (7), ALLOC-EXPANDABLE (11), DEVICE-CAP off.
- **Risks:**
  - **The 24 GiB cap is planned, not enforced.** `gpu_memory_utilization` bounds vLLM's own accounting. With the
    device cap guard off, nothing caps torch's reservation at device level; `memory_patches.py:32-36` records a past
    run at 24.18 GiB device-used.
  - **No NVML on the host.** The driver reservation is not subtracted: snapshot `a100_40_no_nvml` gives a budget of
    22.3 GiB and util 0.564, against 21.8 / 0.551.
  - **Host memory unknown.** No host KV tier is planned (snapshot `a100_40_ram_unknown`), but
    `HERMES_HOSTKV_PRIVATE=1` is still exported, because it depends on the config, not the plan.
  - **Container memory.** 32 GiB of pinned host KV plus the 1.89 GiB table must fit the unpublished container limit.
    The plan keeps half of usable memory minus 16 GiB [comment `resources.py:89-90`].

### Stage 7: Model runner and input embeddings (engine core)

- **Files:**
  - vLLM, in `vllm/v1/worker/gpu/`:
    - `model_runner.py`: `execute_model:1826`; `uses_inputs_embeds = supports_mm_inputs or enable_prompt_embeds`
      (`:281-283`); `prepare_inputs_embeds` is called at `:2073`;
    - `model_states/default.py:prepare_inputs_embeds:97`, which calls `self.model.embed_input_ids(...)` (`:121`)
      and copies the result into `inputs_embeds`.
  - HERMES: `src/hermes/engine/host_embeddings.py`, `src/hermes/engine/emb_so.py`, `src/hermes/csrc/emb_gather.cpp`.
- **CUDA graphs:**
  - vLLM's v1 default mode is FULL_AND_PIECEWISE (`vllm/config/compilation.py:707-722`): full graphs for uniform
    decode batches, piecewise graphs for mixed and prefill batches, with attention run eagerly between the pieces.
  - Capture sizes are [1, 2, 4, 8, 12, 16, 24, 32, 48, 64].
  - Because the runner uses `inputs_embeds`, the embedding lookup runs outside the graph.
- **HERMES functions:**
  - `embed_input_ids:175` (the class patch):
    1. EMB-SO path: `Gatherer.__call__` (`emb_so.py:106`) copies the ids D2H asynchronously, enqueues a CUDA host
       function `emb_enqueue` (C++, memcpy of the rows into pinned staging, `:129`), queues an H2D copy, and records
       one event per slot (`:139`).
    2. On an EMB-SO exception: drain the queued work, synchronise, then disable EMB-SO for the process
       (`:183-197`).
    3. Synchronous fallback: `input_ids.to("cpu")` with a stream sync, `index_select`, and a copy through the
       `_PinnedRing` or, after an EMB-SO failure, a pageable copy (`:198-209`).
  - `emb_so.lib:46` loads `/opt/hermes/lib/libembso.so`, or builds the library with g++ into `/tmp` (`:50-52`). It
    uses at most 8 pool threads (`:60`).
- **Inputs → outputs:** token ids of the step (GPU) → a BF16 `[n, 4096]` embedding tensor (GPU). The rows are byte
  copies of the table [comment `emb_so.py:14`].
- **Activation:** `HERMES_EMBED_ON_CPU=copy` (`vllm_plugin.py:84-86`) and `HERMES_EMB_SO=1`
  (`host_embeddings.py:159`). The compliance guard requires `--enable-prompt-embeds --language-model-only`
  (`compliance.py:66-67`); `language_model_only` disables multimodal inputs (`vllm/config/multimodal.py:303-305`).
- **IDs:** EMBED-CPU (8), EMB-SO (13g).
- **Risks:**
  - `Gatherer.__call__` raises under graph capture (`emb_so.py:107-108`). That should be unreachable, because copy mode
    embeds outside graphs [comment `host_embeddings.py:185`].
  - Out-of-range ids are replaced by row 0 in the host function and raise only at a later call (`emb_so.py:14-16`,
    `:141-144`). The step that read them has already used row 0. The docstring says vLLM's validation makes this
    impossible.
  - A missing or unbuildable library keeps the synchronous gather (logged `EMB-SO NOT active`): exact, with one stream
    sync per step.

### Stage 8: Dense GEMMs (engine core)

- vLLM's BF16 linear layers run unchanged: QKV, the output gate and o_proj of full-attention layers, the GDN in/out
  projections, the MLPs and `lm_head`. No HERMES patch is active.
- The compliance guard keeps weights BF16 (`compliance.py:54`) and refuses `quantization` (`FORBIDDEN_ALWAYS`).
- `src/hermes/engine/final_layer_rows.py`, which compacts the last layer's o_proj and MLP to sampled rows, exists but
  is off: `HERMES_FINAL_LAYER_ROWS` is unset (`vllm_plugin.py:129-131`). In golden the last layer's o_proj and MLP run
  over every row.
- **IDs:** none. **Risks:** none from HERMES.

### Stage 9: Full attention, 8 layers (engine core; I-14 / pth_seg, LL-DCE)

- **Files:**
  - HERMES: `src/hermes/engine/pth_seg_patch.py`, `src/hermes/kernels/seg_fa2.py` (`SegFA2.run_one`,
    `gather_dequant`), `src/hermes/kernels/pth_decode.py` (`PthDecode.__call__:291`, `.mq:316`),
    `src/hermes/kernels/fp8util.py`, `src/hermes/engine/last_layer_dce.py`, `src/hermes/engine/kernel_warm.py`.
  - vLLM: `vllm/v1/attention/backends/triton_attn.py` (`TritonAttentionMetadataBuilder`, `TritonAttentionImpl`,
    `unified_attention`, `_pth_key_value_caches`, `_k_scale_cache`, `_v_scale_cache`); `vllm.vllm_flash_attn
    .flash_attn_varlen_func` (`seg_fa2.py:217`).
- **Builder:**
  - `reorder_batch_threshold` becomes 1+k = 2, so decode rows of ≤ 2 tokens come first (`:94`, `:104`).
  - `build:130` attaches to the metadata `hermes_qsl` (`query_start_loc_cpu`), `hermes_seq_lens`
    (`seq_lens_cpu_upper_bound`) and `hermes_num_reqs`.
- **Routing in `forward:227`.** The first matching case wins:
  1. **`max_query_len == 1`** (a pure one-token decode, including full-graph capture): `PthDecode`, a split-KV
     FlashDecoding kernel. The number of splits is the smallest power of two in [8, 256] that gives 8 waves over the
     device's SM count (`src/hermes/kernels/pth_decode.py:PthDecode.splits:282`). Lengths come from device
     `seq_lens` (`:238-249`).
  2. **`max_query_len == 2` and every row exactly 2 tokens** (a uniform n-gram-verify batch, which is a full graph):
     `_spec_decode:331` → `PthDecode.mq`, the multi-query kernel. Both tokens of a row share each KV tile read
     (`DEC_SPEC=2`, `:251-267`).
  3. **`1 < max_query_len ≤ 2` with mixed row lengths:** `_ragged_decode:353`. Uniform rows use `mq`. Mixed rows
     become pseudo-rows, built from a host index tensor copied H2D; this path is not used under capture
     (`:269-280`, `:366`).
  4. **Prefill or mixed step:** `_split_forward:394`.
     - Decode-like leading rows go through cases 1-3 or the stock `unified_attention` (`:415-443`).
     - Every prefill row range calls `SegFA2.run_one`. It dequantises int8 × scale into BF16 per 16384-token
       segment, attends with FA2's non-paged kernel, and merges the partials exactly through their LSE
       (`:447-475`).
     - On the model's last layer (LL-DCE), only the last 2 rows of each prefill range are attended; the other rows
       are zero-filled (`:457-462`). The layer is identified by `_LAYER_RE` on `layer.layer_name`, against
       `n_layers` (`:292-298`).
  5. **Anything else** goes to the stock `orig_forward` (`:286-290`): broken, no scratch, non-per-token-head, output
     scales, and every step with `max_query_len ≤ 1 + k` that cases 1-3 did not take.
- **Agreement checks:**
  - At start, `kernel_warm.run` (section 3.5).
  - If that did not run, the first `HERMES_PTH_SEG_CHECKS = 2` long prefill calls (context ≥ 16384 and ≥ 64 rows)
    compute both paths and compare rel-L2 < 0.02 (`:302-317`).
- **LL-DCE gating:**
  - `last_layer_dce.STATE["enabled"]` is set by the plugin.
  - `impl_init` keeps LL-DCE with an ngram speculator (`:207-211`). Hidden-state speculators, a last layer that is
    not full attention, and pipeline parallelism disable it (`:197-215`).
  - LL-DCE pauses while any live request needs prompt logprobs (`PLP_REQS`, fed by the `PromptLogprobsWorker`
    wrappers, `last_layer_dce.py:88-99`).
- **State:** the closure dict `shared` (`pth_seg_patch.py:90`: seg, acc, lse, seg_out, dec, spec_k, spec_mq, broken,
  checked, ...) and `_STATS`. These are per process (engine core), and their GPU buffers are listed in stage 6.
- **Activation:**
  - `HERMES_PTH_SEG=1`, `HERMES_PTH_DEC=1`, `HERMES_PTH_DEC_SPEC=2`, `HERMES_PTH_DEC_RAGGED=1`.
  - Kernel parameters: `TILE 64`, `WARPS 4`, `STAGES 2`, `WAVES 8`.
  - `HERMES_PTH_SEG_CHECKS=2`, `HERMES_KERNEL_WARM=1`, `HERMES_PTH_LLDCE=1`.
  - Defaults: `HERMES_LLDCE_ROWS=2`, `HERMES_PTH_DEC_MAX_SEQS=64`, segment 16384, max chunk 8192.
- **IDs:** I-14 (13d), LL-DCE (13c).
- **Risks:**
  - **Fallback scope.**
    - A disagreement, or any exception in the prefill split, sets `shared["broken"]` for the process: stock Triton
      for everything after (`:313-316`, `:319-324`). The stock long-context prefill is about 5× slower [comment
      `:6`, 1.7K vs 9.1K tok/s], which is a TTFT risk, not an error.
    - Decode-kernel exceptions pop `dec` (`:247-249`).
    - Spec and ragged exceptions set `spec_dec_off` or `ragged_off` (`:264`, `:277`).
  - **CUDA graphs.** Full-graph replays run whatever branch was captured. A runtime "DISABLED" of the decode kernel
    after capture does not change the captured graphs [inferred].
  - **Host-side lengths.** `_split_forward` uses the host-side `seq_lens_cpu_upper_bound` for prefill rows. Speculative
    decode rows have optimistic host lengths and are kept on device-length kernels on purpose [comment `:281-285`].
    A prefill row followed by a row of ≤ 2 tokens is "unsupported" and takes the stock path (`:404-409`).
  - **Misleading log.** The install log line says "decode rows stock kernel" (`:503`), and so do the module
    docstring (`:8-10`) and the `register()` docstring (`vllm_plugin.py:23-24`). All three are static text and wrong
    for golden, where `PTH_DEC=1`.

### Stage 10: GDN, 24 linear-attention layers (engine core)

- **Files:**
  - vLLM: `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py` (decode dispatch `:1796-1808`; speculative
    path `_forward_core_decode_spec_fused_norm:2311`, used at `:2493-2498`); `vllm/v1/attention/backends/gdn_attn.py:
    353-371` (`spec_sequence_masks`).
  - HERMES: `src/hermes/engine/gdn_bv8.py`, `src/hermes/engine/kernel_warm.py:_gdn_norm:17`.
- **GDN-BV8** (`gdn_bv8.py:install:46`):
  - It takes the source of `fused_recurrent_gated_delta_rule_packed_decode` and requires the v0.34 anchor exactly
    once, with no SM80 branch already present (`patched_source:37-44`).
  - It inserts an SM80 + fp32 state + K = V = 128 branch with `BV = 8`, `exec`s the function into the module namespace,
    and rebinds every module attribute in `sys.modules` that held the old function (`:52-64`).
  - The output is bit-identical [comment `:5-7`; test `tests/correctness/test_gdn_bv8.py`].
- **When the patched kernel runs.** In golden, as far as the vLLM source shows, it does not run [inferred; not
  measured]. The chain:
  1. The patched function is called only from `_forward_core_decode_non_spec` (`qwen_gdn_linear_attn.py:2259`, call
     at `:2297`).
  2. vLLM takes that path only when `spec_sequence_masks is None`, the step has no prefills and has decodes
     (`qwen_gdn_linear_attn.py:1796-1800`; `VLLM_ENABLE_FLA_PACKED_RECURRENT_DECODE` defaults to 1,
     `vllm/envs.py:1290-1292`).
  3. With any speculative config, the model state marks every decode row with a draft count ≥ 0, including rows
     without drafts ("Decode rows without drafts stay spec rows", `vllm/v1/worker/gpu/model_states/mamba_hybrid.py:
     300-321`). Under CUDA-graph capture the builder derives the counts as `query lengths − 1 ≥ 0`
     (`gdn_attn.py:826-830`).
  4. `gdn_attn.py:355-371` then sets `spec_sequence_masks` whenever any decode row exists, so decode steps take the
     speculative path (`_forward_core_decode_spec_fused_norm:2311`).

  With `num_speculative_tokens = 1` in golden, GDN-BV8 is installed but its kernel is not reached.
- **Activation:** `HERMES_GDN_BV8=1`. `HERMES_GDN_FI_SM80=0` and `HERMES_GDN_TUNE_T` unset (`gdn_patches.py`, off).
- **IDs:** GDN-BV8 (13h).
- **Risks:**
  - If the anchor text is missing, the patch is not installed (logged `GDN-BV8 NOT installed`) and the stock kernel
    runs.
  - The `[hermes]` log line, and `feature_check.py` through it (`benchmarks/evaluation/feature_check.py:36`), report
    GDN-BV8 as installed, while the decode steps it targets do not use it (point 4 above). A measurement credited to
    GDN-BV8 under golden's config would not be measuring it.
  - `kernel_warm` does not warm the packed decode kernel, and nothing in golden checks it.
  - The patch is not an attribute assignment, so the characterisation inventory records only its log line, not a
    patch event. Under stubs the log reads "0 references rebound".

### Stage 11: Speculation (engine core)

- **Files:**
  - vLLM: `vllm/v1/worker/gpu/spec_decode/speculator_config.py:303` (`"ngram"` → `NgramSpeculatorConfig`),
    `spec_decode/ngram/config.py:11-15` (speculator class `NgramGPUSpeculator`), `spec_decode/ngram/speculator.py:151`
    (a GPU Triton scan of the request's own token history for an n-gram of 2-4 tokens; one draft token per request;
    an invalid slot is filled with the last sampled token, `:145-147`),
    `spec_decode/rejection_sampler.py`, and `scheduler.py:299` (`num_spec_tokens`).
  - HERMES: `src/hermes/server/compliance.py:check_speculative:26`, `src/hermes/engine/mtp_window.py` (off).
- **HERMES touch points in golden:**
  - The compliance guard allows `ngram`.
  - The SLO budget counts 2 tokens per decode row (`slo_controller.py:1250`).
  - pth_seg routes 2-token rows to `mq` or ragged decode (stage 9).
  - LL-DCE is kept with ngram (`pth_seg_patch.py:207-211`).
  - `kernel_warm` warms the `mq` shapes (`kernel_warm.py:96-97`).
- **MTP-W** (windowed native MTP draft head) is off:
  - `HERMES_MTP_W` and `HERMES_MTP_VOCAB` are unset.
  - `register` gates it at `vllm_plugin.py:134-144`, and the compliance guard at `compliance.py:71-74`.
  - `host_embeddings._patch_mtp_embed_on_cpu` is installed (trace events 6-7) but has no effect without an MTP
    speculator.
- **IDs:** SPEC-NGRAM (4b); MTP-W (4c) off.
- **Risks:**
  - `docs/compliance_matrix.md` row 4b says prompt lookup is "**off in production**", which golden contradicts.
  - The n-gram path forces every GDN decode step onto the speculative kernel, which bypasses GDN-BV8 (stage 10).
  - The characterisation simulator never drafts n-gram tokens and does not pad decode steps to 1 + k
    (`tests/characterization/test_characterization.py:22-24`).

### Stage 12: Sampling (engine core)

- vLLM's `GPUModelRunner.sample_tokens` (`model_runner.py:2216`) runs the stock sampler and the rejection sampler for
  draft tokens. With `--generation-config vllm`, request parameters apply on top of vLLM defaults [inferred].
- **HERMES dependency:**
  - LL-DCE assumes that only the last scheduled row of a prefill request is sampled, and that nothing reads other rows
    of the last layer's attention output [comment `last_layer_dce.py:3-7`].
  - The prompt-logprob guard pauses LL-DCE while any request needs every row. vLLM's own warm-up uses prompt
    logprobs [comment `last_layer_dce.py:89`].
- **Risks:** if the `PromptLogprobsWorker` guard cannot be installed, LL-DCE is disabled (`last_layer_dce.py:101-102`).

### Stage 13: Output processing (engine core → API server; API-FLUSH)

- **Engine core:** `Scheduler.update_from_output` (stock, wrapped by the SLO controller, stage 4) builds
  `EngineCoreOutputs`, which are sent over ZMQ.
- **API server:**
  1. `AsyncMPClient`'s `process_outputs_socket` task puts every batch into `outputs_queue`
     (`vllm/v1/engine/core_client.py:1246-1294`).
  2. `AsyncLLM.output_handler` (`vllm/v1/engine/async_llm.py:890-935`) loops: `get_output_async` →
     `OutputProcessor.process_outputs`. Processing runs in chunks of `VLLM_V1_OUTPUT_PROC_CHUNK_SIZE`, with
     `await asyncio.sleep(0)` only between chunks of one batch (`:930-931`).
  3. The outputs go to per-request `RequestOutputCollector`s.
- **API-FLUSH** (`src/hermes/engine/api_flush.py:install:54`, wrapper `get_output_async:62-81`):
  - Before awaiting the stock `get_output_async`, the wrapper notes whether the queue was empty (`natural`, `:66`).
  - `needs_flush:29` marks a batch that carries the first token of a request it has not seen. It yields `N_YIELD = 3`
    times (`asyncio.sleep(0)`, `:76-77`) before returning such a batch, if earlier batches were handed out since the
    handler last waited on an empty queue (`dirty`).
  - It holds back nothing, sets no timer and does not reorder.
- **State:** module `STATE` (`api_flush.py:25`). The `started` set is cleared beyond 8192 ids (`:43-44`). API server.
- **Activation:** `HERMES_API_FLUSH=1`, `HERMES_API_FLUSH_YIELDS` default 3.
- **IDs:** API-FLUSH (rows 14/15 unaffected).
- **Risks:** an exception in the bookkeeping disables it for the process and restores stock behaviour (`:69-74`).
  AGENTS.md (decision of 2026-12-11 23:17) records that it never fired on the A100 in 7 runs [comment].

### Stage 14: Detokenization (API server)

- vLLM's `FastIncrementalDetokenizer` primes a tokenizers `DecodeStream` with the whole prompt
  (`vllm/v1/engine/detokenizer.py:197-198`).
- So a request's first detokenizer step costs O(prompt) on the API event loop: 22-25 ms for a 120K-token prompt on the
  dev CPU, 46-52 ms on the pod [comment `api_flush.py:6-11`].
- No HERMES patch is active. `_patch_stream_trace` (`src/hermes/engine/trace.py:58`) is observation only and off.
- **Risks:** the first step of a request that starts later in a queued batch delays tokens of other requests that are
  already in the API process. API-FLUSH only lets earlier outputs leave first; the O(prompt) step itself is unchanged.

### Stage 15: SSE streaming (API server)

- `OpenAIServingCompletion.completion_stream_generator` (`vllm/entrypoints/openai/completion/serving.py:343`) turns
  each `RequestOutput` into SSE chunks. No HERMES patch is active.
- Compliance rows 14 and 15 apply: no change to the prompt or `max_tokens`, no dummy tokens.
- The client measures TPOT as `(t_last − t_first) / (n − 1)` per request [comment `slo_controller.py:4-5`]. A late
  last chunk of a short answer dominates that ratio. Stages 13 and 14 matter here.

## 5. Failure handling (zero-error rule) in golden

| Component | Failure | Behaviour | Scope | Reference |
|---|---|---|---|---|
| Compliance guard | forbidden option | launcher exits with code 2 before start | process | `launch.py:39-42` |
| JIT prewarm | timeout / profiling error | child group killed; real start proceeds | start-up | `prewarm.py:58-71`, `prewarm_exit.py:24-45` |
| FE-TOK | source mismatch at install | not installed, stock tokenization | process | `fe_tok.py:177-179` |
| FE-TOK | exception / unsupported tokenizer | stock call for that request / for the tokenizer | request / process | `fe_tok.py:146-151`, `:188-191` |
| API-FLUSH | exception | disabled, stock | process | `api_flush.py:69-74` |
| prefix_defer pin | exception in `unpin_due` | logged; step output unchanged | step | `prefix_defer.py:219-222` |
| SLO: `plan_step`, shape, update | exception | `st.failed`: stock scheduling | rest of process | `slo_controller.py:1311`, `:1378`, `:1415` |
| SLO: settle, backfill, sibling, overcommit pacing | exception | ignored (first one logged, `*_errors` counted) | step | `:1257-1261`, `:1303-1306`, `:1320-1324`, `:1351-1354` |
| SLO: EDF reorder | exception | ignored, logged on every call, no counter | step | `:1298-1299` |
| Overcommit credit | exception | admission unchanged | call | `:930-936` |
| EMB-SO | library load / build | synchronous gather | process | `host_embeddings.py:161-167` |
| EMB-SO | runtime error | drain + sync, then synchronous gather | rest of process | `host_embeddings.py:183-197` |
| pth_seg setup | exception | `broken`: stock Triton | process | `pth_seg_patch.py:217-222` |
| pth_seg prefill split | exception / disagreement | `broken`: stock Triton | rest of process | `:313-324` |
| split-KV decode / spec / ragged | exception | that path off, stock kernel | rest of process | `:246-249`, `:263-267`, `:276-280` |
| kernel warm-up | exception / disagreement | compile on first use + in-request checks / `broken` | process | `:494-500` |
| GDN-BV8 | anchor mismatch | not installed | process | `gdn_bv8.py:39-43`, `:67-68` |
| LL-DCE | prompt logprobs live | paused | while live | `pth_seg_patch.py:292` |

## 6. Code present but not active in golden

| Code | Gate (golden value) | Note |
|---|---|---|
| `src/hermes/engine/seg_fa2_patch.py:install` (FP8 SEG-FA2 on FlashInfer) | `HERMES_SEG_FA2=0` | the module is still imported in golden for `SEG_TOKENS`, `Q_CHUNK`, `MAX_CHUNK` (`pth_seg_patch.py:87`) |
| `kv_compress.py` (K3), `kvx.py` + `kvx_core.py` + `csrc/kvx_cpu_attn.cpp` (KVX) | `HERMES_KVC=0`, `HERMES_KVX=0` | `libkvx.so` is still built into the image (`Dockerfile:13-15`) |
| `spa_patch.py`, `kernels/spa.py`, `kernels/spa_budget.py` (SPA, GRAY) | `HERMES_SPA=0` | guard: `compliance.py:68-70` |
| `mtp_window.py` (MTP-W) | `HERMES_MTP_W` / `HERMES_MTP_VOCAB` unset | guard: `compliance.py:71-74` |
| `final_layer_rows.py` | `HERMES_FINAL_LAYER_ROWS` unset | |
| `scheduler/ready_reserve.py` (S5) | `HERMES_READY_RESERVE=0`; also skipped when `HERMES_SLO=1` | `vllm_plugin.py:111` |
| `gdn_patches.py` (FlashInfer GDN SM80, tune-T) | `HERMES_GDN_FI_SM80=0`, `HERMES_GDN_TUNE_T` unset | |
| `kv_precision.py` (K scales, fake-quant) | unset | `dev_only` guard for fake-quant: `compliance.py:75-76` |
| `memory_patches.py:_patch_device_cap_torch_limit` | `HERMES_DEVICE_CAP_GIB` unset | |
| `trace.py`, `sched_prof.py`, `step_prof.py` (observation, compliance row 21) | all unset | `HERMES_STEP_PROF` and `HERMES_SCHED_PROF=2` need `dev_only` (`compliance.py:77-82`); the trace flags have no guard |
| `prewarm.py:_jit_prewarm_serve` | `jit_prewarm_mode: profile` | |
| SLO options S9 (`DEFER_S`), backfill, uniform, I-15 `KAPPA_KV`, `KAPPA_EMERG` | 0 / off | |

## 7. What the characterisation does not cover

`tests/characterization/test_characterization.py:19-26` lists these gaps:

- whether the patches fit and run on the real vLLM 0.34 classes (tensors, kernels, CUDA graphs, numerics, tokens);
- patches applied lazily at run time (model load, attention builders, runner);
- the API/SSE path (FE-TOK pieces, API-FLUSH yields);
- the real scheduler and KV manager under the controller (no n-gram drafts in the simulator, a 1088-token page
  assumed, modelled step times);
- the JIT prewarm subprocesses;
- real NVML and cgroup reads;
- memory use.

For the stages above this means:

- Stages 2, 7, 9, 10, 13 and 14 are covered only by their unit or correctness tests and by A100 runs of the image.
- The register-time patch order (section 3.4) and the launcher output (sections 1.1, 1.2, 3.2) are pinned exactly by
  the fixtures.

# Build 0 — audit of the submitted image `hermes:v1.3.0`

Audit run 2026-12-10 12:35–13:10 KST. Question: what does the image that failed the official evaluation on latency
actually run, restored from primary evidence (the image itself first, the repository only where it is byte-identical to
the image). No GPU was used, no server started, nothing pushed, no existing file modified.

Evidence classes used in every table:

| tag | meaning |
|---|---|
| **IMG** | read from the image in this audit: `docker image inspect` / `history`, file hashes, the launcher's `--dry-run`, CPU-only imports (`docker run --network none`, no `--gpus`) |
| **IMG-RUN** | earlier GPU runs of this image id on the dev RTX 5080 (16 GB, SM120), all with a **mounted dev config**, never the image's own config: EXP-068 (CUDA graphs, 32K context, 16 seqs, UVA weight offload), EXP-063 / 064 (eager, 262K context, 8 seqs), validate-image (eager). Functional evidence only |
| **A100-SRC** | A100 **80GB** PCIe pod, 2026-12-10: pip **source install** of identical `src/` (commits 10ff2ec / f88bd03), process mode, EMB-SO inactive, memory + step tracing on. Not the image, not the 40GB card |
| **REPO** | repository at commit cb7169f (used only for files proven identical to the image in 1.1) |
| **INF** | inferred, not observed |

## 0. Findings in short

1. Identity is consistent: image id = GHCR index digest, built from cb7169f, every installed `hermes` Python file and
   the config / entrypoint are byte-identical to that commit (1.1).
2. **The shipped combination has never been executed anywhere**: image + its own production config + an A100 + EMB-SO
   active + CUDA graphs + 262K context + 64 sequences. Image runs used dev configs on a 16 GB SM120 card; A100 runs
   used a source install without EMB-SO and with tracing on (1.2, 5).
3. The latency operating point is set by the config itself: `HERMES_SLO_KAPPA=9.0` (up to 9.5) of the 10x TPOT bound,
   no hard TTFT control, and a short-answer sprint widened from 32 tokens / 1.0 s to 128 tokens / 2.5 s (3.4, 4, 6).
4. Every fresh start JIT-compiles three kernels while serving (prewarm runs in `profile` mode only) (2, 6).
5. A non-root uid breaks the cache redirection of the entrypoint: Docker sets `HOME=/`, the `${HOME:-/tmp}` default
   never fires, and `import vllm.models.qwen3_5.nvidia.model` fails with `PermissionError: '/.cache'` (verified
   CPU-only on the image) (6).

## 1. Identity

| item | value | evidence |
|---|---|---|
| Local tags | `hermes:v1.3.0`, `ghcr.io/fusiontwo/fusiontwo1ssai:v1.3.0` | IMG |
| Image id = OCI index digest | `sha256:62987ac7efa5e960a17abb40a6dfd9fc8599ef10497f70e58dd0f2f7b6dbf9c3` (index, 856 bytes) | IMG (`.Descriptor`) |
| linux/amd64 manifest | `sha256:345180460362f7349883a7726b1a84c42e70f037fa10d159effbec2fa3cbfde2` | IMG (`inspect --platform linux/amd64`) |
| GHCR push | `v1.3.0: digest: sha256:62987ac7… size: 856`, 2026-12-10 11:24:33–11:24:41 KST, exit 0; amd64 manifest `sha256:34518046…`; workflow run 48456246884 success; release 11:24:56 KST | `artifacts/submissions/v1.3.0/push.log` (registry not re-queried) |
| Label `org.opencontainers.image.revision` | `cb7169f4d8c337d64984c88ddc6877f1ce21f543` (set by `make build` from `git rev-parse HEAD`; does not prove a clean tree, 1.1 does) | IMG |
| Build commit | cb7169f, committed 2026-12-10 04:18:54 KST | git |
| Build time | final layers 2026-12-10 04:19:02 KST; `COPY src` + pip install + both `.so` layers 2026-12-10 01:38:34–36 (cache of the rc1 build); `COPY pyproject.toml` layer 2026-12-09 12:37:27 (cache shared with v1.2.2) | IMG (`history`) |
| Base image | `vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd087eb4f6d261736967cc5cde974bd22ff4df50365f8fa419b6b4c484` (amd64 manifest); all 40 base layers are the first 40 of the image's 48 | IMG (layer comparison with the local base) |
| Base index digest | `sha256:20fdb089…` | Dockerfile comment only, not verified |
| Stack in the image | vLLM 0.34.0 (build commit 62d4bc3c), torch 2.14.0, triton 3.8.0, flashinfer 0.7.3, transformers 5.22.2, Python 3.12.3, CUDA 13.0.2 | IMG |
| Size | 36,288,391,644 bytes (base 36,285,568,311; own 8 layers add 2,823,333 bytes) | IMG |
| Config inside the image | `/opt/hermes/configs/production/submission.yaml`, name `v1.3.0-exact`, launcher `config_hash=8a1924ed2ab9399d` | IMG (`--dry-run`) |
| User / workdir / port | no `USER` (root), `/vllm-workspace`, 8000/tcp, no healthcheck | IMG |

### 1.1 Files in the image vs commit cb7169f

| path in the image | compared with | result |
|---|---|---|
| `/usr/local/lib/python3.12/dist-packages/hermes/**` (32 `.py`) | `git show cb7169f:src/hermes/**` | **byte-identical, 32 / 32** |
| same, `csrc/emb_gather.cpp`, `csrc/kvx_cpu_attn.cpp` | cb7169f | **not installed** (pyproject at cb7169f ships no package data). Present and identical in `/opt/hermes/src-pkg/src/hermes/csrc/` |
| `/opt/hermes/src-pkg/src/hermes/**` (34 files) | cb7169f | byte-identical, 34 / 34 |
| `/opt/hermes/configs/production/submission.yaml` | cb7169f | identical (`sha256:6a2aa6f1…`), also identical to the working tree at audit time |
| `/opt/hermes/entrypoint.sh` | cb7169f | identical (`sha256:25b59629…`), unchanged since v1.2.2 |
| `/opt/hermes/src-pkg/pyproject.toml` | cb7169f | identical (`sha256:a4239724…`), unchanged since 7665adf |
| `/opt/hermes/lib/libembso.so` (`d79563da…`), `libkvx.so` (`71f7c23c…`) | rebuilt in the image from `src-pkg` with the Dockerfile's commands | **bit-identical** to the shipped binaries |
| vLLM entry point | `hermes = hermes.engine.vllm_plugin:register` in `vllm.general_plugins` | present |

No file of the installed package differs from cb7169f. Cross-check of the previous submission: `hermes:v1.2.2`
(`sha256:1fd1ed17…`, label 7665adf) has its 28 `.py` files and its config identical to 7665adf.

### 1.2 Image vs repository / documents: mismatches

| # | mismatch | weight |
|---|---|---|
| M1 | The image's own config has **never been started on a GPU** in any recorded run. validate-image, EXP-063 / 064 / 066 / 067 / 068 all mount `configs/` and run a dev config (`provenance.json` of those runs has `config_path: null`; `server.log` line 2 names the dev file). Only the `--dry-run` of this audit resolved the shipped config inside the image | high |
| M2 | Every A100 number filed under v1.3.0 comes from a source install: EMB-SO **inactive** (15 of 16 requested features; `feature_check.py` MISMATCH on all 5 checked runs), `HERMES_MEM_TRACE_S=0.5` and `HERMES_STEP_TRACE=2` exported by the campaign scripts (absent from the image), host KV 28 GiB, process mode without container limits. Already documented in `docs/research/bubble_1210/README.md` 11.1; the config header inside the image still quotes those numbers without the caveat | high |
| M3 | Installed distribution is `hermes-serving 1.2.2` (pyproject not bumped). `launch._jit_prewarm_marker` asks for the version of `hermes`, which raises `PackageNotFoundError`, so the prewarm marker is not keyed on the hermes version as its docstring says (no effect in a fresh container) | low |
| M4 | Development tree at audit time (HEAD a78efb3) differs from the image in `pyproject.toml`, `server/launch.py`, `engine/vllm_plugin.py` and the new `engine/sched_prof.py` (diagnostics and packaging only). During the audit another session modified six more tracked files (among them `src/hermes/scheduler/slo_controller.py`, 12:55 KST). The working tree is not a description of the image | medium |
| M5 | `docs/status/feature_status.md` is organised around v1.0.4: it lists FP8 e4m3 KV, the `seg_fa2` flag and K3 as submitted and has no rows for what v1.3.0 runs (I-14 prefill, split-KV decode, I-13 / 16 / 17 / 18 / 19, sprint, JIT prewarm) | medium |
| M6 | Plugin log line `pth_seg: installed (… decode rows stock kernel …)` is wrong for this config: with `HERMES_PTH_DEC=1` decode rows use the HERMES split-KV kernel | low |
| M7 | `docs/compliance_matrix.md` row 17 says `CUDA_VISIBLE_DEVICES` selects one device: the image sets none (`NVIDIA_VISIBLE_DEVICES=all` from the base). Row 11 names a `--memory-cap-gib` launcher option: the launcher has `--config` and `--dry-run` only. Row 13h and the `fe_tok.py` docstring still call GDN-BV8 / FE-TOK dev or candidate features | low |
| M8 | Flags `HERMES_METRICS` and `HERMES_CONFIG_NAME` are exported and read by nothing in the package | none |

## 2. Entrypoint, startup sequence, Dockerfile

Dockerfile (`docker/hermes/Dockerfile` at cb7169f, matches `docker history`): `FROM` the pinned base; `COPY
pyproject.toml` and `src`; `pip install --no-deps` (asserts the plugin entry point); two `g++ -O3` builds
(`libkvx.so` with `-mavx2 -mfma -mf16c`, `libembso.so` without ISA flags); `COPY configs/production`; `COPY`
entrypoint; `ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 MODEL_PATH=/model
SERVED_MODEL_NAME=submission PORT=8000 HERMES_CONFIG=/opt/hermes/configs/production/submission.yaml`; `ENTRYPOINT
["/opt/hermes/entrypoint.sh"]`. No model, data or credentials (validate-image: PASS).

Entrypoint (8 lines): defaults for `MODEL_PATH`, `SERVED_MODEL_NAME`, `PORT`; `HOME=${HOME:-/tmp}`,
`XDG_CACHE_HOME=/tmp/.cache`, `VLLM_CACHE_ROOT=/tmp/.cache/vllm`, `TRITON_CACHE_DIR=/tmp/.cache/triton` (each only if
unset); `exec python3 -m hermes.server.launch --config "$HERMES_CONFIG"`.

| step | what happens | evidence |
|---|---|---|
| 1 | Launcher loads the config, runs the compliance guard (rejects quantization, speculative decoding, UVA offload, SPA without ack) | REPO; IMG dry-run: no errors |
| 2 | **JIT prewarm, `profile` mode**: the Triton cache dir is empty in a fresh container, so the launcher starts itself once more with `HERMES_JIT_PREWARM=1` (timeout 900 s). That child plans memory, execs `vllm serve`, loads the model, runs vLLM's memory-profiling pass, writes the marker `/tmp/.cache/triton/.hermes_prewarm_9bcf2e222345ccd6` and kills its own process group. The API never becomes ready in this pass | REPO; IMG-RUN (EXP-068 lines 1–116); A100-SRC |
| 3 | Launcher waits up to 30 s until NVML shows no compute process, then reads NVML used memory, creates a CUDA context for `torch.cuda.mem_get_info()` and computes the memory plan (3.5) | REPO |
| 4 | Host KV plan from the cgroup limit and `MemAvailable` (3.6) | REPO; IMG dry-run |
| 5 | `os.execvpe("vllm", argv, env)`: vLLM API server becomes PID 1, engine core is a child; the plugin's `register()` runs in every process | IMG-RUN |
| 6 | Model load; embedding table moved to pinned host memory; SEG-FA2 scratch and split-KV buffers allocated while the model is built; vLLM warmup; CUDA graph capture; KV pool sized from the free memory after warmup; host KV connector created | IMG-RUN; A100-SRC |
| 7 | Serving. Kernels **not** covered by step 2 are compiled on first use (vLLM `jit_monitor` warnings): `_merge_kernel` and `kernel_unified_attention` on the first long prefill, `_fused_gdn_gated_rms_norm_kernel` on a later mixed step (A100), `store_cache_checkpoints_kernel` (dev) | A100-SRC 5 of 5 runs checked; IMG-RUN EXP-068: 3 warnings |

`jit_prewarm_mode: full` (a second pass that serves synthetic requests on 127.0.0.1 to compile exactly those kernels)
is implemented in the image and **not enabled**; no log anywhere contains its marker line.

| start measured | prewarm pass | ready after | evidence |
|---|---:|---:|---|
| A100 80GB PCIe pod, empty caches, source install | 176 s | 298 s | A100-SRC `official-v130-cold` |
| dev RTX 5080, this image, CUDA graphs | 65 s | 168 s | IMG-RUN EXP-068 |
| dev RTX 5080, this image, eager, `--cap-drop ALL`, `--network none`, `/model` ro, root, `--ipc=host` | 52 s | 112 s (restart with marker: 50 s) | IMG-RUN validate-image |

## 3. Resolved runtime configuration

### 3.1 `vllm serve` argv

Printed by `python3 -m hermes.server.launch --dry-run` inside the image (IMG); the dry-run skips the GPU memory plan,
so the last flag is taken from the code and from the A100-SRC log of the same resolved config (same `config_hash`).

```
vllm serve /model --served-model-name submission --host 0.0.0.0 --port 8000 --dtype bfloat16
  --language-model-only --enable-prompt-embeds --enable-prefix-caching
  --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN
  --max-model-len 262144 --max-num-seqs 64 --max-num-batched-tokens 8192
  --generation-config vllm --max-logprobs 0 --renderer-num-workers 4
  --cache-aware-admission-window 64 --cache-aware-admission-threshold 0.0
  --kv-offloading-backend native --kv-offloading-size <H>
  --gpu-memory-utilization <U>
```

`<H>` = host KV GiB: 4 on the dev host (dry-run), 28 on the pod, 32 on a host with >= 96 GiB usable (3.6).
`<U>` = 0.271 on the 80 GB pod; on a 40 GB card about (22.3 − driver reservation) / CUDA total, NOT MEASURED.

### 3.2 HERMES environment (IMG, dry-run `features` line, 36 keys)

| group | values |
|---|---|
| paths on | `HERMES_EMBED_ON_CPU=copy`, `HERMES_PTH_SEG=1`, `HERMES_PTH_LLDCE=1`, `HERMES_PTH_DEC=1`, `HERMES_SLO=1`, `HERMES_PREFIX_DEFER=1`, `HERMES_PREFIX_PIN=1`, `HERMES_HOSTKV_PRIVATE=1`, `HERMES_EXPANDABLE_SEGMENTS=1`, `HERMES_FE_TOK=1`, `HERMES_EMB_SO=1`, `HERMES_GDN_BV8=1` |
| paths off | `HERMES_SEG_FA2=0`, `HERMES_KVC=0`, `HERMES_LLDCE=0`, `HERMES_KVX=0`, `HERMES_SPA=0`, `HERMES_READY_RESERVE=0`, `HERMES_GDN_FI_SM80=0` |
| scheduler | `HERMES_SLO_KAPPA=9.0`, `HERMES_SLO_KAPPA_MAX=9.5`, `HERMES_SLO_SPRINT=128`, `HERMES_SLO_SPRINT_T=2.5`, `HERMES_SLO_OVERCOMMIT=1`, `HERMES_SLO_OC_PACE_IDLE=1`, `HERMES_SLO_SIB_RESERVE=1`, `HERMES_SLO_BANK=1` |
| kernels | `HERMES_PTH_DEC_TILE=64`, `HERMES_PTH_DEC_WARPS=4`, `HERMES_PTH_DEC_STAGES=2`, `HERMES_PTH_DEC_WAVES=8`, `HERMES_PTH_SEG_CHECKS=2`, `HERMES_SEG_FA2_PACK_ROWS=2048` |
| other | `VLLM_HTTP_TIMEOUT_KEEP_ALIVE=75`, `HERMES_METRICS=1`, `HERMES_CONFIG_NAME=v1.3.0-exact` |
| not set | `HERMES_DEVICE_CAP_GIB` (config has no `device_cap_guard`), every `HERMES_*TRACE*` / `HERMES_STEP_PROF`, `OMP_NUM_THREADS`, `TOKENIZERS_PARALLELISM`, `CUDA_VISIBLE_DEVICES`, `FLASHINFER_WORKSPACE_BASE` |

Passed on unchanged: the image `ENV` (offline flags, `MODEL_PATH`, `SERVED_MODEL_NAME`, `PORT`) and the entrypoint's
cache variables.

### 3.3 Item by item

| item | what the image does | evidence |
|---|---|---|
| Attention backend | vLLM `TRITON_ATTN` (KV write, metadata, CUDA graphs) with two HERMES replacements below | IMG config; IMG-RUN and A100-SRC log `Using AttentionBackendEnum.TRITON_ATTN backend` |
| Prefill attention (query length > 1) | HERMES SEG-FA2 on the int8 cache: Triton `_gather_dequant_kernel` (int8 x per-token-head scale into a BF16 scratch, 16,384-token segments, 8,192-row query chunks), vLLM's bundled FlashAttention-2 non-paged kernel (`flash_attn_varlen_func(fa_version=2)`), Triton `_merge_kernel` (exact LSE merge); KV packing for chunks of at most 2,048 rows | REPO `engine/pth_seg_patch.py`, `kernels/seg_fa2.py`; IMG-RUN `pth_seg: installed`, `SEG-FA2 scratch allocated (segment 16384, max chunk 8192)` |
| Prefill, last layer (31) | LL-DCE: only the last 2 rows of each request are attended; paused while a request needs prompt logprobs | REPO; IMG-RUN `lldce: installed (enabled=True)` |
| First 2 long prefill calls | stock `kernel_unified_attention` runs as well (online agreement check, limit rel L2 0.02; observed 2.6e-3 / 3.0e-3 dev, 2.9e-3 / 3.3e-3 A100). This is the call that JIT-compiles the stock kernel while serving | IMG-RUN; A100-SRC |
| Decode attention (decode rows of mixed steps and pure-decode batches inside FULL CUDA graphs) | HERMES split-KV kernel `_pth_decode_split` + `_pth_decode_merge` (tile 64, warps 4, stages 2, waves 8, max seqs 64, max splits 256; 256 … 8 splits by batch size) | IMG-RUN `pth_seg: split-KV decode kernel on (…)` under CUDA graphs |
| Attention fallback | stock vLLM Triton unified kernel (64 softmax segments up to 8 sequences) | REPO |
| Gated DeltaNet, prefill | on SM80: vLLM's `Triton/FLA GDN prefill kernel (requested=auto)`; `HERMES_GDN_FI_SM80=0`. On the dev SM120 card vLLM picks FlashInfer instead, so image runs did not exercise the A100 path | A100-SRC; IMG-RUN |
| Gated DeltaNet, decode | vLLM packed recurrent kernel with value tile BV = 8 on SM80 (GDN-BV8 source patch; the branch tests `is_device_capability(80)` = exactly SM80) | IMG (anchor found once in the image's vLLM); IMG-RUN `GDN-BV8 installed`; branch itself only A100-SRC |
| KV precision / format | `int8_per_token_head`: int8 values + one fp32 scale per token and KV head; block 1,088 tokens; 4 cache groups | IMG config; IMG-RUN; A100-SRC |
| K3 (non-exact KV eviction) | **off** (`kv_compress: false`, `HERMES_KVC=0`); code present | IMG |
| I-14 | **on** (`pth_seg`, split-KV decode, LL-DCE) | IMG; IMG-RUN |
| Overcommit admission (I-13) | **on**, reserve 2 blocks per running request; pacing also with no decode running (I-18, idle wait 2.0 s, then stock vLLM) | IMG; IMG-RUN EXP-063 / 064 (`oc_admits` 4 / 5, `oc_paced` 2,055 / 2,363) |
| Prefix-family reservation (I-17) | **on**: at most 32 blocks, siblings with at most 4,096 tokens left, +2 state pages each, leader within 16,384 tokens of the junction, 8 s per request, 2 s back-off | IMG; IMG-RUN |
| Prefix defer (S3) + junction pin (I-16) | **on**: min 2 shared blocks, max hold 600 s; pin 30 s, at most 15 % of the pool | IMG; IMG-RUN |
| FE-TOK | **on**: prompts of at least 65,536 characters, 8 pieces, `encode_batch`; 4 renderer workers. Use of the fast path per request is not logged | IMG; IMG-RUN `fe_tok: installed` |
| EMB-SO | **on**: `/opt/hermes/lib/libembso.so`, pool `min(8, cpu_count − 2)` threads, 30 us spin, pool used from 1,024 rows | IMG; IMG-RUN `EMB-SO … active (8 pool threads)` |
| GDN-BV8 | **on** (installed); effective only on SM80 | see above |
| Scheduler | S6 metric-exact SLO controller with EDF, bank-and-spend, sprint (3.4) | IMG-RUN `slo: installed (…)` |
| `max_num_seqs` / `max_num_batched_tokens` | 64 / 8,192 | IMG |
| Effective prefill chunk | 7,616 tokens (7 blocks of 1,088), less when the TPOT allowance or free blocks limit the step | A100-SRC (150 of 169 prefill steps at 7,616 in `official-v130-cold`); IMG-RUN |
| CUDA graphs | `FULL_AND_PIECEWISE`, breakable CUDA graph auto-enabled, no torch.compile. With 64 seqs: capture sizes 1, 2, 4, 8, 16, 24, … 128 (19 piecewise), 11 full (up to 64), 9 s, 0.26 GiB | A100-SRC. Image run (16 seqs): 7 piecewise + 5 full |
| SSE streaming | vLLM defaults (`stream_interval` 1, one API server process); HERMES changes only the keep-alive (75 s instead of 5 s); no stream patch active | IMG (vLLM source defaults); A100-SRC non-default args |

### 3.4 Scheduler parameters (S6), effective values

Config values from the image; the rest are code defaults at cb7169f; the image's own startup line (EXP-068) echoes the
starred ones.

| parameter | value | role |
|---|---|---|
| `KAPPA`* / `KAPPA_MAX`* | **9.0 / 9.5** | per-request mean-TPOT target = kappa x predicted batch-1 decode step; raised towards 9.5 under TTFT pressure |
| `TTFT_TARGET`* | 6.0 | projected TTFT / single-run ratio at which kappa starts to rise (half way: 3.0) |
| `SAFETY`* / `MARGIN_S` | 0.85 / 0.003 s | fraction of the allowance a step may use |
| `DEC_CAP_S` | 0.04 s | upper bound of the predicted decode step (target at most 0.36–0.38 s per token) |
| `MIN_PREFILL`* / `READY_MAX_TOKENS`* / `WINDOW` | 64 / 4,096 / 64 | smallest prefill slice / "ready" remainder / waiting-queue window |
| `EDF` / `EDF_FACTOR` | on / 10 | cold waiting documents ordered by arrival + 10 x predicted cold prefill |
| `SPRINT`* / `SPRINT_T`* / `SHORT_MAX`* | **128 tokens / 2.5 s / max_tokens <= 128** | while a short request sprints, a step decodes only sprinting requests: no prefill, other decodes pause |
| `OVERCOMMIT`* / `OC_RESERVE` | on / 2 | I-13 |
| `OC_PACE_IDLE`* / `OC_IDLE_WAIT_S` | on / 2.0 s | I-18 |
| `SIB_RESERVE`* (+ `MAX` 32, `REST_MAX` 4,096, `EXTRA` 2, `NEAR` 16,384, `MAX_S` 8, `BACKOFF_S` 2.0) | on | I-17 |
| `BANK`* / `BANK_FRAC`* / `BANK_MAX_STEPS`* | on / 0.9 / 32 | I-19: decode-only steps until the allowance covers 90 % of the schedulable chunk |
| `BACKFILL`* / `UNIFORM`* / `KAPPA_KV` / `VICTIM_MIN_DEBT` / `TMAX_S`* | off / off / 0 / off / 0 | implemented, disabled |
| step-time model priors | decode 16.2 ms + 0.2 ms / seq + 12.6 ms / Mtok; mixed 20 ms + 73.5 ms / Ktok + 0.84 s / Gtok^2 | refit online every 8 steps, trimmed |
| vLLM side | `cache_aware_admission_window 64`, threshold 0.0; `scheduler_reserve_full_isl` default | IMG argv |

Failure behaviour: any exception in `plan_step`, the shape bookkeeping or the update hook sets `failed` and the process
continues with **stock vLLM scheduling** for the rest of its life (one log line).

### 3.5 GPU memory plan and KV capacity

| quantity | value | evidence |
|---|---|---|
| Budget | `min(24 − 1.7, free − 1.7) − (NVML total − CUDA total)` GiB; `gpu_memory_utilization = budget / CUDA total` (clamped 0.05 … 0.95) | REPO `launch.memory_plan`; config `memory_cap_gib 24`, `memory_margin_gib 1.7`, `count_driver_reserved`, `expandable_segments` |
| 80 GB pod | free 78.84, driver reservation 0.749, budget 21.55 GiB, utilization 0.271 | A100-SRC |
| Non-KV use at that budget | 15.26 GiB weights + non-torch, 0.98 GiB transient, 0.26 GiB CUDA graphs | A100-SRC |
| KV pool | **274 blocks = 4.62 GiB = 290,799 tokens** (1.11 x one 262,144-token request) | A100-SRC |
| Dependence on free memory | above 24 GiB free: constant. Below: each 0.1 GiB less costs about 6 blocks (about 6.4K tokens). vLLM refuses to start when one 262,144-token request no longer fits, i.e. about 27 blocks (0.45 GiB) below the pod's pool: about 23.5 GiB free with the pod's reservation | INF from the pod log; 40 GB card NOT MEASURED |
| Own peak | 22.77–22.80 GiB (device 23.16–23.18 with the pod host's 0.414 GiB blip) | A100-SRC |
| Device-level cap guard | **not enabled** (`device_cap_guard` absent): vLLM's own torch cap applies (`Torch may reserve up to 73.14 GiB` on the pod). The 24 GiB rule rests on the plan's margin alone | IMG; A100-SRC |
| NVML missing | driver reservation counted as 0: budget 0.5–0.75 GiB larger | REPO |

### 3.6 CPU-side settings

| item | value | evidence |
|---|---|---|
| Embedding table | 248,320 x 4,096 BF16 = 1.89 GiB in pinned host memory (`embed_on_cpu: copy`), GPU copy released; rows reach the GPU by explicit copies | IMG-RUN |
| Host KV tier | wanted 32 GiB; granted `min(32, 0.5 x usable − 16)` GiB with usable = `min(cgroup limit − cgroup usage, MemAvailable)`; disabled below 4 GiB or when host memory is unknown; private pinned tensor (no `/dev/shm`) | REPO; IMG dry-run |
| Host KV by host | no cgroup limit, 1 TB: 32 GiB. Limit 96 / 64 / 48 / 40 GiB with nothing used: 32 / 16 / 8 / 4 GiB; 32 GiB: disabled. The real start runs after the prewarm, when the model's page cache (14–21 GiB) is already in `memory.current` (EXP-068: 0.48 GiB before, 14.4 GiB after), so a limit of 64 GiB leaves about 6 GiB and about 56 GiB disables the tier | IMG (`host_kv_plan` evaluated in the image); IMG-RUN; INF for the last clause |
| Host KV use | writes observed; **no read back (external prefix hit) in any run**, image or A100 | IMG-RUN; A100-SRC |
| Torch threads in the engine | vLLM reduces them to 1 (`Reducing Torch threads from 252 to 1`): the synchronous embedding gather is single-threaded | A100-SRC |
| Threads sized from the CPU count | EMB-SO pool `min(8, os.cpu_count() − 2)` = 8 (host count, not the container's quota); tokenizer `encode_batch` uses the Rayon default (all logical CPUs); 4 renderer workers (fixed) | REPO; IMG-RUN |

## 4. v1.2.2 -> v1.3.0

Config diff (non-comment lines, `configs/archive/v1.2.2_submission.yaml` = the v1.2.2 image's config, verified):

| key | v1.2.2 | v1.3.0 |
|---|---|---|
| `name` | `v1.2.2-i14-oc` | `v1.3.0-exact` |
| `vllm_args.renderer_num_workers` | (default 1) | 4 |
| `hermes.memory_margin_gib` | 0.8 | 1.7 |
| `HERMES_SLO_SPRINT` / `HERMES_SLO_SPRINT_T` | 32 / 1.0 | 128 / 2.5 |
| `HERMES_FE_TOK`, `HERMES_EMB_SO`, `HERMES_GDN_BV8` | absent | 1 |
| `HERMES_SLO_OC_PACE_IDLE`, `HERMES_SLO_SIB_RESERVE`, `HERMES_PREFIX_PIN`, `HERMES_SLO_BANK` | absent | 1 |

Unchanged: kappa 9.0 / 9.5, I-14 kernels and their launch parameters, overcommit, 64 seqs, 8,192 batched tokens, host
KV 32 GiB, entrypoint, image `ENV`, base image.

Code diff 7665adf -> cb7169f in `src/hermes` (13 files, +1,875 / −127), runtime effect only:

| feature | change | effect in the image |
|---|---|---|
| FE-TOK | new `engine/fe_tok.py`: `BaseRenderer._tokenize_prompt` splits long prompts at safe newlines and encodes the pieces in one `encode_batch` | on |
| EMB-SO | new `engine/emb_so.py` + `csrc/emb_gather.cpp`: ids D2H, C++ host function, H2D, all stream-ordered; the engine thread no longer waits for the GPU before each step | on (image only; never on an A100) |
| GDN-BV8 | new `engine/gdn_bv8.py`: recompiles one vLLM function with an SM80 branch | on |
| Sprint | same code, window 32 tokens / 1.0 s -> 128 tokens / 2.5 s | config |
| I-17 | `sibling_reserve`, `sibling_step` and a reserve term in the overcommit credit and the pacing | on |
| I-18 | `oc_must_pace`: prefill paced by free blocks also with no decode running; empty steps for at most 2 s | on |
| I-16 | `prefix_defer`: pin of the GPU hit pages of released siblings; a wrapper around `Scheduler.schedule` | on |
| I-19 | banking branch in `plan_step` | on |
| Memory margin | 0.8 -> 1.7 GiB: about 0.9 GiB less budget, KV pool 290,799 tokens (v1.2.2 own peak 23.76 GiB, v1.3.0 22.77–22.80 GiB) | config |
| JIT prewarm | condition "cache empty" -> "cache empty or this build's marker missing"; `full` serving mode added | profile mode as before; `full` off |
| Launcher | `HERMES_BIND_HOST`; `HERMES_KVC` may now be set on the I-14 path; guard against `HERMES_STEP_PROF` | no effect |
| Split-KV decode kernel | optional `PAGE_SCALAR` / `EARLY_V` variants, `max_splits` passed through | defaults: same kernel as v1.2.2 |
| K3 on I-14, `KAPPA_KV`, `VICTIM_MIN_DEBT`, step profiler, step trace v2, stream trace | new code | all off |

## 5. Status matrix

Columns: **active** = active in the submitted image (config in the image and an activation line in a run of the image);
**disabled** = implemented, off; **fallback** = what serves instead when the feature cannot run; **functional** = where
it ran without error; **A100 perf** and **accuracy + SLO** = where measured. "source install" = A100 80GB PCIe pod,
pip install of the same sources, not the image; W03 x3 = `w03-x5-1`, `w03-exact-r2`, `w03-exact-r3` (0.2499 / 0.2529 /
0.2482 QPS, VALID against the SXM4 and the same-pod reference, 0 violations, mean ratio 1.001–1.003, min 0.87–0.93).
Official sample and held-out results of the same config are in 6, R2. No row has an A100 **40GB** measurement and no
row has an A100 measurement of the image.

| feature | active | disabled | fallback | functional | A100 perf | accuracy + SLO |
|---|---|---|---|---|---|---|
| int8 per-token-head KV, Triton backend, CUDA graphs | yes | | | EXP-068 (graphs), EXP-063 / 064 (eager, 262K) | W03 x3 (source install, not the image) | W03 x3 (source install) |
| I-14 prefill (SEG-FA2 on int8 KV, packing) | yes, checks 2 / 2 passed | | stock Triton prefill, for the process (documented 1.7K vs 9.1K tok/s) | EXP-068, 063, 064 | W03 x3 (source install) | W03 x3 (source install) |
| I-14 split-KV decode | yes | | stock Triton decode | EXP-068 (inside graphs) | W03 x3 (source install) | W03 x3 (source install) |
| LL-DCE on I-14 | yes | | full last-layer rows | EXP-068, 063, 064 | W03 x3 (source install) | W03 x3 (source install) |
| JIT prewarm, profile mode | yes | | real start compiles in its profiling pass (+2.2 GiB, may fail the 262K KV check) | EXP-068, validate-image | start 298 s (source install) | n/a |
| JIT prewarm, full mode | | yes | | unit tests with a stub server | NOT MEASURED | NOT MEASURED |
| Embedding on CPU (`copy`) | yes | | | EXP-068, 063, 064 | W03 x3 (source install) | W03 x3 (source install) |
| EMB-SO | yes, 8 threads | | synchronous gather; after a runtime error pageable staging + synchronous H2D | EXP-068 (with graphs), EXP-063 / 064, validate-image; pod: unit tests only | **NOT MEASURED** (inactive in all 28 pod runs that requested it) | **NOT MEASURED** on an A100 |
| FE-TOK + 4 renderer workers | installed; fast-path use not logged | | single-thread tokenizer, per request, silent | EXP-068, 063, 064; fuzz 8,081 texts | W03 x3 as part of the bundle (source install); alone NOT MEASURED | W03 x3 (source install) |
| GDN-BV8 | installed; the SM80 branch cannot run on the dev card | | stock tile | install only (image); 6 / 6 bitwise tests (dev), SM80 tests on the pod | W03 x3 as part of the bundle (source install); alone NOT MEASURED | W03 x3 (source install) |
| GDN prefill on FlashInfer SM80 | | yes | | A100 probe, 12-08 | NOT MEASURED for this config | NOT MEASURED |
| S6 SLO controller + EDF | yes | | stock vLLM scheduling after any controller exception | EXP-068, 063, 064 | W03 x3 (source install) | W03 x3 (source install) |
| Sprint 128 tokens / 2.5 s | yes (`sprint_steps` 65–196) | | | EXP-068, 063, 064 | W03 x3 (source install) | W03 x3 (source install) |
| I-13 overcommit admission | yes | | vLLM whole-prompt admission | EXP-063 / 064 (not reached in EXP-068) | W03 x3 (source install) | W03 x3 (source install) |
| I-18 pacing with no decode | yes | | stock vLLM after 2 s (self-preemption possible) | EXP-063 / 064 (1 step each) | W03 x3 (source install) | W03 x3 (source install) |
| I-17 sibling reserve / step | yes | | none (errors ignored) | EXP-068, 063, 064 | W03 x3 (source install) | W03 x3 (source install) |
| S3 prefix defer | yes | | hold ends after 600 s | EXP-068, 063, 064 | W03 x3 (source install) | W03 x3 (source install) |
| I-16 junction pin | yes (11 pins in EXP-068) | | no pin (cap, lookup error) | EXP-068 | W03 x3 (source install) | W03 x3 (source install) |
| I-19 banking | yes (`bank_steps` 740–856) | | | EXP-068, 063, 064 | W03 x3 (source install) | W03 x3 (source install) |
| Host KV tier, private pinned | yes at 4 GiB; 32 GiB never run | | tier off when host memory is short or unknown: evicted prefixes are prefilled again | writes only; no read back in any run | 28 GiB (source install); read path NOT MEASURED | W03 x3 (source install) |
| Memory plan: margin 1.7, driver reservation, expandable segments | yes | | | EXP-068, validate-image | own peak 22.77–22.80 GiB (source install, 80 GB card) | memory gate, W03 x3 (source install) |
| Device cap guard | | yes | | unit tests | NOT MEASURED | NOT MEASURED |
| K3 KV eviction (K3-I14) | | yes | | dev EXP-056; A100 research runs | 0.2663 / 0.2703 (source install, research arm) | 1 of 7 runs flipped a tie question |
| KVX, SPA, `seg_fa2` FP8 path, S5 ready reserve, EASY backfill, uniform mixing, `KAPPA_KV`, victim order | | yes | | earlier experiments | not part of this config | not part of this config |
| Step / memory / stream traces, step profiler | | yes | | | **on in every A100 run** (memory trace 0.5 s, step trace 2) | |

## 6. Open risks on the evaluation host

Host: 2 x EPYC 7543, 1 TB RAM, A100 40GB PCIe, `--cap-drop ALL`, read-only `/model`, no internet; uid, root
filesystem writability, cgroup limits and the single-run reference are not published.

| # | risk | evidence | consequence |
|---|---|---|---|
| R1 | The shipped combination was never run (1.2 M1, M2) | IMG-RUN and A100-SRC provenance | every latency number is from a different build or card; EMB-SO changes the engine thread's timing in every step, with CUDA graphs it ran only on the dev card (25 requests) |
| R2 | Latency margin set to 9.0–9.5 of 10 by config, measured margins thin or negative depending on the reference | A100-SRC gates: W03 worst TTFT 9.57 / 9.70 / 9.62x (SXM4 reference), 8.3–8.4x (same pod). Official sample: cold SXM4 reference TPOT 9.78x VALID and 14.75x INVALID (a 5-token answer); same-pod cold reference VALID twice (TTFT 3.3–3.7x, TPOT 4.4–4.6x); **warm reference INVALID twice, 13 and 14 violations (10–11 TTFT, 3 TPOT), worst TTFT 30.6x / 38.9x, TPOT 19.75x / 20.67x**. Held-out burst `h10-exact`: 45 of 54 requests over the TTFT limit (worst 274x) against the 12-08 `h10-ref` single run | an evaluator whose single run sees warm prefixes, or a faster reference card, turns the designed margin into violations. The internal 8x gate was failed and waived |
| R3 | Sprint window 4x longer in tokens, 2.5x in time than v1.2.2 | REPO: the sprint branch of `plan_step` returns before the allowance loop: non-sprinting decodes get no token and their TPOT allowance is not consulted; no prefill runs | with many short answers in a row, running summaries pause and waiting documents start later (TTFT). Effect in isolation NOT MEASURED |
| R4 | JIT compilation while serving after every fresh start | A100-SRC, 5 of 5 runs: first chunk 0.72–0.83 s, second 0.96–1.90 s (steady 0.51–0.69 s); the mixed step with the GDN norm kernel 0.12–0.34 s (steady about 0.015 s) | about 1–2 s on the first request's TTFT; one stall of 0.1–0.3 s for whatever decodes then, large against the 10x limit of a few-token answer. `jit_prewarm_mode: full` exists and is off |
| R5 | Non-root uid | IMG, CPU-only, `--user 12345:12345 --cap-drop ALL`: `HOME=/`, the entrypoint default does not apply; `import flashinfer`, `import vllm.models.qwen3_5.nvidia.model` and `last_layer_dce.install()` raise `PermissionError: '/.cache'`; all three import with `HOME=/tmp`. `/tmp` and `/dev/shm` are writable, `/root` and `/opt/hermes` are not | at least LL-DCE off (logged, 4–7 % of a cold prefill); whether vLLM starts at all or uses its generic Qwen3.5 implementation was not tested (needs a GPU). Stock vLLM images share the import problem |
| R6 | Read-only root filesystem | INF: every cache is under `/tmp` or `$HOME` (Triton, vLLM, torch, FlashInfer workspace `~/.cache/flashinfer`, `~/.config/vllm`) | without a tmpfs on `/tmp` no kernel can be compiled: start fails. validate-image never used `--read-only` or `--user` |
| R7 | Host memory sizing | 3.6 | a cgroup limit below about 96 GiB silently shrinks the host tier, below about 56 GiB disables it; with no limit the server pins 32 + 1.9 GiB at start (32 GiB never tried; 28 GiB on the pod) |
| R8 | Free GPU memory at start and start time | 3.5; start 298 s on the pod | less than 24 GiB free shrinks the KV pool (TTFT under load); below about 23.5 GiB the server does not start. The model is read twice (prewarm, real start); a readiness limit under about 5 minutes fails |
| R9 | Thread counts taken from the host | 3.6 | with a CPU quota or cpuset the 8 EMB-SO workers (spin 30 us) and Rayon's per-CPU pool compete with the engine thread and the API process; Python 3.12 `os.cpu_count()` ignores the quota |
| R10 | EMB-SO behaviour on SM80 at 262K / 64 seqs unknown; its error path is slower than v1.2.2 | REPO: after a runtime error no pinned ring exists, the gather uses pageable memory and a synchronous H2D copy | silent slow path for the rest of the process |
| R11 | No device-level cap guard; NVML failure removes the reservation term | 3.5 | memory, not latency |
| R12 | Step-time model starts from A100 80GB / SXM4 priors and is fitted online; a controller exception switches to stock scheduling | REPO | first tens of steps on the 40 GB PCIe card use priors; stock scheduling was measured at 27–72x TPOT (model) |
| R13 | If the evaluator enforces the cap with a process on the same card, the launcher's NVML wait after the prewarm never sees 0 | REPO `device_used_before_us` | +30 s start, nothing else |

### 6.1 Silent-fallback points (one log line, serving continues)

| point | trigger | slower path |
|---|---|---|
| `pth_seg` prefill | setup error, agreement check >= 0.02, any exception | stock Triton prefill for the process |
| `pth_seg` per call | chunk > 8,192 rows, unsupported attention options | stock kernel for that call, counter only |
| split-KV decode | any exception | stock decode for the process |
| LL-DCE | import or config check fails, prompt logprobs requested | all rows of layer 31 |
| EMB-SO | library missing, runtime error | synchronous gather; pageable variant after a runtime error |
| FE-TOK | renderer source differs, tokenizer layout differs, no safe split, truncation, exception | stock tokenizer, per request, no log line unless an exception |
| GDN-BV8 | anchor not found; any card that is not exactly SM80 | stock tile |
| SLO controller | any exception in planning or bookkeeping | stock vLLM scheduling for the process |
| EDF, sibling step, sibling reserve, overcommit credit / pacing | exception | that policy skipped for the step (first error logged) |
| I-18 | prefill cannot advance for 2.0 s | stock vLLM step (may preempt the prefill itself) |
| Prefix defer / pin | hold over 600 s, pin cap, lookup error | request admitted without the hit / without a pin |
| Host KV tier | host memory unknown or under 4 GiB allowed; vLLM spec class missing | tier off / shared `/dev/shm` region |
| Expandable segments | allocator call fails | smaller KV pool |
| JIT prewarm | child fails or times out (900 s), marker not writable | real start proceeds with cold caches |
| Memory plan | NVML unavailable | driver reservation not subtracted |

## Appendix: how the image was read

```
docker image inspect hermes:v1.3.0            # id, labels, env, layers; --platform linux/amd64 for the manifest
docker history --no-trunc hermes:v1.3.0
git archive cb7169f src pyproject.toml docker/hermes configs/production configs/archive | tar -x -C <scratch>
docker run --rm --network none --entrypoint bash hermes:v1.3.0 -c '<sha256sum of package files, config, entrypoint>'
docker run --rm --network none --entrypoint bash hermes:v1.3.0 -c 'python3 -m hermes.server.launch --dry-run'
docker run --rm --network none --cap-drop ALL --user 12345:12345 --entrypoint bash hermes:v1.3.0 -c '<imports>'
python3 benchmarks/evaluation/feature_check.py <run dir> --no-write     # working-tree copy; cross-checked with grep
```

Logs read: `results/dev-rtx5080/exp068-v130-image-graph`, `exp063-…`, `exp064-…`,
`artifacts/validate/hermes_v1.3.0-20261210-041939`, `artifacts/release_check/20261210-041915`,
`results/a100pod/20261210/{official-v130-cold,official-exact,w03-x5-1,w03-exact-r2,w03-exact-r3,h10-exact}` and
`ledger.tsv`. Not done: any GPU run, any registry query, any check on an A100 40GB card.

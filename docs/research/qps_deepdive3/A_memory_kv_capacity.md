# Track A: GPU memory efficiency and KV capacity under the 24 GiB cap

Round 3 deep dive, 2026-12-08. Scope: raise the usable KV pool of the production config (v1.0.4 =
`configs/production/submission.yaml`) from the **~280K tokens measured on the A100 today** toward **450K+**, without
breaking the 24 GiB cap or the accuracy rules. This round extends `docs/research/literature_matrix.md`,
`docs/research/sota_2025/{B,C,D}` and `docs/research/qps_deepdive2/`. Works already covered there are cited only for
what they add on **memory/capacity**.

Evidence markers:
- **[CODE]**: read in the vLLM v0.34.0 source. The local tree `/home/yereum/src-cache/vllm-v0.34.0` was checked
  byte-identical to the image (`extensible_kv_cache.py` md5 `22ffa98c…` in both `hermes:v5spa` and the local tree).
  The image ships torch 2.14.0+cu130 and Triton 3.8.0.
- **[LOG]**: from our server logs. The A100 numbers come from the task brief (A100 80 GB pod with the cap emulated) and
  commit a0c6928. Dev numbers are from `results/dev-rtx5080/*/server.log`.
- **[EST]**: my arithmetic, not measured. No GPU job was run for this report.
- **[V]/[PV]**: the paper/repo page was opened / partially opened (venue, numbers, code paths).

Unit used throughout: FP8 KV = 8 attention layers × 2 × 4 heads × 256 × 1 B = **16 KiB/token**, so **1 GiB = 65,536
tokens**. vLLM's hybrid block = **1088 tokens = 17 MiB** (8 tensors × 2.125 MiB).

---

## 0. Summary

| # | Action (exact unless noted) | Effort | GiB recovered [EST] | KV tokens [EST] | Risk |
|---|---|---|---|---|---|
| 1 | **Accounting fixes.** (a) Stop subtracting SEG-FA2 scratch twice. (b) `max_logprobs: 0`, which drops the 1024×248320 prompt-logprob logits block that vLLM's sizing step allocates and serving never does. | 0.5 day, launcher + config | 0.34 + ~0.45 = **~0.8** | **+52K** | very low |
| 2 | **Allocator fragmentation.** `expandable_segments` for the engine-core worker's torch allocator, set in the plugin after vLLM's config check. Fallback: patch vLLM to keep only the allocated peak plus slack and let the allocator's release-and-retry absorb fragmentation. | 1 day + A100 check | 0.3–0.8 | **+20..52K** | medium (CUDA-graph and allocator interplay must be checked on the A100) |
| 3 | **Activation and workspace diet at the same 8192-token step.** Sequence-chunked MLP (MsT-style custom op); FlashInfer workspace 512→~160 MiB with a q-chunked FI fallback; `FULL_DECODE_ONLY` graphs with capture ≤64. | 3–4 days | 0.55–0.85 | **+36..56K** | low–medium |
| 4 | **Right-size the launcher margin (1.2→0.6 GiB) behind a hard torch cap** derived from the 24 GiB cap. Today vLLM's torch cap comes from physical free memory and does **not** enforce our cap on a 40 GB card. | 1 day + A100 stress peak | 0.4–0.7 | **+26..46K** | medium (cap breach = DQ; needs NVML evidence) |
| 5 | **SEG-HOST: prefill attention over host-resident context.** Stream FP8 KV segments H2D inside SEG-FA2, so a request in prefill keeps no context KV on the GPU; decode stays GPU-resident. Alternative 5′: INT4-RHT KV (`int4_per_token_head`), accuracy-gated. | 1.5–2 weeks (5′: ~1 week + gates) | effective: a second book's whole prefill (≤262K) needs no GPU KV | **+100..262K effective** (5′: ×2 pool) | high (engineering) / 5′ accuracy |

- Cumulative #1–#4 [EST]: 280K + 52K + 33K + 46K + 39K ≈ **450K** (range 410–490K), with no change to the
  model math or accuracy.
- #5 then decouples prefill capacity from the GPU pool.
- Rejected with evidence (section 6): BF16 GDN state (vLLM #68338 shows decode drift on Qwen3.5-9B), query-aware
  eviction for shared books (SCBench), DuoAttention (gate training), lm_head/MLP weight offload (decode cost).

---

## 1. Where the 24 GiB goes on the A100 (production config)

Sources:
- [LOG] Brief: weights 14.82, non-torch 0.15, profile peak activation 0.75, CUDA graphs 0.32, "1.79 GiB for transient
  activations (0.98 allocated at peak)", KV ≈ 4.4 GiB ≈ 280K tokens, 1.07× of 262,144.
- [LOG] Commit a0c6928: 21.2 GiB used at ready.

| Item | GiB | Note |
|---|---|---|
| Launcher margin (`memory_margin_gib`) | 1.20 | Never given to vLLM. The config comment says it includes ~0.22 GiB the host KV tier adds after sizing (EXP-009). |
| SEG-FA2 scratch, subtracted by the launcher (`extra`) | 0.34 | `scratch_bytes()` with Q_CHUNK 8192, trial buffer, pack 2048 |
| Weights (embedding table on CPU) | 14.82 | |
| Non-torch (context, cuBLAS, …) | 0.15 | |
| CUDA graph pool (FULL_AND_PIECEWISE, capture ≤128) | 0.32 | default capture = `min(2·max_num_seqs, 512)` = 128 [CODE `config/vllm.py:2377`] |
| Other persistent torch allocations | **0.98** (residual) | FlashInfer workspace **512 MiB**, the **SEG-FA2 scratch again (~0.34)**, sampler/runner buffers ~0.14 |
| Transient reserve kept by the extensible KV cache | 1.79 | `max(allocated peak 0.98, reserve growth 1.79)` |
| KV pool (attention KV + GDN state blocks) | 4.40 | ≈ 265 blocks × 17 MiB |
| **Total** | 24.00 | |

At ready the device shows 21.2 GiB, i.e. 24 − 1.2 (margin) − ~1.6 (transient reserve not yet touched). Of the ~3 GiB
held back above the KV pool, serving touches roughly 1.0–1.8 GiB [EST from dev EXP-009, where the peak sat 0.4 GiB
under the budget]. That gap is what actions #1–#4 recover.

### 1.1 Finding: the SEG-FA2 scratch is subtracted twice [CODE + LOG]
- `src/hermes/server/launch.py::memory_plan` subtracts `scratch_bytes()` from the budget. Its comment says the scratch
  is "allocated after vLLM's memory profile".
- That was true for the profile-based sizing, but v0.34's **extensible** KV cache sizes itself *after warmup*:
  `measure_kv_cache_bytes` computes `non_kv_used = init_free − free_after_warmup − committed`
  (`vllm/v1/worker/extensible_kv_cache.py:592–618`).
- The scratch is allocated when the first FlashInfer prefill wrapper is built during kernel warmup. In the dev log
  `exp044-official-r10/server.log`, line 116 "seg_fa2: scratch allocated (320 MiB …)" comes **before** line 120 "Memory
  after warmup".
- So the scratch is inside `non_kv_used` **and** inside the launcher's `extra`. The A100 residual of 0.98 GiB "other
  persistent" only adds up if the scratch is in it.
- **Fix:** drop `extra` from `memory_plan` whenever the extensible cache is on (the v0.34 default). Do the same for the
  SPA scratch in dev configs. **+0.34 GiB = +22K tokens.**
- Verify on the A100 log that the scratch line precedes the "Memory after warmup" line.

---

## 2. Why vLLM keeps 1.79 GiB, and what can safely shrink [CODE]

### 2.1 Code path
1. `gpu_worker.py:946`: when the cache is created, `reserved_headroom_bytes = peak_activation_memory` (the profile
   peak, 0.75 GiB).
2. `_compile_or_warm_up_model` (`gpu_worker.py:1010–1100`):
   - resets the peak stats, runs `kernel_warmup` (FlashInfer autotune is excluded through
     `_outside_kv_cache_transient_window`) and `warmup_kernels`;
   - releases the garbage blocks;
   - runs **`run_kv_cache_sizing_warmup`** (`v1/worker/gpu/warmup.py:486`): one mixed prefill+decode step at
     `max_num_batched_tokens` = 8192;
   - calls `record_transient_peak()` (allocated peak − current) **before** graph capture.
3. `_measure_sizing_step` (`warmup.py:452–480`) wraps the sizing step:
   - It `empty_cache()`s first.
   - It records `torch_reserve_growth_bytes = reserved_peak − reserved_before − left_allocated`, i.e. how many **new
     segments** the step needed starting from an empty cache. This includes fragmentation: a 384 MiB MLP block that
     fits no freed 192/128 MiB segment gets a new `cudaMalloc`.
4. `measure_kv_cache_bytes` (`extensible_kv_cache.py:592`):
   `available = min(requested − non_kv_used, headroom − max(1 GiB, 0.75·peak)) − max(peak, growth)`.
   On the A100, `max(0.98, 1.79)` = **1.79**.
5. `measure_kv_cache_blocks` (`:621–708`) then caps torch at `memory_reserved + (free − KV growth − 0.5 GiB)` through
   `set_per_process_memory_fraction`. `KV_CACHE_NON_TORCH_RESERVE_BYTES` = 512 MiB. At that cap the caching allocator
   **releases cached segments and retries** before failing (docstring of `set_torch_memory_limit`, `:377`).

### 2.2 Decomposition of the 1.79 GiB [CODE + EST]
- **Allocated peak 0.98.** The forward pass at 8192 tokens peaks in the MLP: `gate_up` 384 MiB + act 192 MiB + down
  64 MiB + hidden/residual 128 MiB ≈ **0.75 GiB**, which matches the profile peak.
  - The GDN phase (in_proj_qkvz 192 MiB, conv 128 MiB, FLA `h` 128 MiB, w/u 128 MiB, …) is ~0.6–0.7 GiB.
  - Attention (qkv+gate 160 MiB plus SEG/FI outputs) is ~0.4–0.6 GiB.
  - The extra 0.23 GiB on the A100 comes from the sizing step's mixed batch (attention outputs, sampler, logits).
- **Fragmentation ≈ 0.81 (growth − peak).** Dev shows the same pattern: 1.41 vs 0.75 GiB.
- **A measurement artefact, not a serving transient [CODE].**
  - `run_kv_cache_sizing_warmup` sets `prompt_logprobs = max_logprobs` (default **20**).
  - The single-prompt special case is skipped because `max_prompt_len == max_num_tokens` (8192), so the main sizing
    step requests **prompt logprobs on an 8192-token prompt** (`warmup.py:494–521`).
  - `compute_prompt_logprobs_with_chunking` (`sample/prompt_logprob.py:290`) builds logits in **1024-row chunks**:
    1024 × 248,320 × 2 B = **485 MiB**, plus top-k temporaries.
  - The size matches no forward-pass block, so it almost certainly gets its own new segment and inflates
    `torch_reserve_growth_bytes` by ~0.47 GiB.
  - The official client never asks for logprobs, so serving never allocates this block.
  - **`max_logprobs: 0` removes it:** expected growth 1.79 → ~1.3 GiB [EST]. It changes no request parameter. A
    request that asked for logprobs would be rejected, but the official client sends only
    model/prompt/max_tokens/temperature/stream. Keep `tests/compliance/test_api.py` green.

### 2.3 What is safe to shrink
- **Not safe by itself:** patching the formula to keep only `allocated peak`. Fragmentation then shows up during serving
  as release-and-retry. That is still correct up to the torch cap, but every retry is a `cudaFree` (device sync) plus
  `cudaMalloc` in the hot path, which hurts async scheduling and TPOT. Do it only together with #2.
- **Safe:**
  1. Remove allocations that never happen in serving: prompt logprobs, #1b.
  2. Remove fragmentation with a VMM-backed allocator: `expandable_segments`, #2. This is GMLake's idea, which PyTorch
     ships.
  3. Lower the real allocated peak: chunked MLP, smaller FI workspace, #3.
- **Important gap, which is the safety precondition for #4:** vLLM's torch cap uses physical free memory.
  - On a 40 GB card it allows torch to reserve ~17 GiB above our plan. The dev log line "Torch may reserve up to
    8.98 GiB" on a 16 GB card shows the same thing.
  - So vLLM does not enforce the 24 GiB cap; only our soft launcher margin does.
  - Clamp it in the plugin: wrap `ExtensibleKVCache.set_torch_memory_limit` so that
    `limit ≤ cap − (device_used − torch_reserved) − 0.25 GiB`.
  - A pathological spike then becomes a torch OOM, which our stress tests see, instead of a silent cap breach, which
    is a DQ.

---

## 3. Hybrid geometry: what the GDN state costs in the pool [CODE]

- **Page unification** (`platforms/interface.py:1060–1150`):
  - GDN state per layer = recurrent 32 × 128 × 128 × **fp32** (2 MiB) + conv 3 × 8192 × bf16 (48 KiB) = 2.047 MiB.
  - The attention block size is raised to the smallest aligned size whose page holds this: **1088 tokens** × 2 KiB =
    2.125 MiB. Mamba pages are padded by 3.8%.
  - Layers are grouped 8 per group (`kv_cache_planning.py:568`): 1 attention group + 3 GDN groups sharing 8 tensors.
    One block id = **17 MiB** = 1088 tokens of all 8 attention layers, *or* one request's state for 8 GDN layers.
- **Per-request state:**
  - Align mode reserves `2 + checkpoint` = 3 blocks per GDN group, i.e. **9 blocks = 153 MiB ≈ 9.8K token-equivalents**
    per running request in the capacity check (`kv_cache_interface.py:1168`).
  - While serving, 1–2 blocks per group are live (`MambaManager.remove_skipped_blocks`), so 3–6 blocks = 51–102 MiB
    per request.
  - Six requests of one book in decode hold ~0.3–0.6 GiB = **20–39K tokens** of GDN state. This is the price of
    prefix sharing on a hybrid model.
- **Checkpoint retention:**
  - `prefix_cache_retention_interval` defaults to 0, which keeps only reachable boundaries (`reachable_block_mask`,
    `single_type_kv_cache_manager.py:1553`). This is Marconi-style admission and is already in v0.34.
  - Cached checkpoints are evictable, so they do not cut usable capacity.
- **BF16 state would halve all of the above** (block 576 tokens, ~25 MB per request saved). It is **rejected**:
  - vLLM issue #68338 measures that bf16 state rounding at every decode step drifts Qwen3.5-9B's decode from its
    prefill: 0.0217 vs 0.0080 nats, 5.4% vs 0.4% of tokens off by more than 0.1 nat, at 2–4K tokens.
  - Our outputs are 1200 tokens over 262K contexts, so the risk to the 60% per-request floor is not worth ~15K tokens.
  - Qwen3.5's HF config pins `mamba_ssm_dtype: float32`, which vLLM honours (PR #34489).

---

## 4. Works table

Est. gain is for our setting (A100 40 GB, 24 GiB cap, production config). "C" = code read or path confirmed; "P" = paper only.

| # | Work | Venue / year | Link | Code | Mechanism (one line) | Applicability to us | Est. gain [EST] | Risk / compliance |
|---|---|---|---|---|---|---|---|---|
| 1 | vLLM extensible KV cache (v0.34) | vLLM 2026 | docs.vllm.ai | C: `vllm/v1/worker/extensible_kv_cache.py`, `v1/worker/gpu/warmup.py` | VMM-reserved KV, committed after warmup; keeps `max(peak, reserve growth)` free | **Core.** Source of the 1.79 GiB; see section 2 | #1b + #2: 0.8–1.3 GiB | exact; patches only touch sizing |
| 2 | vLLM hybrid KV cache manager (HMA; Jenga lineage, PR #17996) | vLLM 2025 | docs.vllm.ai/en/latest/design/hybrid_kv_cache_manager.html | C: `v1/core/kv_cache_planning.py`, `single_type_kv_cache_manager.py`, `platforms/interface.py` | one page size for all groups; attention block grown to ≥ mamba page | explains the 1088-token / 17 MiB block and the 3–9 state blocks per request | measurement only (GDN state = 20–39K tokens for a 6-request book) | n/a |
| 3 | Jenga | SOSP 2025 | arxiv.org/abs/2503.18292 | none public (4K-LoC vLLM prototype) | LCM large pages split into per-type small pages; mamba checkpoints every 512 tokens | a two-level allocator would give token-exact attention pages beside 2 MiB state pages: finer prefix junction, ~1 block of padding saved per request | ≤ 5K tokens; S3 tail recompute −50% | large vLLM rewrite; not worth it under the cap |
| 4 | Marconi | MLSys 2025 | arxiv.org/abs/2411.19379 | C: github.com/ruipeterpan/marconi `radix_cache_hybrid.py` (simulator) | admit SSM states only at likely branch points; FLOP-per-byte eviction | admission already matched by retention=0 + S3 junction; FLOP-aware eviction useful for **host-tier** eviction order | 0 GPU tokens; fewer recomputes | exact |
| 5 | SGLang hybrid pools (`MambaPool`, `HybridReqToTokenPool`, `HybridLinearKVPool`) | SGLang 2025–26 | github.com/sgl-project/sglang | C: `python/sglang/srt/mem_cache/memory_pool.py` (L640/1600/4490); args `--mamba-full-memory-ratio`, `--mamba-ssm-dtype`, `--max-mamba-cache-size` in `arg_groups/fields/` | separate state-slot pool and token-granular attention pool, static ratio | a static split wastes the pool when concurrency varies; vLLM's unified pool is better under a hard cap; token pages are the one advantage | negative or 0 | engine switch |
| 6 | vAttention | ASPLOS 2025 | arxiv.org/abs/2405.04437 | C: github.com/microsoft/vattention `vattention/vattention.cu` | contiguous virtual KV, physical pages mapped on demand | vLLM v0.34's `ExtensibleTensor` already does this for KV; the lesson for us is the **activation** pool (#2) | 0 extra for KV | n/a |
| 7 | kvcached / Prism | OSDI 2026 | arxiv.org/abs/2505.04021 | C: github.com/ovg-project/kvcached `csrc/page_allocator.cpp`, `kvcached/kv_cache_manager.py` | GPU memory ballooning between engines via VMM | enabler for a future "elastic weight residency" (lend MLP weight pages to KV during prefill-only phases) | future | complex; cap accounting must stay per-process |
| 8 | GMLake | ASPLOS 2024 | arxiv.org/abs/2401.08156 | P (not checked) | VMM stitching of non-contiguous chunks in the caching allocator; −15% fragmentation on average (up to 33%) on A100 | the 0.81 GiB growth−peak gap is exactly this; PyTorch `expandable_segments` is the shipped equivalent | 0.3–0.8 GiB (#2) | exact |
| 9 | PyTorch `expandable_segments` | PyTorch 2.1+ (docs 2.15) | docs.pytorch.org/docs/2.15/notes/cuda.html | C: `test/dynamo/test_cudagraphs_expandable_segments.py` exists | one growable VMM segment per stream | incompatible with IPC/NCCL graph registration (pytorch#158029, vLLM PR #43923); we use neither. vLLM refuses it via **env** when a KV connector is set (`config/vllm.py:1227–1260`), to protect RDMA-registered pages; our KV lives in `ExtensibleTensor`, not the torch allocator | #2 | must test graph capture on A100 |
| 10 | Mini-Sequence Transformer (MsT) | NeurIPS 2024 | arxiv.org/abs/2407.15892 | C: github.com/wdlctc/mini-s `minis/mini_sequence.py` (`LlamaMLPWarpper`, `_LM_head`) | split MLP and LM-head along the sequence; exact | inference version: chunk `gate_up→act→down` in 2048-row pieces in one custom op (opaque to inductor) | 0.15–0.3 GiB (#3) | exact math (GEMM tiling may change rounding: verify ROUGE) |
| 11 | vLLM CUDA-graph modes / shared pool (design doc; PRs #51590, #53682) | vLLM 2025–26 | docs.vllm.ai/en/latest/design/cuda_graphs.html | C: `config/vllm.py:2370–2415` | FULL_AND_PIECEWISE uses the most memory; FULL_DECODE_ONLY saves the piecewise share | mixed steps > 128 tokens are eager anyway, so dropping piecewise graphs costs little | 0.1–0.2 GiB (#3) | none |
| 12 | FlexGen | ICML 2023 | proceedings.mlr.press/v202/sheng23a.html | C: github.com/FMInference/FlexLLMGen `flexllmgen/flex_opt.py`, `experimental/cost_model.py::solve_lp` | LP placement of weights/KV/activations over GPU/CPU/disk; zig-zag blocks | weight offload is ALLOWED (row 8): one MLP layer = 288 MiB, but H2D costs ~13 ms per layer per step, which decode-only steps cannot hide | 0.6 GiB per 4 layers − staging | TPOT; rejected for now (section 6) |
| 13 | HeadInfer | arXiv 2502.12574, 2025 | arxiv.org/abs/2502.12574 | C: github.com/wdlctc/headinfer `headinfer/cache.py` (`OffloadedCache`, `prefetch_layer`) | exact head-wise KV offload with async prefetch; 8B model to 4M tokens on a 24 GB 4090 | evidence that exact prefill over host KV is feasible on PCIe; template for **#5 SEG-HOST** (we stream per segment, not per head) | #5 | exact |
| 14 | LayerKV | arXiv 2410.00428, 2024 | arxiv.org/abs/2410.00428 | none found | layer-wise KV allocation/offload so prefills are not queued on KV capacity; SLO-aware | same goal as #5: admit a long prefill without its full GPU KV | #5 | exact |
| 15 | InstInfer | arXiv 2409.04992, 2024 | arxiv.org/abs/2409.04992 | none | attention in computational storage | needs CSD hardware | 0 | n/a |
| 16 | InfiniGen | OSDI 2024 | usenix.org/conference/osdi24/presentation/lee | C: github.com/snu-comparch/InfiniGen `speedup/infinigen/infinigen/skewing_controller.py` | CPU KV pool; next-layer rehearsal fetches <10–20% of KV | needs offline **skewing of Q/K weights** (a weight transform): treat as weight change, FORBIDDEN-ish; lossy | — | compliance |
| 17 | ShadowKV | ICML 2025 | proceedings.mlr.press/v267/sun25b.html | C: github.com/bytedance/ShadowKV `models/kv_cache.py` (`ShadowKVCache.get_svd`, `get_value_cache`) | rank-160 pre-RoPE K on GPU, V on CPU, sparse chunk fetch; K >6× smaller, ~7× GPU KV | decode-side capacity ×5–7 for the long summary, but lossy sparse decode (track G owns this); prefill still needs full K, which SEG would have to rebuild | decode only | accuracy, ALLOWED* |
| 18 | LMCache (hybrid support) | arXiv 2510.09665 / docs 2026 | docs.lmcache.ai/mp/hybrid_models.html | C: vLLM `kv_connector/v1/lmcache_mp_connector.py` | host/remote KV tier; GDN state as an opaque per-block page | capacity-neutral on the GPU (adds staging buffers); our native `OffloadingConnector` already holds 32 GiB | ≤ 0 GPU | n/a |
| 19 | Mooncake | FAST 2025 | usenix.org/conference/fast25/presentation/qin | C: github.com/kvcache-ai/Mooncake `mooncake-transfer-engine/` | disaggregated KV store | single GPU; no GPU capacity effect | 0 | n/a |
| 20 | SnapKV | NeurIPS 2024 | arxiv.org/abs/2404.14469 | C: github.com/FasterDecoding/SnapKV `snapkv/monkeypatch/snapkv_utils.py` | query-aware top-k from the last-window attention | K3's scoring is SnapKV-like. On **shared** books, query-aware selection fails follow-ups: SCBench En.Sum multi-request 7.3 vs 38.3 full | only for the non-shared summary tail (as K3) | accuracy |
| 21 | PyramidKV | arXiv 2406.02069 | arxiv.org/abs/2406.02069 | C: github.com/Zefan-Cai/KVCache-Factory `pyramidkv/pyramidkv_utils.py` | layer-varying budgets | vLLM keeps one block table per group (all 8 attention layers); per-layer budgets need 8 groups; GovReport ~81% at 2K budget | — | accuracy + large vLLM change |
| 22 | DuoAttention | ICLR 2025 | arxiv.org/abs/2410.10819 | C: github.com/mit-han-lab/duo-attention `duo_attn/train.py`, `attn_patterns/` | retrieval heads keep full KV, streaming heads keep sink+recent; GQA 1.67× | gates are **optimized** (2,000 AdamW steps on synthetic passkeys, weights frozen): "additional training" → UNCLEAR/forbidden; also needs per-head paging | (1.67× decode KV) | compliance |
| 23 | RazorAttention | ICLR 2025 | arxiv.org/abs/2407.15891 | none official | training-free retrieval/echo heads keep full KV, others sink + recent + 1 compensation token; GovReport 93–94% | query-agnostic (fits shared books) but per-head budgets break vLLM's all-heads page; 4 KV heads × 8 layers is a coarse head set | ~1.5–2× decode KV | accuracy; large change |
| 24 | Quest | ICML 2024 | arxiv.org/abs/2406.10774 | C: github.com/mit-han-lab/Quest `quest/models/QuestAttention.py` | per-page min/max bounds, top-K pages per decode step | **keeps the full KV**: bandwidth, not capacity | 0 | n/a |
| 25 | SCBench | ICLR 2025 | arxiv.org/abs/2412.10319 | C: github.com/microsoft/MInference `scbench/` | KV-centric benchmark of shared context across turns/requests | **Key negative evidence:** sub-O(n)-memory methods collapse on later requests (Llama-3.1-8B: SnapKV 15.2 vs 37.2 full, multi-request); full-KV methods hold | guides #5′ / K3 scope | — |
| 26 | KVzip | NeurIPS 2025 | arxiv.org/abs/2505.23416 | C: github.com/snu-mllab/KVzip `attention/score.py` | query-agnostic scores from a context-reconstruction pass; 3–4× KV reduction | the right *kind* of selection for shared books, but ~2× prefill compute (QPS loss) and no Qwen3.5 head scores | — | QPS cost |
| 27 | NVIDIA kvpress (ExpectedAttention, KeyDiff, …) | 2024–26 | github.com/NVIDIA/kvpress | C: `kvpress/presses/expected_attention_press.py`, `keydiff_press.py` | query-agnostic scorers; benchmark compresses context without the question | **ExpectedAttention** is a cheap query-agnostic replacement for K3's score if K3 is ever applied to shared prefixes | enabler | accuracy-gated |
| 28 | vLLM `int4_per_token_head` KV (RHT-rotated INT4, Triton backend) | vLLM 2026 | — | C: `v1/attention/ops/int4_per_token_head.py`, `triton_attn.py:326` | 2 nibbles/byte, one RHT pre-rotation, per-token-head scale with embedded zero-point | **×2 pool** (block becomes 2176 tokens); needs an int4 gather in SEG-FA2 + inverse RHT; accuracy on 262K summaries unknown | +280K (#5′) | ALLOWED* (KV quantization), accuracy gates |
| 29 | vLLM issue #68338 / PR #34489 (GDN state precision) | vLLM 2026 | github.com/vllm-project/vllm/issues/68338 | C: `config/cache.py` `mamba_ssm_cache_dtype` | bf16 state rounds per decode token; Qwen3.5-9B drift measured | rejects BF16 state (section 3) | (would be ~15K) | accuracy |

29 entries; 24 have code paths confirmed. New relative to rounds 1–2: #1, #6–#14, #20–#29. #2–#5, #17–#19 are revisited for
capacity only.

---

## 5. Per-work notes (mechanism → what it buys us → sketch → risk)

Only the works that feed an action. The rest are in the table.

**vLLM extensible KV cache (#1).** Analysed in section 2. Sketch for actions #1/#2/#4:
- `launch.py::memory_plan`: `extra = 0` when `enable_extensible_kv_cache` is not explicitly false.
- `submission.yaml`: `max_logprobs: 0`.
- `vllm_plugin.py` (EngineCore worker only): wrap `ExtensibleKVCache.set_torch_memory_limit` with the cap clamp; log
  both values.
- Risk: none for the double count. The clamp turns a cap breach into an OOM, so it needs stress evidence.

**HMA / Jenga / Marconi / SGLang pools (#2–#5).** The capacity lesson is negative: the hybrid structure costs a fixed
~51–153 MiB per running request. Nothing to gain on the GPU short of a two-level allocator. Two useful items:
- The **S6/admission controller should account 3 blocks per GDN group per request** (9 at peak in align mode), not
  attention tokens only. Otherwise admission overestimates what fits (e.g. 6 followers ≈ 54 blocks ≈ 59K tokens).
- Marconi's FLOP-per-byte score is a good host-tier eviction order once books exceed 32 GiB of host KV.

**GMLake / expandable_segments (#8, #9) → action #2.**
- Sketch: in `vllm_plugin.register()`, only in the EngineCore process and before the first CUDA allocation, call
  `torch._C._accelerator_setAllocatorSettings(<current conf>,expandable_segments:True)`. Use vLLM's
  `device_allocator/alloc_conf.py` helpers so other options survive (setting one field resets the rest).
- Do **not** use the `PYTORCH_ALLOC_CONF` env var, which happens to bypass vLLM's `PYTORCH_CUDA_ALLOC_CONF` check.
  The explicit, documented hook keeps the reason reviewable: `OffloadingConnector` copies to and from the
  `ExtensibleTensor` cuMem mapping and pinned host memory, and registers no torch-allocator pages with a NIC.
- Expected: growth → allocated peak + 2 MiB granules, so the transient reserve goes from 1.79 to ~1.0 GiB (~0.55 after
  #1b and #3).
- Checks on the A100:
  - CUDA graph capture plus replay with 0 errors over 10 min of hard-mixed load;
  - "Memory after warmup" line;
  - TPOT unchanged (expandable segments add a small allocation cost, ~µs per new mapping).
- Fallback if graphs break:
  - Keep the default allocator.
  - Patch `measure_kv_cache_bytes` to keep `peak + 0.25 GiB` instead of `max(peak, growth)`.
  - Rely on the allocator's release-and-retry under the clamped torch cap.
  - Measure how often retries happen (`torch.cuda.memory_stats()["num_alloc_retries"]`) and the TPOT cost.

**MsT (#10) → action #3a.**
- Sketch: register a torch custom op `hermes::chunked_mlp(x, w_gate_up, w_down, rows=2048)` that loops
  `gate_up → SiluAndMul → down` into a preallocated output. Patch `Qwen3NextMLP.forward` (used by Qwen3.5 dense) to
  call it when `x.shape[0] > rows`.
- Being opaque to inductor, it stays inside the piecewise graph with one output allocation.
- MLP-phase peak drops from ~0.77 to ~0.33 GiB, which makes the GDN phase (~0.6–0.7) the new peak. Realized
  **0.1–0.2 GiB**. More needs the GDN in_proj (192 MiB) chunked the same way: in_proj_qkvz is row-independent, the FLA
  core is not.
- Risk: different GEMM tile choice for M=2048 vs 8192 means rounding-level differences. Run the ROUGE gate.

**FlashInfer workspace (part of #3).**
- `FlashInferMetadataBuilder._get_workspace_buffer` sizes `max(394 MiB, 8192·16·256·16 B = 512 MiB)`
  (`flashinfer.py:1282–1305`). One buffer is shared by all builders (`gpu/attn_utils.py:310`).
- With SEG-FA2 serving prefill, FI only needs decode split-KV temporaries (~64–128 MiB at batch 64, hd 256 [EST]), plus
  the trial/fallback prefill.
- Sketch:
  - plugin sets the buffer to 160 MiB;
  - SEG wrapper plans the FI prefill **lazily and in q-chunks of ≤ 2048 rows** only when it actually falls back or runs
    the online A/B. Today "FI is always planned as well".
- Gain ~0.35 GiB. Risk: a fallback path that runs rarely must be tested by fault injection
  (`HERMES_SEG_FA2_FORCE_FAIL`-style).

**CUDA-graph modes (#11) → action #3c.**
- `compilation_config: {cudagraph_mode: FULL_DECODE_ONLY, max_cudagraph_capture_size: 64}` (or 32).
- Decode batches in our workload are ≤ ~20. Mixed steps ≤ 128 tokens become eager; the per-step launch overhead (~3 ms)
  is negligible against S6 budgets.
- Gain 0.1–0.2 GiB [EST]; read it from the "Estimated CUDA graph memory" log line.

**HeadInfer / LayerKV / FlexGen (#12–#14) → action #5 SEG-HOST.** These show that exact prefill over host-resident KV is
practical when per-transfer work is large. SEG-FA2's structure fits this better than per-head streaming:
- **Transfer vs compute:** a 16K-token segment of one layer is 32 MiB FP8. That is 1.5 ms H2D at ~22 GB/s against
  ~14 ms of FA2 work for an 8192-row chunk.
- **PCIe duty:** a 200K context moves 3.2 GiB per 8192-token chunk (all 8 layers, ~0.15 s), against ~1.5–2 s of chunk
  compute, so ~8–10% PCIe duty. It hides behind compute with a double-buffered staging pair (2 × 32 MiB per layer,
  already the size of the SEG scratch).
- **Reuse:** K3's block release (`HERMES_KVC_FREE`) replaces GPU blocks with null blocks. KVX keeps released blocks
  in a pinned host mirror. The host tier writes through. SEG-HOST is the GPU-streaming *consumer* of that mirror, during
  prefill.
- **Policy:**
  - During prefill, a request's completed context blocks may live on the host only; GPU holds the current chunk.
  - At prefill end, blocks are re-admitted with one H2D (≈ 0.15 s for 3.2 GiB): all of them for the short-answer
    followers, the K3 keep-set for the summary.
  - Decode stays GPU-resident. KVX/CPU decode was modelled net negative.
- **Effect:** book B's 20–40 s prefill overlaps book A's decode without needing B's KV on the GPU. That is the
  two-book overlap the 450K target was meant to buy.
- **Risk:** this is a vLLM KV-manager change (a request with null context blocks that the scheduler must not count),
  plus prefix-hash semantics for followers (they hit the host tier). High engineering risk; exact math.

**int4_per_token_head (#28) → alternative #5′.**
- The only built-in route past FP8 that runs on SM80 (Triton backend).
- RHT pre-rotation is the right tool against key outlier channels, the KIVI problem.
- Capacity ×2. Hybrid block becomes 2176 tokens, so S3's tail recompute doubles unless the junction is made
  token-exact (deepdive2 lever #4).
- Needs:
  1. an int4 nibble gather + per-token-head dequant + inverse RHT in SEG-FA2 (or rotate Q and un-rotate O);
  2. decode through the Triton int4 kernel instead of FlashInfer FP8;
  3. the full accuracy gate on A100 vs the BF16/BF16 reference, including the 60% per-request floor on 1200-token
     summaries.
- FP8 already spends part of the 5% accuracy budget, so treat this as a probe first: 20 requests, then the full gate.

---

## 6. Considered and rejected (with numbers)

| Idea | Gain | Why not now |
|---|---|---|
| BF16 GDN recurrent state | ~25 MB per request, block 576 tokens, ~10–20K tokens | vLLM #68338 measures decode drift on Qwen3.5-9B; the HF config pins fp32 |
| lm_head split across CPU/GPU (exact for greedy: max of two argmaxes) | 1.89 GiB = 124K tokens if fully on CPU | EPYC 7543 has no BF16/AMX. 64 rows × 4096 × 124K vocab ≈ 65 GFLOP per step on AVX2 fp32 ≈ 30+ ms per decode step at batch ≥ 32. Only a ~10% vocab split is cheap (0.19 GiB). Parked |
| MLP weight offload with layer prefetch (ALLOWED, row 8) | 288 MiB per layer, net ~0.6 GiB for 4 layers after 2 staging buffers | +13 ms per offloaded layer on decode-only steps (single-run TPOT is the SLO base). Revisit as pressure-triggered "elastic weights" (kvcached-style) only during prefill-dominated phases |
| Lower `max_num_batched_tokens` to 4096 (instead of #3a) | 0.5–0.7 GiB (activations, FI workspace, SEG scratch) | costs ~2–4% prefill [EST: SEG q-chunk 4096 is ~6% slower attention per EXP-013, plus 2× per-step overhead]; keep as the fallback if #3a slips |
| Query-aware eviction on the shared book (SnapKV/PyramidKV/Ada-KV for all requests) | 2–8× | SCBench: follow-up requests collapse; violates the 60% per-request floor |
| DuoAttention | 1.67× decode KV | gate optimization = training (UNCLEAR → off); per-head paging |
| KVzip | 3–4× | ~2× prefill compute |
| InfiniGen | — | Q/K weight skewing |
| SGLang separate mamba pool | — | static split under a hard cap |
| Shrinking vLLM's transient formula alone | 0.8 GiB | turns fragmentation into hot-path `cudaFree`/`cudaMalloc` retries; only together with #2 |

---

## 7. Top 5 actions: implementation, numbers, validation

Order is by gain/risk. #1–#4 are independent config/plugin changes and can ship in one release-check. Every number is
[EST] until the A100 log shows it.

### #1 Accounting fixes: +0.8 GiB ≈ +52K tokens (280K → ~332K)
- **What:**
  - `memory_plan` no longer subtracts SEG/SPA scratch under the extensible cache.
  - `vllm_args.max_logprobs: 0`.
- **Why safe:** the scratch is already in vLLM's `non_kv_used`, and the logits block is never allocated in serving.
- **Validate:**
  - The A100 log shows the scratch line before "Memory after warmup".
  - The "kept for transient" figure drops by ~0.4–0.5 GiB.
  - `test_api.py` passes, and `/v1/completions` without logprobs is unchanged.

### #2 Fragmentation: +0.3..0.8 GiB ≈ +20..52K tokens
- **What:** `expandable_segments` set by the plugin in EngineCore; documented compliance note (allocator setting, no
  UVM/managed memory).
- **Validate:**
  - Graph capture is clean.
  - growth ≈ peak in the log.
  - 30-min hard-mixed run with 0 errors.
  - TPOT p99 unchanged.
  - NVML peak recorded.
- **Fallback:** the `peak + 0.25 GiB` formula plus the torch-cap clamp, with a measured retry count.

### #3 Activation and workspace diet: +0.55..0.85 GiB ≈ +36..56K tokens
- **What:**
  - (a) chunked-MLP custom op (+0.1–0.2, more with chunked GDN in_proj);
  - (b) FI workspace 160 MiB with lazy, q-chunked FI fallback/trial (+0.35);
  - (c) `FULL_DECODE_ONLY`, capture ≤ 64 (+0.1–0.2).
- **Validate:**
  - correctness tests;
  - ROUGE gate;
  - fault-injected SEG fallback still serves;
  - CUDA-graph memory line;
  - TPOT single-run unchanged.

### #4 Margin right-sizing behind a hard cap: +0.4..0.7 GiB ≈ +26..46K tokens
- **What:**
  - Plugin clamps vLLM's torch limit to `cap − non_torch_used − 0.25 GiB`.
  - Then `memory_margin_gib` 1.2 → 0.6, keeping the host-tier ~0.22 inside it.
- **Caveat:** if the evaluator exposes only ~24 GiB free, vLLM's own 1 GiB physical floor
  (`KV_CACHE_MARGIN_FLOOR_BYTES`) binds instead and the gain shrinks to ~0.2 GiB. Keep that floor; it guards
  physical OOM.
- **Validate:** NVML peak (`benchmarks/evaluation/nvml_sampler.py`) ≤ 23.4 GiB over the hard-* suite on the A100, with
  peak/ready deltas logged. Ship only with that evidence.

### #5 SEG-HOST prefill over host-resident KV (exact): effective +100..262K tokens of prefill concurrency
- **What:** section 5 sketch. Reuses K3 release, the KVX host mirror and the host tier.
- **Model first:** add a "prefill KV on host" mode to `benchmarks/sim/hard_sim.py` and measure the gain on hard-* before
  building. The gain exists only when two long books overlap, i.e. under saturation or the private workload.
- **Alternative #5′ (INT4-RHT KV):** ×2 pool, ~1 week, accuracy-gated; probe first.

**Expected end state after #1–#4:** about 2.0–3.2 GiB recovered, so the KV pool goes from 4.4 to ~6.6 GiB ≈ **410–490K
tokens** (mid ≈ 450K) under the same 24 GiB cap. That fits two ~210K books, or one 262K book plus the tail of another.
K3's pressure trigger fires less often, which also helps accuracy.

## 8. Measurement checklist for the next A100 pod window (≈ 45 min, startup probes + one stress run)
1. Baseline v1.0.4: capture the "Memory after warmup", "GPU KV cache size", "Torch may reserve up to" and "Estimated
   CUDA graph memory" lines, plus NVML idle and peak.
2. +#1 (two knobs separately) → the same lines.
3. +#2 → the same lines plus `num_alloc_retries` after a 10-min hard-mixed run.
4. +#3c only (config) → the graph memory line.
5. All together with margin 0.6 → hard-mixed-r0.5 for 30 min: NVML peak, errors, TPOT/TTFT ratios.

Use `scripts/runpod/pod_bench.sh` and the scratch `startup_probe.sh` pattern (it greps exactly these lines). Terminate
the pod right after.

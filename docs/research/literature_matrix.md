# Literature matrix: long-context serving for Qwen3.5-9B on a single A100-40GB (24 GiB cap)

Compiled 2026-12-04. Our setting: Qwen3.5-9B hybrid model (24 GDN + 8 full-attention layers, 4 KV heads, head_dim 256), vLLM v0.34.0, one A100 40GB (SM80, PCIe 4.0), 24 GiB GPU cap, 1 TiB host DRAM, 70K-210K-token contexts with about 6 requests per shared prefix.
Rules: KV-cache quantization is allowed. Weight quantization, draft models and extra training are forbidden.

Verification markers:
- **verified**: the cited page or PDF was opened and the fields below come from it.
- **partially verified**: the landing page or abstract was opened, but some fields (marked UNVERIFIED) need the full paper.
- **source-verified**: checked against the local vLLM v0.34.0 source tree (`/home/yereum/src-cache/vllm-v0.34.0`, tag v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).

Exact numbers are collected in `sources_notes.md`.

## 1. Summary table

| # | Work | Problem addressed | Fits our rules? | Hybrid GDN support | Runs on SM80? | In vLLM / SGLang (late 2026) | Relevance to us | Status |
|---|---|---|---|---|---|---|---|---|
| 1 | Strata (OSDI'26) | Hierarchical KV caching is I/O-bound: small page transfers, loading stalls, delay hits | Yes (exact caching) | Not in paper; Marconi named as complementary future work | Probably; I/O kernels are generic CUDA, but the paper tested H200/GH200/H20 only | SGLang (HiCache GPU-assisted I/O) | **High** (6 requests per long prefix, so delay hits and reload bandwidth matter) | verified (page + PDF) |
| 2 | SGLang HiCache blog | Prefixes evicted from GPU; reload must cost less than recompute | Yes | **Yes**: FULL/SWA/MAMBA state snapshots in Unified Radix Cache, backed up to host/L3 | Not stated (benchmarks on H200, H20) | SGLang | High if we used SGLang; design reference for vLLM | verified |
| 3 | Sarathi-Serve (OSDI'24) | Prefill/decode interference (throughput vs TBT) | Yes | N/A (scheduler); vLLM chunked prefill works with hybrid models | **Yes** (evaluated on A100) | vLLM chunked prefill (default in V1), SGLang chunked prefill | High (TPOT SLO with 200K-token prefills) | verified |
| 4 | InfiniGen (OSDI'24) | KV transfer from CPU bottlenecks offloaded decode | **Gray**: offline Q/K weight "skewing" (an orthogonal transform, output-equivalent) | No (attention only) | Likely (RTX A6000, SM86) | No | Low/medium | verified (page + PDF) |
| 5 | Mooncake (FAST'25) | Multi-node KVCache-centric P/D disaggregation | Yes | Not in abstract | Production on A800 (SM80 class) | vLLM MooncakeConnector/StoreConnector; SGLang HiCache L3 backend | Low (single GPU) | partially verified |
| 6 | KIVI (ICML'24) | KV memory at long context and large batch | Yes (KV quantization only, tuning-free) | No (attention KV only) | Yes (A100-80GB throughput tests) | Not as KIVI; vLLM has `int4/int8_per_token_head` (different scheme) | Medium: accuracy evidence for summarization | verified (abs + HTML) |
| 7 | TurboQuant (Google) | KV/vector quantization overhead from per-block constants | Yes (data-oblivious, no training) | Not in blog; vLLM v0.34 supports hybrids (see #8) | Blog speed tests on H100 | vLLM `turboquant_*` | Medium | verified |
| 8 | vLLM TurboQuant analysis | Is TurboQuant worth it in vLLM? | Yes | Blog (vLLM 0.20.2) says hybrids not supported; **v0.34.0 source supports hybrids** | Blog: H100 only; **source has an SM<8.9 FP8-e4b15 path** | vLLM | Medium: 4bit_nc gives about 3.4x capacity, costs throughput | verified + source-verified |
| 9 | UltraQuant | 4-bit KV for agent workloads | Yes | Not mentioned | **No in practice on SM80** (FP8 query path; FlyDSL kernel is gfx950-only) | vLLM `ultraquant_4bit` (in the ROCm priority list, not CUDA's) | Low on A100 | verified + source-verified |
| 10 | SemKV | Quality cliff in low-bit KV; mixed precision above the cliff | Yes (post-hoc; cliff calibration) | Not mentioned | Not stated | No | Low/medium (methodology: measure the cliff) | partially verified |
| 11 | FlashOffloading | KV offload latency in prefill and decode | Yes | Not addressed | Not tested (Ascend 910C) | vLLM-Ascend only | Low/medium (ideas: rolling HBM cache, hot cache) | partially verified |
| 12 | vLLM Qwen3.5 25K TPS blog | Qwen3.5-397B P/D serving on GB200 | Uses NVFP4 weights and MTP (both **forbidden** for us) | Yes (GDN) | No (Blackwell kernels) | vLLM | Low; a few flags are useful | verified |
| M | Marconi (MLSys'25) | Prefix caching for hybrid (attention+SSM) LLMs | Yes (exact) | **Yes (core topic)** | **Yes** (8x A100-40GB) | Ideas partly in vLLM "align" mode and SGLang branch checkpoints | **High** | verified (abs + HTML) |

## 2. Per-paper sections

### 1. Strata: Hierarchical Context Caching for Long Context LLM Serving (OSDI 2026). Verified.
Sources: https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang and the PDF https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf (text extracted locally).
- **Problem:** GPU/CPU/SSD KV caching becomes I/O-bound for long contexts. Paged KV (page size 32) causes kilobyte-sized transfers that use only about 22% of PCIe 5.0 bandwidth. Layer-wise load/compute overlap still stalls prefill, because a long cached context with few new tokens leaves no compute to hide behind. Schedulers ignore load cost and "delay hits" (concurrent requests for a context whose miss is still being resolved).
- **Core algorithm:**
  - GPU-assisted I/O: CUDA-thread copy kernels between GPU memory and registered pinned host memory, with decoupled GPU and host layouts (page-first on the host). By default 2 CUDA blocks load and 1 block backs up.
  - A cache-aware scheduler that mitigates delay hits, balances batches so load latency is hidden, and overlaps complementary work.
- **Versus prior work:** CachedAttention and Pensieve overlap layer-wise but do not handle small-transfer inefficiency or delay hits. Larger pages trade away hit rate, which Strata avoids. `cudaMemcpyBatchAsync` reached 38 GB/s versus 48 GB/s for the GPU kernel.
- **Code:** implemented inside SGLang. No separate repo or commit is given. UNVERIFIED which SGLang PRs carry Strata, but the HiCache blog's "GPU-assisted I/O kernels" (PR #7313) match the design.
- **Hardware:** 8x H200 (PCIe 5.0 x16, 64 GB/s, 1.6 TB DRAM, 1 TB pinned); 8x H20 with NVMe (7 GB/s); GH200 (H100 + Grace, 384 GB/s).
- **Hybrid support:** no. The Discussion names Marconi as complementary and a direction for extending to hybrids.
- **A100:** not tested. The I/O kernels are plain CUDA loads and stores, so SM80 should work (inference, UNVERIFIED). PCIe 4.0 (about 25 GB/s practical) makes I/O efficiency matter more, not less.
- **Compliance:** yes. Exact caching, no weight or model change.
- **Accuracy risk:** none (exact reuse).
- **Difficulty:** high to port to vLLM. Low if we switch to SGLang HiCache.
- **Implemented in:** SGLang (HiCache). vLLM has LMCache and a native offloading connector, without Strata's delay-hit-aware scheduling (UNVERIFIED for vLLM internals beyond the offloading config).
- **What we could extend:**
  - Delay-hit handling is directly relevant: about 6 requests share each 70K-210K prefix, so the scheduler should hold siblings until the first prefill has populated the cache instead of recomputing in parallel.
  - Use large contiguous host transfers for the 8 full-attention layers only. At BF16 that is 32 KiB/token, about 6.1 GiB for 200K tokens and 6.4 GiB for 210K (our derivation).

### 2. SGLang HiCache blog ("hybrid-model caching with up to 15.5x input throughput", 2026-10-19). Verified.
Source: https://www.sglang.io/blog/hicache
- **Problem:** the GPU prefix cache is too small, so prefixes are evicted shortly before reuse. Restoring from a lower tier must be cheaper than recomputing.
- **Core design:**
  - Tiers: L1 GPU, L2 host DRAM, L3 shared storage (Mooncake, 3FS). HiRadixTree tracks locations.
  - Layer-wise host-to-GPU loading overlapped with compute.
  - Prefetch policies: best-effort, wait-complete, timeout.
  - Write policies: write-through, write-through-selective (by hit count), write-back.
  - GPU uses a layer-first layout; host and storage use page-first.
  - GPU-assisted I/O kernels give up to 3x the throughput of `cudaMemcpyAsync`.
  - **Hybrid models:** Unified Radix Cache checks which states (full KV, SWA KV, recurrent snapshots) exist and decides where computation resumes. HiCache backs up and restores recurrent-state snapshots. Incremental "branch-checkpoint" backup copies only a new snapshot on an existing prefix.
  - Buffer-only mode for hosts with little memory.
- **Versus prior work:** extends RadixAttention with tiers and hybrid-state support.
- **Code:** github.com/sgl-project/sglang; PRs #2693, #7313, #7704, #21259 (recurrent state storage), #30393, #33639 (incremental branch checkpoint), #34798. No release tag given.
- **Hardware:** 4x H200 (2026 multi-turn), 8x H20-3e (2025 LooGLE).
- **Hybrid support:** yes (FULL, SWA, MAMBA). Qwen3-Next and Qwen3.5 are not named; the benchmarks use DeepSeek-V4-Flash and Inkling-Small.
- **A100:** not stated.
- **Compliance:** yes. Note the blog's draft-model state recovery is for speculative decoding, which we cannot use.
- **Accuracy risk:** none (exact).
- **Difficulty:** low if switching engines (UNVERIFIED that Qwen3.5 GDN works with HiCache in SGLang). High to replicate in vLLM.
- **What we could extend:** the branch-checkpoint test (6.4K shared prefix; full recovery went from 1/10 to 10/10 requests) is exactly our pattern: a GDN state checkpoint at the end of the shared prefix. The same idea applies to vLLM's "align" mode.

### 3. Sarathi-Serve (OSDI 2024). Verified.
Source: https://www.usenix.org/conference/osdi24/presentation/agrawal; repo https://github.com/microsoft/sarathi-serve (no release tags; README says it is a vLLM fork, tested on H100 and A100 with CUDA 12.3).
- **Problem:** batching prefills and decodes forces a choice between throughput and latency (generation stalls).
- **Core algorithm:**
  - Chunked prefills split each prompt into near-equal chunks.
  - Stall-free scheduling admits new prefills without pausing decodes.
  - Uniform batches reduce pipeline-parallel bubbles.
- **Versus prior work:** Orca and vLLM prioritize prefill and stall decodes; FasterTransformer prioritizes decode at the cost of throughput.
- **Hardware:** A100 (Mistral-7B on 1 GPU, Yi-34B on 2 GPUs); Falcon-180B with pipeline parallelism.
- **Hybrid / SM80:** the scheduler is model-agnostic and was evaluated on A100. In vLLM v0.34 the Mamba "align" prefix-cache mode checkpoints at scheduler-step boundaries, so chunk size interacts with checkpoint placement (source-verified: `mamba_cache_mode` doc).
- **Compliance:** yes. **Accuracy risk:** none. **Difficulty:** none, since it is built in. `--max-num-batched-tokens` sets the chunk/token budget.
- **What we could extend:** tune `max_num_batched_tokens` against the TPOT SLO. With 200K-token prefills, a single prefill takes many steps, and decode TPOT is governed by the chunk size.

### 4. InfiniGen (OSDI 2024). Verified (page + PDF text).
Source: https://www.usenix.org/conference/osdi24/presentation/lee; PDF https://www.usenix.org/system/files/osdi24-lee.pdf; repo https://github.com/snu-comparch/InfiniGen (artifact-evaluation code; arXiv 2406.19707).
- **Problem:** in offloading-based inference, moving the KV cache over PCIe dominates decode time.
- **Core algorithm:**
  - Rehearsal: at layer i-1, compute approximate attention scores for layer i from the current input, partial (top-column) query weights and a partial key cache.
  - Prefetch only the KV of tokens that matter.
  - The offline "skewing controller" multiplies W_Q and W_K by an orthogonal matrix A from SVD. Because A·A^T = I, Q·K^T is unchanged.
  - Dynamic KV pool management in CPU memory with counter-based victim selection.
- **Versus prior work:** H2O drops tokens permanently and INT4 quantization loses accuracy. InfiniGen keeps all KV in CPU memory and fetches selectively.
- **Hardware:** RTX A6000 48GB, Xeon Gold 6136, 96GB DDR4, **PCIe 3.0 x16**. Models: OPT-6.7B/13B/30B, Llama-2-7B/13B.
- **Hybrid support:** no. **SM80:** likely (SM86 tested).
- **Compliance:** **gray zone.** Skewing rewrites the Q/K projection weights offline (output-equivalent, not quantization). Organizers may treat any weight modification as forbidden. The KV selection is also approximate (sparse attention).
- **Accuracy risk:** medium to high for summarization. It drops low-score tokens from attention, and ROUGE-Lsum over 200K contexts may suffer. The paper reports accuracy better than H2O/INT4 at the same budget, not parity with full KV.
- **Difficulty:** high. It is built on FlexGen; there is no vLLM or SGLang integration.
- **Implemented in vLLM/SGLang:** no.
- **What we could extend:** only the speculative-prefetch idea for the 8 attention layers. Probably not worth it given our accuracy floor.

### 5. Mooncake (FAST 2025, Best Paper). Partially verified.
Source: https://www.usenix.org/conference/fast25/presentation/qin; repo https://github.com/kvcache-ai/Mooncake (Apache-2.0; no release tag seen on the page).
- **Problem:** serving Kimi at scale under SLOs with long contexts; trades storage for less computation.
- **Core design:**
  - Prefill and decode clusters are separated.
  - Idle CPU, DRAM, SSD and NIC resources are pooled into a disaggregated KVCache.
  - A KVCache-centric global scheduler targets throughput under SLOs.
  - The repo provides the Transfer Engine (RDMA/TCP/NVLink and more), Mooncake Store (multi-tier DRAM/SSD) and P2P store.
- **Hardware:** A800 and H800 clusters (abstract). Other details are UNVERIFIED (PDF not read).
- **Hybrid support:** UNVERIFIED. vLLM has a hybrid SSM-FA NIXL transfer path (blog #12); Mooncake-specific hybrid support was not checked.
- **SM80:** production on A800 (an export variant of A100).
- **Compliance:** yes. **Accuracy risk:** none.
- **Difficulty:** high and pointless on one GPU. A local DRAM tier is simpler.
- **Implemented in:** vLLM (MooncakeConnector, MooncakeStoreConnector), SGLang (HiCache L3 backend), LMCache.
- **What we could extend:** nothing directly. The "trade storage for compute" principle supports using our 1 TiB of DRAM as a prefix tier.

### 6. KIVI (ICML 2024). Verified (abstract + arXiv HTML).
Source: https://arxiv.org/abs/2402.02750 and https://arxiv.org/html/2402.02750; repo https://github.com/jy-yuan/KIVI
- **Problem:** KV memory limits batch size and context length.
- **Core algorithm:**
  - Tuning-free asymmetric 2-bit quantization: keys per-channel, values per-token.
  - Group size G=32.
  - The most recent R=128 tokens stay in full precision (residual window).
- **Versus prior work:** earlier work quantized K and V the same way (per-token). KIVI shows key outliers are channel-wise.
- **Hardware:** a single A100-80GB for throughput tests.
- **Hybrid support:** applies only to attention KV, which is fine because only our 8 attention layers hold KV. GDN state is separate.
- **SM80:** yes (the authors' CUDA/Triton kernels).
- **Compliance:** yes (KV-only, no training).
- **Accuracy risk:** low to medium. Summarization ROUGE with KIVI-2 is close to 16-bit on Llama-3-8B, Mistral-7B-v0.2 and LongChat. Some base-model MultiNews cases drop (Llama2-7B 3.51 to 1.14, Mistral-7B 19.99 to 17.92). KIVI-4 is essentially lossless. See `sources_notes.md`.
- **Implemented in vLLM/SGLang:** not as KIVI. vLLM v0.34 has `int4_per_token_head` and `int8_per_token_head` (per-token-per-head scales, Triton backend), which differ from KIVI's per-channel keys. Source-verified that these dtypes are in `TritonAttentionBackend.supported_kv_cache_dtypes` with no SM gate for int types.
- **What we could extend:** a per-channel-key INT4 variant with a BF16 residual window in vLLM's Triton backend. This is medium-to-high effort.

### 7. TurboQuant (Google Research blog, 2026-03-24). Verified.
Source: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/; papers: TurboQuant arXiv 2504.19874 (ICLR 2026), PolarQuant arXiv 2502.02617, QJL arXiv 2406.03482. The blog links no code.
- **Problem:** per-block quantization constants add 1-2 bits per value.
- **Core algorithm:**
  - Random rotation, then PolarQuant (polar-coordinate recursive transform with no per-block normalization) for most bits.
  - A 1-bit QJL (Johnson-Lindenstrauss sign-bit) residual to unbias inner products.
- **Hardware:** H100 for the attention-logit speed test (4-bit up to 8x versus 32-bit keys, JAX baseline).
- **Accuracy:** the blog claims about 3-bit KV with no loss on LongBench, NIAH, ZeroSCROLLS, RULER and L-Eval (Gemma, Mistral, Llama-3.1-8B). These are author claims.
- **Compliance:** yes (data-oblivious, no training).
- **Hybrid / SM80:** see #8.
- **Accuracy risk:** low at about 4 bits per the authors. The vLLM study (#8) is more conservative.

### 8. vLLM blog: TurboQuant analysis (2026-05-11). Verified, plus source checks on v0.34.0.
Source: https://vllm.ai/blog/2026-05-11-turboquant (tested vLLM 0.20.2, commit 6ec9bbec3).
- **Findings:**
  - Storage-only compression: KV is dequantized to BF16 for attention.
  - Variants: `turboquant_k8v4` (K FP8, V 4-bit), `turboquant_4bit_nc`, `turboquant_k3v4_nc`, `turboquant_3bit_nc`.
  - Capacity: FP8 2x, k8v4 about 2.4x, 4bit_nc up to 3.4x.
  - Throughput: 66-80% of BF16; TTFT up to 2x slower at burst.
  - Recommendations: FP8 by default; k8v4 offers no advantage over FP8; 4bit_nc loses 1-4 points (validate first); avoid 3-bit.
  - Long-context MRCR on Qwen3-30B to 256K: BF16 45.8, FP8 43.1, k8v4 43.0, 4bit_nc 42.3, k3v4_nc 33.5, 3bit_nc 31.2. The loss concentrates at 128K-256K.
- **Blog hardware:** 2x and 4x H100. The blog says sliding-window and **hybrid models are not supported** (as of 0.20.2).
- **v0.34.0 source (source-verified):**
  - **Hybrid models are now handled.** `TurboQuantConfig.get_boundary_skip_layers` has an explicit `is_hybrid` branch that disables boundary skipping and logs "TQ hybrid: full-attention layers …". Page-size padding for Mamba is in `platforms/interface.py`.
  - **SM80:** `TURBOQUANT` is in the CUDA backend priority list. Its Triton store and decode kernels pick `FP8_E4B15` when compute capability < (8,9) (a comment says "Ampere/Ada"), avoiding the SM89+-only `fp8e4nv` for k8v4 keys.
  - Prefill uses `flash_attn_varlen_func`. vLLM forces `flash_attn_version=2` for TurboQuant/UltraQuant, and FA2 supports SM80.
  - The FlyDSL/SoA path is ROCm-only, so on CUDA the Triton AoS path is used.
- **Prefix caching:** for prefix-cached or chunked "continuation" chunks with q_len > 128, `_continuation_prefill` dequantizes the whole cached prefix to fp16 per layer. At 200K tokens that is about 0.8 GB transient per layer for K+V with 4 KV heads × 256 dims (our derivation). This costs memory and time under the 24 GiB cap; measure it.
- **Compliance:** yes (KV-only).
- **Accuracy risk:** k8v4 is low. 4bit_nc is medium (1-4 points; the long-context MRCR drop is at 128K+, which is our regime). 3-bit is high.
- **Difficulty:** a flag. Runtime on A100 still needs a smoke test (UNVERIFIED at runtime).

### 9. UltraQuant: 4-bit KV Caching for Context-Heavy Agents (arXiv 2606.20474, EMNLP 2026 Industry). Verified (abstract) + source-verified.
Source: https://arxiv.org/abs/2606.20474. No code repo is listed; it is integrated into vLLM as `ultraquant_4bit`.
- **Problem:** KV capacity for multi-round agent traces.
- **Core algorithm:**
  - Walsh-Hadamard rotation, asymmetric K/V, QJL removed, block-scale variants.
  - Deployed form: FP8 queries, FP4 (E2M1) KV, UE8M0 group scales, using CDNA4 scaled-MFMA.
- **Hardware:** AMD CDNA4 (MI355-class, gfx950).
- **Numbers:** qualified-request throughput versus BF16 of 2.71x (MiniMax-M2.5) and 4.38x (Qwen3-235B). The abstract reports no quality metrics.
- **Hybrid support:** not mentioned in the paper. The vLLM backend shares TurboQuant's packed-layout plumbing, including the Mamba page padding.
- **SM80: effectively no** (source-verified, not run):
  - `ULTRAQUANT` appears only in the ROCm backend priority list (`platforms/rocm.py`), not CUDA's (`platforms/cuda.py`).
  - The fast FlyDSL decode requires gfx950.
  - The Triton fallback (`ops/ultraquant/triton_unified_attention.py`) loads queries as `tl.float8e4nv`. Triton (3.3.1 checked locally) adds `fp8e4nv` to the supported FP8 dtypes only for capability >= 89, and raises "not supported in this architecture" otherwise.
- **Compliance:** yes. **Accuracy risk:** unknown (no quality numbers in the abstract).
- **Implemented in:** vLLM (ROCm-oriented).

### 10. SemKV (arXiv 2608.28911). Partially verified (abstract).
Source: https://arxiv.org/abs/2608.28911
- **Problem:** uniform low-bit KV degrades abruptly, not gracefully: a "quality cliff".
- **Core algorithm:**
  - Measure the cliff for the target model and setting.
  - Keep all tokens, rank them by a model-internal importance score, and assign one of two adjacent precisions above the cliff.
  - Using TurboQuant-MSE as the base quantizer lowers the cliff.
- **Numbers:** Llama-3.1-8B matches FP16 down to 2.322 bits per value and collapses at 2.0. SemKV gives 6.0x storage reduction with no detectable difference; with TurboQuant-MSE, 7.9x.
- **Hardware, code:** not stated (UNVERIFIED). **Hybrid support:** no (Llama, Mistral only).
- **Compliance:** yes (post-hoc; needs a cliff-measurement sweep, not training).
- **Accuracy risk:** low above the cliff by construction, but the cliff must be measured on Qwen3.5 and on long summarization.
- **Difficulty:** high. Mixed per-token precision needs new kernels. Not in vLLM or SGLang.
- **What we could extend:** methodology. Sweep `int8_per_token_head`, `int4_per_token_head` and `turboquant_4bit_nc` on our ROUGE set to find where Qwen3.5 falls off the cliff.

### 11. FlashOffloading (arXiv 2611.07542). Partially verified (abstract).
Source: https://arxiv.org/abs/2611.07542; code https://github.com/vllm-project/vllm-ascend/tree/releases/v0.30.0
- **Problem:** offloading KV to DRAM frees HBM, but load and management overhead raises latency, so the added concurrency does not turn into throughput.
- **Core algorithm:** host-DRAM-centric KV for both prefill and decode, with:
  - a rolling HBM cache for prefill;
  - a hot cache for decode;
  - a reverse sparse index (no extra miss-lookup cost);
  - a compute-load overlapped kernel.
  The sparse index suggests decode reads only part of the KV. Whether this is lossy is UNVERIFIED.
- **Hardware:** Ascend 910C P/D-disaggregated platform. The model is GLM-5.2 with MTP3 (a draft-like speculative method we cannot use). PCIe generation not stated.
- **Numbers:** under a 30 ms TPOT constraint, prefill throughput up to 1.38x and decode up to 1.91x.
- **Hybrid support, A100, accuracy:** not addressed or reported (UNVERIFIED).
- **Compliance:** core offload yes; their MTP setup no.
- **Implemented in:** vLLM-Ascend only.
- **What we could extend:** the "rolling HBM window during prefill" idea for 200K-token prefills under a 24 GiB cap.

### 12. vLLM blog: Qwen3.5 at 25K TPS/GPU (2026-08-06). Verified.
Source: https://vllm.ai/blog/2026-08-06-qwen35-25k-tps
- **Setting:** Qwen3.5-397B-A17B-**NVFP4** on a GB200 NVL72, P/D disaggregation with Dynamo, vLLM nightly-d223c90. GDN prefill microbenchmarks on 8x B200.
- **Optimizations:**
  - FlashInfer Blackwell GDN prefill kernel (FlashInfer PR #3001; vLLM PR #40717): up to 5.92x kernel speedup, 1.13x end-to-end prefill, 12% lower TTFT. Blackwell-only, so **not usable on SM80**.
  - HMA + NIXL hybrid SSM-FA state transfer (PRs #35758, #36687, #37416, #37635, #37310, #41869).
  - Async-scheduling race fixes for hybrid models (PRs #48481, #45357). Without them, accuracy collapsed to zero.
  - Flags: `--mamba-ssm-cache-dtype bfloat16` (more decode capacity), `--language-model-only` (fused QK-norm+RoPE+gate path), `--async-scheduling`, `--max-num-batched-tokens 16384`.
  - Prefix caching was disabled (random data).
- **Compliance:** NVFP4 weights are forbidden for us; KV/state flags are fine. MTP is not used in the blog.
- **Relevance:** low overall. Useful items:
  - `--mamba-ssm-cache-dtype bfloat16` halves GDN state (48 to about 24 MiB per sequence). Accuracy impact on 200K-token recurrence is unknown and must be measured; the blog only checked GSM8K.
  - `--language-model-only`.
  - Confirmation that the hybrid async-scheduling fixes matter for accuracy.

### M. Marconi: Prefix Caching for the Era of Hybrid LLMs (MLSys 2025). Verified (abstract + arXiv HTML v3).
Sources: https://arxiv.org/abs/2411.19379 and https://arxiv.org/html/2411.19379v3; repo https://github.com/ruipeterpan/marconi
- **Problem:** SSM states are updated in place, so they cannot be rolled back to a shorter prefix.
  - Reuse is all-or-nothing and needs an exact prefix match at a checkpointed position.
  - Each state is 10-100x larger than one token's KV.
  - Fine-grained checkpointing (every 32 or 256 tokens) creates many large, rarely hit entries. With block size 32, 25.0% of KV blocks were reused but only 0.4% of SSM states.
- **Checkpoint placement:**
  - After decoding, at the last decoded token (serves input+output reuse such as multi-turn chat).
  - During prefill, at speculative branch points: radix-tree nodes where a new sequence diverges from a cached one (serves purely-input reuse such as shared system prompts or documents).
  - Chunked SSM kernels cache the state at the second-to-last chunk boundary; non-chunked kernels use a two-pass prefill.
- **Admission:** before prefill, a speculative radix-tree insertion checks whether the input creates a new intermediate node; if so, the state at that prefix is checkpointed. A shared prefix is identified on its 2nd occurrence and reused from the 3rd. At most 2 SSM states are admitted per sequence.
- **Eviction:** FLOP-aware utility S(n) = recency(n) + α · flop_efficiency(n) (FLOPs saved per byte), both normalized. Nodes with at most 1 child are evictable, not just leaves; KV of an evicted intermediate node merges into its child.
  - α starts at 0 (pure LRU).
  - After a bootstrap window of 5-15x the requests seen before the first eviction, a grid search replays the trace and picks the best α (takes seconds).
- **Versus prior work:** vLLM+ and SGLang+ (fine-grained checkpoint baselines with LRU).
- **Hardware:** AWS p4d.24xlarge (8x **A100-40GB**, 1152 GB RAM). Jamba-1.5-Mini TTFT runs on 4x A100-40GB under vLLM FP16. Main simulation model: 7B hybrid (4 attention / 24 SSM layers).
- **Hybrid support:** core topic (Mamba1/Mamba2-style states). GDN is not tested, but GDN state is a fixed-size recurrent state, so the same logic applies (inference).
- **SM80:** yes. **Compliance:** yes (exact). **Accuracy risk:** none.
- **Difficulty:** medium in vLLM.
  - vLLM v0.34 "align" mode already checkpoints Mamba/GDN state only at i·block_size positions and at the end of each scheduler step (source-verified: `mamba_cache_mode` doc).
  - `enable_mamba_shared_prefix_checkpoint` adds a checkpoint at the shared-prefix junction, but only with EAGLE/MTP (source-verified), so it is not usable for us as is.
  - Marconi's branch-point admission and FLOP-aware eviction are not in vLLM (UNVERIFIED for SGLang beyond the HiCache branch-checkpoint feature).
- **What we could extend:** for our 6-requests-per-prefix workload, make sure the end of the shared document has a GDN checkpoint.
  - Option: align `mamba_block_size` and chunk boundaries so a checkpoint lands exactly at the shared-prefix end.
  - Option: patch vLLM to register a checkpoint at the radix branch point without requiring EAGLE.
  - The GDN state is small (about 48 MiB per checkpoint, versus about 6.1 GiB BF16 KV for a 200K prefix on the 8 attention layers), so FLOP-aware eviction should strongly favor keeping long-prefix entries.

## 3. Briefly noted (one line each; abstract-level, verified unless marked)
- **PagedAttention / vLLM (SOSP'23)**, https://arxiv.org/abs/2309.06180: OS-style paged KV blocks with near-zero fragmentation and sharing; 2-4x throughput versus FasterTransformer/Orca. Code: github.com/vllm-project/vllm.
- **RadixAttention / SGLang**, https://arxiv.org/abs/2312.07104: radix-tree automatic KV prefix reuse plus a compressed FSM; up to 6.4x throughput. The arXiv page lists no venue (it appeared at NeurIPS 2024 per common knowledge; UNVERIFIED here). Code: github.com/sgl-project/sglang.
- **LMCache**, https://arxiv.org/abs/2510.09665: KV cache layer that offloads and shares KV across GPU, CPU, storage and network for vLLM/SGLang, with batched movement and compute/I/O pipelining; up to 15x throughput with vLLM. Code: github.com/LMCache/LMCache. Hybrid/GDN support UNVERIFIED. vLLM v0.34 exposes it as `kv_offloading_backend="lmcache"`.
- **FlashInfer (MLSys'25)**, https://arxiv.org/abs/2501.01005: block-sparse, composable KV formats with JIT attention templates and a load-balanced, CUDA-graph-compatible scheduler; 29-69% ITL reduction and 28-30% long-context latency reduction. Code: github.com/flashinfer-ai/flashinfer.
- **FlexGen**, https://arxiv.org/abs/2303.06865: LP-based placement of weights and KV across GPU, CPU and disk plus 4-bit weight/KV compression for throughput on one 16GB GPU (OPT-175B at about 1 token/s). Its 4-bit weight compression is forbidden for us.
- **ShadowKV**, https://arxiv.org/abs/2410.21465: low-rank key cache on GPU, values offloaded to CPU, sparse KV reconstructed on the fly; up to 6x batch and 3.04x throughput **on A100**. Lossy (sparse attention); training-free status UNVERIFIED. Code: github.com/bytedance/ShadowKV.
- **CacheGen (SIGCOMM'24)**, https://arxiv.org/abs/2310.07240: custom KV codec into bitstreams with bandwidth-adaptive compression for KV streaming; 3.5-4.3x smaller KV and 3.2-3.7x lower fetch+process delay. Code: github.com/UChi-JCL/CacheGen.
- **LayerKV**, https://arxiv.org/abs/2410.00428: layer-wise KV block allocation and offload to host with an SLO-aware scheduler; up to 69x TTFT reduction and 28.7% fewer SLO violations. GPUs not named; no code listed.
- **Marconi (MLSys'25)**: see section M above.

## 4. What is directly usable in vLLM v0.34.0 on A100 (source-verified, not yet run)
| Option | Flag(s) | SM80 path | Notes |
|---|---|---|---|
| Hybrid prefix caching | `--enable-prefix-caching` (implies `mamba_cache_mode="align"`), `--mamba-block-size` | yes | GDN state checkpointed at i·block_size and at scheduler-step ends |
| Shared-prefix junction checkpoint | `enable_mamba_shared_prefix_checkpoint` | n/a | Requires EAGLE/MTP, so not usable for us without a patch |
| CPU KV offload tier | `kv_offloading_size=<GiB>`, `kv_offloading_backend=native` or `lmcache` | yes | Native offloading handles `MambaSpec` groups and needs prefix caching for hybrid block alignment |
| TurboQuant KV | `--kv-cache-dtype turboquant_k8v4` / `turboquant_4bit_nc` (/ `k3v4_nc`, `3bit_nc`) | **yes** (Triton; FP8-e4b15 keys for k8v4 on SM<8.9; FA2 prefill) | Hybrid models supported in v0.34; long-prefix continuation dequantizes the full prefix |
| UltraQuant KV | `--kv-cache-dtype ultraquant_4bit` | **no** (FP8-e4nv query path, gfx950 kernel; not in CUDA backend list) | ROCm-oriented |
| INT8 per-token-head KV | `--kv-cache-dtype int8_per_token_head` | **yes** (Triton backend; only `fp8*` dtypes are rejected below SM89) | About 2x capacity; scales stored in head padding |
| INT4 per-token-head KV | `--kv-cache-dtype int4_per_token_head` | yes (same backend) | More aggressive; validate the accuracy cliff |
| FP8 per-token-head KV | `--kv-cache-dtype fp8_per_token_head` | **no**: the Triton backend raises ValueError on SM<89 for any `fp8*` dtype | |
| GDN state dtype | `--mamba-ssm-cache-dtype bfloat16` | yes | Halves GDN state; accuracy at 200K tokens unknown |

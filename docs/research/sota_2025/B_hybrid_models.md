# B. Serving hybrid (linear-attention / SSM + attention) models: survey of 2025+ work

Scope: prefix caching and state checkpoints for hybrid models, memory management for KV + recurrent state together,
GDN / linear-attention prefill kernels, Qwen3-Next / Qwen3.5 serving, state offload vs recompute, and where
long-context prefill time goes. Marconi (MLSys'25) is already in `docs/research/sources_notes.md` and is not repeated.

Survey date: 2026-12-04. Local vLLM tree: `/home/yereum/src-cache/vllm-v0.34.0` (paths below are relative to it).

Verification legend:
- **V**: I opened the page, PDF, or repo myself and the numbers come from it.
- **PV**: I opened the page but some fields only came from search snippets or figures I could not read.
- **UNVERIFIED**: I could not confirm the field.

All reported results are the authors' own claims. None were reproduced here.

---

## 0. What our model looks like to a serving engine

| Item | Value | Source |
|---|---|---|
| Layout | 8 × (3 × (GDN → FFN) → 1 × (Gated Attention → FFN)), 32 layers, hidden size 4096, FFN 12,288 | HF model card Qwen/Qwen3.5-9B (V) |
| GDN | 16 QK heads, 32 V heads, head_dim 128 | HF card (V) |
| Attention | 16 Q heads, 4 KV heads, head_dim 256, RoPE on 64 dims | HF card (V) |
| Context | 262,144 native | HF card (V) |
| Full-attention KV | 32 KiB/token BF16 → 4.6 GiB for a 150K-token document | `docs/model_analysis.md` (analytic) |
| GDN state | ≈49 MiB per sequence (fp32), the same as about 1.5K tokens of KV | `docs/model_analysis.md` |

Consequence: after the BF16 weights are loaded, only about 3–5 GiB of the 24 GiB is left for cache. That is about
**one document's KV**. The GDN state is cheap by comparison (one checkpoint ≈ 1% of a document's KV). For us, the
hybrid-specific problem is therefore not state memory. It is (a) whether a prefix hit can resume, because the
recurrent state exists only at checkpoints, and (b) how long a document's attention KV can stay cached.

---

## 1. Works surveyed (2025 or later)

### 1.1 Jenga: Effective Memory Management for Serving LLM with Heterogeneity. **V (abstract) / PV (venue)**
- **Venue/date:** arXiv 2503.18292, 24 Mar 2025. SOSP 2025, pp. 446–461, DOI 10.1145/3731569.3764823 (PV: from the researchr listing in search results, not opened).
- **URL:** https://arxiv.org/abs/2503.18292
- **Code:** no standalone repo is listed on the arXiv page. The paper says it is implemented on vLLM (authors include Woosuk Kwon and Kaichao You).
- **Problem:** PagedAttention assumes every layer has the same per-token embedding size and the same dependency pattern. Mixed layer types (sliding window, Mamba, vision embeddings) break that assumption.
- **Mechanism:** a two-level allocator. Its large page is the LCM of the per-layer-type page sizes, and per-type small pages sit inside it. Each layer type gets its own caching and eviction policy (for example, prefix-hit rules that depend on layer type).
- **Results:** up to 79.6% better GPU memory utilization, and up to 4.92× (1.80× average) more throughput than vLLM. The abstract names no hardware ("various GPU configurations"; UNVERIFIED).
- **Fits our rules:** yes. Memory management only.
- **SM80:** not hardware-specific.
- **In vLLM v0.34:** yes, as the hybrid memory allocator: `vllm/v1/core/kv_cache_coordinator.py` (`HybridKVCacheCoordinator`, line ~617) and `MambaSpec` in `vllm/v1/kv_cache_interface.py`. It can be disabled with `--disable-hybrid-kv-cache-manager` (`vllm/config/scheduler.py:194`).
- **What we can take:** keep the HMA on. Disabling it removes Mamba prefix caching. Per-layer-type eviction is the right idea for us: one GDN checkpoint per document should outlive the KV blocks in the middle of the document.

### 1.2 Hybrid Models as First-Class Citizens in vLLM (vLLM team, PyTorch blog). **V**
- **Venue/date:** PyTorch blog, 5 Nov 2025.
- **URL:** https://pytorch.org/blog/hybrid-models-as-first-class-citizens-in-vllm/
- **Code:** vLLM upstream (https://github.com/vllm-project/vllm).
- **Problem:** in V0, Mamba state was a separate tensor per `max_num_seqs`, which caused OOM risk and blocked prefix caching and P/D disaggregation.
- **Mechanism:** one allocator for KV and Mamba state. The attention block size is raised until the attention page is at least as large as the Mamba state page, and the Mamba page is padded so the two are exactly equal (the example uses 672-token attention blocks). Mamba tensors are re-strided so that attention and Mamba views of the shared `KVCacheTensors` do not corrupt each other. The kernel block size is decoupled from the manager block size. `FULL_AND_PIECEWISE` CUDA graphs hide the Triton launch overhead.
- **Results:** V1 vs V0 on H100, 32K random input and 128 output tokens: Nemotron-Nano-12B-v2 throughput +2% to +18%; granite-4.0-h-tiny up to +91%. Mamba prefix caching was "experimental" at the time.
- **Fits our rules:** yes.
- **SM80:** yes. Triton Mamba/GDN kernels and FlashAttention backend.
- **In vLLM v0.34:** yes, plus later additions:
  - `mamba_cache_mode` (`"align"`/`"none"`, `vllm/config/cache.py:314`)
  - `mamba_block_size` (line 303)
  - `mamba_page_size_padded`
  - `prefix_match_unit` (line 204)
- **What we can take:** at our size, page alignment forces large attention blocks (about 1088 tokens, see `docs/model_analysis.md`). Use `prefix_match_unit` (vLLM PR #46384, July 2026, found in search; the local flag is confirmed) so that prefix matching is finer than the physical block.

### 1.3 Hybrid Models Meet SGLang: More than Full Attention (SGLang team, PyTorch blog). **V (text) / PV (benchmark figures are images only)**
- **Venue/date:** PyTorch blog, 3 Dec 2025.
- **URL:** https://pytorch.org/blog/hybrid-models-meet-sglang-more-than-full-attention/
- **Code:** https://github.com/sgl-project/sglang (follow-up PR #14792 added page size > 1, the overlap scheduler, and branching-point caching. Merged 15 Dec 2025 according to the search result; PV).
- **Problem:** recurrent state is updated in place, so it cannot be rolled back. It is huge per request, and the kernels are "all or nothing" for reuse.
- **Mechanism:**
  - Separate Mamba pool and KV pool, with the ratio set by `--mamba-full-memory-ratio`. An elastic pool built on CUDA VMM resizes the two at runtime.
  - `MambaRadixCache`:
    - **match** returns the deepest node that holds a Mamba state and copies that state into a private request slot.
    - **insert** forks a state checkpoint after chunked prefill or decode.
    - **evict** keeps two LRU lists: KV is evicted from leaf to root, and Mamba states can be evicted from any node.
  - Speculative decoding: one state slot per draft token.
  - P/D: the state is transferred atomically.
- **Results:** H200, Qwen3-Next-80B-A3B-FP8, TP2. MTP at batch 1: 257 / 307 / 325 tok/s with acceptance lengths 2.71 / 3.41 / 4.23. Prefix-cache gains are shown only in a figure (UNVERIFIED numbers).
- **Fits our rules:** yes for prefix caching. MTP counts as a "draft model?" question. The model's own MTP head is not a separate draft model, but check the rules; out of scope here.
- **SM80:** Triton kernels, not arch-gated (PV).
- **In vLLM v0.34:** the equivalent is `mamba_cache_mode="align"` (`vllm/v1/core/single_type_kv_cache_manager.py`, `MambaManager`, ~line 1440). The shared-prefix junction checkpoint is `enable_mamba_shared_prefix_checkpoint`, but it only applies with EAGLE/MTP (`vllm/config/cache.py`).
- **What we can take:** the "copy the checkpoint into a private slot, never mutate the cached one" rule, and separate eviction for state vs KV. vLLM already copies in align mode, so the open item is eviction priority, not correctness.

### 1.4 Unified Radix Cache (SGLang/LMSYS blog). **V**
- **Venue/date:** LMSYS blog, 11 Aug 2026.
- **URL:** https://www.lmsys.org/blog/2026-08-11-unified-radix-cache
- **Code:** SGLang, enabled with `SGLANG_ENABLE_UNIFIED_RADIX_TREE=1`.
- **Problem:** separate radix trees per attention type (full / SWA / Mamba) do not compose with the hierarchical cache (HiCache).
- **Mechanism:** one radix tree keyed by token. Each layer type attaches as a component with its own validator:
  - FULL needs KV along the whole path.
  - SWA needs a contiguous trailing window.
  - MAMBA needs a checkpoint at the frontier, and the state is copied before mutation.

  The match boundary is the deepest node that every validator accepts. Each component has eviction hooks for GPU L1 and host L2, and HiCache moves component data across GPU → host → L3.
- **Results:** DeepSeek-V4-Flash, 4×H200: L1-only 9.4K tok/s; L1+L2 14.3K tok/s; L3 145.5K effective input tok/s at a 98% hit rate. Session-aware eviction on Qwen3.5-397B lowers TTFT by 2.9–16.6% compared with LRU.
- **Fits our rules:** yes.
- **SM80:** not stated (UNVERIFIED).
- **In vLLM v0.34:** comparable pieces are `HybridKVCacheCoordinator` plus `OffloadingConnector`, which handles Mamba align (`vllm/distributed/kv_transfer/kv_connector/v1/offloading/scheduler.py:138`, `resolve_mamba_align_size`).
- **What we can take:** a GPU→host L2 tier gives a large multiplier when the working set (several 150K-token documents) exceeds GPU memory. That is exactly our case.

### 1.5 vLLM PR #45845: Honor prefix-cache retention interval for Mamba/linear attention. **V**
- **Venue/date:** GitHub PR, opened 16 Jun 2026 and merged 23 Jun 2026.
- **URL:** https://github.com/vllm-project/vllm/pull/45845
- **Code:** in vLLM.
- **Problem:** align mode snapshots the recurrent state at block boundaries. With small blocks (128), the snapshots took about 80% of the KV pool and pushed out live attention prefixes. The hit rate fell from about 85% to 75%.
- **Mechanism:** `MambaManager` keeps one state per retention-interval segment plus the latest replay boundary, the same way SWA retention works. A hit resumes from the nearest retained boundary, which is at most one interval coarser.
- **Results:** Kimi-Linear-48B-A3B, TP4, 50 prompts × 60 turns, GPU UNVERIFIED. With interval 512, the hit rate is 98.5% and throughput about 200K tok/s. Before the change, throughput was about 18% lower and p99 about 3× worse.
- **Fits our rules:** yes.
- **SM80:** not hardware-specific.
- **In vLLM v0.34:** yes. `prefix_cache_retention_interval` (`vllm/config/cache.py:285`) defaults to `0`, which keeps only semantic checkpoints: the latest replay boundary and shared-prefix junctions. `None` keeps all checkpoints. Validation is in `vllm/v1/core/kv_cache_coordinator.py:33`.
- **What we can take:** keep the default `0`. With about 6 requests per document there is exactly one useful junction, the end of the document. Dense checkpoints (about 18 per 150K-token document at 8K steps, about 0.9 GiB) would cost as much as 30K tokens of KV.

### 1.6 LMCache: Hybrid attention models (Qwen3.5 / Qwen3-Next GDN) with vLLM. **V (doc page; no date shown, UNVERIFIED)**
- **URL:** https://docs.lmcache.ai/mp/hybrid_models.html
- **Code:** https://github.com/LMCache/LMCache
- **Problem:** external, host-tier KV reuse for GDN hybrids.
- **Mechanism:** the GDN conv and SSM state are registered as opaque pages, in their own object group separate from the attention layers. `--mamba-cache-mode align` is mandatory because GDN does not support the `all` mode. The connector chunk is rounded up to a multiple of vLLM's unified block size N (N=544 for Qwen3.5-0.8B, N=784 for the 27B).
- **Results:** no performance numbers. One stated limitation: outputs are **not bit-exact** between cached and fresh runs, because the GDN kernels are not batch-invariant. The doc says to validate by score instead.
- **Fits our rules:** yes. Explicit CPU copies, no UVM.
- **SM80:** not stated.
- **In vLLM v0.34:** the `LMCacheMPConnector` is external. The in-tree alternative is `OffloadingConnector` (`vllm/distributed/kv_transfer/kv_connector/factory.py:237`; the CPU backend is `vllm/v1/kv_offload/cpu`; flags `--kv-offloading-size` / `kv_offloading_backend`, `vllm/config/cache.py:407`). For Mamba it treats the state as a single page (`offloading/config.py:79`).
- **What we can take:** cached-path outputs will differ slightly from cold-path outputs. That matters for our ROUGE ≥ 60% per-request floor, so measure it. Proof that host offload of KV plus GDN state works for exactly our model family.

### 1.7 Gated Delta Networks: Improving Mamba2 with Delta Rule (Yang, Kautz, Hatamizadeh). **V**
- **Venue/date:** ICLR 2025 (camera ready, arXiv 2412.06464 v3, 6 Mar 2025).
- **URL:** https://arxiv.org/abs/2412.06464
- **Code:** https://github.com/NVlabs/GatedDeltaNet (kernels in FLA).
- **Problem:** Mamba2 gating forgets quickly but cannot do targeted updates. DeltaNet does targeted updates but cannot erase quickly.
- **Mechanism:**
  - Recurrence: `S_t = S_{t-1}·α_t(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ`.
  - Chunkwise training and prefill: the intra-chunk part uses a WY representation through the UT transform, `T = [I + strictLower(diag(β)(Γ⊙KKᵀ))]⁻¹ diag(β)`. The inter-chunk state passes `S_{[t+1]} = decay(S_{[t]}) + (Ũ − W·S_{[t]}ᵀ)ᵀK`. Almost all of the work is matmuls on tensor cores, but the state pass over chunks is sequential.
- **Results:** training throughput on one H100 for 1.3B models is about the same as DeltaNet and slightly behind Mamba2 (exact values are only in a figure, UNVERIFIED). The hybrids are H1 (GDN + SWA) and H2 (Mamba2 + GDN + SWA).
- **Fits our rules:** this is the model's own operator.
- **SM80:** the FLA Triton implementation runs on Ampere.
- **In vLLM v0.34:** `vllm/third_party/flash_linear_attention/ops/{chunk.py, chunk_delta_h.py, wy_fast.py, solve_tril.py, chunk_o.py}`, with `FLA_CHUNK_SIZE = 64` (`ops/utils.py:32`). Called from `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`.
- **What we can take:** the chunk_delta_h stage is sequential over 64-token chunks, with parallelism only across heads × V-tiles. At B=1 and 32 heads, an A100's 108 SMs are poorly filled. This is why batching two prefills, or splitting one prefill with context parallelism, helps GDN more than it helps GEMMs.

### 1.8 flash-linear-attention (FLA) library, 2025–2026 releases. **V (README)**
- **Venue/date:** GitHub repo. The README news covers GDN in Qwen3-Next (2025-09), KDA (2025-10), CP for GDN/KDA (2026-03), TileLang backend (2026-04), and the FlashQLA backend for GDN (2026-07).
- **URL / code:** https://github.com/fla-org/flash-linear-attention
- **Mechanism:** Triton chunked kernels. `chunk_gdn` is the prefill path and `fused_recurrent` the decode path.
- **Results (README, GB200, CUDA 12.9), fwd `chunk_gdn` vs FlashAttention-2:**
  - B1, T8192, H96, D128: 1.265 ms vs 3.753 ms.
  - B2, T16384, H16, D128: 1.029 ms vs 5.035 ms.

  FA2 wins at small T.
- **Fits our rules:** yes.
- **SM80:** "platform-agnostic". The README does not name A100 specifically (UNVERIFIED for SM80 tuning).
- **In vLLM v0.34:** a vendored copy is in `vllm/third_party/flash_linear_attention`. On SM80, `_resolve_gdn_prefill_backend` (`qwen_gdn_linear_attn.py:185–350`) always returns `"triton"`. FlashInfer GDN is SM90 and SM10x/12x only; CuteDSL is SM10x/11x only. The fused CUDA **decode** kernel (`VLLM_GDN_DECODE_KERNEL=cuda`, the default) needs only compute capability ≥ 8.0 (`qwen_gdn_linear_attn.py:953`), so we get it.
- **What we can take:** the local benchmark `benchmarks/kernels/benchmark_gdn_chunk.py` can measure our real GDN prefill share on the A100. Re-tuning Triton autotune configs for SM80 is the only kernel lever we have.

### 1.9 FlashQLA: Efficient Context Parallelism for Gated DeltaNet (Qwen team). **V**
- **Venue/date:** arXiv 2611.32039, 24 Nov 2026.
- **URL:** https://arxiv.org/abs/2611.32039
- **Code:** https://github.com/QwenLM/FlashQLA
- **Problem:** the sequential dependency between chunks limits GDN parallelism when batch or head counts are small, which is the long-context case.
- **Mechanism:**
  - Decay-aware boundary-state preparation.
  - Context parallelism inside one GPU and across GPUs ("Dual CP"), with summaries shared between levels.
  - Auto-CP selection.
  - TileLang kernels with warp-group specialization.
  - The API takes `initial_state` and `cu_seqlens`.
- **Results:** single GPU (H200), 1.7–3.1× forward and up to 4.4× backward vs FLA Triton. 8×H200 up to 1M tokens: 4.8× forward.
- **Fits our rules:** yes (exact kernel).
- **SM80:** **No.** The repo lists SM90/100/103/120/121 and CUDA ≥ 12.8.
- **In vLLM v0.34:** not present. No `flashqla` in the tree; GDN prefill backends are triton/flashinfer/cutedsl/aiter/sycl/hip only.
- **What we can take:** the kernel cannot be used. The *idea* (intra-GPU CP: compute per-segment chunk summaries in parallel, then a short sequential combine) is the only known way to fill 108 SMs at B=1. A Triton port is possible but expensive, and GDN is a small share of our prefill (see §2).

### 1.10 SparseGDN: Chunk Sparse in Linear Attention. **V (HTML, partial)**
- **Venue/date:** arXiv 2610.41420, 30 Oct 2026.
- **URL:** https://arxiv.org/html/2610.41420
- **Code:** UNVERIFIED (none given).
- **Problem:** GDN-core prefill cost at long context.
- **Mechanism:** training-free *approximation*. It keeps only the diagonal and adjacent 16-token blocks of the intra-chunk inverse. A selector based on tail-activation norms, recurrent lifetime, and gate visibility decides which pair-chunk events to keep (about 29%), and the kept events are executed sparsely in CSR form.
- **Results:** Qwen3.5-9B GDN-core speedup is 1.50× at 4K and 1.93× at 128K (GPU UNVERIFIED; Triton 3.5). RULER: 96.62 → 96.50. GDN core only; projections, attention, and MLP are excluded.
- **Fits our rules:** grey. Not weight pruning, but outputs change, which puts ROUGE at risk.
- **SM80:** UNVERIFIED.
- **In vLLM v0.34:** no.
- **What we can take:** this is the only 2026 paper that times Qwen3.5-9B's GDN core at 128K. A 1.9× gain on about 5–10% of prefill (§2) is at most about 5% end-to-end. **Not worth the ROUGE risk.**

### 1.11 HiState: Hierarchical Prefix Cache Management for Hybrid LLM Serving in Agentic Workloads. **V (abstract)**
- **Venue/date:** arXiv 2610.41508, 30 Oct 2026.
- **URL:** https://arxiv.org/abs/2610.41508
- **Code:** UNVERIFIED (none given).
- **Problem:** a recurrent checkpoint cannot recover a shorter prefix, and keeping many checkpoints evicts other sessions' prefixes.
- **Mechanism:** KV stays in fast memory and historical recurrent checkpoints go to SSD. Key observation: a hit reads many KV entries but only **one** checkpoint, so offloading checkpoints is cheap. Adaptive checkpoint interval and unified eviction.
- **Results:** up to 5.73× p99 TTFT vs vLLM-Marconi and 5.44× vs SGLang-HiCache, on coding-agent traces. Hardware and models UNVERIFIED.
- **Fits our rules:** yes.
- **SM80:** not hardware-specific.
- **In vLLM v0.34:** no. It is built on vLLM. The nearest in-tree feature is `OffloadingConnector` with Mamba-align support.
- **What we can take:** keep the single end-of-document GDN checkpoint (49 MiB) in host RAM. Restoring it is about 2 ms over PCIe, compared with re-prefilling the whole document.

### 1.12 TideCache: Efficient Hybrid LLM Serving with Transparent Cache Management and Layer-Wise Streaming. **V (abstract)**
- **Venue/date:** arXiv 2611.26619, 19 Nov 2026 (MIT Han lab and others).
- **URL:** https://arxiv.org/abs/2611.26619
- **Code:** UNVERIFIED.
- **Problem:** hybrid caches have demands that differ by layer type, and only the global-attention layers need long prefixes.
- **Mechanism:**
  - A transparent cache pool redistributes physical pages behind fixed virtual addresses.
  - A **cache streamer** uses the compute time of bounded-state (GDN/SWA) layers to prefetch the *next global-attention layer's* prefix KV from host into GPU slots shared across those layers. Generated KV stays resident.
  - The scheduler chooses resident or streamed execution per request.
- **Results:** GB300/GH200 superchips, compared with SGLang + HiCache: up to 2.04× more agent turns, P50 per-token latency −20–59%, P50 TTFT 1.40–3.05×. Models UNVERIFIED.
- **Fits our rules:** yes (explicit copies).
- **SM80:** no hardware gate, but the paper assumes a fast C2C link. Our PCIe4 is about 20× slower (UNVERIFIED ratio).
- **In vLLM v0.34:** no.
- **What we can take:** our 3:1 layout gives 3 GDN+FFN layers of compute per attention layer to hide each attention layer's KV transfer. Per attention layer, a 150K-token prefix is 150K × 4 KiB ≈ 0.57 GiB, about 25 ms at 25 GB/s. Only worth it when several requests share the streamed prefix (§3, idea 3).

### 1.13 FrontierReplay: Split-Free Exact Prefix Caching for Hybrid Language Models. **V (abstract)**
- **Venue/date:** arXiv 2611.26020, 19 Nov 2026.
- **URL:** https://arxiv.org/abs/2611.26020
- **Code:** UNVERIFIED.
- **Problem:** exact checkpoints in the middle of a prompt force the prefill to be split, which adds scheduler steps. Coarse grids waste reuse.
- **Mechanism:** run the prefill uncut, log a short window of the recurrent-layer inputs, then rebuild the exact state at a predictable boundary (turn end, branch point) with a cross-layer, state-only replay kernel. The paper says this is 6–37× cheaper per token than recompute. Retention is frontier-aware, and unused checkpoint slots are given back to KV.
- **Results:** median TTFT −16–89% vs exact caches, goodput up to 4.26×. Approximate replay methods lose up to 17% accuracy. Hardware and models UNVERIFIED.
- **Fits our rules:** yes (exact).
- **SM80:** UNVERIFIED.
- **In vLLM v0.34:** partially. Align mode plus `prefill_checkpoint` positions (`single_type_kv_cache_manager.py:1451–1770`, `get_mamba_prefill_checkpoint_position`) take the split-at-boundary route.
- **What we can take:** for us the junction is the end of the document, and the hit loses at most one block (about 1K tokens). The split cost is one extra step per document, so the gain is small. Note it, don't build it.

### 1.14 DASC: Decay-Aware State Compression for Hybrid Linear-Attention Serving. **V (abstract)**
- **Venue/date:** arXiv 2608.30386, v1 31 Aug 2026, v2 9 Oct 2026.
- **URL:** https://arxiv.org/abs/2608.30386
- **Code:** UNVERIFIED.
- **Mechanism:** per-head and per-channel retention horizons are derived from the decay gates of GDN/KDA. Only long-horizon state units are stored, in a ragged layout. On reuse the dropped units are zero-filled, or refreshed by replaying a bounded suffix. **Lossy.**
- **Results:** KDA checkpoints 2.63× smaller. Under a fixed checkpoint budget, mean TTFT −42.6% and input throughput +68.4%. Hardware UNVERIFIED.
- **Fits our rules:** risky (lossy state).
- **SM80:** UNVERIFIED.
- **In vLLM v0.34:** no.
- **What we can take:** nothing directly. With one checkpoint per document, checkpoint memory is about 1% of KV, so compression gains nothing for us.

### 1.15 Qwen3-Next: Towards Ultimate Training & Inference Efficiency (Qwen team). **PV**
- **Venue/date:** Alibaba Cloud blog repost dated 14 Oct 2025. The original Qwen blog was Sept 2025; I did not open the original (UNVERIFIED).
- **URL:** https://www.alibabacloud.com/blog/qwen3-next-towards-ultimate-training-%26-inference-efficiency_602580
- **Code:** HF `Qwen/Qwen3-Next-80B-A3B-*`. The vLLM model is `vllm/model_executor/models/qwen3_next.py`.
- **Mechanism:** a 3:1 GDN : gated attention layout, the same one Qwen3.5-9B inherits. Output-gated attention, head_dim 256, RoPE on 25% of dims, native MTP.
- **Results:** prefill throughput about 7× Qwen3-32B at 4K and more than 10× beyond 32K. Decode about 4× at 4K and more than 10× beyond 32K. Hardware UNVERIFIED.
- **Fits our rules:** MTP would count as speculative decoding. Is it allowed? It is not a separate draft model, but it is a rules question.
- **SM80:** yes, through the Triton path.
- **In vLLM v0.34:** yes. `qwen3_next.py` and `qwen3_5_mtp.py`.
- **What we can take:** the official story is that long-context prefill is dominated by the 25% of layers that are attention. That matches §2.

### 1.16 Kimi Linear: An Expressive, Efficient Attention Architecture (Kimi team). **V (abstract)**
- **Venue/date:** arXiv 2510.26692, 30 Oct 2025.
- **URL:** https://arxiv.org/abs/2510.26692
- **Code:** the paper says the KDA kernel and vLLM implementation are open-sourced (links UNVERIFIED on the abstract page; KDA is in FLA and vLLM `kda_checkpoint.py`).
- **Mechanism:** a KDA (channel-wise gated delta rule) + MLA hybrid.
- **Results:** up to 75% less KV and up to 6× decode throughput at 1M context. Hardware UNVERIFIED.
- **Fits our rules:** different model, so only for reference.
- **In vLLM v0.34:** yes. `vllm/model_executor/layers/mamba/kda_checkpoint.py` and `gdn/kimi_gdn_linear_attn.py`.
- **What we can take:** the vLLM retention-interval work (§1.5) was driven by this model's multi-turn serving, so our flags are tested against a real hybrid workload.

**Count of 2025+ works opened:** 16 (1.1–1.16) plus the Qwen3.5-9B HF card. Fully or mostly verified: 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9. Abstract-level only: 1.10–1.14, 1.16. Partial: 1.1 (venue), 1.15 (original source).

---

## 2. Prefill time split for a ~150K-token prompt on an A100-class GPU

**No source I found gives a measured GEMM / full-attention / GDN breakdown at 100K–200K tokens for a GDN hybrid.**
- SparseGDN times only the GDN core and does not name the GPU.
- FLA gives kernel times on GB200.
- The Qwen blog gives only relative throughput.

The split below is therefore an **estimate** built from the numbers listed next.

### Inputs

| Input | Value | Provenance |
|---|---|---|
| Linear-layer FLOPs | ≈13.8 GFLOP/token (FFN 4.83B + GDN projections 1.61B + attention projections 0.47B params, ×2) | my analytic estimate from the HF card dims. Matches `docs/model_analysis.md` |
| Full-attention FLOPs at position p | 8 layers × 4 × 16 heads × 256 × p = 131,072·p FLOP/token | analytic |
| Total attention for causal prefill to L | 65,536·L² | analytic |
| GDN-core FLOPs | ≈0.13 GFLOP/token: ~(3·d_k·d_v + 4·C·d)·2 per head-token × 32 heads × 24 layers, C=64 | analytic, rough. FLOPs are about 1% of the total, but the kernel is latency-bound |
| FLA `chunk_gdn` speed | 1.265 ms for B1×T8192×H96×D128 = 0.79M head-tokens, on GB200 | FLA README (source) |
| SparseGDN | Qwen3.5-9B GDN core is the target, 1.93× at 128K. Absolute ms only in figures | source |
| A100 BF16 dense peak | 312 TFLOPS | NVIDIA spec, not re-fetched here (UNVERIFIED in this session) |
| Our dev-GPU measurement | cold TTFT 41.4 s for a ≈143.6K-token book on RTX 5080 *with weight offload*. Not A100 | `experiments/EXPERIMENTS.md` (local) |

### Estimate for L = 150K, batch 1, chunked prefill at 8K, FA2 + FLA-Triton on A100 40GB PCIe (all ranges are my assumptions)

| Component | FLOPs | Assumed A100 rate | Time (est.) | Share |
|---|---|---|---|---|
| Dense GEMMs (QKV/O, GDN in/out projections, FFN) | 2.07 PFLOP | 170–235 TFLOPS (55–75% of peak; the PCIe 250 W part may clock down) | **8.8–12.2 s** | ~45–50% |
| Full attention, 8 layers (FA2, head_dim 256, GQA 4:1, causal, paged chunked prefill) | 1.47 PFLOP | 130–190 TFLOPS (hdim 256 is less efficient than 128) | **7.7–11.3 s** | ~40–45% |
| GDN core, 24 layers (chunk_gdn: kkt, solve_tril, wy, chunk_delta_h, chunk_o) | ~0.02 PFLOP | scaled from FLA GB200: 115M head-tokens → ~0.19 s on GB200; ×4–10 for A100 plus the low SM fill at H=32 | **0.7–1.9 s** | ~4–8% |
| Elementwise and memory-bound ops (conv1d, gates, L2norm, RMSNorm, RoPE, KV write, GDN state checkpoint writes) and launch overhead | n/a | bandwidth-bound | **0.4–1.5 s** | ~2–6% |
| **Total cold prefill** | | | **≈18–26 s** | |

Cross-checks:
- Attention FLOPs per token pass GEMM FLOPs at p ≈ 13.8e9/131,072 ≈ 105K. At L = 150K the attention:GEMM FLOP ratio is 0.71.
- At L = 210K the ratio is about 1.0, so attention reaches about half of prefill.
- Our existing analytic range (15–40 s, `docs/model_analysis.md`) brackets this estimate.

Implications:
1. On SM80 the GDN layers are **not** the prefill bottleneck. Kernel work on GDN (FlashQLA, SparseGDN, autotune) is capped at roughly 5–8% of cold prefill.
2. About 90% of the cost is GEMM plus 8-layer attention, and exactness rules out shrinking either one. **Not prefilling again** (prefix reuse, host-tier caching) is the lever.
3. A cached follow-up whose suffix is about 200 tokens costs about 200 × (13.8 + 19.7) GFLOP ≈ 6.7 TFLOP, under 0.1 s of compute (estimate). Its TTFT is therefore dominated by queueing behind cold prefills (see EXP-007) and by cache *availability*.

---

## 3. Top 3 actionable ideas for our setting (ranked)

### 1. Host-RAM tier for document prefixes: attention KV plus the single end-of-document GDN checkpoint
- **Evidence:**
  - HiState: one checkpoint per hit, so moving checkpoints off GPU is cheap.
  - SGLang Unified Radix Cache: L1→L2 gave +52% tok/s.
  - LMCache hybrid doc: works for Qwen3.5 GDN in align mode.
  - TideCache.
- **Why it matters for us:** after the weights there is about 3–5 GiB of cache, which is about one 150K-token document at BF16 KV (4.6 GiB). Poisson arrivals interleave documents, so a document's prefix is evicted between its 6 requests and the whole document is re-prefilled, at an estimated 18–26 s on A100.
- **What a restore costs (estimate):**
  - KV: 4.6 GiB at about 20–25 GB/s pinned PCIe4 → **0.2–0.25 s**.
  - GDN checkpoint: 49 MiB → about 2 ms.

  That is about 100× cheaper than recompute. Host RAM (1 TiB) holds every document of the run.
- **vLLM v0.34 cost: low–medium.**
  - In-tree `OffloadingConnector` with the CPU backend (`--kv-offloading-size`, `vllm/config/cache.py:407`). It is already Mamba-align aware (`offloading/scheduler.py:138`; Mamba counted as one page in `offloading/config.py:79`).
  - Requires `--enable-prefix-caching`, which gives `mamba_cache_mode=align`, and keeping `prefix_cache_retention_interval=0`.
- **Work items:**
  1. Confirm that the end-of-document GDN checkpoint is offloaded and restored, not only the attention blocks. Otherwise a KV hit with no state hit falls back to a full recompute.
  2. Check that restore overlaps with compute.
  3. Measure ROUGE drift between cached and cold paths, since LMCache warns that output is not bit-exact.

### 2. Make checkpoint and eviction policy document-aware: protect the junction checkpoint, keep checkpoints sparse, match at a finer unit
- **Evidence:**
  - vLLM PR #45845: dense snapshots took about 80% of the pool, and sparse retention brought the hit rate back to 98.5%.
  - Jenga and SGLang: separate eviction for state vs KV.
  - FrontierReplay and Marconi: checkpoint only at predictable branch points.
- **Settings:** keep `prefix_cache_retention_interval=0` (semantic checkpoints only). Set `prefix_match_unit` (`vllm/config/cache.py:204`) so a hit is not rounded down to the about-1088-token physical block.
- **Small scheduler/manager patch:** the end-of-document checkpoint of a document that still has pending or expected follow-ups must never be evicted before that document's KV, because the KV is useless without the state. This plugs into our S3/S5 deferral logic.
- **Expected effect:** fewer "KV hit but no state" full recomputes under memory pressure. Each one avoided saves a whole cold prefill. Without idea 1 this matters most; with it, it is a cheap safety net.
- **Cost:** low for the flags. Medium for an eviction-priority hook in `MambaManager` / `kv_cache_coordinator.py`.

### 3. Layer-wise streaming of attention KV for same-document follow-ups (TideCache idea, adapted to PCIe)
- **Idea:** once a document's 5 short questions are batched together (same prefix), keep its attention KV in host RAM and stream each attention layer's prefix (≈0.57 GiB per layer at 150K tokens) into one shared GPU slot while the preceding 3 GDN+FFN layers run.
- **Benefit:** frees GPU memory for a second concurrent document and the summary decode, with no recompute.
- **Cost (estimate):** about 25 ms per attention layer, about 0.2 s per forward pass, amortized over every request in the batch that shares the prefix.
- **Constraints:**
  - Acceptable for the TTFT of follow-ups.
  - For decode it adds about 0.2 s per step, which must stay under 10× the single-run TPOT. That may only work if the 5 questions decode together and the step is not latency-critical, or with FP8 KV (half the bytes) if allowed.
- **Cost: high.** It needs a custom attention-layer prefetch hook in the model runner (attention layers 4, 8, …, 32) and a shared staging buffer, and nothing in v0.34 does this. Attempt it only after ideas 1 and 2 are measured.

**Deprioritized:**
- GDN kernel work: FlashQLA is SM90+, SparseGDN is lossy, and either is capped at about 5–8% of cold prefill (§2). Do a quick `benchmarks/kernels/benchmark_gdn_chunk.py` run on the A100 first to confirm the GDN share.
- DASC state compression: our checkpoint memory is already about 1% of KV.
- MTP speculative decoding: rules question ("draft models" forbidden). Not pursued here.

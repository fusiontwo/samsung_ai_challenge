# A. Sparse and approximate PREFILL attention for long contexts: implementation-level deep dive

Date: 2026-12-05. Author: research agent (cluster A). Status: research only. Nothing here has been built or run.

**Compliance label for the whole cluster: GRAY.** Sparse attention changes the attention *compute* at prefill. It does
not change weights, the stored KV or the input. It may fall under "attention backend choice / custom kernels" if the
accuracy gates pass, but the organizers have not confirmed this. Any release that uses it must say so, and the user
decides (AGENTS.md; `docs/compliance_matrix.md`).

**GPU labels.** No A100 measurements exist. Every A100 number below is either quoted from a paper, with the paper's own
hardware named, or marked **[EST]**. Claims are tagged **VERIFIED** (read in paper or code) or **UNVERIFIED**.

**Sources read (shallow clones under `/tmp/claude-1000/s/294420420801/scratchpad/repos/`)**

| Repo | Commit read |
|---|---|
| microsoft/MInference | `eaa226e` (2026-11-18) |
| bytedance/FlexPrefill | `a24b27b` (2025-05-19) |
| mit-han-lab/x-attention | `e379887` (2025-07-06) |
| mit-han-lab/Block-Sparse-Attention | `49d6c39` (2026-01-17) |
| thu-ml/SpargeAttn | `ae5b629` (2026-02-24) |
| jiwonsong-dev/CompactAttention | `c10c359` (2026-10-18) |
| vllm-project/flash-attention | `cb32b88` (2026-12-03) |

Also read: legacy vLLM `v0.9.0/vllm/attention/backends/dual_chunk_flash_attn.py` (downloaded), the installed vLLM
v0.34.0 source (`.../scratchpad/src/vllm`, cited below as `vllm/...`), and FlashInfer 0.7.3 (`.../scratchpad/src/flashinfer`,
cited as `flashinfer/...`).

---

## 0. TL;DR

- **None of the four named works runs as-is in our setting** (SM80, head_dim 256, GQA 4, FP8 paged KV, chunked
  prefill, prefix caching). VERIFIED from code:
  - The MInference CUDA kernel (the one vLLM and SGLang merged) is head_dim **128 only**. Its Triton fallback is ≤128.
    vLLM v0.34 also removed the index-builder op and the backend that used it.
  - FlexPrefill requires `q_len == k_len` and head_dim ≤128. It runs batch 1 only and loops over heads on the host.
  - XAttention's executor (Block-Sparse-Attention) is ≤128. Head_dim 256 passes its argument check and then **silently
    launches nothing**. Its estimator needs `num_q_heads == num_kv_heads`.
  - SpargeAttn supports head_dim {64,128} only. Its causal mask is top-left aligned, so it is wrong for a chunk
    attending to a longer prefix. Its SM80 SageAttn2 API passes `is_causal=False` to the kernel. It also quantizes Q
    and K to INT8.
- **The idea all four share is sound and portable**: a cheap block-score estimate, then attention over only the
  selected KV blocks. Two pieces of evidence make it fit our case:
  - **CompactAttention** (NeurIPS 2026, code available) does exactly this for *chunked* prefill. It runs a dense
    FlashInfer paged-prefill kernel over a per-group gathered page table, with no copy. It reports 2.79× attention
    speedup at 128K on H200 at near-dense RULER.
  - In **our own vLLM v0.34 + FlashInfer 0.7.3 install**, the same mechanism can be built from parts that already ship
    on SM80 with head_dim 256 and FP8 KV. One part is FlashInfer's paged prefill, which v1.0.2 already uses. The other
    is the per-KV-head re-paging trick that `VariableBlockSparseAttentionWrapper` uses internally.
- **Hybrid-model evidence** (Qwen3.5-9B, Qwen3-Next) says the 8 full-attention layers of our model *are* sparse enough:
  - An oracle that keeps only the top 2048 keys per query stays within 0.48 RULER points of dense on **Qwen3.5-9B**
    (4K–100K).
  - Training-free MInference, FlexPrefill and XAttention lose 0.45–1.23 RULER points on Qwen3-Next.
  - Speedups on hybrids are diluted because only 1 in 4 layers is attention: 1.42× TTFT at 128K on Qwen3.5-9B with a
    *trained* indexer.
- **Top idea ("PSP", page-sparse prefill)**: implementation-level sparse prefill for the 8 attention layers. It uses a
  FlashPrefill-style mean-K selector, keeps the question suffix dense, and is gated to deep chunks (position >32K).
  - **[EST] +18% to +62% saturated QPS** (central **+38%**, i.e. 0.29 → ~0.40 QPS in our A100 model).
  - Risk: accuracy on per-request ROUGE (the 60% floor) and integration (FlashInfer `plan()` needs lengths on the
    host).
  - Cost: about 7–10 days. Compliance: GRAY.

---

## 1. Our setting: what a sparse prefill must work with (VERIFIED in local vLLM v0.34 / FlashInfer 0.7.3)

### 1.1 Where it hooks in
- **Hook point.** Qwen3.5 full-attention layers are `Qwen3NextAttention` (`vllm/model_executor/models/qwen3_5.py:155-164`).
  They call `self.attn(q, k, v)`, then apply the sigmoid output gate *outside* the backend
  (`vllm/model_executor/models/qwen3_next.py:476-490`). The attention backend therefore only has to return
  softmax(QKᵀ)V. On SM80 with FP8 KV, the backend is `FlashInferImpl.forward` (`vllm/v1/attention/backends/flashinfer.py:2217`).
  Prefill tokens sit at the back of the batch. The dense prefill call is `prefill_wrapper.run(prefill_query,
  kv_cache_for_fi, q_scale, k_scale, v_scale, out=...)`, a `BatchPrefillWithPagedKVCacheWrapper` over the whole paged
  context (prefix plus the current chunk) (`flashinfer.py:2389-2483`).
- **What a sparse path must replace.** It must replace only that prefill call, for the 8 layers. Decode stays dense.
- **What a plugin needs.** It can wrap `FlashInferImpl.forward`. When `num_prefill_tokens > 0` and the request's
  context exceeds a threshold, it routes the prefill slice to a sparse executor. Otherwise it falls through.

### 1.2 Pages, layout and planning
- **Pages.** The vLLM hybrid block is 1088 tokens with FP8 KV (`docs/model_analysis.md:26`). On SM80, FlashInfer's
  kernel page size must be ≤64 (`flashinfer.py:587-611`, assertion at `flashinfer.py:1004-1011`), so the kernel sees
  **64-token pages** (1088 = 17 × 64). **64 tokens is therefore the natural block-sparse granularity**, and prefix-cache
  hits (multiples of 1088) are always page aligned.
- **KV layout.** The cache is logically `[L, B, H, N, C]` with K and V packed in the content dim
  (`vllm/v1/kv_cache_layout.py:11-27`; `flashinfer.py:2347-2380`, "HND and contiguous", `kv_cache_permute.split(hs,
  dim=-1)`). When the layout is block-contiguous (`kv_cache_layout.py:45-47`), each (block, kv-head) slice
  `[N=64, C=2·256]` is one contiguous run. That means **each (block, kv-head) slice can be addressed as its own
  1-head page** through an `as_strided` view with page stride `N·C`. This is the trick FlashInfer's
  `VariableBlockSparseAttentionWrapper` uses: it rewrites `[num_kv_heads, num_blocks, block, D]` as
  `[num_kv_heads*num_blocks, block, 1, D]` and runs the paged prefill kernel with one "request" per (kv_head,
  row-block) (`flashinfer/sparse.py:1940-2010`). Applying it to vLLM's cache, with no copy, is a design claim:
  **UNVERIFIED** at run time.
- **Planning cost.** `BatchPrefillWithPagedKVCacheWrapper.plan()` copies `qo_indptr` and the KV lengths to the host
  (`flashinfer/prefill.py:3837-3853`). An *adaptive* (threshold) selection computed on the GPU therefore forces one
  GPU→CPU sync per layer. A *fixed per-tile budget* whose length is known on the host avoids this: only
  `paged_kv_indices` is filled on the device. VERIFIED (code). The cost of the sync is UNVERIFIED.
- **Causal alignment for sparse sub-requests.** FlashInfer's causal mask is bottom-right aligned
  (`kv_idx ≤ q_idx + kv_len − qo_len`). Take a page list `[selected past pages (all < tile start)] ++ [contiguous pages
  ending at the tile's last token]`. Masking stays exact: the past pages are always visible, and the trailing run keeps
  a constant position offset. RoPE is already applied to the cached K (vLLM caches post-RoPE K), so dropping pages does
  not shift positions. This follows from the kernel's documented semantics; it has not been tested (UNVERIFIED).

### 1.3 FLOP model (from the shared brief)
- Linear: 13.8 GFLOP/token.
- Attention: 8 layers × 4·16·256 = **131,072 FLOP per (query token, key)**.
- Worked example: an 8K chunk at position 150K costs 1.61e14 attention FLOP against 1.13e14 linear FLOP. **Deep chunks
  are attention-dominated.**
- Workload: attention is 10.7 of 27.3 PFLOP = 39%.

### 1.4 The [EST] QPS formula used throughout
Let `f` be the fraction of saturated GPU time spent in full-attention prefill kernels. `r` is the cost of the sparse
version relative to dense:

`r = ρ/η + o`

- `ρ` = FLOP-weighted kept density. It includes sink, local window and the current chunk's diagonal.
- `η` = efficiency of the sparse executor per kept block, relative to dense FlashInfer.
- `o` = selector and planning overhead, relative to dense attention.

Then **QPS_new / QPS_old = 1 / (1 − f·(1 − r))**.

How `f` is bounded:
- Attention is 39% of the FLOPs.
- FA2 with head_dim 256 and in-kernel FP8→BF16 runs at or below GEMM efficiency (the brief puts it 0–25% slower). This
  pushes the time share up.
- GDN (~12 s of ~207 s) and overheads push it down.

So f ≈ 0.30–0.45, central 0.38. [EST]

External anchor on Qwen3.5-9B: a 1.42× TTFT gain at 128K from near-total sparsification (§6) implies an attention time
share of at least ~0.30 at 128K.

---

## 2. MInference 1.0 (Jiang et al., NeurIPS 2024 spotlight)

**Bibliography.** arXiv 2407.02490.
- Code: github.com/microsoft/MInference @ `eaa226e`.
- Kernel merged into vLLM's FlashAttention fork (vllm-project/flash-attention PR #33) and SGLang (PR #5327), per the
  README.
- Used by Qwen2.5-1M through vLLM PR #11844 (the DualChunk backend).

### 2.1 Mechanism
**Offline step.** Each head is assigned one of three patterns:
- A-shape: sink plus local window.
- Vertical-Slash: top-k columns plus top-k diagonals.
- Block-Sparse: top-k 64×64 blocks from mean-pooled Q and K.

The assignment comes from a "kernel-aware" search that maximizes attention-output recall at a fixed FLOP budget
(about 1K global plus 4K local tokens).

**Online step, Vertical-Slash.** Per head, the **last 64 queries** are multiplied with all keys and softmaxed. Column
sums give the vertical top-k and diagonal sums give the slash top-k. These are converted to per-64-row-block lists of
slash *blocks* (64×64) and vertical *columns* (1×64). The sparse FA kernel then visits only those.

### 2.2 Implementation (VERIFIED)
- **Offline search.** `minference/modules/minference_forward.py:129-227` (`search_pattern`) builds the dense softmax
  matrix and scores the candidate settings `[(30,800),(100,750),(500,700),(3500,100)]` and block_sparse `(8,1)` by
  attention-mass recall. The paper (VERIFIED) says it uses **one calibration sample** (synthetic KV-retrieval, 30K
  tokens), takes ~15 min on one A100, and searches the space of Table 7. Configs ship per model as JSON, e.g.
  `configs/Qwen2.5_7B_Instruct_128k_instruct_kv_out_v32_fit_o_best_pattern.json`. In that Qwen2.5-7B config all 784
  heads are vertical_and_slash; the most common setting, (1000, 6096), covers 411 heads.
- **Online estimation.** `minference_forward.py:381-396` (`vertical_and_slash_kernel`): `last_q = min(64, q_len)`,
  `topk` over vertical and slash with sink/local forced.
- **Index builder.** `csrc/vertical_slash_index.cu:27-100` (`convert_vertical_slash_indexes_kernel`) produces
  `block_count/block_offset/column_count/column_index` with BLOCK_M = BLOCK_N = 64.
- **Kernels.**
  - Preferred: `sparse_attn_func` from SGLang or vLLM (`minference/ops/pit_sparse_flash_attention_v2.py:11-31`).
  - Triton fallback: `_triton_mixed_sparse_attention`, which asserts `Lk in {16,32,64,128}`
    (`pit_sparse_flash_attention_v2.py:171-172`).
- **The vLLM FA2 sparse kernel.**
  - Source: `vllm-flash-attention/csrc/flash_attn/flash_api_sparse.cpp`. It checks
    `params.d == 128, "run_mha_fwd_sparse only supports headdim=128 for now to keep binary small."` (`:156`), no
    split-KV (`:155`), BLOCK_M fixed at 64 (`:146-149`), and contiguous K/V only (a `block_table` is declared but
    unused, `:383`).
  - Template traits for Headdim 256 exist (`flash_fwd_sparse_launch_template.h:69`, 64×64 tiles, 4 warps), so a rebuild
    could add them.
  - Indices are per *query* head, so GQA is not shared (`flash_fwd_sparse_kernel.h:223-224,259`).
  - The causal mask is bottom-right aligned, so it supports `seqlen_k > seqlen_q` (`flash_fwd_sparse_kernel.h:49-53,242`).
- **The shipped v0.34 binary.** `vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so` contains only the
  `run_mha_fwd_sparse_<…,128,…>` instantiations (checked with `strings`). The Python wrappers are still present
  (`vllm/vllm_flash_attn/flash_attn_interface.py:612-778`).
- **What v0.34 removed.** The `convert_vertical_slash_indexes` custom op and the DualChunk backend are gone: no match in
  `vllm/` Python or `.so` files.
- **MInference's own vLLM patch** (`minference_forward.py:1173-1330`, `forward_vllm_080`):
  - It targets the V0 engine.
  - It is sparse only when there is no prefix/paged context. With `block_tables` non-empty it falls back to dense
    `flash_attn_varlen_func` (`:1325`).
  - It runs a Python loop over heads (`:903`).
- **Legacy vLLM DualChunk backend** (v0.9.0, `dual_chunk_flash_attn.py`):
  - This one *did* run MInference with chunked prefill and a paged prefix. Per chunk it took the last 64 queries of
    that chunk (`:752`), scored intra/succ/inter KV gathered with `k[block_tables_…]` (gather copies, `:739-803`), and
    built per-head vertical/slash buffers in Python loops (`:852-960`).
  - It shows the method can be made chunk-compatible, at high host overhead.
  - Qwen2.5-1M (arXiv 2501.15383, VERIFIED): "leverage the last 64 tokens within each chunk", 32K chunks. On
    1M-token sequences they also needed a "sparsity refinement" calibration that recovers recall via
    exp(lse_sparse − lse_full).

### 2.3 Fit for SM80 / head_dim 256 / GQA 4 / FP8 KV / vLLM v0.34 / hybrid / chunked
- **No as shipped.**
  - head_dim 256 is unsupported in both the CUDA and the Triton paths.
  - There is no paged-KV input (it would need a gather copy of up to 200K × 4 heads × 512 B ≈ 400 MB per layer per
    chunk, or a kernel change).
  - BF16/FP16 only, so FP8 KV would need dequantization into the gather.
  - The v0.34 index op is gone.
- **Hybrid.** The pattern configs are per model and per head. None exists for Qwen3.5, so it would need an offline
  search (GRAY, see 2.6).
- **Chunked prefill.** Only via the Qwen2.5-1M "last 64 queries of each chunk" approximation. That estimate is weaker
  for early queries of an 8K chunk (UNVERIFIED for our model).

### 2.4 Reported results
- Speed: single **A100**, BF16, LLaMA-3-8B-1M-class models (paper, VERIFIED).
  - End-to-end prefill: 1.8× at 100K, 4.1× at 300K, 6.8× at 500K, 10× at 1M.
  - Kernels at 1M: Vertical-Slash about 13×, Block-Sparse about 30× faster than FlashAttention.
  - Index overhead: 5–20% (25% for Block-Sparse).
- Sparsity at 128K: "up to 96.8%"; "reduces 95% of FLOPs". No per-length FLOP ratio at 100–200K is given.
- With the vLLM/SGLang merged kernel (README): 1.64× at 64K, 2.4× at 96K, 2.9× at 128K, 5.2× at 256K. The hardware is
  not stated in the README (UNVERIFIED).
- **Not shown:**
  - head_dim 256, FP8 KV, batches with more than one request, paged prefix or prefix caching.
  - Any hybrid model.
  - The 100K figure (1.8× end-to-end) is the regime we care about. That gain is modest, and it is for an all-attention
    model.

### 2.5 Accuracy evidence (VERIFIED, paper)
- **InfiniteBench En.Sum** (full → MInference):
  - LLaMA-3-8B-262K: 20.2 → 20.5
  - Yi-9B-200K: 8.2 → 7.9
  - GLM-4-9B-1M: 28.3 → 28.8
  - LLaMA-3-70B-262K: 20.7 → 20.6
- **RULER average**:
  - LLaMA-3-8B-262K: 84.4 → 87.0
  - Yi: 78.1 → 74.7
- **Other papers**:
  - FlexPrefill paper (Llama-3.1-8B RULER 128K): MInference 58.17 vs full 78.13.
  - XAttention paper (Llama-3.1-8B RULER 128K): 54.12 vs 76.89.
  - Taken together, MInference degrades at the longest contexts.
- **Qwen2.5-1M**: the original MInference "drops sharply" on NIAH above ~400K. After refinement it "recovers most".
- **Qwen-family GQA**: only NIAH (Qwen2-7B) in the paper.

### 2.6 Compliance
- GRAY: approximate attention compute.
- The offline per-head search is a model-specific calibration artifact, not data or KV "tied to the evaluation".
  However, it is **precomputation from model activations**. If it were ever run on InfiniteBench longbook text (the
  likely evaluation source), it would be evaluation leakage. Any calibration must use held-out non-InfiniteBench text.
  Flag it to the user.

### 2.7 [EST] Effect on our workload
- As shipped: 0. It cannot run.
- If rebuilt (head_dim 256 kernel, paged gather) with MInference's ~95% FLOP reduction: ρ ≈ 0.08–0.15. η is low
  because of gathering (≈0.6) and o ≈ 0.1–0.2, so r ≈ 0.25–0.45. QPS ×1.26–1.40 with f = 0.38.
- Its weaker 128K accuracy in third-party RULER results makes it a poor choice.

### 2.8 Integration cost
- 10–15 days: rebuild FA2 sparse for head_dim 256 plus FP8 dequant, a paged gather, a GPU index builder, and per-chunk
  estimation.
- High risk: per-head host loops, gather memory, and an outdated design.
- **Not recommended.**

---

## 3. FlexPrefill (Lai et al., ICLR 2025 oral)

**Bibliography.** arXiv 2502.20766; OpenReview OfjIlbelrT. Code: github.com/bytedance/FlexPrefill @ `a24b27b`.

### 3.1 Mechanism
There is no offline search. For each head, the last `block_size` (128) queries are scored against all keys.
- The block-pooled estimated distribution is compared with the true one using the square-root Jensen–Shannon
  divergence.
- If D_JS < τ (0.1), the head is "query-aware": block-level attention from mean-pooled Q and K selects blocks until
  cumulative mass reaches γ.
- Otherwise the head uses a vertical-slash pattern sized to reach mass γ (0.9 or 0.95).
- A minimum budget of 1024 tokens applies, and the first and last key blocks are always kept.

### 3.2 Implementation (VERIFIED)
- `flex_prefill/ops/flex_prefill_attention.py`.
- **Entry checks** in `flex_prefill_attention` (`:1791-1880`):
  - `assert batch_size == 1` (`:1824`)
  - `assert q.shape[1] == k.shape[1]` (`:1836`): **no q_len < k_len, so no chunked prefill**
  - `assert head_dim in {16,32,64,128}` (`:1837`)
  - `block_size in {16,32,64,128}` (`:1838`)
- **Pattern selection** in `get_active_blocks` (`:1661-1788`):
  - It uses einsum over the last 128 queries (GQA-aware reshape, `:1675-1690`).
  - The vertical/slash budget divides by a hard-coded 128, not by `block_size` (`:1708-1709`). This is a latent bug
    when block_size ≠ 128.
  - A Python loop runs over query-aware heads with full (num_blocks)² block attention (`:1761-1787`).
  - `torch.unique` runs per head on the host (`:1629`).
- **Sparse kernel.** `triton_block_wise_prefill_attention` (`:1190-1325`) is a Triton FA over a flattened block-index
  list. It allows head_dim ≤256 (`:1220`) but asserts `q_len == k_len` (`:1219`, `:1255`).
- **vLLM support.** README: "has not yet been thoroughly tested", with `enable_chunked_prefill=False, max_num_seqs=1`.

### 3.3 Fit
- **No as shipped**: q == k only, batch 1, head_dim ≤128 at entry, host-side loops, contiguous BF16 only.
- The selection logic is reusable for chunks: score the chunk's last 128 queries against the whole cached prefix. The
  same per-chunk caveat as MInference applies.
- No offline search means it adapts to a new model (Qwen3.5) with only γ/τ chosen. That is good for compliance.

### 3.4 Reported results (VERIFIED, paper; **single A100 80GB**)
- **Attention latency at 128K** (RULER, ms, full → FlexPrefill):
  - LLaMA-3.1-8B: 658.83 → 185.75 (γ=0.9) or 271.07 (γ=0.95)
  - Qwen2-7B: 569.86 → 173 (γ=0.9)
  - GLM-4-9B: 1066.21 → 279.82 (γ=0.9)
- **Speedup at 128K**:
  - LLaMA-3.1-8B: 3.49× at γ=0.9, 2.43× at γ=0.95.
  - γ sweep: 0.97 → 1.89×, 0.85 → 4.60×, 0.6 → 9.81×.
- **Sparsity at 128K**: shown only in a figure; numbers not reported in text.
- **Not shown**: head_dim 256, batching, chunked or paged prefill, FP8, hybrids.

### 3.5 Accuracy (VERIFIED, paper)
- **InfiniteBench En.Sum** (full → FlexPrefill):
  - LLaMA-3.1-8B: 31.91 → 31.82
  - GLM-4-9B: 28.60 → 28.90
  - **Yi-9B-200K: 8.32 → 6.62 (−20%)**
  - Qwen2-7B: 4.65 → 14.27 (the full-attention baseline is evidently broken; the paper does not comment)
- **RULER average**: LLaMA 88.70 → 89.18; Qwen2 68.83 → 70.75. At 128K LLaMA: 78.13 → 79.09.
- **XAttention paper's LongBench, Llama-3.1-8B**: GovReport 34.22 → 32.76 (−4.3%); average 40.34 → 36.83 (−8.7%).
- **SpargeAttn paper, Llama-3.1 at 0.5 sparsity**: LongBench 38.68 → 38.33.
- **Summary**: summarization is mostly preserved, but one of four models lost 20% En.Sum. That is the kind of
  per-model risk our ≥95%-mean and ≥60%-per-request gates punish.

### 3.6 Compliance
GRAY: approximate compute. It needs no calibration on data.

### 3.7 [EST] Effect
- Paper-level r ≈ 0.29–0.41 at 128K on A100 (latency ratio including selection).
- With f = 0.38: QPS ×1.29–1.37. With f = 0.30: ×1.21–1.27.
- This requires rewriting it for chunks, paging, head_dim 256 and GQA, i.e. building §6.

### 3.8 Integration cost
7–12 days if rewritten. **Not usable as-is.** Its *selector* (γ-coverage) is a candidate inside §6.

---

## 4. XAttention (Xu et al., ICML 2025, MIT Han lab)

**Bibliography.** arXiv 2503.16428.
- Code: github.com/mit-han-lab/x-attention @ `e379887`.
- Executor: github.com/mit-han-lab/Block-Sparse-Attention @ `49d6c39`.

### 4.1 Mechanism
- **Block scoring.** Each B×B (128) block of the attention matrix is scored by the sum of **antidiagonal** entries,
  sampled at stride S (8 or 16). Every row and every column of the block contributes one entry, which catches both
  vertical and slash patterns.
- **Implementation of the scoring.** It reshapes Q (reversed within each stride) and K into `L/S × (S·d)` matrices.
  One GEMM therefore yields the antidiagonal sums at 1/S of the QKᵀ cost. A softmax over those scores is then summed
  per block.
- **Selection.** Blocks are kept per query-block row until cumulative mass reaches τ (0.9).
- **Optional per-head thresholds.** Thresholds can be lowered by DP ("not a mandatory component").

### 4.2 Implementation (VERIFIED)
- **Estimator** (`xattn/src/Xattention.py:13-299`, `xattn_estimate`):
  - **Supports q_len < k_len**: the chunk is treated as the bottom rows, with offset `(k_block_num − q_block_num)`
    (`:150-170`, `:250-258`). This is the only one of the four with that property.
  - `assert num_q_head == num_kv_head` (`:31`, `:53`). GQA must be repeat-expanded: K ×4 = 200K × 16 × 256 × 2 B =
    1.6 GB per layer at 200K. Not viable without a rewrite.
- **Triton kernels** (`xattn/src/kernels.py`):
  - `flat_group_gemm_fuse_reshape` (`:325-363`): BLOCK_M = BLOCK_N = 128; it loads `tl.arange(0, HEAD_DIM)` whole
    (`:222-223`) and requires `q_len % (stride·128) == 0` (`:336-337`).
  - `softmax_fuse_block_sum` (`:238-290`).
  - Shared memory at head_dim 256 with default pipelining: Q 128×256 plus K 256×128 in BF16 = 128 KB per stage. This
    likely fails or spills on SM80's 164 KB if more than one stage is used (UNVERIFIED).
- **Executor.** `block_sparse_attn_func` (Block-Sparse-Attention), called with `assert block_size == 128`,
  `assert batch_size == 1` (`Xattention.py:356-357`).
- **Block-Sparse-Attention head-dim support.**
  - It only instantiates hdim 32/64/128 for SM80 (`csrc/block_sparse_attn/src/flash_fwd_block_hdim{32,64,128}_*_sm80.cu`).
  - `HEADDIM_SWITCH` has **no branch above 128** (`src/static_switch.h:40-52`).
  - Meanwhile `mha_varlen_fwd_block` only checks `head_size <= 256` (`flash_api.cpp:312`). With head_dim 256 the
    dispatch lambda falls through and **no kernel is launched**, so the output is silently uninitialized. VERIFIED
    in code; not executed.
  - Block granularity must be a multiple of 128 (`flash_api.cpp:270-276`).
  - The mask is bottom-right aligned (`flash_fwd_kernel.h:137-141`).
  - No paged KV.

### 4.3 Fit
- **No as shipped**: head_dim 256 unsupported (and silently wrong), no GQA in the estimator, no paging, batch 1.
- The **antidiagonal estimator is the most chunk-friendly selector** of the four. In a rewrite it could read the
  paged FP8 K directly.

### 4.4 Reported results (VERIFIED, paper)
- **Densities** (Llama-3.1-8B, RULER, S = 4/8/16):
  - 64K: 9.43 / 10.98 / 11.32%
  - 128K: 6.20 / 6.89 / 7.32%
- **Speedup.** Maximum prefill-attention speedup over FlashInfer's FA: **13.5× (S=16) and 9.8× (S=8)**, at the
  densities above. The text says "256K", but the densities match its 128K column (inconsistent in the paper).
- **Hardware not named in the text.** The demo says "a single A100" (README). Treat the GPU as UNVERIFIED.
- **Pattern-selection time**: up to 24.9× faster than MInference's and 5.9× faster than FlexPrefill's.
- **Not shown**: head_dim 256, chunking, paging, hybrids, batching.

### 4.5 Accuracy (VERIFIED, paper; Llama-3.1-8B-Instruct, S=8)
- **LongBench** (full → XAttention):
  - GovReport 34.22 → 34.41
  - QMSum 23.25 → 23.26
  - MultiNews 26.69 → 27.04
  - Average 40.34 → 40.60
- **RULER 128K**: 76.89 → 72.31 (S=8) and 71.11 (S=16). FlexPrefill scores 74.67 there.
- **Third-party, Qwen3-Next** (UniPrefill paper): RULER average 94.76 → 93.53, the largest loss of the methods tested.

### 4.6 Compliance
GRAY. Per-head threshold DP is optional (calibration); the fixed-τ mode needs no data.

### 4.7 [EST] Effect
- Selector cost o ≈ 1/(2S) of dense attention = 3.1% (S=16) to 6.3% (S=8). This is too costly relative to a mean-K
  selector (§6, o ≈ 1%), but it is more faithful.
- With ρ ≈ 0.10–0.20 and η ≈ 0.85: r ≈ 0.15–0.30, giving QPS ×1.36–1.48 at f = 0.38. Only via a §6-style executor.

### 4.8 Integration cost
- Estimator port to paged FP8 and GQA-max aggregation: 3–4 days on top of §6.
- The Block-Sparse-Attention executor is unusable.

---

## 5. SpargeAttn (Zhang et al., ICML 2025, thu-ml)

**Bibliography.** arXiv 2502.18137. Code: github.com/thu-ml/SpargeAttn @ `ae5b629`.

### 5.1 Mechanism
SpargeAttn has two stages, both on top of SageAttention, which quantizes **Q and K to INT8 per block**.
- **Stage 1.** Compress each block by its mean, but only blocks whose tokens are self-similar (cosine threshold θ).
  Compute the pooled QKᵀ softmax and keep blocks by top-CDF τ or top-k. Non-self-similar blocks are always computed.
- **Stage 2.** Inside the kernel, skip the PV product for a warp when exp(m_local − m_global) is negligible (λ,
  `pvthreshd`).
- **Hyperparameters.** θ, τ and λ are **tuned per layer offline** on five sample inputs under L1-error bounds (paper).
  The newer `*_topk` APIs need no tuning.

### 5.2 Implementation (VERIFIED)
- **API** (`spas_sage_attn/core.py`):
  - `spas_sage2_attn_meansim_topk_cuda` (`:106-170`).
  - `assert headdim in [64, 128]` (`:133`; also `:67, :200, :259, :302`).
  - On SM80 it calls `qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(q_int8, k_int8, v,
    o, lut, valid_block_num, pvthreshd, q_scale, k_scale, 1, False, 1, scale, 0)` (`:138-141`). The 11th argument is
    `is_causal` (binding at `csrc/qattn/qk_int_sv_f16_cuda_sm80.cu:188-201`), and it is hard-coded to **False** even
    when the caller passes `is_causal=True`. Causality then comes only from the block mask, so diagonal blocks are
    computed non-causally. VERIFIED in code; effect not run.
  - The SageAttn1-based APIs pass `_is_causal` correctly (`:265`, `:308`).
- **Causal mask** (`csrc/qattn/attn_utils.cuh:335-348`): `out_of_boundary = (kv_idx > q_idx)` with no
  `kv_len − qo_len` offset. It is **top-left aligned**, so it is wrong for a query chunk at the end of a longer KV.
- **SM80 kernel**: CTA_Q 128, CTA_K 64, PV accumulation in fp32 despite the name (`qk_int_sv_f16_cuda_sm80.cu:308-345`).
  Generated instantiations cover head_dim {64,128} only (`csrc/qattn/instantiations_sm80/autogen.py:13`).
- **Block map**: `get_block_map_meansim_fuse_quant` (`spas_sage_attn/utils.py:371-421`) makes INT8 Q/K a by-product
  of selection, so **the sparsity and the quantization are coupled in the API**.

### 5.3 Separating sparsity from INT8 Q/K
- `block_sparse_sage2_attn_cuda` (`core.py:172-233`) accepts an external block mask but still runs INT8 QKᵀ.
- No BF16-QK sparse path exists on SM80, so using only the sparsity means taking the selector
  (`get_pool_sim_triton_simmean_fuse_quant`) and running it through another executor.
- INT8 QKᵀ is an *activation* quantization inside attention. It is not weight quantization and not KV storage.
- It is a second, independent accuracy risk on top of FP8 KV and sparsity, so it is GRAY+.

### 5.4 Reported results (VERIFIED, paper)
- **Language** (Llama-3.1-8B, 128K, full → SpargeAttn at 0.54 sparsity):
  - WikiText ppl 6.013 → 6.020
  - LongBench 38.68 → 39.06
  - InfiniteBench 0.6594 → 0.6638
  - NIAH 0.907 → 0.909
- **Hardware**: RTX 4090 (24K) and L40 (128K). Kernel speed is reported in TOPS: 156.9 → 708.1 (unitless "1/t").
- **Sparsity grows with length**: 6.8% at 8K, 54% at 128K. 54% is low compared with XAttention's 93% at 128K.
- **No A100, no head_dim 256, no chunking, no hybrids.**

### 5.5 Compliance
- GRAY+: sparsity plus INT8 Q/K.
- Tuned mode is an offline per-layer calibration (same caveat as MInference).

### 5.6 [EST] Effect
- Not usable (head_dim, causality, top-left mask).
- Even if fixed, 54% sparsity at 128K gives r ≈ 0.5, and INT8 helps on SM80 only if the kernel is fast for head_dim
  256: about ×1.2–1.25 QPS.
- **Not recommended.**

### 5.7 Integration cost
High. It needs a new head_dim 256 SM80 kernel with corrected causal alignment and paging. Its useful idea, the
self-similarity gate, is cheap to copy into §6's selector.

---

## 6. Fifth entry: substitutes that do fit. Recommended basis: CompactAttention-style block-union on FlashInfer paged prefill ("PSP")

### 6.1 CompactAttention (Song et al., NeurIPS 2026 spotlight)
**Bibliography.** arXiv 2605.16839. Code: github.com/jiwonsong-dev/CompactAttention @ `c10c359`.

**Mechanism.**
- *Any* 2D block selector, such as FlashPrefill (training-free) or SeerAttention (learned), produces
  M[b,h,i,j] (query block i, KV block j).
- The mask is OR-ed over query blocks of the chunk ("Q-block union") and over the query heads of a KV group
  ("intra-group union"). That gives one page table per (request, KV group).
- The current chunk is always kept.
- A **dense** FlashInfer paged-prefill kernel runs over the gathered page list with no copy. Only CSR
  `kv_indptr/kv_indices` are built, by a fused CUDA kernel (paper).

**Code read.**
- `compact_attn/modules/flashprefill_prefill.py:880-1130` (`flashprefill_compactattn_prefill_full_kv`) has modes
  `fi_zero_copy`, `fi_zero_copy_subgroup` and `fi_zero_copy_per_query`.
- `compact_attn/kernels/varlen/indexed_dense_prefill_varlen.py:1681-1694` builds a FlashInfer
  `BatchPrefillWithPagedKVCacheWrapper(kv_layout="NHD")`.
- **Selector**: FlashPrefill (arXiv 2603.06199), vendored at `compact_attn/flashprefill_vendor/flashprefill_native_forward.py`.
  - `compute_block_score_chunked` (`:103-208`) scores Q tiles against strided or **mean-pooled K blocks**, with a causal
    offset from `query_start_token`. It is chunk-native.
  - `deal_output_score_chunked` (`:377-416`) keeps a block if `score >= α·max`, plus sink, window, last blocks and an
    optional min-budget top-k.
  - The mean-K cache (`flash_prefill_compute_mean_k`, `:506`) is maintained incrementally, so scoring a chunk costs
    O(chunk × pages × d).

**Fit (VERIFIED/UNVERIFIED as marked).**
- The design maps 1:1 onto our stack: FlashInfer paged prefill is already our SM80 FP8-KV head_dim-256 path.
- Their KV layout is head-major `[B,Hkv,L,D]`. Ours is page-major, but per-(block, head) contiguous (§1.2), so the
  as_strided per-head page view gives the same zero-copy property (UNVERIFIED at run time).
- Hardware tested: RTX PRO 6000 (SM120, FA2) and H200 (SM90, FA3). **SM80 not tested**, but the FA2 backend is the one
  we already run (UNVERIFIED for their code).
- head_dim not stated (UNVERIFIED).
- Their Triton selector loads `tl.arange(0, D_HEAD)` whole. At 256 this needs smaller tiles on SM80 (UNVERIFIED).

**Reported results (VERIFIED, paper).**
- **H200**, LLaMA-3.1-8B, chunk 1024, batch 8, attention time vs dense: 32K **1.34×**, 64K **1.90×**, 128K **2.79×**
  (55,619.7 → 19,899.9 ms). End-to-end 1.98× at 128K. 1.25× over plain FlashPrefill block-sparse at 128K.
- **Accuracy**:
  - RULER average, LLaMA: dense 82.78 → CA-FP 82.30.
  - 128K: 76.59 → 74.17.
  - Qwen3-30B-A3B: 90.46 → 89.37.
  - LongBench-v2 LLaMA: 30.4 → 30.4.
- **Not shown**: SM80, head_dim 256, FP8 KV, 8K chunks, hybrids, InfiniteBench/summarization.

**Important for us.** Q-block union over a whole chunk *inflates density as the chunk grows*. They used 1K chunks; we
use up to 8K. The remedy is in 6.4: one sub-request per (KV head, 128-query tile), so only the 4-head group union
remains.

### 6.2 vLLM v0.34's own QSA sparse paged attention (alternative executor; VERIFIED in code)
- **Where it is.** `vllm/models/qwen4_exp/nvidia/qsa.py:129-279` registers `Qwen4ExpQSABackend` (`is_sparse() → True`,
  FP8/BF16 KV, kernel block `MultipleOf(16)`). It subclasses `Qwen3NextAttention`, the **same class as Qwen3.5's
  attention**.
- **Kernel.** `vllm/models/qwen4_exp/nvidia/ops/qsa.py:73-275` is a Triton split-K kernel that reads per-row
  token-index lists directly from the paged cache, with sigmoid output gate, FP8 byte-decode on SM80 and an SM80 config
  of BLOCK_N 128 / 4 warps (`:627-630`).
- **FlashInfer equivalent.** `flashinfer/sparse.py:2309-2421` (`qsa_sparse_paged_attention`):
  - Hard requirement **head_dim 256**, GQA ≤16.
  - "FP8 and BF16 run on SM80 through SM90" (`flashinfer/experimental/qsa_nvfp4/backend.py:27-35, 104-117`).
- **What is missing.** QSA's *trained* indexer (Qwen4-exp weights) does not exist for Qwen3.5. Training one is
  forbidden. A training-free selector would have to fill `logical_indices [rows, width+1]`.
- **Why it ranks lower.** The kernel is *per query row* (decode-style, M = group size): no Q-tile reuse, 4/16 tensor-core
  rows. Its memory-bound break-even is about 15% density without L2 reuse [EST, from A100 1.5 TB/s vs ~150 TF/s FA2,
  16 FLOP per FP8 KV byte at GQA 4]. It pays off only at very high sparsity (top-2048 at 100K+ ≈ 2%).
- **Evidence anchor.** arXiv 2606.07703 (Qwen3.5-9B, vLLM 0.20 chunked prefill, "GPU 80G", top-2048 per query with a
  *distilled* indexer): TTFT speedup 1.07× at 32K, 1.14× at 64K, 1.28× at 100K, **1.42× at 128K, 1.93× at 256K**
  (VERIFIED, paper). The indexer is trained, so not allowed for us. But these numbers bound what near-total attention
  sparsification buys on *exactly our model*.

### 6.3 Other substitutes checked
- **FlashPrefill V2** (arXiv 2608.19758; github.com/qhfan/FlashPrefillv2): training-free, paged KV, continuous batching,
  chunked (8K/16K), FP8 operands, SGLang backend. **Hopper only (TMA/WGMMA)**, H20 numbers. Not SM80 (VERIFIED, paper).
- **The vLLM FA2 sparse kernel** (MInference's): head_dim 128 only (§2.2).
- **FlashInfer `BlockSparseAttentionWrapper` / `VariableBlockSparseAttentionWrapper`** (`flashinfer/sparse.py:363,
  1657`):
  - Need contiguous single-request K/V.
  - The variable version calls `torch.cuda.synchronize()` inside `plan` (`:2023`).
  - Useful as a *reference* for the per-kv-head re-paging trick, not as the executor.
- **UniPrefill** (arXiv 2605.06221, NeurIPS 2026): **drops tokens** from downstream computation. That is input-token
  dropping, so **FORBIDDEN** for us. Cited only for its hybrid evidence (§7).

### 6.4 Proposed HERMES design "PSP" (page-sparse prefill)
Applies to the 8 full-attention layers, prefill tokens only, chunks whose start position is ≥32K.

1. **Page summaries.**
   - When a chunk's K is written, compute mean-pooled K per (64-token page, kv head) in BF16.
   - Store it in a side tensor indexed by physical page. Size: 4 heads × 256 × 2 B = 2 KiB/page/layer ≈ 31 KiB per 1K
     tokens over 8 layers. At 2 × 262K tokens that is ~16 MiB of GPU.
   - Optionally add a SpargeAttn-style self-similarity flag that forces dissimilar pages to "always keep".
   - Prefix-cache hits reuse the summaries with the page. The host KV tier would need to carry them, or recompute them
     on restore from FP8 K (cheap).
2. **Scoring** (one Triton kernel per layer):
   - For each (q-tile of 128 queries, q-head): softmax over pages of `q·k̄`, scored per query and summed over the tile,
     as in FlashPrefill.
   - Then take the max over the 4 heads of the GQA group, giving a page score per (kv head, tile).
   - Cost: 2 · chunk · pages · 256 · 16 FLOP. That is 1/128 of dense QKᵀ, or o ≈ 0.4% plus elementwise work
     [EST ≈ 1–2%].
3. **Selection.**
   - Always keep: sink page 0, a local window of 2K tokens, and the tile's own causal prefix inside the current chunk.
     Then keep the top pages up to a **fixed budget per position bucket**, so lengths are known on the host and `plan`
     needs no device→host sync (§1.2).
   - Optional safety: also keep pages above α·max (FlashPrefill rule). Any tile whose kept set would exceed its budget
     then falls back to dense for that tile. This needs a single per-layer flag readback; measure that cost.
4. **Execution.**
   - Build one FlashInfer sub-request per (kv head, q-tile): `num_kv_heads=1`, `num_qo_heads=4`, qo_len ≤128 (512 packed
     rows), page list = kept past pages plus the trailing contiguous run.
   - Use a second `BatchPrefillWithPagedKVCacheWrapper` owned by the plugin, with the same FA2 FP8-KV JIT module as
     v1.0.2. Plan once per layer.
   - Output goes straight into `output[num_decode_tokens:]`, with the dense path unchanged for decode.
5. **Dense guards** (accuracy):
   - The **unique suffix of every request** (the question or instruction after the shared book prefix) is computed
     **dense**. It is small, it is the part that "reads" the book, and decode is dense too, so only the book's internal
     contextualization is approximated.
   - Chunks starting below 32K are dense: the loss is ≈ (32/120)² ≈ 7% of a book's attention FLOPs.
   - A per-layer on/off mask (e.g. keep the most retrieval-critical full-attention layers dense) is chosen offline on
     held-out non-InfiniteBench text.
6. **SLO controller.** Feed S6's step-time regression a density-weighted attention term
   (`c2·Σ n·(start + n/2)·ρ̂`) so the chunk-size controller does not over-predict.
7. **Consistency.** The KV computed under PSP is cached and shared by all 6 requests of a book. Results stay
   deterministic, but an approximation error is *correlated* across those 6 requests.

**[EST] effect.**
- **Inputs**:
  - ρ: FLOP-weighted kept density, including sink, window and current-chunk diagonal (≈4% at 100K), plus the 4-head
    union. Set to 0.10–0.30, central 0.20. Basis: XAttention/FlexPrefill report 6–11% at 64–128K on Llama; book text
    is more diffuse and we need conservative budgets.
  - η = 0.85: sub-requests of 512 rows on the same FA2 kernel; split-kv for long page lists.
  - o = 0.03–0.05: scoring, top-k, CSR build, extra `plan` per layer.
  - So r ≈ 0.15–0.50, central 0.28.
- **QPS ratio = 1/(1 − f(1 − r))**:

| Case | f | r | QPS ratio | Gain | QPS (from 0.29) |
|---|---|---|---|---|---|
| Central | 0.38 | 0.28 | 1.38 | **+38%** | 0.29 → 0.40 |
| Conservative | 0.30 | 0.50 | 1.18 | +18% | → 0.34 |
| Optimistic | 0.45 | 0.15 | 1.62 | +62% | → 0.47 |

- Upper bound if attention were free (r = 0): ×1.61 at f = 0.38.
- These are model numbers, not measurements. They are plausible against CompactAttention's 1.98× end-to-end on an
  all-attention 8B model and 2606.07703's 1.42× at 128K on our exact model.

**Integration cost [EST].** 7–10 dev days:
- Page-summary write hook: 1 day.
- Scoring/selection Triton kernel for head_dim 256 on SM80: 2–3 days.
- CSR builder and sub-request planner, as_strided per-head page view, FlashInfer FP8 path: 2–3 days.
- Plugin wrapper of `FlashInferImpl.forward`, suffix-dense guard, S6 density term: 1–2 days.
- Tests, including a bit-exact dense equivalence when the budget equals all pages: 1 day.

**Risks:**
- Accuracy against the per-request 60% floor, especially on 128-token answers.
- FlashInfer `plan` host cost per layer (8 extra plans per step).
- Interaction with the host KV tier, which must carry page summaries or recompute them on restore.
- Organizer ruling on GRAY.

---

## 7. Hybrid-model evidence (Qwen3.5 / Qwen3-Next / Gemma-3)

- **arXiv 2606.07703**, "How Much Dense Attention is Necessary? Oracle-Guided Sparse Prefill for Full/GQA Layers in
  Hybrid Long-Context Models" (Wang et al., June 2026; no code link). VERIFIED, paper.
  - **Model: Qwen3.5-9B.** An attention-mass top-k *oracle* per query (top-k 2048 at 32K–100K) matches dense RULER-13
    within **0.48 points** from 4K to 100K: −0.13 at 100K with 96% sparsity.
  - So the 8 full-attention layers of our model are retrieval-capable at very high sparsity **if the selector is good**.
  - Not tested: summarization, training-free selectors (left to "later versions"), and per-layer concentration. The
    authors' deployable indexer is *distilled* (trained), so not allowed for us.
- **UniPrefill**, arXiv 2605.06221v2 (NeurIPS 2026; github.com/qhfan/UniPrefill). VERIFIED, paper, Table 1.
  - **Qwen3-Next-80B-A3B (3:1 GDN:attention)**, RULER average: dense 94.76; MInference 94.31; FlexPrefill 93.97;
    XAttention 93.53.
  - TTFT at 128K: 1.05× / 1.08× / 1.05×.
  - Gemma-3-12B (5:1 sliding-window:full): 79.99 → 78.26–79.25.
  - Conclusion: training-free sparse prefill **keeps accuracy on hybrids**, but end-to-end gains shrink because only
    1 in 4 layers is accelerated.
  - Their timing is HF Transformers, batch 1, on an 80B MoE. Its attention share is far below our dense 9B at 100–200K,
    so the 1.05× does not transfer (UNVERIFIED how far off).
- **No evidence found** of sparse prefill hurting *summarization* specifically on hybrids. No InfiniteBench En.Sum
  numbers on any hybrid model (searched; not found).
- **Interpretation for us** [EST]:
  - GDN layers already carry local and recency information. The full-attention layers are the only exact long-range
    path, so selector recall matters more than in all-attention models.
  - The oracle result says the information is concentrated, so the risk is in the *estimator*, not in sparsity itself.
  - This argues for (a) conservative budgets, (b) the dense-suffix guard, and (c) measuring page-level recall of each
    selector against exact attention on our model before building the kernel (rec. 1).

## 8. Compatibility matrix (VERIFIED from code unless marked)

| | SM80 | head_dim 256 | GQA native | FP8 / paged KV | q_len < k_len (chunk vs prefix) | Batch > 1 | Offline calibration |
|---|---|---|---|---|---|---|---|
| MInference (FA2 sparse) | yes | **no** (128 only) | no (per q-head) | no / no | yes (kernel); estimator via per-chunk last-64 (Qwen2.5-1M) | varlen yes | **yes** (per-head pattern search) |
| FlexPrefill | yes (Triton) | **no** at entry | partial | no / no | **no** (assert) | **no** | no |
| XAttention + Block-Sparse-Attn | yes | **no** (silent no-op) | **no** (assert) | no / no | **yes** (estimator offset; BSA bottom-right) | no (assert) | optional |
| SpargeAttn | yes (INT8 QK) | **no** | yes | no / no | **no** (top-left mask) | yes | tuned mode yes; topk mode no |
| CompactAttention (+FlashPrefill selector) | UNVERIFIED (FA2 path) | UNVERIFIED | yes (group union) | FlashInfer paged; FP8 UNVERIFIED | **yes** (designed for it) | yes | no |
| vLLM QSA kernel / FlashInfer `qsa_sparse_paged_attention` | **yes** | **yes (only 256)** | yes (≤16) | **yes / yes** | yes (per-row indices) | yes | needs a selector (trained in QSA) |
| PSP (proposed, §6.4) | yes (our FA2 path) | yes | yes | yes / yes | yes | yes | none required (budgets chosen on held-out text) |

---

## 9. Top recommendations for HERMES v3 (ranked)

### Rec 1: Measure before building (selector recall / density harness)
**What.** An offline harness on the dev box (RTX 5080, functional, labelled as such):
- Hook the 8 full-attention layers of Qwen3.5-9B on held-out books from `benchmarks/stress` (**not** InfiniteBench
  longbook).
- Per 8K chunk, compute exact page-level attention mass per (kv-head, 128-query tile) with dense attention.
- Report:
  - Recall (mass kept) and FLOP-weighted density ρ for each selector: mean-K (FlashPrefill), antidiagonal (XAttention,
    S=16), last-128-query (FlexPrefill), oracle.
  - Results per budget, per layer and per position bucket.
- Also record lse_sparse − lse_full, the recall metric Qwen2.5-1M used.

**Gain.** A decision, not throughput. It produces the ρ and recall that every [EST] above depends on.

**Risk.** Low. Runs chunk by chunk, so it fits 16 GB with offload.

**How to measure.** It *is* the measurement. Go if ρ ≤ 0.25 at ≥0.98 mass recall in the deep chunks. Cost: 2–3 days.

### Rec 2: Build PSP (§6.4)
**What.** Page-sparse prefill on FlashInfer paged prefill, with:
- per-(kv-head, q-tile) sub-requests
- mean-K page summaries
- fixed per-bucket budgets
- dense suffix and dense shallow chunks
- per-layer enable mask
- S6 density term

**Gain [EST].** +18% to +62% saturated QPS, central +38% (0.29 → ~0.40).

**Risk.** Medium-high.
- Accuracy against the per-request ROUGE floor.
- `plan` cost.
- The GRAY ruling.

**Measuring without an A100:**
- **Accuracy.** Run the release pipeline on the dev box with PSP on vs off against the BF16/BF16 reference through
  `benchmarks/evaluation/gates.py`. Numerics are GPU-independent apart from kernel ordering. Use internal targets:
  mean ratio ≥0.98, min ≥0.80.
- **Equivalence.** With budget = all pages, PSP must be bit-identical (or within FA2 nondeterminism) to dense.
- **Speed.** Log ρ per step, microbenchmark η of the sub-request executor against dense on the 5080 (relative only),
  and project A100 time with the S6 step model × (1 − f(1 − r)), labelled [EST].
- **Labelling.** Release notes must label it GRAY. The user decides on any submission.

### Rec 3: If PSP's sub-request planning is too costly, use the QSA executor
**What.** Fall back to the vLLM QSA Triton kernel already in v0.34 (`models/qwen4_exp/nvidia/ops/qsa.py`; SM80,
head_dim 256, FP8 KV, gate fused), fed by the same training-free page selector expanded to per-row token lists.

**Gain [EST].** Positive only at very high sparsity (ρ ≤ ~0.05). Roughly +10% to +35%, bounded by the 1.42× TTFT at
128K that 2606.07703 measured on Qwen3.5-9B with near-total sparsity.

**Risk.** Medium:
- Kernel efficiency for prefill (per-row gather).
- Selector width per row.
- `supports_kv_connector=False` on that backend: we would call the op, not the backend.

**How to measure.** Same harness as rec 2.

### Do not pursue
- MInference, FlexPrefill, XAttention or SpargeAttn code as-is (head_dim, chunking, GQA and correctness blockers in §2–5).
- Any SpargeAttn-style INT8 Q/K (a second approximation).
- UniPrefill-style token dropping (forbidden).
- Any trained indexer (QSA/2606.07703 style; forbidden).

---

## 10. Things I could not verify
- Run-time behaviour of anything above. No GPU jobs were run: no A100, and the dev GPU was not used per the brief.
- That FlashInfer 0.7.3 FA2 paged prefill accepts the as_strided per-(block, kv-head) page view of vLLM's packed K|V
  cache with identical K/V strides, and its performance with ~2 × 64 sub-requests of 512 rows per layer.
- XAttention's Triton estimator compiling for head_dim 256 on SM80, and the GPU used for its 13.5×/9.8× figures (README
  says A100 for the demo; the paper text does not name it).
- The hardware for MInference's README figures (1.64×–15× with the merged kernel).
- FlexPrefill sparsity ratios at 128K (figure only).
- CompactAttention on SM80 or at head_dim 256. FlashPrefill V1's head_dim support.
- Whether the "Coarse Semantic Blocks" paper (arXiv 2611.04313) is right that FlashPrefill V2's kernels support
  head_dim 256 (PDF not text-extractable here; Hopper only in any case).
- The attention time share `f` on A100 for our stack. It is the dominant uncertainty in every [EST]. Get it from an
  A100 profile or from the S6 model's constants once calibrated.
- Any summarization (En.Sum / ROUGE) result for sparse prefill on a hybrid GDN/attention model. None found.

### Sources (web)
- MInference: https://arxiv.org/abs/2407.02490
- FlexPrefill: https://arxiv.org/abs/2502.20766
- XAttention: https://arxiv.org/abs/2503.16428
- SpargeAttn: https://arxiv.org/abs/2502.18137
- Qwen2.5-1M: https://arxiv.org/abs/2501.15383
- CompactAttention: https://arxiv.org/abs/2605.16839
- FlashPrefill: https://arxiv.org/abs/2603.06199
- FlashPrefill V2: https://arxiv.org/abs/2608.19758
- UniPrefill: https://arxiv.org/abs/2605.06221
- Oracle-guided sparse prefill on Qwen3.5: https://arxiv.org/abs/2606.07703
- Coarse Semantic Blocks: https://arxiv.org/abs/2611.04313
- vLLM Qwen3-Next blog: https://vllm.ai/blog/2025-09-11-qwen3-next

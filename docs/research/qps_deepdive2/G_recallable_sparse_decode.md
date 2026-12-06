# Track G: recallable, query-aware sparse decode attention with host-offloaded KV (K3 successor)

Deep-dive round 2, 2026-12-06. Brief: `docs/research/qps_deepdive2/BRIEF.md`. Scope: the summaries' decode phase
only. Prefill stays dense and exact, so row 13b is not touched.

**Evidence labels:**
- **VERIFIED**: I read the code at the given path:line, or the table in the paper text.
- **UNVERIFIED**: not checked, or only read off a figure.
- **[EST]**: my own arithmetic, with the inputs shown.

**Repos and commits read:** shallow clones under `/tmp/claude-1000/trackG/`, treated as data and never executed.
- Quest `01c1623`
- ArkVale `0c3b45e`
- ShadowKV `e51904c`
- OmniKV `5c33cb5`
- RetroInfer (microsoft/RetrievalAttention, V2 on main) `6a8d58d`
- Twilight `ee9b1c4`
- RocketKV `63637c8`
- FlashInfer 0.7.3 `decode.py`, copied from the `hermes:dev` image
- vLLM v0.34.0 at `~/src-cache/vllm-v0.34.0`

## 0. Summary

1. **Why K3 loses context.** The literature names the failure. A keep set decided once, at the end of prefill, from
   the last prompt queries is "H2O/SnapKV-style irreversible eviction". It is exactly what the recall papers were
   built against.
   - OmniKV, Table 4: at a 30% memory budget, static H2O on GovReport keeps 73% of dense on Yi-9B (22.5 vs 30.7).
     Dynamic per-step selection at the same budget keeps 100% (30.9).
   - ArkVale, Fig. 4a: on a GovReport sample, a page that is unimportant early becomes top-ranked about 4.5K
     decode positions later.
   - **Cleanest evidence: RocketKV Table 3 (VERIFIED).** At identical budgets on Llama-3.1-8B, GovReport keeps
     55 / 68 / 82% of dense with static SnapKV, against 87 / 98 / 99% with dynamic per-step selection, at budgets of
     256 / 1K / 4K. Putting the static stage in front of the dynamic one makes it *worse* (76 / 94 / 99%).
   - PQCache shows the same: SnapKV 77% vs dynamic 96% at a 10% budget.
   - These are the same symptoms as our books 86 and 5.
2. **The mechanism to copy is ArkVale's (VERIFIED):**
   - Every page is backed up to pinned host memory.
   - The GPU holds a fixed budget of pages per layer. Decode attends to *all* resident pages, not to a top-k subset.
   - A per-page box digest scores every page against the current query on every step.
   - Non-resident winners are recalled *into the slot of the lowest-scored resident page*.
   - The attention page table never changes; only slot contents do.
3. **This maps onto vLLM v0.34 with no FlashInfer change.**
   - Each attention layer has its own KV tensor, and the FlashInfer page table is shared by the 8 layers. So one
     table listing W private "slot" pages can hold a *different* logical page in each layer.
   - Per-layer selection then costs no per-layer page tables: the K3 metadata hook already sets the block table,
     and the plan stays static.
   - Keys carry RoPE, so the order of pages in the table does not matter.
4. **Size in our setting [EST].**
   - **Working set:** W = 32K tokens per summary on the GPU is 0.5 GiB. K3's floor keeps max(64K, 50%) = 1.0-1.6
     GiB.
   - **Digests:** ArkVale-style box digests, LServe-hierarchical (32-token logical inside 64-token kernel pages),
     in FP8, cost 54-102 MiB per summary on the GPU (110K to 209K tokens).
   - **Selection:** about 40-80 µs per summary per step for 8 layers.
   - **Recall:** capped at 4 pages per layer per step, that is 4 MiB = 0.18 ms over PCIe4 per summary per step, on a
     16-30 ms decode step.
   - **Host copy of the prompt KV:** 1.7-3.2 GiB per active summary, pinned.
5. **Accuracy evidence.** Every published result is a dataset mean on ≤32K-token LongBench or 128K-token
   InfiniteBench, with 512-token outputs. **No work reports a per-sample worst case.**
   - At budgets of 1-4K tokens (1-12% of context), dynamic selection holds 96-101% of dense on GovReport (Quest,
     RetroInfer, OmniKV, Twilight tables).
   - Very small budgets fail even with dynamic selection: Quest-256 gives 79%, and ShadowKV at 1.56% gives 81% on
     En.Sum for GLM-4-9B.
   - Our W = 32K is 15-45% of the context, far above those budgets.
   - **[EST]** The systematic loss on books 86 and 5 should mostly go. What remains is the greedy-divergence noise
     floor we measured (v3 vs v3: sd 0.099, min 0.80). Not measured.
6. **QPS [EST, from `hard_sim` K3 keep-sweep rows].** W = 32K lies between the "keep 30%" and "keep 20%" rows. That
   is +3.7 to +6.4% QPS over K3 (keep 50%) on sample-burst, +5 to 6% on dist20-burst, and +2.5 to 3% on long10-burst.
   Selection and recall overhead is ≤ 0.5% of makespan. There is no change at the official arrival rate. The main
   value is removing the 0.66× accuracy tail, so G can run where K3 cannot be trusted.
7. **Recommendation, in two stages:**
   - **(1)** A dev-only accuracy probe that measures dynamic selection at W = 8/16/32K on books 86 and 5 plus
     held-out books, before building anything.
   - **(2)** If the probe passes, G = "K3 slots + ArkVale recall". Details in §4 and §5.

## 1. What K3 does, and why a recallable successor is the right axis

K3 (`src/hermes/engine/kv_compress.py`; design §8):
- Scores 1088-token blocks once, using the softmax mass of the last 64 prompt queries summed over all 8 layers.
- Keeps max(64K, 50%) of the blocks: half top-scored, half uniform.
- Rewrites the FlashInfer block table on every decode step (`compact`, kv_compress.py:206-279).
- Releases the dropped blocks in the scheduler (`free_dropped`, :322-378).

Literature and our own data point to four weaknesses:

| Weakness | Evidence | G fix |
|---|---|---|
| One query window (the instruction tail) decides for 600-1200 generated tokens | OmniKV Fig. 1c: tokens missing from a prefill-time H2O set receive up to ≈0.4 of attention mass at some decode steps. ArkVale Fig. 4a: importance drifts within one GovReport sample. Our books 86 and 5 lose 0.05-0.08 ROUGE in every K3 variant (EXPERIMENTS.md, EXP-026 root cause) | re-score every step (or every N steps) with the current query |
| One keep set for all 8 layers | OmniKV Fig. 8: selection overlap between dense-Llama layers is 0.8-0.95, but the *last* layer is only 0.35-0.5. Layer 31 is a full-attention layer in our model | per-layer selection (free in the slot design, §4.2) |
| 1088-token granularity | Quest and ArkVale use 16-32-token pages. ArkVale Fig. 3: fewer than 10 pages of 32 tokens hold more than 99% of a layer's mass. A 1088-token block spends most of its bytes on unneeded tokens | 64-token kernel pages, the finest stock FlashInfer allows on SM80 (`flashinfer.py:587-606`) |
| Irreversible: dropped blocks are gone | every recall system keeps a full host copy | full prompt KV in pinned host memory, recalled over PCIe |

## 2. The works

### 2.1 Quest (ICML'24; mit-han-lab/Quest @01c1623)

**Mechanism (VERIFIED).**
- Per KV page of 16 tokens, per head, it keeps element-wise max and min of the post-RoPE keys.
  - These are stored in a second paged cache with max in the "K" slot and min in the "V" slot
    (`kernels/include/decode/decode_attn.cuh:273-274`; `quest/utils/controller.py:29-37`).
  - FP16: 2·D·2 B per page per head. That is 512 B at D = 128 and **1 KiB at D = 256**.
- The digest of the last page is updated on every appended token by `__hmax`/`__hmin`
  (`decode_page.cuh:398-449`).
- The score is the upper bound Σᵢ max(qᵢMᵢ, qᵢmᵢ) (`decode_attn.cuh:155`, checked).
- RAFT radix top-k runs with one 512-thread block per head (`decode_select_k.cuh:25-61`; head count hard-coded to
  32 at `topk.cu:28,34`).
- Sparse decode runs in a forked FlashInfer decode with a **per-head** page table, `indices[num_heads,
  budget-1]`, which the top-k output buffer writes directly (`decode_page.cuh:99-102, 325-345`).
- The last page is always included. No sink is forced. Layers 0-1 stay dense (`models/llama.py:428-436`).
- Budgets: 512-4096 tokens.

**Cost.**
- Estimate traffic is 1/S of KV traffic in FP16. For our BF16 digests over FP8 KV it is 2/S, which is 1/32 at
  S = 64.
- Top-k takes 5-10 µs below 128K (paper §4.3.1).
- Kernel speed: 7.03× FlashInfer self-attention at 32K and budget 2048 on an RTX 4090. End to end: 1.74× at 32K
  on an Ada 6000, batch 1.

**Fit.**
- The kernels are MHA-only (`// TODO: Currently GROUP_SIZE == 1`, `decode_page.cuh:101`), FP16-only, batch 1,
  page 16, with a host-built index every step. None of it is usable as is.
- The GQA results for Llama-3.1 come from the HF masked simulation with *per-Q-head* selection. No aggregation
  over the group is tested.
- There is no offload; all KV stays on the GPU.
- At S = 1088 the per-channel bound becomes uninformative: per-channel extremes come from different tokens, and the
  bound tends to Σ|qᵢ|·(the channel's tail extreme) for every page. At S = 64 it is probably still usable. The paper
  has no page-size accuracy ablation, only a latency sweep for S = 4-32 (Fig. 8a).

**Results (VERIFIED from Twilight Table 5, which re-runs Quest; LongBench truncated to 31.5K, 512-token outputs).**

| Model | Full | Quest-256 | Quest-1024 | Quest-4096 | Quest-8192 |
|---|---|---|---|---|---|
| LLaMA-3.1-8B (GQA 4), GovReport | 35.01 | 27.53 (79%) | 33.71 (96%) | 34.34 (98%) | 34.62 (99%) |
| LLaMA-3.1-8B, QMSum | 25.24 | 20.11 (80%) | 23.67 (94%) | 24.36 (97%) | 24.98 (99%) |
| LLaMA-3.1-8B, MultiNews | 27.37 | 26.59 | 26.60 | 26.75 | 26.70 (98%) |
| LongChat-7B, GovReport | 31.03 | 22.64 (73%) | 29.94 (96%) | 31.54 | 31.18 |

- No per-sample results. Our protocol matches theirs in one respect: dense prefill, sparse question tail and
  generation.

**Compliance.**
- As shipped, Quest is sparse *reading* with the full KV resident. That is approximate attention, not KV management,
  so it is closest to row 13b (UNCLEAR) and has no memory benefit anyway.
- Its digest and bound are runtime signals: ALLOWED* as the selector inside an eviction or offload scheme.

**What we take:** the digest idea, the running update of the last page's digest, and the bound.

### 2.2 ArkVale (NeurIPS'24; pku-liang/ArkVale @0c3b45e): the template for G

**Mechanism (VERIFIED).**
- **Digest:** a "cuboid-mean" box, not plain min/max. `_summarize_keys` (`source/arkvale/infer_state.py:448-462`,
  checked): c = (max+min)/2, r = mean over tokens of |c−k| per dimension, stored as (c+r, c−r).
  - Paper Fig. 7 rates this the best of six digests: about 95% top-1 recall accuracy. A centroid-only digest gets
    below 5% top-1.
  - Digests live in their own paged cache from the same GPU pool, in fp16/bf16. Size is 2·D per page per KV head,
    i.e. 1/page_size of the page's KV.
- **Pages:** 32 tokens by default; 16 is also used. Kernels are built only for head_dim 128 and GQA groups {1,4,8}
  (`gen_dispatch.py:24-26`).
- **Score:** the same bound as Quest, Σ max(q·bmax, q·bmin) (`arkvale_cpp/src/estimate.cu:43`, checked). It is
  averaged over the Q heads of a group (`estimate.cu:556-560`); by default one group spans all KV heads.
- **Select:** RAFT radix top-k per (request, group). Sinks and the last `nw` pages are forced.
  - For every top-k page not in the GPU cache, a recall id is emitted.
  - Victims are the *lowest-scored resident pages* (`select.cu:99-143`).
- **Attention reads every resident page,** not the top-k: `attn_page_ids = kvc.c2p`, and
  `assert not state.use_sparse_attn` (`adapter/modeling.py:150-166`, checked).
- **Recall:** `kvc.pool[ei][..., heads, :].copy_(cpu_page, non_blocking=True)` *into the victim's slot*. The page
  table keeps its ids (`infer_state.py:405-424`, checked).
  - It runs synchronously on the default stream before attention, with a Python loop and host syncs.
  - An optional prefetch (InfiniGen-style speculative q from the previous layer) exists but is not evaluated.
- **Backup:** every page that fills is copied GPU→pinned host on a side stream (`infer_state.py:432-446`). The host
  therefore holds the full KV, and eviction never loses data.
- **Prefill:** the last prompt token's query picks the initial resident set (`infer_state.py:484-516`).

**Per-step budget and recall volume (VERIFIED from paper text, figure reading).**
- Defaults: budget 128 pages (4096 tokens), top-k 32 pages, 1 sink page, 2 window pages, first 2 layers dense.
- Fig. 4b, recalls per step at p = 32 (likely per layer; UNVERIFIED):

  | Capacity | k=24 | k=32 | k=40 |
  |---|---|---|---|
  | 128 pages | 1.5 | 2.2 | 5.4 |
  | 64 pages | 5.3 | 10.2 | 20.9 |

  - Text: under 10 recalls per step, about 5 MB, "hundreds of µs".
  - **Recall is small when capacity ≥ 4× top-k.** That is the regime W = 32K puts us in.

**Results.**
- LongChat-7B (MHA) only. GovReport is the only summarization set: "nearly equals Origin with budgets over 2048"
  (Fig. 8, plot only; exact values UNVERIFIED).
- Passkey: eviction baselines (StreamingLLM, H2O, TOVA) score 0-40%; ArkVale scores 95-100%.
- A100-80GB, batch 4: decode up to 2.2× faster; throughput up to 4.6× under a 40 GB KV limit.
- No per-sample results.

**Fit.** The algorithm fits; the code does not.
- Missing: head_dim 256 builds, FP8, and vLLM integration. GQA is untested in the paper.
- Its recall path (Python loop, per-page `copy_`, host syncs) would cost milliseconds at our batch sizes and must be
  rewritten as batched DMA.

**Compliance:** eviction plus host offload plus a runtime digest: ALLOWED*.

### 2.3 ShadowKV (ICML'25; bytedance/ShadowKV @e51904c)

**Mechanism (VERIFIED).**
- **Prefill, per request:** `torch.svd` of the request's own pre-RoPE K (heads concatenated), keeping rank 160,
  online (`base.py:129-133`, `kv_cache.py:483-511`). The paper puts the cost at 1-7% of prefill.
- **Landmarks:** the mean of post-RoPE K per chunk of 8 tokens (`kv_cache.py:555-556`).
- **Outlier chunks:** 48 chunks at a 2048 budget, with the lowest cosine similarity to their own landmark; kept
  dense on the GPU (`:558-588`).
- **Local window:** the last 4 chunks, dense.
- **V:** pinned host memory.
- **Decode step:**
  - Landmark GEMM and softmax.
  - Max over the GQA group.
  - Top-256 chunks per KV head (`:622-640`).
  - Hit/miss split against the previous step's buffer, about 60% temporal hits (§4.1; `gather_copy.cu:187-235`).
  - Missed V is fetched by a kernel that **dereferences pinned host memory directly** (UVA zero-copy,
    `copy.cuh:438-497`).
  - Missed K is rebuilt from U·SV with RoPE re-applied (CUTLASS batch-gather GEMM, `rope_new.cu`).
  - Then `flash_attn_with_kvcache`.
- **Budget:** 2048 tokens (1.56% at 128K); 256 on LongBench.

**Results (VERIFIED).**
- RULER 128K: near dense.
- **Long-document summarization is the weak spot:**

  | Model | GovReport | % of dense | InfiniteBench En.Sum | % of dense |
  |---|---|---|---|---|
  | Llama-3-8B-1M | 34.18 → 31.62 | 92.5% | 23.05 → 21.50 | 93.3% |
  | GLM-4-9B-1M | 29.97 → 28.54 | 95.2% | 28.61 → 23.22 | **81.2%** |
  | Llama-3.1-8B | 34.45 → 32.79 | 95.2% | 26.42 → 24.23 | 91.7% |
  | Yi-9B-200K | — | 98.6% | — | 100% |

  (Tables 1, 8, 16.) No per-sample results.
- Throughput on A100: 2.2-3.0×, mostly from larger batches.

**Fit.**
- Needs pre-RoPE K. Ours is post-RoPE FP8, but invertible since only 64 of 256 dims rotate (partial RoPE 25%,
  `docs/model_analysis.md:11`).
- Hard-coded 1/√128 scale and head-128 RoPE.
- A 128-token generated-token buffer; our summaries are 600-1200 tokens.
- No CUDA graphs, no batching beyond static batches.
- Rank 160 is unproven for Qwen3.5 keys after QK-norm at D = 256.

**Compliance.**
- The online SVD is a runtime signal: OK.
- The zero-copy V fetch is not "explicit copies". Compliance-matrix row 9 makes zero-copy UVA UNCLEAR even for
  weights; for KV I would treat it the same.
- The `--minference` option loads offline patterns: forbidden.

**Verdict:** not for us. The accuracy at small budgets is the opposite of what we need, and the memory win (low-rank K
on the GPU) is the most invasive part.

### 2.4 OmniKV (ICLR'25; antgroup/OmniKV @5c33cb5)

**Mechanism (VERIFIED).**
- **Filter layers** recompute a token-level top-k every decode step: q·Kᵀ over prompt tokens, max over all Q heads,
  `torch.topk` (`modeling/omnikv.py:40-48, 168-216`).
- **Sharing:** the following layers reuse that index set until the next filter layer.
- **Budget:** 6.7% of the prompt, or 2048 tokens.
- **Dense layers:** the first layers plus each filter layer and the layer after it (`spec_cache.py:272-281`).
- **Offload:** the non-filter layers' KV goes to CPU. Selected tokens are gathered on CPU threads
  (`index_select`) into a pageable temporary and then copied H2D (`spec_cache.py:290-306`).
  - [EST] About 6-7 GB/s effective, inferred from the latency table.
  - The LightLLM port's CPU gather index is a placeholder (comment "incorrect, only for measuring efficiency",
    `flash_decoding.py:98-105`), so its speed numbers are not from correct code.
- **Filter layers are chosen by offline profiling on data:** {2,8,18} for Llama-3-8B, {6,11,30} for Yi-9B (paper
  §5, Table 8, `configs/example.json`). **That is calibration fitted to the model: forbidden for us.** A structural
  rule such as "every full-attention layer" or "layer 3" is the compliant variant.

**Results (VERIFIED; means only).**
- **GovReport at 30% memory:** OmniKV 34.2 / 30.9 / 33.5 against full 34.5 / 30.7 / 35.2 (Llama-3-8B / Yi-9B /
  70B). **Static H2O at the same budget: 31.2 / 22.5 / 32.9.** The Yi row (73% vs 100%) is the clearest static vs
  dynamic contrast in this survey.
- **InfiniteBench En.Sum at 128K by budget (Table 3):**

  | Budget | Score | % of full |
  |---|---|---|
  | 128 | 19.1 | 87% |
  | 1024 | 20.5 | 93% |
  | 2048 | 21.4 | 97% |
  | 6400 | 22.5 | full |

  Decoded with top-p sampling at temperature 0.8, so noisy.
- **Ablation (Table 7):** per-layer selection 37.2 vs shared 37.4 vs dense 38.1. **Sharing buys speed, not
  accuracy.**

**Fit and verdict.**
- The insight that selections are similar across neighbouring layers is for dense Llama stacks. Our 8 attention
  layers are 4 apart with GDN layers between them, and the last layer is attention. In the slot design per-layer
  selection costs almost nothing (§4.2), so sharing is not needed.
- The only thing worth taking: the first attention layer (layer 3) can give an **early prefetch hint** for layers
  7-31 within the same step.

### 2.5 RetroInfer (arXiv 2505.02922; microsoft/RetrievalAttention V2 @6a8d58d)

**Mechanism (VERIFIED in code).**
- **Index:** per request and layer, spherical k-means over mean-centered post-RoPE keys.
  - 10 iterations within 8K-token segments, about one cluster per 16 tokens (`config/config.py:52-60`;
    `cache_hub/kmeans.py:375-410`).
  - Per cluster per KV head: centroid, value **sum**, variance (V2) and size, in bf16.
- **Three zones:**
  - **Steady:** 4 sinks, 64 recent tokens, all generated tokens.
  - **Retrieval:** the top 1.8% of clusters, exact.
  - **Estimation:** the next 23% of clusters, approximated as size·exp(q·C/√d)·VS. V2 adds the second-order term
    log(1+(q∘q)·σ̃²) (`attention.cu:293-331`).
- **Wave buffer:** a GPU cache of 8-token blocks with GPU-side CLOCK replacement (V2, `wave_buffer_gpu.cu:218-431`).
  - Missed blocks are read by the fused attention kernel with `cp.async` **straight from mapped pinned host
    memory** (`attention.cu:80-83, 227-263`; `cudaHostRegisterMapped`, `wave_buffer_gpu.cu:112-133`).
  - Zero-copy, like ShadowKV.

**Results (VERIFIED, v1 paper Table 2).**
- GovReport: 34.71 / 34.76 / 34.66 against dense 34.30 / 35.41 / 35.25 (Llama-3.1-8B / Qwen2.5-7B /
  Llama-3-8B-1048K), i.e. 98-101%.
- On the same table Quest gets 30.35-31.54 and InfiniGen 30.81-33.10.
- GPU cache at 5% of KV: hit rate 0.79-0.94.
- 4.4-4.5× dense throughput on A100.
- No En.Sum, no per-sample results.

**Fit.**
- Metadata of about 3 KiB per token over 4 heads and 8 layers is ≈ 0.64 GB at 209K (versus 3.3 GB of KV). Too large
  for our memory goal.
- The index updates every 1024 generated tokens and turns CUDA graphs off at that point (`retroinfer_cache.py:105,
  175-178`). A 1200-token summary would hit this.
- Zero-copy reads.
- A standalone engine with static batches.

**What we take:** the *estimation zone* idea (§4.6, option). Approximate the non-resident mass instead of ignoring it.
This is the one mechanism that corrects the error of *any* keep set. It is also the most "approximate attention"-like,
so treat it as UNCLEAR.

### 2.6 Twilight (NeurIPS'25 spotlight, arXiv 2502.02770; tsinghua-ideal/Twilight @ee9b1c4)

**Mechanism (VERIFIED).**
- **Select then prune:** a base selector (Quest with 16-token chunks, B₀ = 8192 tokens) produces a candidate set.
- **Estimate:** q·K̂ with per-token INT4 min-max K̂ (`pyimpl/quantize.py:4-13`).
- **Prune:** softmax, then a top-p mask with p = 0.85-0.95, found by a binary-search threshold kernel
  (`csrc/include/sampling.cuh:140-394`).
- **GQA:** the paper says the group's set is the union over its Q heads (App. B.2). The accuracy code selects per Q
  head (`attention.py:124-126`).
- The efficient kernels live in an empty submodule.

**Results (VERIFIED, Table 5).**
- Quest-Twi on LLaMA-3.1-8B, at an average of 427 tokens after pruning:
  - GovReport 34.39 vs full 35.01
  - QMSum 25.23 vs 25.24
  - MultiNews 26.99 vs 27.37
- **The point for us:** top-p shows the *needed* budget varies by head and by step. A fixed budget is either
  wasteful or lossy.
- For G, it suggests a cheap guard: compute what fraction of the estimated attention mass lies outside W (§4.6). If
  it exceeds a threshold, enlarge W for that request.

**Compliance:** top-p on estimated scores is a runtime signal. The INT4 K copy is a second KV representation; it is
fine if it is only used for selection.

### 2.7 RocketKV (ICML'25; NVlabs/RocketKV @63637c8) and 2025-26 successors

**RocketKV mechanism (VERIFIED).**
- **Stage 1 = SnapKV.**
  - The last 32 queries' softmax is summed over the window and over the GQA group, then max-pooled with kernel
    63.
  - Top-(prompt_budget) tokens are kept permanently.
  - Code: `pipeline/inf_stream_llm/inf_llm/attention/rocket.py:163-191`.
- **Stage 2 = "hybrid sparse attention" (HSA), every step** (`gpt-fast/rocket.py:395-418`, checked):
  - Per-chunk K min/max, chunk 2-8 tokens.
  - Pick the top-r head-dim channels by Σ_group|q|.
  - Use the sign of the group-summed q to choose min or max per channel.
  - Compute approximate scores with a SparQ temperature.
  - Top-k per KV head, shared by its group; exact attention over the gathered K/V.
- **Budget split** (`infllm_utils.py:143-156`, checked):
  - r = min(0.2 + 0.06·log2(L/B), 0.8), capacity = L/(L/B)^r.
  - Half of B goes to top-k.
- **RocketKV-MT** (`attention/rocket_mt.py:152-216`) keeps the *full* KV and rebuilds the SnapKV-filtered copy per
  turn. It is the authors' own admission that stage 1 is irreversible.

**The key ablation for us (VERIFIED, arXiv 2502.14051 Table 3).**
- Setup: Llama-3.1-8B-Instruct, 512-token outputs (`dataset2maxlen.json`, checked).
- GovReport / QMSum / MultiNews, full = 35.2 / 25.2 / 27.2:

  | Budget | Exact-TopK | SnapKV (static) | HSA (dynamic) | RocketKV (static+dynamic) |
  |---|---|---|---|---|
  | 256 | 34.8 / 25.1 / 26.8 | **19.2** / 22.6 / 19.2 | 30.7 / 23.2 / 26.6 | 26.6 / 24.7 / 24.2 |
  | 1024 | 34.7 / 25.1 / 27.1 | **23.8** / 23.8 / 23.1 | 34.6 / 24.9 / 26.9 | 33.0 / 25.2 / 26.6 |
  | 4096 | 35.2 / 25.1 / 27.2 | **29.0** / 24.9 / 26.9 | 34.9 / 25.3 / 27.2 | 34.7 / 25.0 / 27.1 |

- On GovReport, static SnapKV keeps 55 / 68 / 82% of dense. Dynamic HSA keeps 87 / 98 / 99%.
- **Putting a static stage in front of the dynamic one makes GovReport worse at every budget.** That is the K3
  failure pattern measured cleanly.
- The same holds on Mistral (Table 11) and LongChat (Table 17). Reported by the sub-agent, not re-checked.

**Successors** (paper text via fetch; UNVERIFIED unless noted; summarization numbers only where reported):

- **LServe (MLSys'25, arXiv 2502.14866), VERIFIED from text.**
  - The paper calls min/max key statistics effective "with a moderate page size". At larger pages they "become
    homogenized and less representative".
  - Fix: **hierarchical paging.** Logical pages of N_L tokens inside physical pages of N_P = g·N_L. Physical page
    score = max over its logical pages.
  - With physical 64 / logical 16 it matches 16-token granularity at the same budget (Fig. 13, no numbers in text).
  - Reusing a selection across steps (Table 6, RULER 64K, Llama-3-8B, dense 86.8):

    | Reuse interval | 1 | 2 | 4 | 8 | 16 |
    |---|---|---|---|---|---|
    | Budget 4K | 86.2 | 85.6 | 85.6 | 84.8 | 83.2 |
    | Budget 8K | 86.1 | 85.8 | 85.5 | 85.6 | 84.8 |

    Default reuse is 4.
  - Its streaming heads use offline-calibrated DuoAttention gates: **forbidden for us**.
- **FreeKV (arXiv 2505.13109).**
  - Speculative retrieval: step i uses the pages selected at step i−1, double-buffered recall from CPU on A100
    40GB.
  - Runtime correction: if the group-mean cosine similarity of consecutive queries is below τ (0.8-0.9), that head
    reselects synchronously.
  - Consecutive-query cosine similarity: Qwen3-8B 0.82-0.85, Llama-3.1 0.87-0.89. Correction rate 10-14% at
    τ = 0.8.
  - Page 32, budget 2048. No summarization numbers.
- **RetroAttention (arXiv 2508.09001).**
  - Consecutive top-k page overlap is 82.8% at interval 1 and 73.8% at interval 8.
  - Quest at a 5% budget on GovReport / MultiNews / QMSum: 33.81 / 26.26 / 25.10 vs full 35.17 / 27.15 / 25.26
    (96% / 97% / 99%).
  - **But refreshing selection only every 2 steps collapses long-generation reasoning** (GSM8K 52.6 → 25.2 in
    LongGenBench). Our design attends all of W and lag affects only recall, so this risk applies to the recall lag
    only. Measure it.
- **PQCache (SIGMOD'25, arXiv 2407.12820), Llama-3.1-8B at a 1/10 budget**, GovReport / QMSum / MultiNews, full
  35.23 / 25.11 / 27.30:

  | Method | GovReport / QMSum / MultiNews |
  |---|---|
  | Oracle | 34.78 / 25.23 / 26.78 |
  | **SnapKV (static)** | **27.15** (77%) / 24.74 / 22.65 |
  | PQCache (dynamic, CPU KV, GPU block cache with hit rate 0.5-0.6) | 33.97 (96%) / 25.24 / 25.95 |

- **SpeCache (arXiv 2503.16163).** A low-bit KV copy on GPU selects, full KV sits on CPU, with speculative
  prefetch. Mistral GovReport: 32.1 vs 32.9 at 0.16×, but **27.8 (84%) at 0.10×**.
- **SCOPE (arXiv 2412.13649).** On long-output decode, SnapKV-compressing *only the prefill* drops GSM8K+ 53.3 →
  27.8, while compressing only the decode cache by 25% keeps 52.2. Static prompt eviction hurts long outputs most.
- **Overlap of consecutive selections:**
  - "Predict, Reuse, and Repair" (arXiv 2606.30389): Quest re-selects only ≈ 68% of blocks between steps.
  - ClusterKV: cache hit 63% at R = 1, 74% at R = 2.
  - ShadowKV: ≈ 60%.
  - These are at small budgets (1-2K). With W ≫ the needed set, per-step churn relative to W is much smaller.
- **YAKV (arXiv 2604.08426), a warning.**
  - On *context-intensive* extraction (Text2JSON, Qwen3-4B), ArkVale-style box digests and ShadowKV landmarks
    fail: 22.1 and 69.4 vs 91.3 full.
  - Per-token selection from a 2-bit key copy restores 90.8.
  - No summarization numbers. A summary of a whole book is closer to "context-intensive" than NIAH is. **This is the
    strongest argument for measuring digest quality (box vs per-token low-bit K) in the probe.**
- **Sparse Frontier (arXiv 2504.17768).** Excludes summarization. Finds that decode tolerates more sparsity than
  prefill, and that eviction is worse than Quest because "discarded tokens can become relevant later".

## 3. Accuracy evidence on long-document summarization, consolidated

| Work | Model | Task | Budget | Dynamic / static | % of dense (mean) | Worst case reported? |
|---|---|---|---|---|---|---|
| Quest (Twilight T5) | LLaMA-3.1-8B (GQA 4) | GovReport ≤32K | 256 / 1K / 4K / 8K | dynamic | 79 / 96 / 98 / 99 | no |
| Quest (Twilight T5) | LLaMA-3.1-8B | QMSum | 256 / 1K / 4K / 8K | dynamic | 80 / 94 / 97 / 99 | no |
| Twilight top-p | LLaMA-3.1-8B | GovReport / QMSum / MultiNews | avg 427 | dynamic | 98 / 100 / 99 | no |
| RetroInfer | Llama-3.1-8B, Qwen2.5-7B, Llama-3-1M | GovReport | 1.8% exact + 23% estimated | dynamic + estimate | 98-101 | no |
| ShadowKV | 4 models | GovReport / En.Sum | 1.56% | dynamic | 92-99 / **81**-100 | no |
| OmniKV | Llama-3-8B-262K | En.Sum 128K | 128 / 1K / 2K | dynamic (shared) | 87 / 93 / 97 (sampled) | no |
| OmniKV T4 | Yi-9B | GovReport | 30% memory | **static H2O** vs dynamic | **73** vs 100 | no |
| ArkVale | LongChat-7B | GovReport | ≥2K | dynamic + recall | ≈100 (plot) | no |
| RocketKV T3 | Llama-3.1-8B | GovReport | 256 / 1K / 4K | **static SnapKV** | **55 / 68 / 82** | no |
| RocketKV T3 | Llama-3.1-8B | GovReport | 256 / 1K / 4K | dynamic HSA | 87 / 98 / 99 | no |
| RocketKV T3 | Llama-3.1-8B | GovReport | 256 / 1K / 4K | static + dynamic | 76 / 94 / 99 | no |
| PQCache T2 | Llama-3.1-8B | GovReport | 10% | static SnapKV vs dynamic PQ | 77 vs 96 | no |
| RetroAttention T10 | Llama-3.1-8B | GovReport / MultiNews / QMSum | 5% | dynamic Quest | 96 / 97 / 99 | no |
| SpeCache | Mistral-7B | GovReport | 16% / 10% | dynamic + CPU KV | 98 / 84 | no |
| K3 (ours, EXP-025/026) | Qwen3.5-9B | En.Sum 71-209K | max(64K, 50%) | static, 1088-token blocks | mean ≈ 1.0, worst **0.66** | yes (ours) |

**Reading.**
1. Dynamic selection at 1-12% of context holds about 95-100% of dense mean on summarization. Static eviction at
   the same budget holds only 55-82%.
   - The cleanest controlled comparison is RocketKV Table 3: identical budget and model, static vs dynamic, and
     static+dynamic worse than dynamic alone.
   - Static eviction at 30% can still drop to 73% (OmniKV, Yi-9B).
   - GovReport is the discriminating task. QMSum and MultiNews barely move.
2. Nobody publishes the per-request tail our 60% floor needs. Our own noise floor without any compression is a
   minimum of 0.80 (v3 vs v3 at different batch shapes, n = 30, EXP-028).
3. All published numbers use contexts of 32K or less, or 128K at most, and 512-token outputs. Our books are 71-209K
   and our outputs reach 1200 tokens.

So the literature supports the direction, but **only our own measurement can set W**.

## 4. G for our setting: concrete design

### 4.1 Data structures and sizes

**Constants:**
- FP8 KV costs 2 KiB per token per attention layer (K 1 KiB + V 1 KiB = 4 KV heads × 256 B each). Over 8 layers that
  is 16 KiB per token.
- Kernel page: 64 tokens, which is 128 KiB per layer. Manager block: 1088 tokens = 17 kernel pages = 17 MiB over all
  8 layers.

| Item | Unit | Size | 110K book | 209K book |
|---|---|---|---|---|
| Box digest, ArkVale (c+r, c−r), BF16 | per 64-token page, per layer, 4 KV heads | 2·4·256·2 B = 4 KiB (3.1% of the page) | 1719 pages × 8 × 4 KiB = **54 MiB** | 3266 × 8 × 4 KiB = **102 MiB** |
| Same in FP8 (bound rounded outward) | same | 2 KiB | 27 MiB | 51 MiB |
| Same per 1088-token block, BF16 (too coarse, §2.1) | per block per layer | 4 KiB | 3.2 MiB | 6 MiB |
| GPU working set W = 32K tokens | per request | 30 manager blocks = 510 MiB | 510 MiB | 510 MiB |
| K3 keep max(64K, 50%) | per request | — | 64K = 1.0 GiB | 104.5K = 1.63 GiB |
| No compression | per request | — | 1.68 GiB | 3.19 GiB |
| Host copy of the prompt KV (pinned) | per request | 16 KiB/token | 1.68 GiB | 3.19 GiB |

**Choice of digest.**
- **Kind:** ArkVale's box. It has the best recall in their Fig. 7 at the same size as Quest's min/max.
- **Unit:** LServe hierarchical paging (§2.7). The physical, recalled unit is the 64-token kernel page, so no custom
  attention kernel is needed. Digests are kept per *logical* sub-page of 32 (or 16) tokens, and the page score is the
  max over its sub-pages. Reason: LServe reports that min/max statistics "become homogenized" above about 16 tokens.
- **Size [EST]:**

  | Logical page | Precision | 110K book | 209K book |
  |---|---|---|---|
  | 32 | FP8, bounds rounded outward | 54 MiB | 102 MiB |
  | 16 | FP8 | 108 MiB | 204 MiB |
  | 64 | BF16 | 54 MiB | 102 MiB |

  Logical 32 in FP8 costs the same as one BF16 digest per 64-token page.
- **Our budget regime is easier than LServe's:** we keep W = 15-45% of the context, not 2-6%, so coarse scoring is
  more forgiving. The logical page size is a probe dimension (§5).
- **Fallback if box digests prove unreliable** for whole-book summarization (YAKV warning, §2.7): per-token
  selection from a 2-bit K copy, 64 B + scale per token per head.
  - That is 2.2 KiB per token over 8 layers × 4 heads, i.e. 0.44 GiB at 209K: 4× the box digests.
  - It needs a token-to-page reduction before recall.
- Digests are only needed for pages that can be non-resident, i.e. the prompt minus sink and tail. The generated
  tail stays resident.
- Compute them in the SEG-FA2 prefill wrapper on the final chunk, where K is already dequantized per 32K segment.
  That is where K3 scores today (`score_final_chunk`, kv_compress.py:66-100). The cost is one pass over K, ≈ 0.1 ms
  per layer at 209K [EST].

**Working set, per request and per layer.** W tokens = 30 slot blocks × 17 kernel pages = 510 kernel pages, made of:
- the sink page (tokens 0-63);
- the last 2 prompt blocks plus the generated tail (kept in their original blocks, as K3 does);
- (W − sink) dynamic pages, initialised from the K3-style prefill window score at 64-token resolution.

### 4.2 Why per-layer selection is nearly free here (the slot trick)

- vLLM v0.34 gives each attention layer its own KV tensor. A block id owned by the attention group addresses the same
  page in all 8 tensors.
- The FlashInfer decode plan and its page table are built once per step for the whole group
  (`FlashInferMetadataBuilder`).
- In the native SM80 wrapper with CUDA graphs, the indices buffer *is* the builder's `self.paged_kv_indices`
  (`flashinfer.py:1496-1519`, VERIFIED). `run()` reads `self._paged_kv_indices_buf` on every call (FlashInfer 0.7.3
  `decode.py:3722`, VERIFIED).

**Design:**
- Give a G request W private slot pages. They are fresh blocks from `BlockPool.get_new_blocks`, which strips prefix
  hashes (`block_pool.py:681`), so they are never prefix-shared.
- Its block table becomes [W slot pages] + [tail pages], with seq_len = W + tail. This is the same rewrite K3 already
  does in `compact()`, and the plan is unchanged in shape step to step.
- **Slot p of layer L may hold a different logical page than slot p of layer L′.** Decode attention over the past is
  permutation-invariant (non-causal over cached keys, keys stored after RoPE), so order is irrelevant.
- Per-layer selection then changes only *slot contents*, never the table. That is ArkVale's "overwrite the victim's
  slot" scheme (`infer_state.py:405-424`), applied per layer.

**Cost of per-layer selection vs shared:**
- 8 small scoring and top-k launches instead of 1 (≈ 40-80 µs per summary per step in total; batch all G rows into
  one launch per layer).
- No extra memory and no extra page tables.

**Shared selection (OmniKV) would only help in two ways:**
- Within-step recall for layers 7-31 from layer 3's selection (no lag).
- 1 MiB recall units (a 64-token page over 8 layers) instead of 128 KiB.

Neither is needed at our recall volumes. OmniKV's own ablation shows no accuracy gain from sharing, and its
similarity evidence (0.8-0.95 between dense-Llama neighbours, 0.35-0.5 at the last layer) does not transfer to
attention layers 4 apart with GDN between them. **Recommendation:** per-layer, with an optional layer-3 hint for
early prefetch.

**GQA.** The kernel page holds all 4 KV heads, so a page is resident for all heads at once.
- Score each page as Σ over the 4 KV heads of the max over that head's 4 Q heads of the box bound. Normalise per head
  first (subtract each head's max bound, then exp) so no head dominates.
- Union semantics are what Twilight reports as the GQA reality (App. B.2). The working set is large (510 pages), so
  the union costs little.
- Per-KV-head tables would need the flattened (request×head) FlashInfer trick and strided head views. UNVERIFIED for
  the v0.34 layout; not needed at first.

### 4.3 Per-step timeline (decode steps of G requests)

```
step t forward (FULL CUDA graph):     each attention layer L copies the decode q of all rows into Qbuf[L]
                                       (fixed-shape copy, graph-safe; ~16 KiB per row per layer)
step t+1 prepare (outside the graph, in the K3 hooks: prepare_attn / builder.build):
  1. for each G row r, each layer L: score[r,L,p] = Σ_kvh max_{q in group} Σ_d max(q_d·hi_d, q_d·lo_d)
       over r's non-tail pages (one Triton kernel per layer over all G rows)
  2. top-k over non-resident pages vs bottom-k over resident dynamic pages; swap while score(in) > score(out)·(1+δ),
     at most R pages per layer per row per step (recall cap)
  3. H2D on a copy stream: pinned host [layer][page] (128 KiB contiguous) -> staging ring (GPU)
  4. main stream: wait copy event; D2D staging -> victim slots (~1.3 TB/s); update the slot map
step t+1 forward attends the updated slots (same table, same plan)
```

**Lag.** Selection uses q from step t (the previous token's query) for step t+1. This is ArkVale's prefetch idea and
FreeKV's speculative retrieval (§2.7).
- Pages are recalled one token late, and only pages outside W are affected.
- FreeKV measures a consecutive-query cosine similarity of 0.82-0.85 on Qwen3-8B, the closest relative of our
  model.
- FreeKV-style correction is a runtime signal and adds no cost to the lagged path: when cos(q_t, q_{t−1}) < τ for a
  layer, that layer is marked "uncertain" and its recall cap is doubled for the next step.
- Variant: no lag, ArkVale-exact. Select inside the forward on q_t and stall on the H2D. It costs R × 128 KiB per
  layer, i.e. 23 µs per page, serialised per layer. Useful as an accuracy upper bound in the probe.

**Recall budget [EST].**
- Cap R = 4 pages per layer per step: 4 × 128 KiB × 8 = **4 MiB per summary per step = 0.18 ms at 23 GB/s**, fully
  overlapped with the 16-30 ms step except the D2D (≈ 3 µs).
- ArkVale measured 1.5-5 recalls per layer per step at capacity 4× top-k (p = 32). At W = 510 pages of 64 tokens
  (≫ 4× any plausible top-k) we expect fewer.
- Even 8 concurrent summaries at the cap use 32 MiB per step = 1.4 ms of PCIe, about 7% of the link for 20 ms. They
  compete with host-tier book restores (a 110K-token restore is 1.68 GiB = 75 ms). Give recall its own stream with
  higher priority; it is latency-critical and small.

**Selection cost [EST].**
- Reads 4 KiB per page per layer. A 110K summary is 1719 × 4 KiB × 8 = 54 MiB per step = 42 µs at 1.3 TB/s; a 209K
  summary 79 µs; top-k adds ≈ 5-10 µs per launch.
- Every N = 4 steps instead of every step (LServe-style reuse, §2.7) brings this to ≈ 20 µs per summary per step.
  LServe shows this is safe on RULER (−0.6 points at N = 4). RetroAttention shows reuse collapsing *attention* on long
  generation. In G, reuse only delays recall; attention still covers all of W.
- Compare the decode step: weights 15.9 GB / 1.3 TB/s = 12.2 ms + t0 4 ms (`a100_sim.py:29-37`). Single-run TPOT
  ≈ 15-25 ms.

**Host store.**
- Private pinned buffer per G request, laid out [layer][page][K | V], so one recall is one descriptor
  (`ops.swap_blocks_batch` / `cudaMemcpyBatchAsync`). Not the Triton zero-copy path, which vLLM uses only for pages
  under 28 KiB (`kv_offload/cpu/gpu_worker.py:60-76`; our pages are 128 KiB).
- Filled by D2H of the prompt pages at compaction: 1.7-3.2 GiB at ≈ 23 GB/s = 75-140 ms, async. Block release
  already waits ≥ 3 s (`FREE_DELAY_S`).
- Later optimisation: reuse the OffloadingConnector's copy of the book (already stored by the host tier), with a pin
  against LRU eviction. Its layout is per 1088-token block "canonical" (UNVERIFIED for per-page addressing).

### 4.4 Integration into vLLM v0.34 (files, risk)

| Piece | Where | Risk |
|---|---|---|
| Digests on the final prompt chunk | `kv_compress.score_final_chunk` (SEG-FA2 wrapper) | low; same place as K3 scoring |
| Digest pool + slot map + host store | new `src/hermes/engine/kv_recall.py`, sized at start, counted in the 24 GiB plan (`memory/budget.py`) | medium: digests (≈ 100 MiB per summary) must come out of the KV pool budget |
| Slot allocation, release of the original prompt blocks, free at finish/preempt | scheduler hook next to `free_dropped` (kv_compress.py:322-378), `BlockPool.get_new_blocks/free_blocks` | **high**: slots must be unhashed, private (ref_cnt 1), and freed on every exit path |
| q capture per layer | FlashInfer backend `forward` wrapper (inside the graph, fixed shape) | medium: the FULL graph's padded rows (K3 fixed the same issue) |
| Selection + recall + D2D | `prepare_attn` / `build` hooks (outside the graph) | medium: stream/event ordering against async scheduling (the scheduler runs one step ahead) |
| Table rewrite | unchanged K3 `compact()` path (slot pages instead of kept blocks) | low (already audited: 0 violations in 3340+ steps) |
| Audit | extend `_audit`: no slot is read while its copy is in flight; slot-map vs host-page checksum in debug | — |

**Failure modes:**
- A slot overwritten while step t still reads it. Order the D2D on the main stream after step t, or use the staging
  ring.
- A recycled slot still carrying a prefix hash, which would corrupt other requests: wrong KV served to a sibling
  request.
- Host-store pages evicted while in use.
- PCIe contention with book restores.
- Preemption of a G request: its slots must be freed. Simplest is recompute-on-resume, as K3 does.
- A FlashInfer plan computed with a wrong page count.
- Any exception: disable G for good and fall back to K3/full, like K3's `_disable`, only if no blocks were released
  yet. Otherwise use K3's safety-preempt path.

### 4.5 Accuracy expectation vs K3 [EST, to be measured]

**G removes all four K3 weaknesses (§1)** while attending fewer tokens (32K vs 64K+):
- per-step queries;
- per-layer sets;
- 17× finer granularity;
- reversibility.

**Literature (§3):** dynamic selection at budgets of 1-8K holds 94-100% of dense mean on summarization. W = 32K is 4-30×
those budgets.

**Our noise floor:** greedy decoding diverges chaotically; v3 vs v3 at different batch shapes gives a mean ratio of
1.007, sd 0.099, min 0.80 (EXP-028).

**Expectation:**
- Mean summary ratio ≈ 1.0.
- Worst case on books 86 and 5 back inside the no-compression spread (0.33-0.38 and 0.35-0.41 ROUGE), not at
  0.25-0.27.
- The overall worst-case ratio ≈ the noise floor (≈ 0.80), versus K3's 0.66.

**Risks that could make it worse:**
- The lag-1 query.
- The GQA union.
- Box-bound looseness at 64 tokens. Neither paper tests 64; both use 16-32.

The probe (§5, rec. 1) measures exactly these.

### 4.6 Optional accuracy guards (runtime signals only)

- **Mass guard (Twilight idea).** Every N steps, estimate the softmax mass outside W from the digests (bound-based,
  per head). If it exceeds ε (e.g. 5%), raise W for that request, or stop compressing it (the pressure trigger stays).
- **Estimation zone (RetroInfer idea).** Add the non-resident pages' contribution approximately, as size·exp(q·c)·V̄
  with per-page mean K and V. This corrects the error of *any* keep set. However, it adds a mean V per page (+2 KiB
  per page per layer) and a custom merge with the FlashInfer LSE. It is approximate attention, so compliance is
  UNCLEAR (row 13b analogue): do it only after asking.

### 4.7 [EST] QPS effect

**Inputs:** `hard_sim` K3 keep sweep (design §8.1, `results/sim/hard_v3/k3_keep_sweep.json`), cost preset v3-segfa2.
- For a 110K book, G with W = 32K keeps 29%, which is the "keep 30% (32K floor)" row.
- For a 209K book it keeps 15%, below the "keep 20% (16K floor)" row's 42K.
- So G-32K lies between those two rows. Its overhead is selection plus recall plus digest memory:
  - per decode step per summary, ≈ 0.1-0.3 ms on a 16-30 ms step;
  - decode-only steps are ≈ 11% of makespan after K3;
  - so ≤ 0.5% of makespan;
  - digests cost ≈ 5-10% of W in memory.

| Scenario | K3 keep 50% (current) | Keep 30% row | Keep 20% row | G-32K [EST] vs K3 |
|---|---|---|---|---|
| sample-x1 (official rate) | 0.1082 | 0.1082 | 0.1082 | 0 (arrival-bound; pressure trigger never fires) |
| sample-burst | 0.2832 | 0.2936 | 0.3013 | **+3.5 to +6%** |
| dist20-burst | 0.2408 | 0.2536 | 0.2557 | **+5 to +6%** (and fewer SLO violations: 30 → 18 in the rows) |
| long10-burst | 0.1428 | 0.1463 | 0.1475 | **+2 to +3%** |

**Where the extra value is:**
- **Accuracy:** it makes the 30%/20% points usable at all. K3 at those points would compound its 0.66× tail.
- **Heavier private workloads:** more and longer summaries. The memory freed per summary relative to K3 grows with
  book length: 110K frees +0.45 GiB (≈ 29K tokens of pool); 209K frees +1.0 GiB (≈ 66K tokens, 14% of the ≈ 474K
  pool).
- **Robustness to the trigger:** because accuracy is safe, the trigger could be relaxed to always-on. The model shows
  no extra QPS from always-on, so keep "pressure".

**Not included:**
- Faster decode attention. Reading 32K instead of 64K+ tokens per summary saves ≈ 0.4 ms per summary per decode step;
  part of this is already in the rows if the sim uses the kept context (UNVERIFIED).
- Any SLO effect of the lag-1 recall. None expected, since there are no stalls.

### 4.8 Compliance

- **Mechanism:** KV eviction from the GPU plus CPU offload plus re-admission of evicted KV. All are named as allowed
  under the accuracy condition (rules: "KV cache 관리 (paging, prefix caching, CPU offload, KV quantization, eviction
  등)"). **ALLOWED***: per-request accuracy must be ≥ 60% and mean ≥ 95% vs the BF16/BF16 baseline. Add it as row 5b
  of the compliance matrix next to K3 (5a).
- **Selection signals:** the current or previous decode query, the request's own keys (digests) and prefill-window
  attention. All are runtime signals. No offline calibration:
  - no OmniKV-style profiled filter layers;
  - no ShadowKV `--minference` patterns;
  - thresholds (W, R, N, δ, ε) tuned on held-out books only, never on the evaluation sample (row 20).
- **Explicit copies only:** pinned host buffer plus `cudaMemcpyAsync` or batched DMA. **No kernel dereferencing mapped
  host memory** (the ShadowKV and RetroInfer-V2 style; row 9 is UNCLEAR for zero-copy). No UVM.
- **Host memory:** 1.7-3.2 GiB pinned per active summary. It must fit the container limit, which is unpublished.
  Cap the number of concurrent G requests by the host budget, the same way as the 32 GiB host tier.
- **What G must not become:** a Quest-style sparse *read* with all KV resident on the GPU. That is approximate
  attention without any KV-management purpose, closest to row 13b (UNCLEAR). The probe does this on dev only. The
  shipped G attends everything resident.

## 5. Ranked recommendations

1. **G-probe: accuracy of dynamic selection before building anything (dev only, ≈ 1-2 days).**
   - **Setup:** eager mode, batch 1, the 10 sample summaries plus held-out books, with books 86 and 5 first. In the
     attention forward of decode rows, compute per layer the box-digest score of every 64-token page. Attend only
     sink + top pages up to W + tail via a gathered SDPA. Full KV stays resident, so this is a simulation; it is not
     a submission config.
   - **Grid:** W ∈ {8K, 16K, 32K}; selection every 1 or 4 steps; q lag 0 or 1; per-layer vs shared (layer 3);
     box vs min/max digest; logical page 64/32/16; an "oracle" row (exact per-step attention-mass top pages) to
     separate digest error from budget error; and K3's static keep set at the same W as the control.
   - **Accept** if the summary ratio min is ≥ 0.80 and the mean is ≥ 0.98 vs v3 on held-out books, at the smallest
     W that passes.
   - **Expected [EST]:** W = 32K passes; 16K probably passes; 8K borderline.
2. **G = K3 slots + ArkVale recall (≈ 1-1.5 weeks, if the probe passes).** Implement §4:
   - (i) slot blocks plus static fine-grained 64-token selection by D2D copy at compaction. This is already a better
     K3 ("K3-fine"): finer granularity, per layer, no host involvement, so it can ship alone if (ii) slips.
   - (ii) a private pinned host store plus per-step lagged recall with cap R = 4.
   - (iii) audit extensions.
   - **[EST]:** +3.5-6% QPS over K3 in burst scenarios, 0 at the official rate; worst-case accuracy from 0.66× to
     about the 0.80 noise floor. Gate on `gates.py` against the BF16/BF16 reference plus the stress matrix.
3. **Cheap K3 hardening from the same literature, if G is not built:**
   - Score at 64-token resolution and per layer, with the box digest instead of the 64-query window. This needs the
     slot mechanism of 2(i), so it is really step (i).
   - Add a Twilight-style mass guard: at the moment of compaction, if the estimated mass outside the keep set from
     the last-64-query window exceeds ε, skip compression for that request. This directly targets the books 86/5
     pattern.
   - Not recommended: ShadowKV (low-rank K, worst En.Sum loss, zero-copy), RetroInfer (0.64 GB metadata per request,
     zero-copy, graph-off index updates), OmniKV-as-is (offline-profiled filter layers).

## 6. Could not verify

- ArkVale exact GovReport scores per budget (Fig. 8 is a plot only), and whether Fig. 4b's recall counts are per
  layer or per model.
- Per-sample / worst-case ROUGE for any work: none is published. MultiNews/QMSum for ArkVale, ShadowKV, RetroInfer.
- Any work at page size 64 or larger with accuracy numbers. Quest/ArkVale have no page-size accuracy ablation. How
  loose the box bound is at 64 tokens for Qwen3.5 keys (QK-norm, D = 256, partial RoPE) is unknown.
- GQA union selection accuracy, as opposed to per-head selection. Twilight states union but evaluates per head.
- Behaviour of any of these methods on a hybrid model where only 8/32 layers have KV and GDN layers carry state.
  Untested anywhere.
- Whether vLLM's OffloadingConnector host copy can be addressed per 64-token page per layer (the canonical layout),
  so the private host store could be dropped.
- Whether `hard_sim` already counts the kept context in decode KV reads for K3 (affects the decode-speed part of §4.7).
- Per-KV-head page tables via strided head views in FlashInfer 0.7.3 with the v0.34 KV layout.
- The exact v0.34 FlashInfer KV layout (NHD vs HND, K/V adjacency) for our config. A 64-token page per layer is
  128 KiB either way, but it is one descriptor only if K and V of a page are contiguous.
- OmniKV En.Sum numbers were sampled (top-p 0.95, T 0.8), not greedy.
- Successor-paper numbers came from fetched arXiv text through a sub-agent and were not re-checked against the PDFs:
  LServe Table 3, FreeKV, RetroAttention, PQCache, SpeCache, SCOPE, YAKV, "Predict, Reuse, and Repair", ClusterKV.
  RocketKV Table 3 and LServe Table 6 / hierarchical-paging text were re-fetched and checked by me.
- LServe Fig. 13: physical 64 / logical 16 "comparable" to granularity 16. The text gives no numbers.
- Whether ArkVale's box digest fails on whole-book summarization the way YAKV reports it failing on Text2JSON.
- No work evaluates a dynamic selector on En.Sum/GovReport at ≥64K context with greedy 1K-token outputs, which is our
  regime.

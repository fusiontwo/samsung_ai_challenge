# Track I — Model-free exact speculative decoding for a hybrid GDN model, and cheaper long-context decode on SM80

Date 2026-12-06. Labels: **VERIFIED** = I read the code or paper text (path:line or commit given). **UNVERIFIED** = I did not.
**[EST]** = estimate with its formula. **[model]** = `benchmarks/sim/hard_sim.py` cost model (A100 constants), not a measurement.
**[offline]** = replay of real greedy outputs (EXP-017, dev box). Token sequences do not depend on the GPU, but step *times* do.

Sources read:
- vLLM v0.34.0 at `~/src-cache/vllm-v0.34.0` (paths below are relative to it). This build ships only Model Runner V2
  (`vllm/v1/worker/gpu/`). There is no `gpu_model_runner.py`, and `vllm/v1/spec_decode/` holds only `metrics.py` and `dynamic/`.
- Shallow clones in `/tmp/claude-1000/trackI/`: snowflakedb/ArcticInference `aca5d9a8` (2026-09-08),
  hao-ai-lab/LookaheadDecoding `eed010da` (2025-03-05), hyx1999/SAM-Decoding `aaf93981` (2026-05-12), FasterDecoding/REST
  `154d0f0a` (2025-09-11), and a sparse checkout of flashinfer-ai/flashinfer `e50e8b05` (2026-12-05, master). **Caveat:**
  vLLM v0.34 pins FlashInfer 0.7.3, and I did not have that source tree here. FlashInfer facts are from master and are marked as such.
- arXiv abstracts: 2411.04975 (SuffixDecoding), 2402.02057 (Lookahead), 2411.10666 (SAM), 2405.10480 (LeanAttention),
  2311.01282 (FlashDecoding++).
- Our data: `results/workload_analysis/ngram_acceptance_exp017.json` and `benchmarks/spec/ngram_acceptance.py`. I also ran two
  scratch experiments (scripts under `/tmp/claude-1000/s/481785915770/scratchpad/`, method given in §6). No repository code was changed.

---

## 0. Short answers to (a)–(d)

**(a) Does vLLM v0.34 support model-free speculation (ngram / suffix) on hybrid Mamba/GDN models? Yes. VERIFIED.**
Nothing in config validation blocks hybrid + ngram/suffix.
- `Qwen3_5ForCausalLMConfig` only sets the SSM dtype and strips M-RoPE (`model_executor/models/config.py:1293-1347`).
- `MambaModelConfig` only sets the align cache mode and block size (`config.py:1081-1117`).
- The only method allow-list for a Qwen model is for Qwen4Exp, and it explicitly permits `ngram`/`ngram_gpu` (`config.py:1382-1391`).
- `VllmConfig` spec checks concern token budgets and ReplaySSM (Mamba2/KDA only, `config/vllm.py:3598-3670`), not GDN.

How rollback works for GDN (the MTP/EAGLE machinery is reused unchanged):
1. *State slots.* The GDN `MambaSpec` gets `num_speculative_blocks = num_speculative_tokens` (`layers/mamba/abstract.py:94-98`).
   The conv state width grows to `conv_kernel-1+K` (`mamba_utils.py:280-301`). Each running request therefore holds K extra
   state blocks per GDN group. This is true in align mode too: `single_type_kv_cache_manager.py:1736-1795` adds them on the
   request's first allocation, and `MambaSpec.max_memory_usage_bytes` is `page × (2 + K + ckpt)` in align mode
   (`kv_cache_interface.py:1168-1174`).
2. *Verification forward.* `gdn_attn.py:358-422` marks decode rows with ≥0 drafts as spec rows. A row with 0 drafts stays a spec
   row so the previous accepted offset is still applied (`model_states/mamba_hybrid.py:300-317`).
   `spec_state_indices = block_table[:, :K+1]` (`gdn_attn.py:463-465, 484-486`). On CUDA, the recurrent kernel
   (`csrc/gdn/fused_gdn_decode_kernel.cu`, `ops.fused_gdn_decode_post_conv_mtp`, K+1 ≤ 9) and its Triton fallback
   (`third_party/flash_linear_attention/ops/fused_sigmoid_gating.py:102-166`) **read the initial state from slot
   `num_accepted_tokens[i]-1`** and **write the state after every one of the K+1 tokens to slots 0..K** (`.cu:194-197, 347-360`).
3. *Commit.* After rejection sampling, `postprocess_state` scatters `num_accepted = max(num_sampled,1)` per request
   (`mamba_hybrid.py:388-412`, kernels `:490-513`). The next step starts from the state after the last accepted token. Nothing
   is copied back. `causal_conv1d_update(num_accepted_tokens=…)` shifts the conv window the same way (`qwen_gdn_linear_attn.py:1858-1870`).
   In align mode, `run_fused_postprocess_align` saves the running state when acceptance crosses a block boundary (`mamba_hybrid.py:425-440`).

Interaction with our configuration:
- *Align-mode prefix caching:* supported (above). The coordinator only requires block size ≥ the prefill lookahead for
  multi-module MTP (`kv_cache_coordinator.py:139-158`), which is irrelevant here.
- *FP8 KV:* nothing spec-specific. On SM80 the FlashInfer **native FA2 decode wrapper takes uniform multi-token queries**:
  `_use_fa2_native_decode()` returns true below SM90 (`attention/backends/flashinfer.py:120-122`), the reorder threshold rises to
  K+1 (`:1058-1072`, `backend.py:652-671`), and `q_len_per_req = num_decode_tokens // num_decodes` (`:1977-1980`). Verify rows
  therefore stay on the FP8 decode path.
- *Async scheduling:* supported. The scheduler emits `-1` placeholders and the worker fills in the drafts
  (`v1/core/sched/async_scheduler.py:20-41`, `scheduler.py:1358-1380, 1643-1646`). The GPU ngram/suffix proposers never sync
  with the host (`ngram/speculator.py`, `suffix/speculator.py` docstring). No async+spec restriction exists in
  `config/vllm.py:1598-1637`.
- *Full CUDA graphs:* supported. FlashInfer on SM80 reports `UNIFORM_BATCH` cudagraph support for causal spec queries
  (`flashinfer.py:1214-1218`). The scheduler pads every new decode to 1+K tokens "to preserve full cudagraph"
  (`scheduler.py:1358-1380`). GDN keeps `decode_cudagraph_max_bs × (K+1)` persistent buffers (`gdn_attn.py:212-260`).
  Variable-length (adaptive) verification is **not** graph-capturable on SM80: `get_varlen_cudagraph_max_query_len` returns
  None for FA2 native decode (`flashinfer.py:1259-1270`).
- *Our own launcher* currently refuses the key: `src/hermes/server/launch.py:28` lists `speculative_config` as forbidden
  (compliance row 4).

**(b) Greedy exactness.** The acceptance rule is exact argmax matching: `is_greedy = temp == 0.0` → `accepted = target_argmax
== draft_sampled`; on rejection the target argmax is emitted (`spec_decode/rejection_sampler_utils.py:589, 617-634, 747-752`).
In exact arithmetic the output therefore equals non-speculative greedy decoding. **It is not bit-identical in practice.** Four
things change with speculation on (VERIFIED from code paths; the size of the effect is UNVERIFIED):
1. *GDN recurrence.* Without spec, pure-decode steps use the Triton `fused_recurrent_gated_delta_rule_packed_decode`
   (`qwen_gdn_linear_attn.py:1795-1808, 2297`). With spec, every decode row goes through the CUDA MTP kernel
   (`:2425-2441, 2495-2498`). Both use FP32 math and an FP32 state, but the dot-product reduction orders differ.
2. *GEMM shapes.* M = B becomes M = B·(K+1), which can change the cuBLAS kernel and split.
3. *FlashInfer decode tile.* The packed query length is (K+1)·4. With **K ≤ 3 it stays 16 rows, the same CTA_TILE_Q=16 as plain
   decode. With K ≥ 4 it becomes 20+ rows and the tile switches to CTA_TILE_Q=64** (`include/flashinfer/utils.cuh:411-441`,
   FlashInfer master). The KV-split plan also depends on the packed length (`attention/scheduler.cuh:556-700`, master).
4. *Prefill.* Unchanged. Chunked GDN prefill is used only for prefill rows. Spec rows never take the chunk kernel, and
   `prefill_runs_as_decode` makes padded prompt tails run as spec rows (`mamba_hybrid.py:282-286`).

This is the same class of difference our server already has from continuous batching (batch-composition-dependent GEMMs) and
from SEG-FA2 (summation order). Lossy acceptance modes exist and must stay off: `rejection_sample_method` ∈ {`synthetic`,
`fly`} (FLy "is a lossy speculative decoding method", `config/speculative.py:1700-1722`) and `block` for non-greedy. The
default `standard` is the only acceptable value.

**(c) [EST/model] effect.** It is small on the sample.
- *Arrival-bound (sample ×1):* +0.0–0.4%. In the model, QPS goes 0.1082 → 0.1083.
- *Saturated, v3 without K3:* **+2.5% to +4.8%**.
- *With K3 keep-30%:* −0.7% to +2.7%, which is inside the model's ±3% noise.

The summaries hold memory and form the tail, but they only reach 1.07–1.21 tokens/step. A cross-request corpus raises that to
1.16–1.23 [offline]. The next-sentence answers reach 3.9–5.7× fewer steps, but they are short and barely affect QPS. Stock
vLLM also costs **3·K·1088 KV-pool tokens per running request** (13K tokens = 204 MiB at K=4) and K extra FP32 GDN-state
writes (50 MB each) per decode row per step. See §6.

**(d) Compliance.** My reading:
- n-gram / suffix lookup over the request's own prompt and output with greedy verification: **ALLOWED*** (not a model, not
  trained, output equals the model's greedy output). Status stays **UNCLEAR until the organizers answer**, because the rules
  name only "a separate draft/proxy model" and our matrix bans `speculative_config` wholesale.
- Cross-request output memory (SuffixDecoding global tree, vLLM `suffix_decoding_corpus_tokens`): **UNCLEAR, higher risk**. It
  can read as "response caching", and it is worth only about +1%, so keep it off.
- Jacobi / lookahead (the model itself, no extra weights): **UNCLEAR**, and impractical for GDN (§4).
- REST / static SAM datastores: **PROHIBITED for us** (dataset inside the image; precomputation).
- Built-in MTP head: unchanged, **UNCLEAR, kept off**.

A question to send is drafted in §8.

---

## 1. Work 1 — Prompt Lookup Decoding and vLLM v0.34 `ngram_gpu`

**Mechanism.**
- Algorithm: take the last n tokens of (prompt + generated so far), find an earlier occurrence in the same sequence, and propose
  the K tokens that followed it. One forward verifies the K drafts plus 1 bonus token.
- Data: the request's own token history only. No model, no training.
- PLD (apoorvumang, 2023) does this on the host with a sliding-window search, longest n first (UNVERIFIED repo, but our
  `benchmarks/spec/ngram_acceptance.py` re-implements the rule and is VERIFIED).

**Implementation in vLLM v0.34 (VERIFIED, `v1/worker/gpu/spec_decode/ngram/`).**
- Both `method=ngram` and `ngram_gpu` map to `NgramGPUSpeculator` (`ngram/config.py:11-47`). The defaults are
  `prompt_lookup_min = max = 5`, "arbitrarily chosen" (`:20-24`).
- The token history must live on the GPU: `prefer_dense_token_history=True` makes `RequestState.all_token_ids` a dense GPU
  tensor `[max_num_seqs, max_model_len]` int32 instead of the default UVA mapping (`states.py:31-42`,
  `model_runner.py:291-306`). For us that is 64 × 262144 × 4 B = **64 MiB of GPU memory**. It also removes a UVA mapping that is
  otherwise on by default.
- Kernel 1, `_ngram_scan_kernel`: grid (B, ⌈L/256⌉), BLOCK_L=256 for L≥1024. Each program compares one 256-position block
  against the length-MAX_N suffix held in registers, for every n in [MIN_N, MAX_N]. It packs `n·(L+1)+pos+1` so a single max
  selects the longest n and then the rightmost position (`ngram/speculator.py:20-79`).
- Kernel 2, `_ngram_finalize_kernel`: grid (B). It reduces the block maxima and gathers K tokens. **Slots without a match are
  filled with the last sampled token and still verified** ("only affects efficiency", `:145-148`). Every decode row therefore
  always carries K+1 tokens.
- Cost [EST]: 200K positions × ≤5 compares ≈ 1–4 MB of int32 reads per request per step, about 10 µs on A100.

**Fit to our setting.**
- SM80: fine. Triton only.
- The proposer reads `input_ids`. Our `embed_on_cpu=copy` already copies the step's ids to the host (one sync per step), so draft
  ids flow through. Any `-1` placeholder reaching `torch.index_select` would raise; ngram never emits −1, but this needs a
  guard (§7).
- K3's audit assumes one slot per compacted decode row (`src/hermes/engine/kv_compress.py:170-175`, `sm.numel() == 1`,
  `qlens[i] == 1`). It must be generalized to K+1.
- S6 must count K+1 tokens per decode row against the step budget.

**Reported results.** PLD reports roughly 2–4× on input-grounded tasks (summarization, QA over context) with greedy decoding at
batch 1 (UNVERIFIED, README). **Ours [offline]** (`ngram_acceptance_exp017.json`, 60 real greedy outputs, tokens/step):

| config n_min:n_max:K | summary | next-sentence | blank |
|---|---|---|---|
| 1:3:4 | **1.211** (draft acceptance 6%) | 4.18 | 1.84 |
| 2:4:4 | 1.148 | 3.88 | 1.28 |
| 3:5:5 | 1.066 | 3.96 | 1.00 |
| 2:4:8 | 1.150 | **5.67** | 1.28 |
| 3:8:8 | 1.066 | 4.85 | 1.00 |

The vLLM default (5:5) would be close to the 3:5:5 row. Use **n_min=1, n_max=3**.

**Compliance:** ALLOWED* in my reading (see §8). **Integration cost** is in §7.

---

## 2. Work 2 — SuffixDecoding (NeurIPS'25 spotlight; Snowflake ArcticInference)

**Mechanism (VERIFIED, `csrc/suffix_decoding/suffix_tree.{h,cc}`, `arctic_inference/suffix_decoding/cache.py`).**
- *Data structure:* a depth-limited suffix tree (`max_depth`, default 64) with path compression. Each node stores a
  (ref_seq, ref_idx) pointer into the token arrays (O(N) memory), a `count` of suffixes passing through it, and children kept
  in decreasing-count order through a group-bucketed doubly linked list, so the best child is O(1) (`suffix_tree.h:28-80`).
  `append()` keeps a sliding window of ≤ max_depth "active nodes" per sequence, so ingestion costs O(max_depth) per token.
- *Two trees:* a **local** tree per active request (its prompt, plus its response as it grows) and a **global** tree of
  previous responses, LRU-bounded by `max_cached_requests` (`cache.py:45-110, 175-215`).
- *Speculation:* `speculate()` tries every match length 1..|context| and stops at the first miss. For each match it builds a
  draft whose length is capped by `max_spec_factor·match_len + max_spec_offset`, extends it greedily along the highest-count
  child while the cumulative probability (count ratio) is ≥ `min_token_prob`, and keeps the draft with the best score (sum of
  probabilities) (`suffix_tree.cc:593-622, 825-853`). An optional tree mode expands a heap of candidate branches
  (`_speculate_tree`, `:855ff`).
- The ArcticInference vLLM plugin runs this on the CPU between steps (`arctic_inference/vllm/spec_dec`, UNVERIFIED in detail).

**vLLM v0.34's own `suffix` method is a GPU re-implementation, not the C++ tree** (VERIFIED, `spec_decode/suffix/speculator.py`).
- `_suffix_local_scan_kernel` finds, per 1024-position block, the longest match (≤ `suffix_decoding_max_tree_depth`, default 24)
  of the request's suffix in its own history (`:73-111`).
- A device-resident corpus of finished responses (`suffix_decoding_corpus_tokens`, default 2^20), indexed by hashes of the
  last 2 and 4 tokens with 8 slots per bucket, supplies cross-request candidates. Those vote token by token (`:113-198`, `:497-600`).
- `max_spec_factor` / `min_token_prob` are "Deprecated and has no effect: the GPU suffix speculator always drafts"
  (`config/speculative.py:598-604`). The default K is min(8, depth) (`suffix/config.py:24-31`).
- Online acceptance statistics feed `enable_adaptive_verification`, which is documented as "Currently only supported for
  method=dspark" (`speculative.py:633-635`). It produces ragged verify lengths, which SM80 FlashInfer cannot run in a full graph (§0a).

**Fit.**
- Local matching against the book is exactly prompt lookup with variable n. It cannot fix the summaries: their drafts are
  accepted 4–8% of the time because summaries paraphrase rather than copy.
- Cross-request memory, [offline] (my scratch replay: prompt lookup plus a corpus of the outputs of all earlier arrivals,
  longest match wins, ties go to the local match):

| config | mode | summary | next-sentence | blank |
|---|---|---|---|---|
| 1:3:4 | local only | 1.211 | 4.18 | 1.84 |
| 1:3:4 | + response corpus | **1.228** | 3.88 | 2.19 |
| 2:8:8 | local only | 1.150 | 5.67 | 1.28 |
| 2:8:8 | + response corpus | 1.162 | 5.53 | 2.09 |

  The corpus adds +1.0–1.4% steps saved on summaries. It hurts next-sentence answers, because longer corpus matches
  displace the correct local option. **Not worth its compliance risk.**
- Adaptive draft length (`max_spec_factor·match_len`) would matter only if verification were expensive. At our decode batch
  sizes it is almost free (§6), so fixed K is fine.

**Reported results.** Up to 5.3× on agentic workloads (SWE-Bench, Text-to-SQL); 2.8× faster than EAGLE-2/3 and 1.9× faster than
Token Recycling (abstract, VERIFIED). These are repetitive agentic loops, not long-document summarization. I did not find an
InfiniteBench/LongBench summarization number (UNVERIFIED).

**Compliance.** Local tree: as for Work 1. Global response tree: UNCLEAR+ ("response caching" wording), so off.
**Integration.** Use vLLM's built-in `suffix` with `suffix_decoding_corpus_tokens=0` and `max_cached_requests=0`. It needs the
same changes as ngram (§7). ArcticInference itself is a separate plugin for an older vLLM and was not evaluated.

---

## 3. Work 3 — SAM-Decoding (suffix automaton; arXiv 2411.10666) and REST (NAACL'24)

**SAM mechanism (VERIFIED, `samd_sam_only/sam/{dyn_sam,static_sam}.py`, `samd/draft.py:24-66`).**
- A *dynamic* suffix automaton over the request's prompt + generated text (states: `next`, `link`, `length`, `min_endpos`)
  is extended online in amortized O(1) per token.
- The current longest-match state is tracked incrementally by `transfer_state` along suffix links, so each step costs O(1)
  amortized instead of a scan. A *static* SAM is built offline from a corpus.
- The draft is the continuation after the match's end position, with length `min(max_predicts, 1 + α·match_len)`
  (`static_sam.py:182-183`). It picks dyn vs static by match length with a `len_bias`. If no match reaches `len_threshold`, it
  falls back to a tree drafter (EAGLE-2 or Token Recycling).

**REST mechanism (VERIFIED, `DraftRetriever/src/lib.rs`).** A datastore of tokenized corpus text (UltraChat 12 GB, The Stack
27 GB) with a libsais suffix array. It binary-searches the context suffix, collects continuations, builds a trie of candidates,
and verifies them with tree attention (`rest/model/`).

**Fit.**
- Dynamic SAM gives the same draft source as prompt lookup, with an O(1) lookup. vLLM's GPU scan already costs about 10 µs, so
  SAM has no advantage for us.
- Static SAM and REST need a corpus inside the image (forbidden by our hygiene rule 19, and arguably "precomputation").
- Their tree drafts need tree attention. **Tree verification is incompatible with GDN layers** without per-branch recurrent
  state (§4), and vLLM's hybrid spec path is linear-chain only.

**Reported results.** SAM: 18%+ faster than other retrieval-based methods on Spec-Bench; +3.28–11.13% when combined with EAGLE-2
(abstract, VERIFIED). REST: about 1.6–2.4× on HumanEval/MT-Bench at batch 1 (UNVERIFIED).

**Compliance.** Dynamic SAM: like n-gram. Static SAM / REST: **PROHIBITED for us**. EAGLE fallback: **PROHIBITED** (draft model).
**Integration.** None recommended.

---

## 4. Work 4 — Lookahead Decoding (Jacobi + n-gram pool; ICML'24, arXiv 2402.02057)

**Mechanism (VERIFIED, `lade/decoding.py`, `lade/models/modeling_llama.py:1073-1106`).**
- Each step feeds one forward with three parts: (i) a **lookahead branch**, a 2-D window of W future positions × (N−1) Jacobi
  levels whose tokens are refined each step; (ii) a **verification branch** of up to G candidate (N−1)-grams pulled from an
  n-gram pool keyed by the last token (`update_token_map`, `:37-78`, LRU per key when `GUESS_SET_SIZE` is set); (iii) the
  current token.
- A custom attention mask (`j_make_causal_mask_multilevel`) makes each lookahead token see its own level's history and each
  candidate see only itself. Jacobi trajectories add new n-grams to the pool. `POOL_FROM_PROMPT` seeds the pool from the prompt
  (`:104-129, 915-916`).
- The default N=5, W=7, G=7 (README) puts about 1 + 4·7 + 7·4 ≈ 57 query tokens in every step.
- The implementation is HF-Transformers Llama-only (monkey-patched `greedy_search`), batch 1, and asserts no logits
  processors (`:966-967`).

**Fit (poor).**
1. GDN layers are recurrent. The lookahead window (several levels at the same future positions) and multiple candidate branches
   are **not one linear sequence**, so each branch needs its own copy of the 24-layer state (50 MB FP32 per branch) and a
   separate recurrence. vLLM's GDN spec path accepts only one chain per request (`spec_state_indices [B, K+1]`).
2. Even for the 8 attention layers this needs a custom mask that FlashInfer's decode wrapper does not take. vLLM v0.34 has no
   model-free Jacobi method. Its Jacobi code (`spec_decode/xpress/`) drives a *drafter checkpoint* (`qwen3_xpress.py`), which is
   prohibited.
3. About 57 tokens per step per request turns cheap memory-bound decode into compute and is destructive in mixed steps.
4. Lookahead's own gains come from Jacobi on chat/code. Our summaries already show that the model does not repeat text.

**Reported results.** Up to 1.8× on MT-Bench; up to 4× with multi-GPU strong scaling on code completion (abstract, VERIFIED).
Summarization speedups were not checked (UNVERIFIED).

**Compliance.** Uses only the model, no new weights, lossless under greedy verification → **UNCLEAR** (worth including in the
organizer question; §8). **Integration cost:** very high (new GDN multi-branch kernel, custom attention mask, scheduler). **Not recommended.**

---

## 5. Work 5 — Decode attention at long context and small batch on SM80: FlashInfer split-KV (what we run), LeanAttention, FlashDecoding++

**FlashInfer decode on SM80 (VERIFIED in vLLM; kernel internals from FlashInfer master).**
- vLLM builds `BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True, backend="fa2")` on SM8x (`flashinfer.py:1507-1525`).
  This runs the FA2 prefill-template kernel with GQA packing: 4 query heads per KV head become 4 rows.
- The plan (`PrefillSplitQOKVIndptr`, `attention/scheduler.cuh:556-700`) does the following:
  - `cta_tile_q = FA2DetermineCtaTileQ(packed_len)`: 16 for packed ≤ 16, 64 for 17–64 (hd 256) (`utils.cuh:411-441`).
  - `PrefillBinarySearchKVChunkSize` binary-searches the KV chunk size so that Σ tiles_q·⌈kv_len/chunk⌉ ≤
    `max_batch_size_if_split` (≈ occupancy × #SM) (`scheduler.cuh:101-130`). The result is **split-KV ("FlashDecoding") with an
    LSE merge** that balances work units of equal KV length across requests of different lengths. In CUDA-graph mode a
    uniform q_len is required (`:600-611`).
- With FP8 KV, K/V tiles are converted to BF16 in registers. SM80 has no FP8 convert instruction, so the conversion is ALU work.

**LeanAttention (arXiv 2405.10480; VERIFIED abstract only — the repo URL I tried does not exist).**
- It treats the online-softmax rescale as an associative reduction and applies **stream-K** decomposition: a fixed persistent
  grid where each CTA processes an equal number of KV tiles that may span head/request boundaries, with partial results fixed
  up afterwards.
- Reported: 2.6× average and up to 8.33× at 512K context **vs FlashAttention-2**, which has no split-KV at decode.

**FlashDecoding++ (arXiv 2311.01282; abstract VERIFIED).**
- Asynchronous softmax with a unified max (removes the cross-partition rescale sync), flat-GEMM tiling with double buffering
  for small-M GEMMs, and a heuristic dataflow choice.
- Reported: up to 4.86× vs HF and 1.37× vs state-of-the-art engines on average.

**Fit and value for us [EST].** Decode-only step on A100 [model `a100_sim.Cost`]:
`t = 4 ms (CPU/launch) + 15.9 GB / 1.30 TB/s = 12.2 ms (weights) + Σ_ctx·16 KiB / 1.30 TB/s (KV)`.
- With K3 keep-30%, a summary reads about 33–64K tokens → 0.4–0.8 ms of KV per row. Without K3, a 150K book is 1.9 ms per row.
- At the decode batch sizes we see (1–10 rows), the KV term is ≤ 30% of a decode-only step and the weights dominate.
- Decode-only time is 25.8 s per sample-burst after K3 [model]. A perfect 2× faster decode-attention kernel would therefore save
  ≤ 0.15 × 25.8 s ≈ 4 s → **≤ 2%**, and less if FlashInfer is already near bandwidth.
- LeanAttention's headline gain is against a no-split FA2. FlashInfer already splits KV and balances it, so the stream-K
  increment over it is likely ≤ 10–20% of the attention term (UNVERIFIED).
- **The unknown that matters** is whether FlashInfer's FP8→BF16 decode on SM80 reaches HBM bandwidth with head_dim 256
  (UNVERIFIED). A 30-minute microbenchmark (B ∈ {1,4,8}, ctx ∈ {32K,64K,150K}, q_len ∈ {1,4,5}, FP8 vs BF16) on the A100
  settles both this and the spec tile question in (b).
- For speculation: **K=3 keeps the packed query at 16 rows (same CTA_TILE_Q=16 as plain decode). K≥4 moves to 64-row tiles
  with 2–3× the shared memory** (FlashInfer master). Prefer K=3 unless the benchmark shows no difference.

**Compliance.** Exact kernels: ALLOWED (row 13). **Integration:** FlashDecoding++/LeanAttention are not in vLLM v0.34 or
FlashInfer for SM80. Porting means writing a CUDA kernel and an attention-backend shim, for ≤ 2%. **Not recommended**, beyond the benchmark.

---

## 6. [EST/model] effect of model-free speculation on our workload

**Per-step costs at A100 constants.**
- *Verification GEMMs:* memory-bound while `2·p_lin·n / f_gemm < W/BW`, i.e. n < 12.2 ms · 0.7·312e12 / (2·6.92e9) ≈ **190
  tokens per step**. Up to about 38 decode rows at K=4 (47 at K=3), the K extra tokens per row are nearly free in GEMM terms.
- *Attention:* the KV is read once per (row, KV head, chunk) whatever q_len is, so it is about the same (tile caveat in §5).
- *GDN:* the spec kernel writes K+1 FP32 states (50.3 MB each over 24 layers: 24 × 32 × 128 × 128 × 4 B) instead of 1.
  Extra traffic is K × 50.3 MB per decode row per step = **0.155 ms/row at K=4**. At 10 rows that is +1.5 ms on a ~17–25 ms
  decode-only step (+6–9%).
- *Mixed steps* (7616-token prefill chunk + B decode rows): B·K extra tokens (40 at B=10, K=4) is +0.5% GEMM, plus 1.5 ms of
  GDN writes, on a 0.5–1.0 s step → **< 1%**. In exchange the summaries emit 1.21 tokens per step, so their decode residency
  (the Little's-law driver in design §7) shrinks by up to 17%.
- *Align mode:* chunks are floored to 1088-token multiples. With max_num_batched_tokens 8192 the chunk stays 7616 as long as
  B·(K+1) ≤ 576, i.e. B ≤ 115 at K=4. S6 budgets below 8192 must be checked for crossing a block boundary.
- *Memory (stock vLLM):* each running request (prefill or decode) holds K extra mamba blocks in each of the 3 GDN groups. All
  groups share one `BlockPool` (`kv_cache_coordinator.py:120`), and one 8-layer GDN block costs exactly one 1088-token
  attention block (17 MiB). So the cost is **3·K·1088 tokens per running request**: K=3 → 9.8K tokens (153 MiB), K=4 → 13.1K
  (204 MiB). At 10–15 running requests that is 3–4% of the 454K pool at K=3 and up to 6% at K=4.
- *Block size* [EST from shapes]: the GDN page is 2048 KiB + 16·(3+K) KiB of conv state, and the 1088-token FP8 attention page
  is 2176 KiB. K ≤ 5 keeps block_size 1088. K ≥ 6 grows it, to an estimated 1152 (which changes K3 and prefix-cache granularity).

**Scenario model.** Method (scratch `spec_sim.py`, subclassing `hard_sim` without editing it, cost preset `v3-segfa2`):
- Each request needs ⌈out/a⌉ decode steps, with a = 1.211 for summaries and 3.74 for short requests (the 1:3:4 measurement,
  next + blank weighted).
- Each decode row adds K tokens to the GEMM term and K × 50.3 MB of GDN writes.
- "Stock" subtracts 3·K·1088 tokens per running request from the pool. "1-slot" assumes the memory-neutral GDN variant (rec. 3).
- Per-token TPOT gets *more* slack than the model shows (the model counts per step), so the SLO results are conservative.

| scenario (QPS) | v3 base | ngram K=4 stock | K=4 1-slot | K=2 stock (a=1.15) | spec on short requests only | upper bound: summary a=1.5 |
|---|---|---|---|---|---|---|
| sample-x1 (official rate) | 0.1082 | 0.1083 | 0.1083 | 0.1082 | 0.1083 | 0.1083 |
| sample-burst | 0.2603 | 0.2733 (+5.0%) | 0.2744 (+5.4%) | 0.2704 | 0.2595 | 0.2884 (+10.8%) |
| dist20-burst | 0.2166 | 0.2239 (+3.4%) | 0.2270 (+4.8%) | 0.2220 | 0.2163 | 0.2380 |
| long10-burst | 0.1301 | 0.1319 (+1.4%) | 0.1357 (+4.3%) | 0.1325 | 0.1303 | 0.1411 |
| **with K3 keep-30%:** sample-burst | 0.2936 | 0.2992 (+1.9%) | 0.3014 (+2.7%) | 0.3001 | 0.2915 | 0.3077 |
| K3-30 dist20-burst | 0.2536 (18 viol.) | 0.2519 (24 viol.) | 0.2534 (24) | 0.2552 (18) | 0.2514 | 0.2590 |
| K3-30 long10-burst | 0.1463 | 0.1472 (+0.6%) | 0.1472 | 0.1472 | 0.1458 | 0.1488 |

Decode-only seconds: sample-burst v3 goes 56.5 → 46.3 (stock) / 43.9 (1-slot). With K3 it goes 25.8 → 19.4 / 16.0.

Reading:
1. The gain comes almost entirely from the summaries' 1.07–1.21×. Speculating only the short requests is −0.3% to −0.9%:
   they pay for the K+1 rows while their decode time is not on the critical path.
2. With K3 the remaining decode-only time is small, so the gain shrinks to the noise level. Stock memory costs about 1–3
   points in the long/dist scenarios.
3. Arrival-bound: only the final request's tail matters. The tail of a 900-token summary is 900 × 17.2 ms ≈ 15.5 s →
   15.5 × 1.03 / 1.21 ≈ 13.2 s with spec, saving about 2.3 s of 555 s → ≤ +0.4%. The model gives +0.1% because the sample's
   last finisher is not a summary.
4. For the private workload this lever grows only if outputs copy from the prompt (extraction, quoting, option selection,
   code). The next-sentence rows show 4–5.7× is reachable for that kind of request. It is a hedge, not a sample-workload win.

**TPOT SLO.** Single-run TPOT is measured interference-free. If the organizers measure it on *our* server, speculation lowers
single-run and loaded TPOT by the same acceptance factor (same tokens and drafts), so the ratio is unchanged. If they measure it
on a non-speculative reference, every request gains slack equal to its tokens/step (4× for next-sentence). The model says
kappa is not binding (design §8.1), so neither case changes QPS much. Streaming several tokens per SSE chunk is real generated
text (row 15 is unaffected).

---

## 7. Integration in vLLM v0.34 + HERMES (if the organizers say yes)

Minimal path: built-in `ngram_gpu` with `{"method":"ngram_gpu","num_speculative_tokens":3,"prompt_lookup_min":1,
"prompt_lookup_max":3}` and `rejection_sample_method` left at `standard`.

Files to touch:
1. `src/hermes/server/launch.py` and the compliance tests: lift the `speculative_config` ban only for model-free methods.
   Assert method ∈ {ngram, ngram_gpu, suffix with corpus 0} and rejection_sample_method == standard.
   `docs/compliance_matrix.md`: a new row, with the organizer answer quoted.
2. `src/hermes/engine/kv_compress.py` (K3): `_audit` and the decode-view builder assume one slot per compacted row
   (`:170-175`). Generalize to q_len = K+1 (slot mapping, `seq_len − removed` with K+1 new tokens, end-aligned causal mask).
   Rejected drafts write KV into slots past the accepted length. vLLM rewinds `num_computed_tokens`, and K3's release logic must
   not treat those slots as read.
3. `src/hermes/scheduler/slo_controller.py` (S6): a decode row costs K+1 tokens of budget. TPOT credit should use real tokens
   emitted (several per step).
4. `vllm_plugin.py` embed_on_cpu: add a guard against negative ids (placeholders). Confirm the per-step D2H sync coexists with
   async scheduling plus drafts (it already syncs every step).
5. Memory plan (`src/hermes/memory/budget.py`, launcher margin): account for +64 MiB dense token history, +3·K·1088 pool tokens
   per running request (stock), and slightly larger CUDA-graph captures (uniform decode capture sizes × (K+1)).
6. Tests:
   - Greedy equivalence on the dev box: spec vs non-spec outputs on held-out books. Expect occasional near-tie divergence;
     gate on ROUGE vs BF16.
   - FlashInfer decode microbenchmark for q_len 1/4/5 (§5).
   - K3 audit with q_len > 1.

Optional rec. 3, the **memory-neutral GDN verify ("1-slot replay-commit")**:
- The verify kernel reads state S0 and computes all K+1 outputs, **without** writing per-token states. It saves the
  post-conv (q, k, v, g, β) of the K+1 tokens (about 16 KB per token per layer).
- After sampling, a commit kernel replays the recurrence from S0 for the `num_accepted` tokens and writes the result back to the
  one slot.
- Set `num_speculative_blocks=0` the way `use_replayssm` already does for Mamba2 (`abstract.py:94-98`).
- Cost: one extra 2×50 MB state pass per row per step (≈ the same as today's single write), instead of K extra writes and K
  pool blocks.
- Files: `qwen_gdn_linear_attn.py` (spec path), `mamba_hybrid.postprocess_state`, `MambaSpec`, a new CUDA/Triton kernel.
- Risk: medium-high (CUDA graphs, align-mode checkpoints at block crossings, `run_fused_postprocess_align`).
- Value [model]: +0.4 to +2.9 points over stock, mainly in the long/burst scenarios.

Failure modes:
- K3 view bugs with q_len > 1 (stale reads). Mitigation: audit mode.
- Pool shrink under stock spec causing extra preemption in bursts (dist20+K3 violations went 18 → 24 in the model).
- Async-scheduling placeholder ids reaching custom code.
- A FlashInfer tile switch at K=4 slowing decode attention.
- Organizer ruling against it after submission, which would invalidate results. So do nothing before a written answer.

---

## 8. Compliance reading and the question to send

Rules (docs/competition_rules.md): forbidden are "changing the model, additional training or distillation, **a separate
draft/proxy model**", "precomputation tied to evaluation problems: response caching…", and changing request parameters.
Allowed: any serving framework or scheduler, custom kernels. The built-in MTP head is our open question 1.

My reading per technique:

| technique | extra parameters? | data source | output vs plain greedy | my verdict |
|---|---|---|---|---|
| prompt lookup / ngram_gpu, local suffix match, dynamic SAM | none | this request's prompt + its own generated tokens | identical up to batch-shape numerics (argmax verification) | ALLOWED* in spirit, **UNCLEAR formally → ask** |
| cross-request response corpus (SuffixDecoding global tree, vLLM `suffix` corpus) | none | earlier requests' *outputs* (in-session) | same as above | UNCLEAR+, can read as "response caching" → **off** |
| Jacobi / lookahead | none (the model itself) | model's own parallel guesses | same as above | UNCLEAR → include in the question (impractical anyway) |
| REST / static SAM | none | external text datastore in the image | same | **PROHIBITED for us** (data in image / precomputation) |
| EAGLE / draft model / xpress drafter / dflash / dspark | yes, separate weights | — | — | **PROHIBITED** |
| built-in MTP head (`qwen3_5_mtp`) | yes, shipped in the checkpoint | — | lossless if greedy | **UNCLEAR, kept off** (open question 1) |
| lossy acceptance (`fly`, `synthetic`) | — | — | **differs** | **PROHIBITED** (changes outputs; spirit of fake results) |

Draft question (post to /qna, Korean first, English below):

> **[문의] 모델을 사용하지 않는 추측 디코딩(n-gram / prompt lookup) 허용 여부**
> 규정에서 "별도의 draft/proxy 모델"은 금지되어 있습니다. 다음 기법이 허용되는지 확인 부탁드립니다.
> (1) 추가 모델·추가 가중치·학습 없이, **해당 요청 자신의 prompt와 지금까지 생성한 토큰**에서 n-gram(접미사) 일치를 찾아
> 다음 토큰 후보를 만들고, **제출 모델(Qwen3.5-9B BF16) 한 번의 forward로 검증**하여 temperature=0 greedy argmax와 일치하는
> 토큰만 채택하는 방식(vLLM `speculative_config` method `ngram`/`ngram_gpu`, 다른 요청의 응답은 사용하지 않음).
> 출력은 일반 greedy 디코딩과 동일하며(배치 구성에 따른 부동소수점 차이 수준), prompt·max_tokens·temperature는 변경하지 않고,
> 스트리밍은 실제 생성된 토큰만 전송합니다(한 chunk에 여러 토큰이 담길 수 있음).
> (2) 같은 방식이지만 후보를 모델 자신의 병렬(Jacobi/lookahead) 추측으로 만드는 경우.
> (3) (이전 문의와 별개로) Qwen3.5-9B 체크포인트에 포함된 내장 MTP head를 사용하는 self-speculative decoding.
> 각각 허용/불허 여부를 알려주시면 감사하겠습니다.

> **[Question] Is model-free speculative decoding (n-gram / prompt lookup) allowed?** The rules forbid "a separate draft/proxy
> model". Please confirm whether the following are allowed: (1) with no additional model, weights or training, propose next-token
> candidates from n-gram (suffix) matches in **the request's own prompt and its own generated tokens**, verify them with **one
> forward pass of the submitted model (Qwen3.5-9B, BF16)**, and accept only tokens equal to the temperature-0 greedy argmax
> (vLLM `speculative_config` method `ngram`/`ngram_gpu`; no other request's output is used). Output equals ordinary greedy
> decoding up to batch-dependent floating-point differences. Prompt, max_tokens and temperature are unchanged, and streaming
> sends only really generated tokens (a chunk may carry several). (2) The same, with candidates produced by the model's own
> parallel (Jacobi/lookahead) guesses. (3) Self-speculative decoding with the MTP head shipped inside the Qwen3.5-9B checkpoint.

---

## 9. Ranked recommendations

1. **Send the §8 question now and keep speculation off until a written answer arrives.** Cost: zero.
   - Value: unlocks a +2–5% [model] lever for saturated runs without K3 (+0–3% with K3), and a hedge worth up to about 4× fewer
     decode steps for copy-style private requests.
   - Meanwhile, run the 30-minute A100 FlashInfer decode microbenchmark (q_len 1/4/5, FP8 vs BF16, 32–150K). It answers the
     K=3 vs K=4 tile question and whether FP8 decode on SM80 is bandwidth-bound (the only decode-kernel unknown worth time).
2. **If allowed: `ngram_gpu`, K=3, prompt_lookup 1..3, standard rejection, no cross-request corpus.**
   - Apply the §7 HERMES changes: K3 q_len>1 audit, S6 counts K+1, launcher/matrix row, embed guard, memory plan.
   - Gate on accuracy (ROUGE vs BF16 on held-out books) and on K3 audit cleanliness.
   - Expected [model]: sample-burst +4–5% (v3) / +2% (K3-30); arrival-bound ±0.
3. **Only if (2) ships and long/burst scenarios dominate: the memory-neutral 1-slot GDN verify kernel.**
   - It removes the 3·K·1088-token per-request pool cost and the K extra 50 MB state writes. [model] +0.4 to +2.9 points over stock.
   - Medium-high effort and risk.

Not recommended: Lookahead/Jacobi (GDN multi-branch, huge effort); REST and static SAM (data in image); cross-request corpus
(+1%, compliance risk); porting LeanAttention/FlashDecoding++ for SM80 decode (≤ 2% ceiling, FlashInfer already splits KV).

## 10. Could not verify

- Bit-level divergence rate between spec and non-spec greedy outputs on Qwen3.5-9B (GDN CUDA MTP kernel vs Triton packed
  decode, GEMM M change, FlashInfer tile change). Needs a dev-box A/B.
- Whether `ops.fused_gdn_decode_post_conv_mtp` is built into the v0.34 wheel for SM80. If not, vLLM falls back to the Triton
  `fused_sigmoid_gating_delta_rule_update` (`qwen_gdn_linear_attn.py:869-881`).
- FlashInfer 0.7.3 (vLLM's pin) tile and split-KV behaviour. I read FlashInfer master `e50e8b05`. The CTA_TILE_Q 16→64
  switch at K=4 is from master.
- Achieved HBM bandwidth of FlashInfer FP8-KV decode on A100 with hd 256 (the model assumes 1.30 TB/s).
- Exact hybrid block size for K ≥ 6 (estimated 1152). Read the "block_size=" log line.
- That adaptive verification (`enable_adaptive_verification`) works with `suffix` on hybrid GDN. Documented as DSpark-only;
  irrelevant at fixed K.
- Actual running-request concurrency on the A100 (drives the stock-spec memory cost). The model uses its own admission.
- ArcticInference's vLLM plugin path (the CPU suffix tree inside vLLM) and LeanAttention source (the repo URL was not found).
  Paper numbers come from abstracts only.
- Whether the organizers' single-run TPOT reference is measured on our server or on a reference stack (§6, TPOT SLO).
- The cross-request corpus replay approximates "finished earlier" by "arrived earlier" (seq order).

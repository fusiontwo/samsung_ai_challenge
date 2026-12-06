# H. Cutting prefill compute on SM80 for long prompts: exact final-layer pruning and INT8 attention compute

Track H of deep-dive round 2 (2026-12-06). Brief: `docs/research/qps_deepdive2/BRIEF.md`.
This builds on `docs/research/qps_deepdive/B_dense_attention_sm80.md` (B: SM80 hd256 attention, smem roofline §6.1, SEG-FA2)
and `C_gemm_gdn_pipeline.md` (C: GEMM/GDN, LM head reads only the logits rows, prefill CUDA graphs ≈0). Neither is repeated here.

Labels: **VERIFIED** means I read the code or paper. **UNVERIFIED** means the claim is second-hand or inferred. **[EST]** means
my own arithmetic, with the inputs given. No A100 was available, so nothing here is an A100 measurement.

Sources read:
- vLLM v0.34.0 at `~/src-cache/vllm-v0.34.0`.
- Shallow clones under `/tmp/claude-1000/h_track/` (treated as data):
  - `thu-ml/SageAttention` @ eed55af (2026-12-04);
  - `INT-FlashAttention2024/INT-FlashAttention` @ 7f7bfb0;
  - `snowflakedb/ArcticInference` @ aca5d9a;
  - `ggml-org/llama.cpp` @ 2ed8d09 (2026-12-06).
- Papers: arXiv 2410.02367, 2411.10958, 2409.16997, 2412.08585, 2410.03960, 2602.03295 and 2611.09709 (abstract only).
- GitHub PRs: thu-ml/SageAttention#408 and ddalcu/mlx-serve#891.

---

## 0. Answers in one page

| Question | Answer |
|---|---|
| Is layer 31's non-KV work dead for non-sampled prefill rows? | **Yes, exactly.** Layer 31 (full attention) is the last layer. Rows not in `logits_indices` need only `input_layernorm` → K/V slice of `qkv_proj` → k-norm + RoPE → KV-cache write. The following are dead for those rows: Q+gate projection, attention, output gate, `o_proj`, post-attention add-norm, MLP and final norm. Nothing in layers 0-30 is dead, because layer 31's K/V need layer 30's output for every token. VERIFIED from `vllm/models/qwen3_5/nvidia/model.py:399-464,558-621` and `model_executor/models/qwen3_next.py:470-494` |
| Does vLLM v0.34 already prune rows for Qwen3.5? | **No.** All 32 layers run on all N rows. Row selection happens only after the model: `sample_hidden_states = hidden_states[input_batch.logits_indices]` (`v1/worker/gpu/model_runner.py:1729-1730`). VERIFIED |
| Is there in-tree machinery to reuse? | **Yes: `--kv-sharing-fast-prefill`** (YOCO / Gemma3n / Gemma4). The GPU runner stages `logits_indices` (`FastPrefillHelper`, `v1/worker/gpu/attn_utils.py:86-137`). A wrapped metadata builder (`create_fast_prefill_custom_backend`, `v1/attention/backends/utils.py:1074`) rewrites the eligible layers' attention metadata to one query per request (`make_kv_sharing_fast_prefill_common_attn_metadata`, `:762-847`). Today it is armed only for KV-*sharing* layers. Three patch points make it work for "own-KV, logits-rows-only" layer 31. VERIFIED |
| Saving | Per token: **402.7 MFLOP of 13.84 GFLOP dense GEMM (2.91%)** and **1/8 of attention FLOPs**. Per cold book [EST, sim constants]: 71K **−5.4%**, 110K **−6.4%**, 209K **−7.9%**, 262K **−8.5%** of prefill time. Sample (1.197M unique tokens): **−10.8 s of 156.5 s (−6.9%)**, i.e. **≈ +5.5-6.5% QPS at saturation** |
| Prior art | **llama.cpp** prunes only the last layer's FFN and final norm. It runs `ggml_get_rows(cur, inp_out_ids)` *after* attention+`o_proj` (`src/models/qwen35.cpp:193-196`), so it misses the attention part, which is the biggest part for us. **ArcticInference SwiftKV** (vLLM plugin) runs later layers on logits rows only, with metadata surgery, but fills KV approximately (distilled). **vLLM fast prefill** has the right engine hooks for KV-sharing layers. I found no system that does the exact "own KV for all rows, everything else for logits rows" on the last layer. The approximate relatives (SwiftKV, POP, RidgeFill) are not compliant |
| INT8 attention on SM80 at hd256: what exists? | **No released SM80 kernel supports hd256.** SageAttention 1/2 raise `Unsupported head_dim` above 128 (`sageattention/core.py:276-277,429-430,577-578`, `csrc/dispatch_utils.h:23-34`). INT-FlashAttention instantiates only hd128 (`csrc/flash_fwd_hdim128_*_qi8.cu`). TurboAttention has no code. SageAttention#408 (hd256) is Blackwell-only and still open. The only hd256 INT8-QK kernel I found is Apple Metal (mlx-serve#891, 2026): kernel 1.29-1.32×, end-to-end +7% at 64K and +14% at 128K on a Qwen-family hd256 model |
| Would INT8-QK^T + BF16-PV inside SEG-FA2 help on A100 at hd256? | **Modestly.** hd256 caps FA2-class kernels at 16 query rows per warp (registers), and smem bandwidth is the bound (B §6.1). INT8 QK halves the K-operand smem bytes *and* doubles the MMA rate for QK^T, but PV stays BF16. Per 128×64 tile: smem 640 → 464 KiB, tensor-pipe time 4096 → 3072 clk. With FA2's softmax/sync overhead unchanged, **kernel speedup ≈1.15× (range 1.05-1.25×) [EST]**. That is far below Sage's 1.47× at hd128 on A100 (VERIFIED chart). On the sample: −3 to −14 s (central −9 s, ≈ +5% QPS), at the cost of a CuTe FA2 fork (1-2 weeks) |
| Compliance of INT8 QK | KV quantization is allowed, and storing K as INT8 is ALLOWED*. Quantizing **Q (an activation)** inside attention is not named in the rules. It changes the attention math in the same way as the approximate-attention row 13b of the compliance matrix. **UNCLEAR → keep off.** It needs a written organizer answer plus per-request accuracy evidence (§6.5). Without Q quantization there is no INT8 tensor-core speedup at all |
| Other exact prefill savings | (a) **Shared-prefix tail recompute.** S3 floors the junction to a 1088-token block, so every follower recomputes ≈544 tail tokens at full context. That is ≈0.80 PFLOP of 27.2 on the sample (**≈3%**). It is removable exactly with a token-exact GDN checkpoint plus a partial-block KV copy. (b) Skip the LM head on steps that sample nothing: ≈0.2%. (c) GDN chunk size, prefill CUDA graphs, GDN∥attention overlap: ≈0 (see §8) |

**Ranked recommendations (detail in §9):**
1. **L31-KVO** (last-layer KV-only prefill): exact, ALLOWED, ≈ +6% QPS, 3-5 days.
2. **Token-exact shared-prefix junction**: exact, ALLOWED, ≈ +2-3% on sample-like workloads, 4-7 days.
3. **INT8-QK SEG-FA2 kernel**: only after a written organizer answer. Ask now, build later. +4-6% if allowed.

---

## Part 1 — Exact final-layer dead-compute elimination

### 1. What runs today for layer 31 during prefill (vLLM v0.34, CUDA path) — VERIFIED

- **Model entry.** `vllm/models/qwen3_5/__init__.py` routes CUDA to `vllm/models/qwen3_5/nvidia/model.py` (eager plus breakable CUDA graphs, no Inductor; C §1.1). Our config sets `language_model_only: true`. `Qwen3_5ForConditionalGeneration.forward` (`:890-913`) calls `self.language_model.model(...)` = **`Qwen3_5Model.forward` (`:558-621`)**.
- **Layer loop** (`:582-593`): `for layer in islice(self.layers, start, end): hidden_states, residual = layer(positions, hidden_states, residual)`. Every layer sees all N tokens of the step.
- **`Qwen3_5DecoderLayer.forward` (`:399-464`)** for a full-attention layer runs, all on N rows:
  1. `input_layernorm.forward_fused` (flashinfer gemma add+RMSNorm, in place);
  2. `self.self_attn(hidden_states, positions)`;
  3. `post_attention_layernorm.forward_fused`;
  4. `self.mlp` (`Qwen2MoeMLP`: `gate_up_proj` 4096→24576, SiLU·mul, `down_proj` 12288→4096).
- **`Qwen3NextAttention.forward` (`model_executor/models/qwen3_next.py:470-494`)**:
  - `qkv_proj` is 4096 → 10240 = [Q+gate 16×256×2 = 8192 | K 1024 | V 1024] (`:325-333`, split at `:420-422`).
  - `fused_qk_rmsnorm_rope_gate` (`:427-445`) handles q_gate and k together, so it needs equal token counts.
  - `self.attn(q, k, v)`, then `fused_sigmoid_gate_mul`, then `o_proj`.
- **`Attention.forward` (`model_executor/layers/attention/attention.py:516-610`)**:
  - The output buffer is sized from `query.shape[0]` (`:554-559`).
  - The KV write is a separate op, `unified_kv_cache_update(key, value, layer_name)` (`:572-580,759-781`). It uses the per-layer `slot_mapping` from the forward context, not the attention metadata.
  - Then comes `unified_attention_with_output(...)` (`:802-830`). It carries the `@eager_break_during_capture` and `@maybe_transfer_kv_layer` decorators, so KV-connector `save_kv_layer` runs here.
  - **So K/V for N rows and Q for n ≠ N rows are already supported by the layer API.** The query count is set by the attention metadata.
- **After the loop:**
  - `self.norm(hidden_states, residual)` on N rows (`:599-606`).
  - Runner: `logits_indices = combine_sampled_and_draft_tokens(...)` (`v1/worker/gpu/model_runner.py:1580-1591`). This is one row per scheduled request, the last token of its chunk (C §1.4).
  - `sample()`: `hidden_states[input_batch.logits_indices]` (`:1729-1730`).
  - **No row pruning anywhere before that.** (grep for `logits_indices` in `vllm/models/qwen3_5`: none.)

**Dead set for non-sampled rows (exact, by dataflow).** Layer 31's hidden output feeds only the final norm and the LM head.
The LM head reads only `logits_indices` rows (with prompt logprobs off). Layer 31's KV cache is read by later steps for
every token, and it depends only on `input_layernorm(h_30 + r_30)` → `W_k`/`W_v` → k-norm/RoPE. Layers 0-30 are all live,
because layer 31's K/V for every token need them. **No exactness caveat beyond floating-point reassociation:**
a GEMM over n rows may pick a different cuBLAS kernel than over N rows, and the sampled row's attention runs in a different
kernel (decode vs SEG-FA2). This is the same class of difference as batch-composition nondeterminism.

### 2. Savings arithmetic [EST from shapes]

Per prefill token (2 FLOP/MAC), Qwen3.5-9B, hidden 4096, FFN 12288:

| removed for non-sampled rows | MFLOP/token |
|---|---|
| Q+gate part of `qkv_proj` (4096×8192); the K/V part 4096×2048 = 16.8 MFLOP stays | 67.1 |
| `o_proj` 4096×4096 | 33.6 |
| MLP: `gate_up` 4096×24576 + `down` 12288×4096 | 302.0 |
| **GEMM total** | **402.7 = 2.91% of 13.84 GFLOP/token** (matches C's 13.84 TFLOP/1K) |
| attention (1 of 8 full-attention layers) | **12.5% of attention FLOPs** (131072·L/8 per token at context L) |
| elementwise: post-attn add-norm, SiLU·mul, output gate, q-norm/rope (≈158 KB/token HBM) | ≈0.13 ms per 1K tokens, negligible |

What stays per step:
- The sampled row's attention reads the layer-31 FP8 KV (2 KiB/token): ≈0.17 ms per row at a 110K context
  (110K×2 KiB / 1.3 TB/s).
- That is 14 steps × ≤0.17 ms ≈ 2 ms per 110K book.

Per cold book, using the brief's A100 sim constants (per 110K: linear 7.0 s, attention 5.1 s ∝ L², GDN 1.1 s):

| book L | prefill time [model] | saving = 0.0291·T_lin + 0.125·T_attn | % |
|---|---|---|---|
| 71,024 | 7.36 s | 0.40 s | 5.4% |
| 110,000 | 13.20 s | 0.84 s | 6.4% |
| 208,446 | 33.66 s | 2.68 s | 7.9% |
| 262,144 | 48.27 s | 4.11 s | 8.5% |
| **sample, 10 unique prefixes (1,196,650 tokens)** | **156.5 s** (lin 76.2, attn 68.4, GDN 12.0) | **10.8 s** | **6.9%** |

QPS at saturation = N / makespan. Decode-only steps are unaffected (≈11% of the makespan after K3, per the brief).
- With a prefill-bound fraction f = 0.89: ΔQPS ≈ 1/(1 − 0.89·0.069) − 1 = **+6.5%**.
- With f = 0.75: +5.4%.
- The saving grows with book length, so the hard private scenarios (200K+ books, attention > GEMM) gain the most.
- It stacks multiplicatively with SEG-FA2: it removes 1/8 of whatever attention costs.

### 3. Prior art (≈5 works)

#### 3.1 vLLM `--kv-sharing-fast-prefill` (YOCO-style; Gemma3n, Gemma4) — VERIFIED code, v0.34

1. **Mechanism.** In YOCO-style models, the trailing cross-decoder layers reuse an earlier layer's KV. So during prefill they
   only need to run for the rows whose logits are sampled.
   - The runner stages `logits_indices` into a persistent buffer: `FastPrefillHelper.prepare`, `v1/worker/gpu/attn_utils.py:98-137`.
     - It returns `None` (feature not armed) for FULL CUDA graphs, micro-batching or LoRA (`:107-114`).
     - Otherwise it pads to a captured piecewise size.
   - `init_attn_backend` wraps the backends of `get_kv_sharing_fast_prefill_eligible_layers` (`:170-197`; trailing run of
     KV-*sharing* layers) with `create_fast_prefill_custom_backend` (`:247-250`). This gives them their own attention group
     and metadata builder.
   - That builder calls `make_kv_sharing_fast_prefill_common_attn_metadata` (`v1/attention/backends/utils.py:762-847`). It
     replaces `query_start_loc` with one query per logits row (bucketize + scatter_add, no sync when `max_logits_per_req == 1`)
     and keeps `seq_lens`, block tables and `slot_mapping`.
   - Each request thus becomes a q_len = 1 "decode" over its full context. FlashInfer runs it through the decode wrapper.
   - The model side (`gemma3n.py:947-1022`, `fast_prefill_forward`) gathers hidden/positions at `logits_indices_padded`,
     runs the cross-decoder on those rows, and scatters back.
2. **Implementation.** Files above. The metadata is enabled in `build_attn_metadata` (`attn_utils.py:541-546`), and the
   runner creates the helper at `model_runner.py:812-815`.
   - Engine guards: requests with `prompt_logprobs` raise `VLLMValidationError` (`v1/engine/async_llm.py:440-450`), and so do
     requests with `prompt_logprob_token_ids` (`v1/engine/input_processor.py:155-163`).
   - Config warns that model changes are needed (`config/vllm.py:1930-1944`).
3. **Fit.** This is the right engine hook for us, but eligibility is defined by `kv_sharing_target_layer_name`. Layer 31 writes its own KV, so it is not
   eligible as-is. FlashInfer is our decode backend, and the q_len = 1 path is exactly what layer 31's rows need.
   - Each extra attention group adds a FlashInfer builder whose float workspace is **≥394 MiB**
     (`flashinfer.py:1282-1305`, `envs.py:234`) unless it is shared. That is 25K FP8 tokens of pool, about 1% of a book.
4. **Results.** None reported for our case. Gemma3n's design target is the same prefill early exit.
5. **Compliance.** ALLOWED: engine feature, exact.
6. **[EST].** See §2.
7. **Integration.** See §4.

#### 3.2 Snowflake ArcticInference SwiftKV (vLLM plugin) + SwiftKV paper (EMNLP'25, arXiv 2410.03960) — VERIFIED code and paper

1. **Mechanism.**
   - For prompt tokens, layers > l skip "QO projections, Attention, and MLP". Their KV is computed from layer l's output by
     *re-trained* K/V projections (SingleInputKV).
   - "The very last input token still needs to compute all layers" (paper, quoted).
   - This is the same row-selection idea applied to many layers, made possible by an approximation.
2. **Implementation** (`arctic_inference/vllm/swiftkv/llama_swiftkv.py`):
   - `LlamaSwiftKVPrefillRunner.forward` (`:221-271`) runs layers < l on all rows and computes K/V of all later layers.
   - `swiftkv_select` (`:573-703`) writes them with `reshape_and_cache_flash` (or a bulk custom op). It then **mutates the
     attention metadata in place** (`_fix_flashinfer_metadata` `:433-571`: rebuilds `qo_indptr` and the paged indptrs, and
     reorders decode-first) and gathers the logits rows into CUDA-graph static buffers.
   - `forward` (`:705-768`) forces `CUDAGraphMode.NONE` when the row count differs from the captured batch (`:733-755`) and
     scatters the rows back.
   - Ported to vLLM ≥0.26 (comments "v0.26 … drift").
3. **Fit.** The plumbing pattern carries over directly: K/V-for-all, rows-for-rest, eager fallback on mixed steps. The
   approximation does not carry over. It mutates FlashInfer metadata after `plan()`, which is fragile; the §3.1 builder path
   is cleaner.
4. **Results** (paper, H100): throughput 1.2-1.3× at 2K input, 1.8-1.9× at 128K (Llama-3.1-8B, 25-50% of layers skipped);
   quality loss <0.5% at 25% skipping.
5. **Compliance.** **PROHIBITED as published.** The distilled K/V projections are model training and changed weights. The
   exact special case (l = 31 with layer 31's own unchanged K/V weights) is ALLOWED, and that is L31-KVO.
6. **[EST].** Only the exact case applies: §2.
7. **Cost.** Reference code only.

#### 3.3 llama.cpp `inp_out_ids` last-layer cropping — VERIFIED code (2ed8d09)

1. **Mechanism.**
   - `build_inp_out_ids()` (`src/llama-graph.cpp:3046-3066`) holds the output rows.
   - In `src/models/qwen35.cpp:193-196` (and `qwen3next.cpp:171-174`), at `il == n_layer - 1` the code runs
     `cur = ggml_get_rows(cur, inp_out_ids); inpSA = ggml_get_rows(inpSA, inp_out_ids)`.
     **This happens after `build_layer_attn`**, which already ran the Q/K/V projections, attention over all rows, the gate
     and `wo`.
   - So llama.cpp saves only the last layer's FFN, post-norm and output norm.
   - The same "skip computing output for unused tokens" pattern appears in ~all llama.cpp models.
2. **Implementation.** Graph-level `ggml_get_rows`; the comment notes the topology is kept constant for pipeline parallelism.
3. **Fit.** It shows the MLP part (302 of 403 MFLOP/token) is standard practice. Moving the crop **before** the attention
   core is what adds the 12.5%-of-attention part, which is the larger share for long books.
4. **Results.** Not reported separately.
5. **Compliance.** ALLOWED (exact).
6. **[EST].** The llama.cpp level alone: 0.0218·T_lin ≈ 1.7 s on the sample (1.1%).
7. **Cost.** N/A.

#### 3.4 Approximate relatives: POP (arXiv 2602.03295, 2026) and RidgeFill (arXiv 2611.09709, 2026-11) — abstracts read

- POP omits deep layers in prefill with "independent KV projections" (trained), up to 1.37× prefill.
- RidgeFill predicts late-layer inputs from a split layer with a closed-form ridge map fitted on calibration text. It reports
  1.25-1.31× TTFT on a 27B model with llama.cpp on A100, with RULER −1.2/−1.4 points.
- **Compliance: PROHIBITED/UNCLEAR.** POP involves training; RidgeFill involves calibration fitted to the model and changes
  outputs. Neither is usable.
- Both confirm the generic structure of L31-KVO: the last prompt rows go through the full model, and the rest only feed KV.

#### 3.5 PrefillOnly (already covered; not re-surveyed)

It exploits single-output-token prefill. It is not a final-layer row prune for generation workloads.

### 4. L31-KVO design for HERMES (plugin-only; vLLM v0.34 hooks)

**Hooks (exact names).**

| # | Target in vLLM v0.34 | Patch |
|---|---|---|
| H1 | `vllm.v1.worker.gpu.attn_utils.get_kv_sharing_fast_prefill_eligible_layers(vllm_config, draft_layer_names)` (`:170-197`) | Return `{name of layer 31's Attention}` (`language_model.model.layers.31.self_attn.attn`, read from `static_forward_context`) when `HERMES_L31KVO=1`. `init_attn_backend` (`:216,247-250`) then wraps its FlashInfer backend with `create_fast_prefill_custom_backend`, so layer 31 gets its own attention group |
| H2 | `vllm.v1.worker.gpu.attn_utils.FastPrefillHelper.prepare` (`:98-137`) | Return `None` unless `batch_desc.cg_mode == CUDAGraphMode.NONE` (eager steps, i.e. >512 tokens; these are the steps that matter) **and** no request in the batch has prompt logprobs. That keeps breakable/FULL graphs identical to today |
| H3 | `vllm.models.qwen3_5.nvidia.model.Qwen3_5Model.forward` (`:558-621`) | Run layers 0-30 unchanged. For layer 31: if `get_forward_context().attn_metadata[L31]` is a `KVSharingFastPrefillMetadata` with `logits_indices_padded is not None` (same test as `gemma3n.py:959-967`), run `_l31_kv_only(...)`; otherwise run the normal layer |
| H4 | `FlashInferMetadataBuilder._get_workspace_buffer` (`v1/attention/backends/flashinfer.py:1282-1305`) | Share one float workspace across both FlashInfer builders. Saves ≥394 MiB. Kernels run sequentially on one stream; each wrapper keeps its own int/plan buffers |
| H5 | `launch.py` | Add `kv_sharing_fast_prefill: true` to `vllm_args` (this creates `FastPrefillHelper`, `model_runner.py:812-815`). Add the shared workspace to the memory plan |

**`_l31_kv_only` (N rows in, n = len(logits_indices) rows out).**
1. `x, residual = layer.input_layernorm(h, residual)` on all N rows (in place, as today).
2. K/V for all rows: `kv = F.linear(x, W_qkv[8192:10240])`. Rows 8192: of the fused weight are contiguous, so this is a view
   with no copy. Then k-RMSNorm(1+w) and partial RoPE (rotary_dim 64 = 25%) on k for all rows.
   - Use the rotary op with `key=None` and k passed as "query", or a small Triton kernel.
   - The fused `fused_qk_rmsnorm_rope_gate` needs equal q/k counts. **Do not apply RoPE twice to the K written to the cache.**
3. Rows: `idx = logits_indices_padded[:n]`.
   - Compute `q_gate = F.linear(x[idx], W_qkv[:8192])`.
   - Apply q-norm/RoPE/gate split at `positions[..., idx]` (works for (N,) and (3,N) M-RoPE positions).
4. `o = layer.self_attn.attn(q_rows, k_all, v_all)`:
   - `Attention.forward` writes KV for N rows through `unified_kv_cache_update` with the full per-layer slot mapping.
   - It runs attention for n queries under the fast-prefill metadata (q_len = 1 per request → FlashInfer decode path over the
     FP8 paged cache).
   - The KV-connector hooks still fire.
5. Then `fused_sigmoid_gate_mul(o, gate)` → `o_proj` → `post_attention_layernorm(o, residual[idx])` → MLP →
   `self.norm` on n rows.
6. Scatter into an N×4096 output at `idx`. The other rows are never read (`sample()` reads only `logits_indices`).

**Pitfalls and how to handle them.**
1. **prompt_logprobs / prompt_token_id_logprobs.**
   - These need every row's hidden state (`PromptLogprobsWorker.compute_prompt_logprobs`, `gpu/sample/prompt_logprob.py:124ff`).
   - The global flag makes the engine *reject* such requests (HTTP 400), which would be an error under the zero-error rule.
   - The official client sends no `logprobs`/`echo` (VERIFIED: grep of `third_party/official_challenge/2627`), but the
     safer build removes that validation and disarms per step in H2 when `uses_prompt_logprobs` is set for any request in
     the batch.
2. **CUDA graphs / torch.compile.**
   - Qwen3.5 on CUDA has no Inductor (C §4), so Python control flow in `Qwen3_5Model.forward` is fine in eager steps.
   - H2 keeps the feature off in FULL and breakable-PIECEWISE (≤512-token) steps. In those steps the custom builder returns
     unmodified metadata (`utils.py:771-776`) and H3 takes the normal path.
   - **Both sides must agree.** H3 keys off the metadata type and `logits_indices_padded`, never off token counts.
   - Extending to piecewise steps needs Gemma3n-style static buffers. Not worth it: these steps are small.
3. **Gated attention output.** The gate comes out of the same GEMM as Q (first 8192 output rows, per head [q_h | gate_h]).
   Slice weight *rows*. The gate must be computed only for the n rows.
4. **mRoPE positions.** Gather along the last dim. The CUDA path strips M-RoPE for text, but `language_model_only` models
   may still pass (3,N) positions (B §1). Handle both.
5. **Spec decode / MTP: keep off.**
   - With drafts, `max_logits_per_req > 1` hits the `# TODO fix this sync` D2H copy (`utils.py:828-832`).
   - EAGLE-style hidden-state consumers are rejected by config (`config/vllm.py:1930-1940`).
6. **K3 scoring.** `kv_compress.score_final_chunk` sums attention mass over *all 8 layers* for the last W = 64 prompt
   queries, inside the SEG-FA2 prefill wrapper.
   - With L31-KVO, layer 31 has one query per request and goes through the decode wrapper, so its term disappears (7 layers
     score).
   - Option A: accept it and re-run the K3 accuracy probe.
   - Option B: make the "live rows" for K3-eligible final chunks the last 64 tokens. This needs an index set separate from
     `logits_indices` (ArcticInference keeps one), and layer 31 then uses the prefill wrapper with q_len = 64 (causal
     bottom-right). Cost: 64 rows per summary, negligible.
7. **K3 decode-view patch.** It acts on the FlashInfer builder class, which the layer-31 builder subclasses.
   - In the fast-prefill metadata, prefilling requests look like decodes (q_len = 1). K3 must select its compressed block
     tables by request id, never by "is a decode row".
   - Prefilling requests have no keep set yet, so this should already hold. Add an assert.
8. **KV-connector (host tier).** `save_kv_layer` for layer 31 receives the layer-31 group's metadata (`num_actual_tokens = n`).
   Check that `OffloadingConnector` does not size anything from it (UNVERIFIED; it stores by block id).
9. **Extra planning cost.** One more FlashInfer `plan()` per eager step for the layer-31 group (CPU, ≈0.1-0.5 ms; hidden by
   async scheduling).
10. **Not bit-identical.** Validate with the gates on the sample: greedy output agreement rate plus ROUGE ratios. Expect
    differences only where BF16 baseline runs already differ between batchings.

**Memory.**
- No new peak. The layer-31 MLP intermediate shrinks from N×24576 to n×24576, but peak activations are set by other layers.
- With H4: +0 MiB. Without H4: +394 MiB.

**Integration cost.** 3-5 days: H1/H2/H4 ≈ 1 day, H3 ≈ 1-2 days, tests + K3 interplay ≈ 1-2 days. Risk is medium,
mostly from metadata consistency. Files to touch:
- `src/hermes/engine/vllm_plugin.py` (flag and patches);
- new `src/hermes/engine/l31_kvo.py`;
- `src/hermes/server/launch.py` (vLLM arg and memory plan);
- `tests/correctness/` (compare final-row logits and greedy outputs, flag on vs off).

**Compliance: ALLOWED.**
- Exact dead-code elimination: every weight is used at BF16 for every token whose output is consumed.
- The rule against "pruning" refers to *weights*. Here no weight is removed and no output changes.
- Same class as computing logits only for the last row, which vLLM already does.

---

## Part 2 — Quantized attention compute on A100 INT8 tensor cores

A100 facts: INT8 mma `m16n8k32` at 624 TOPS (2048 MAC/clk/SM, 2× BF16) and INT4 `m16n8k64` at 1248 TOPS. **There is no FP8
MMA** (SM89+), so every "FP8 PV" design is off-limits on SM80.

### 5.1 SageAttention v1 (ICLR'25, arXiv 2410.02367) — VERIFIED paper + code

1. **Mechanism.**
   - INT8 Q and K (per-block in the paper's default; per-token variant "T"). P̃ and V stay FP16 with an FP16 accumulator.
   - **K smoothing:** subtract mean(K) over the sequence (a 1×d vector). Since q·(k−μ) = q·k − q·μ, every score in a row
     shifts by the same amount, which softmax ignores: exact.
   - Per-layer adaptive kernel choice by offline cosine similarity, ≥99.8% (this is calibration, see compliance).
2. **Implementation** (repo, current):
   - API dispatch: `sageattention/core.py:149-163` (sm80 → `sageattn_qk_int8_pv_fp16_cuda`, pv_accum fp32).
   - Kernel `csrc/qattn/qk_int_sv_f16_cuda_sm80.cu`:
     - template `qk_int_sv_f16_attn_kernel<CTA_Q, CTA_K, WARP_Q, WARP_K, head_dim, DTypeQK∈{Int8, Int4}, …>` (`:44-64`);
     - hd64/128 configs: **CTA_Q = 128, CTA_K = 64, WARP_Q = 32, WARP_K = 64** (`:792-795`, WARP_Q = 16 for hd128 fp16+fp32
       accum `:1150`), i.e. 4 warps;
     - smem = Q int8 + K int8 + V fp16 (`:815`);
     - the int32 S is converted with `__int2float_rz` (`:282-294`), then the online softmax runs.
   - Quantizers: `per_warp_int8_cuda`, `per_thread_int8_triton` (BLKQ 128, WARPQ 32, BLKK 64, `:607-611`).
   - Varlen: Triton only (`sageattn_varlen`, per-block).
   - **No paged KV.**
   - **head_dim > 128 raises `ValueError("Unsupported head_dim")`** (`core.py:276-277,429-430,577-578`), and the C++
     `DISPATCH_HEAD_DIM` accepts only 64/128 (`csrc/dispatch_utils.h:23-34`).
   - The kernel template accepts kInt4, but the host code instantiates only kInt8.
3. **Fit.** Not usable as shipped: hd256 is unsupported, there is no paged/FP8-KV input, and the API takes BF16 Q/K/V.
4. **Results.**
   - Paper: RTX 4090/3090 only, ≈2.1× over FA2 (kernel).
   - LLM accuracy: Llama2-7B WikiText 5.823 → 5.824, MMLU unchanged.
   - Repo A100 chart (`assets/A100_hd128.png`, hd128, kernel only, excluding quantization): **causal 32K: FA2 193 vs
     Sage 8+16 284 TOPS (1.47×)**; 8K: 186 vs 261 (1.40×).
   - SageAttention2's paper cites "SageAttention1 1.37× on A100".
5. **Compliance.** Q quantization is UNCLEAR (§6.5). The per-layer offline selection is calibration fitted to the model, so
   it would need to be dropped.
6. **[EST].** Not directly applicable (hd256).
7. **Cost.** N/A.

### 5.2 SageAttention2 / 2++ (ICML'25, arXiv 2411.10958; 2++ 2025) — VERIFIED paper + code

1. **Mechanism.**
   - INT4 (SageAttn2-4b) or INT8 (-8b) Q and K at **per-thread** granularity, matched to the mma output layout: query rows
     8k+i share a scale, keys 8k+2i and 8k+2i+1 share a scale.
   - Q smoothing: per-block mean subtracted, with a GEMV correction ΔS. K smoothing as in v1.
   - P̃ and V are quantized to **FP8 e4m3** (V per-channel) with two-level FP32 accumulation, because the FP8 mma accumulator
     is effectively FP22.
   - 2++ uses an FP16-accumulating FP8 mma.
   - **All FP8-PV parts require SM89+.** The paper's Table 9 marks SageAttention2 ✗ on A100.
   - On SM80 the current repo runs the "8+16" path (INT8 QK per-thread or per-warp, FP16/BF16 PV) from §5.1, with
     `pv_accum_dtype` ∈ {fp32, fp16, fp16+fp32} (`core.py:457-620`).
2. **Implementation.** As §5.1. INT4 QK exists only in the kernel template on SM80 (not exposed).
3. **Fit.**
   - INT4 QK would quadruple the QK MMA rate on A100. Per-thread INT4 needs Q+K smoothing to be usable: without smoothing,
     Llama3.1 LAMBADA drops to 72.6% and ppl rises to 11.7 (paper).
   - hd256 is unsupported.
   - SageAttention#408 (2026-11, OPEN) adds hd256 only to the Blackwell SageAttention3 path, "for the Qwen3.5/Qwen3-Next
     family".
4. **Results.**
   - LLM: Llama3.1-8B LongBench 49.40 → 49.59 (8b) / 48.79 (4b); GLM4-9B LongBench 49.78 → 49.60 (8b).
   - Kernel speed: RTX4090 up to ≈3× FA2; L20/H20/H100 figures. No A100 figures in the paper.
   - **The only long-context evidence is the LongBench average.** No per-sample worst case is reported, and no InfiniteBench
     summarization.
5. **Compliance.** UNCLEAR for Q in INT8/INT4. FP8 P is moot on SM80.
6. **[EST].** INT4-QK at hd256 SM80: QK^T time could drop to about 1/4. With the same smem/overhead model as §6.2,
   QK → 0.25: tile ≈ (232 + 256 + 64 + 32 KiB) smem → ≈1.2-1.3× kernel. Accuracy risk at d = 256 (error grows ~√d) is
   higher than INT8. **Not recommended.**
7. **Cost.** N/A.

### 5.3 INT-FlashAttention (arXiv 2409.16997, Peking U.) — VERIFIED paper + code

1. **Mechanism.**
   - A FlashAttention-2 (v2.5.7) CuTe fork.
   - "half-INT8": INT8 Q and K with **per-token** scales, FP16/BF16 V.
   - "full-INT8": additionally P×127 → INT8 and V per-tensor INT8.
2. **Implementation.**
   - `csrc/kernel_traits.h:28-52`: `MMA_Atom_Arch_Int8 = MMA_Atom<SM80_16x8x32_S32S8S8S32_TN>`, `TiledMma_Int8` with Tile
     `<16·kNWarps, 16, 32>`, int8 smem layouts, `SM75_U32x4_LDSM_N` for int8 ldmatrix.
   - `csrc/flash_fwd_kernel_half_qi8.h`:
     - `acc_s_int = partition_fragment_C(tiled_mma_Int8, …)` (`:332`);
     - `convert_type_tensor<float>` (`:353`);
     - `apply_rescale_mask` applies the per-row Q and per-column K scales together with the causal mask (`:354`);
     - then the **unchanged FA2 softmax/PV** (`:380-388`).
   - Only hdim128 is instantiated (`flash_fwd_hdim128_{bf16,fp16}_sm80_{half,full}_qi8.cu`). Non-paged, non-varlen API
     (`flash_fwd_launch_template.h:117-176`).
3. **Fit.** **The closest template for an SEG-FA2 INT8 variant.** SEG-FA2 already calls FA2's non-paged hd256 kernel. The
   int8 change is local to the QK^T GEMM, the Q/K smem layouts and the scale epilogue.
4. **Results.**
   - **RTX 4090**, not A100 (despite "Ampere" in the abstract): −31% at 1K, −72% at 8K, −73% at 16K inference time vs FA-FP16.
   - MRE half-INT8 0.78-0.93% (normal inputs). No end-to-end LLM evaluation.
5. **Compliance.** UNCLEAR (Q). Full-INT8 also quantizes P, which is further from exact.
6. **[EST].** §6.2.
7. **Cost.** Porting to hd256 + BF16 + varlen + LSE output: 1-2 weeks.

### 5.4 TurboAttention (arXiv 2412.08585, Microsoft/Georgia Tech, preprint) — paper read; **no code**

1. **Mechanism.**
   - FlashQ: INT8 symmetric per sub-block (64) Q, K, V and INT8 QK^T and PV (Triton). KV cache progressively quantized to
     4/2-bit with head-wise mixed precision.
   - SAS: e^−x as LUT(integer part) × cubic polynomial(fraction) in FP16, and **scores below a threshold (−6) are zeroed**
     (sparsity).
2. **Implementation.** Not released (UNVERIFIED beyond the paper).
3. **Fit.** Poor. INT8 P·V, approximate exp and score sparsification change the math in three places. The 2-bit KV conflicts
   with our accuracy floor. head_dim is not stated.
4. **Results.** **A100-80GB SXM**: up to 1.8× prefill attention and 1.7× decode vs FlashAttention FP16; 2.37× max
   throughput (batch 1-64, 1K context). Accuracy only on GSM8K/AQuA/BBH (8-shot CoT). **No long-context or summarization
   evaluation.**
5. **Compliance.** UNCLEAR for activation quantization. The SAS sparsity puts it in the approximate/sparse-attention row
   (UNCLEAR, off).
6. **[EST].** Not applicable.
7. **Cost.** Would need a rewrite.

### 5.5 2026 successor with hd256: mlx-serve#891 (merged 2026-10-18) — VERIFIED PR text (Metal, not CUDA)

1. **Mechanism.** SageAttention-1-style INT8 Q/K **inside an hd256 causal prefill kernel** for the "Qwen3.5/3.6/3.8 dense
   family":
   - Q int8 with one scale per 64 rows;
   - K int8 with one scale per 32 keys and the **per-head K mean removed**;
   - int32 accumulator → fp32 scores → fp32 online softmax;
   - **P and V stay half**.
   - One fused quantize pass each for Q and K; query widths <64 keep the old kernel.
2. **Implementation.** `kernels/nax_attention.metal` (`QT` template param), `nax_attention.zig` `attention256Int8`. Opt-in
   `MLX_SERVE_INT8_QK=1`. Follow-up idea: quantize K once at cache write.
3. **Fit.** Same structure as the proposed SEG-FA2-I8 and the same head_dim. It is the only hd256 data point found, but on
   Apple M5 Ultra, whose GPU has different smem/tensor balances from SM80.
4. **Results.**
   - Kernel 1.29-1.32× (8K-128K keys); end-to-end prefill +3.0% at 32K, +7.1% at 64K, +14.1% at 128K (27B, 4-bit weights).
   - Quality: NLL +0.001 nats on 23K tokens; teacher-forced top-1 agreement 98.2-98.3% flat to 114K.
   - **Greedy: 64/64, 48/64 (diverges at token 48), 64/64** on three long prompts.
   - The divergence result matters for us. Greedy 600-1200-token summaries will diverge from the BF16 reference in most
     requests, so per-request ROUGE ratios must be measured. A small NLL change does not guarantee them.
5. **Compliance (for us).** UNCLEAR (Q quantization).
6. **[EST].** §6.2.
7. **Cost.** N/A (reference only).

Also checked:
- SageAttention3 (arXiv 2505.11594): FP4 microscaling on Blackwell. N/A on SM80.
- vLLM v0.34 has INT8 *storage* (`int8_per_token_head`, `config/cache.py:44-66`), but only for TRITON_ATTN, and that path
  casts K to Q's dtype before `tl.dot` (`v1/attention/ops/triton_unified_attention.py:155-170,613-663`). So there is
  **no INT8 MMA in vLLM** (VERIFIED). FlashInfer 0.7.3 has no INT8-QK prefill either.

### 6. Could an INT8-QK^T + BF16-PV SEG-FA2 ("SEG-FA2-I8") give a real speedup at hd256 on SM80? [EST]

#### 6.1 Design

SEG-FA2 already dequantizes each 32K FP8 segment into BF16 scratch and then calls FA2 `run_mha_fwd_hdim256`
(128×64 tile, 8 warps, 1 CTA/SM; B §2, §7). SEG-FA2-I8 changes:
- Segment pass: FP8 e4m3 K → BF16 → subtract a per-(request, layer, KV head) smoothing vector μ → INT8 with **per-token
  scales**, all in one kernel. This writes 1 B/elem instead of 2 B, so K scratch halves: 32 MiB less at a 32K segment.
  V stays BF16 scratch.
- Q pass: BF16 → INT8 per-token (or per-16-row) scale, 12 KiB/token/layer of traffic: ≈0.1 s over the sample.
- Kernel: an INT-FlashAttention-style CuTe change to FA2's hd256 forward. `SM80_16x8x32_S32S8S8S32_TN` for S = QK^T, int32
  → fp32, then `S·sq_i·sk_j`, then the unchanged FA2 online softmax and BF16 PV, with LSE output for the segment merge.
- **Smoothing with segments stays exact.** Use one μ per (request, layer, head), fixed at the request's first chunk and
  stored (4×256 fp32 per layer). Every segment then sees the same row shift q·μ, and the LSE merge stays consistent. Add
  q·μ·scale back to the returned LSE wherever the LSE is consumed (K3 scoring).

#### 6.2 Smem and register budget, per CTA-tile 128 q × 64 kv, hd256, 8 warps, 16 rows/warp

| | BF16 FA2 (B §6.1) | INT8-QK + BF16-PV |
|---|---|---|
| cp.async writes (K + V) | 32 + 32 KiB | 16 + 32 KiB |
| Q re-reads from smem (Q not in registers at hd256) | 64 KiB | 32 KiB |
| K B-operand reads (8 warps × K tile) | 256 KiB | 128 KiB |
| V B-operand reads | 256 KiB | 256 KiB |
| **smem bytes per tile** | **640 KiB** | **464 KiB (0.725×)** |
| tensor-pipe clk (QK^T + PV) | 2048 + 2048 = 4096 | 1024 + 2048 = 3072 |
| smem-bound clk (128 B/clk/SM) | 5120 | 3712 |
| smem buffers (Q + K + V) | 64 + 32 + 32 = 128 KiB (FA2's own comment "128 x 64 (128KB smem)") | 32 + 16 + 32 = 80 KiB |

**Registers per thread:**

| item | count |
|---|---|
| O accumulator, fp32 | 16×256/32 = 128 |
| S, int32 then converted in place to fp32 | 32 |
| P, bf16, as the A operand for PV | 16 |
| transient Q/K/V fragments | ≈16-24 |
| softmax stats + scales | ≈8 |
| addressing | ≈20 |
| **total** | **≈225-235** |

INT8 does *not* free registers, because the int32 S needs as many registers as fp32. **The register file (64K regs/SM)
caps the kernel at 8 warps/SM in both designs.** 2 CTAs/SM would need ≈118K registers. So the smaller smem footprint
(80 KiB, which would fit 2 CTAs) buys no occupancy. Keeping Q in registers (int8: +32 regs) would remove the Q re-reads
but spills past 255. This register limit is the binding constraint at hd256.

**Time per tile.**
- B's central e = 0.55 for FA2 hd256 implies ≈7450 clk per tile, i.e. ≈2330 clk of non-overlapped softmax, MUFU exp and
  syncs beyond the 5120-clk smem bound.
- INT8 adds I2F conversion of 8192 S elements (≈512 clk on the conversion pipe, partly hidden) and the scale FMAs (≈128 clk).
- Estimates:
  - optimistic: 3712 + 2330 = 6040 clk → **1.23×**;
  - central (half the I2F exposed): ≈6450 clk → **1.15×**;
  - pessimistic (overhead does not shrink, I2F fully exposed, +3% quantization passes): ≈7000 clk → **1.06×**.
- At hd128, Sage reaches 1.47× on A100 because 32 rows/warp halve the B-operand traffic per MAC, and INT8 then shifts a
  larger share of the bound. hd256 has no such headroom.

#### 6.3 Effect on our workload [EST]

| | value |
|---|---|
| Attention time saved, sample | 68.4 s × (1 − 1/s): s = 1.06 / 1.15 / 1.23 → −3.9 / **−8.9** / −12.8 s |
| As % of 156.5 s prefill | −2.5% / **−5.7%** / −8.2% |
| QPS at saturation (f = 0.89) | ≈ +2% / **+5%** / +8% |
| Combined with L31-KVO | attention becomes 7/8 first, so the SEG-FA2-I8 gain shrinks by 12.5% (central −7.8 s) |
| Hard scenarios (200K+ books) | larger: attention > GEMM there. At 209K the central saving is −2.4 s of 33.7 s (−7.1%) |
| Memory | +32 MiB pool (K scratch halved) − per-request μ (8 layers × 4 KiB) |

#### 6.4 Integration cost and failure modes

- **Cost.**
  - Build a CuTe kernel from the FA2 hd256 forward plus the INT-FlashAttention int8 traits: 5-8 days.
  - Q/K quantize + smoothing kernels (Triton): 1-2 days.
  - SEG-FA2 wrapper changes: 1 day.
  - Error tests vs the fp32 reference, A/B, accuracy gates: 2-3 days.
  - **≈1.5-2 weeks.** Build time must stay inside the image (precompiled .so).
- **Main risks.**
  - (a) The A100 gain may land at the low end (≈1.06×). It can only be confirmed on an A100.
  - (b) Per-request ROUGE on greedy long summaries. mlx-serve saw greedy divergence at token 48 on one of three prompts.
    Double quantization (e4m3 → INT8) of K adds error on top of the FP8 KV error.
  - (c) Outlier heads at d = 256: no published hd256 accuracy data on CUDA.
  - (d) Compliance (§6.5).

#### 6.5 Compliance reading

- The rules allow KV quantization (row 5, ALLOWED*). Storing K as INT8 per token is covered.
- The **INT8 tensor-core speedup also requires quantizing Q**. Q is a query activation, neither weight nor KV.
- The rules are silent on activation quantization inside attention. It changes the attention math the way approximate or
  sparse prefill attention does (compliance matrix row 13b: UNCLEAR, disabled).
- My reading: **UNCLEAR**, and closer to row 13b than to row 5.
- What would be needed before any release:
  1. a written organizer answer to the question: "Is quantizing the attention *query* activation to INT8 (BF16 weights
     unchanged, KV quantization as allowed) permitted if the accuracy condition holds?";
  2. the user's decision;
  3. accuracy evidence under the internal gates: mean ROUGE ratio ≥0.98 and **min per-request ≥0.80** vs the BF16/BF16
     reference, on the sample plus held-out InfiniteBench books (`benchmarks/stress/loadgen.py` held-out set). Both FP8 KV
     and K3 must be on, because the errors compound.
- Without (1), do not build beyond a microbenchmark.

---

## Part 3 — Other exact prefill savings for this hybrid model (short)

### 7. Shared-prefix tail recompute (exact, ALLOWED) [EST]

- Hybrid prefix caching ("align" mode) keeps a GDN state only "at position i·block_size" or at a scheduler-step end
  (`config/cache.py:314-321`).
- S3 (`src/hermes/scheduler/prefix_defer.py:1-18`) stops the leader at the **block-floored** junction. Each follower
  therefore recomputes (L_shared mod 1088) ≈ 544 tokens on average at full context, plus its question.
- Each recomputed token costs dense 13.84 GFLOP plus attention 131072·L ≈ 14.4 GFLOP at 110K, i.e. ≈2× an average prefill
  token.
- Sample: 50 followers × 544 × ≈28 GFLOP ≈ **0.80 PFLOP of 27.2 PFLOP (≈3%)** → ≈ +2-3% QPS. More books with more requests
  per book scale this linearly.
- **Fix:**
  - (a) Split the leader's chunk at the *token-exact* junction and register a GDN checkpoint there. vLLM has a related
    `enable_mamba_shared_prefix_checkpoint`, but only for EAGLE (`config/cache.py:322-327`).
  - (b) Give the follower the leader's KV for the partial block by copying that one block (1088×16 KiB ≈ 17 MB; vLLM
    prefix caching shares only full blocks).
- Cost 4-7 days (KV manager plus mamba-state bookkeeping), medium-high risk. Verify first how S3's measured hit length
  compares to the true LCP on the sample.

### 8. Smaller items

- **Skip the LM head on steps that sample nothing used.** Steps where every request is mid-prefill still compute one
  throw-away logits row per request. The cost is the 2.03 GB LM-head weight read, ≈1.35 ms/step (C §1.4). Over a 110K book
  at 8K chunks that is ≈19 ms, **≈0.15%**. Exact, trivial, low value.
- **GDN chunk size** (`FLA_CHUNK_SIZE = 64`, C §1.3). Changing C trades intra-chunk O(C·d) against state passing O(d²/C)
  per token. It is mathematically exact but GDN is ≈8% of prefill (1.1 of 13.2 s). The fused FlashInfer SM80 kernel (C, rec. 2) is
  the better lever there. **≈0-1%.**
- **Prefill CUDA graphs:** ≈0 at ≥8K-token steps (C §4).
- **Overlapping GDN and attention kernels.** Within one step, layers are strictly sequential (layer i+1 needs layer i's
  output for all rows). The GDN and attention layers cannot overlap except across independent requests, which batching
  already covers, or via NanoFlow-style nano-batching (C §2: net +0.5-2%, ranked last). Overlapping the L31-KVO K/V path
  with layer 31's row work gains nothing measurable (it is ~0.2 ms).
- **Non-final chunks with L31-KVO.** For a request in the middle of its prefill, even its one row is dead. Skipping layer
  31's row entirely on such chunks saves ≈0.2 ms/step. Negligible; keep one row per request for simplicity
  (`FastPrefillHelper` asserts `num_logits > 0`).

---

## 9. Ranked top-3 recommendations

1. **Build L31-KVO behind `HERMES_L31KVO=1`. Exact, ALLOWED. ≈ −6.9% prefill time on the sample (−5.4% for 71K books,
   −7.9% for 209K), ≈ +5.5-6.5% QPS at saturation [EST]. 3-5 days.**
   - Hooks: H1 `get_kv_sharing_fast_prefill_eligible_layers`, H2 `FastPrefillHelper.prepare`, H3 `Qwen3_5Model.forward`,
     H4 shared FlashInfer workspace, H5 `kv_sharing_fast_prefill: true`.
   - Gate it on:
     - bit-level agreement of final-row logits within BF16 noise;
     - greedy-output agreement on the sample;
     - `gates.py` vs the BF16 reference;
     - a K3 re-probe if Option A (§4, pitfall 6) is used.
   - Disarm per step for any prompt-logprob request instead of letting vLLM reject it.
2. **Token-exact shared-prefix junction.** Exact, ALLOWED. ≈3% of sample FLOPs → +2-3% QPS. 4-7 days. Scales with
   requests per book in the private workload. First measure S3's actual follower recompute on the dev box (functional only).
3. **INT8-QK SEG-FA2-I8: ask the organizers now, build only on a yes.** +4-6% QPS central if allowed (1.06-1.23× attention
   kernel at hd256 [EST]). 1.5-2 weeks. Until the answer arrives, a hd256 int8-vs-bf16 **microbenchmark** on the 5080 is
   allowed as a functional test (not an A100 claim). Do not ship.

## 10. Could not verify

- **Any A100 number at hd256:** FA2 hd256 efficiency (B's e = 0.55 is itself [EST]); the INT8-QK kernel speedup (1.06-1.23×
  is an smem/register model); I2F/softmax overlap on SM80.
- Whether `OffloadingConnector.save_kv_layer` (host KV tier) relies on `attn_metadata.num_actual_tokens` (pitfall 8).
- The exact `fused_qk_rmsnorm_rope_gate` and rotary-op signatures for a K-only call with partial interleaved mRoPE. I did
  not read the kernel source.
- Whether `language_model_only` Qwen3.5 on the CUDA path passes 1-D or (3,N) positions at runtime (both are handled by the
  design).
- K3's builder patch behaviour when prefilling requests appear as q_len = 1 rows in the layer-31 group (pitfall 7).
- SGLang / TensorRT-LLM last-layer row pruning. Not searched in code. I know of none, but this is UNVERIFIED.
- TurboAttention's code and head_dim (not released). INT-FlashAttention on A100 (paper measured RTX 4090 only).
- mlx-serve#891's ROUGE-type long-summary accuracy (only NLL/top-1/greedy-prefix agreement reported). Its numbers are Apple
  M5, not SM80.
- S3's real follower recompute length on the sample (§7 assumes uniform 0-1087 tail + question).
- SwiftKV paper text beyond ~100K characters. The vLLM-file claims for SwiftKV come from the ArcticInference repo, not from
  the paper.

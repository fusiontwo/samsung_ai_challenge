# E. Prefill-dominant, long-context serving and memory under a hard cap: implementation-level deep dive

Cluster E of the HERMES QPS deep dive, compiled 2026-12-05. Scope: PrefillOnly, Medha, activation memory vs. prefill
chunk size in vLLM v0.34 for Qwen3.5-9B on SM80, KV-capacity techniques (lossless and lossy), a short engine check
(SGLang / TensorRT-LLM / LMDeploy), and a design for the hardest plausible private scenario.

**Labels.** VERIFIED = I read it in the paper or the code. UNVERIFIED = not confirmed. [SRC] = local source read, cited
as `path:line` under the vLLM v0.34.0 tree `/tmp/claude-1000/s/294420420801/scratchpad/src/vllm` (paths below are
relative to that package root). [EST] = my estimate, formula given. [SIM] = output of the project's saturation model
`benchmarks/sim/hard_sim.py` (A100 constants are estimates; use it for relative comparisons only, never as A100
results). No number here was measured on an A100.

**Note on file paths.** The brief refers to `vllm/v1/worker/gpu_model_runner.py`. In v0.34 that file no longer exists.
The GPU runner is `v1/worker/gpu/model_runner.py`, and memory sizing goes through the extensible KV cache
(`v1/worker/extensible_kv_cache.py`, `v1/worker/gpu/warmup.py`). [SRC]

---

## 0. Summary

1. **Above ~4K tokens, prefill chunk size is limited by memory, not compute.** The engine has three transients that grow
   with `max_num_batched_tokens`, and the KV cache has to give up that space:
   - activations, peaking in the GDN layer on SM80's Triton/FLA path at about **124 KiB/token** [EST from SRC];
   - FlashInfer's prefill workspace, `max(394 MiB, T·16·256·16 B)` = 64 KiB/token above 6.3K [SRC];
   - allocator slack (dev measurement: 1.41 GiB reserved vs. 0.75 GiB allocated at 8K).

   The total held back is ~1.5–2.3 GiB at 8K, 2.9–4.7 GiB at 16K and 5.9–9.3 GiB at 32K [EST]. **32K chunks cannot fit a
   262K context under the cap.**

   Bigger chunks buy almost nothing. GEMMs on A100 are compute-bound from M ≈ 200 tokens. Medha's analysis also shows
   chunked attention is compute-bound at any c ≥ ~40–2K tokens. [SIM] predicts **max chunk 4096 > 8192 > 16384**
   (+0–5% and −6 to −13% QPS relative to 8192).
2. **PrefillOnly's "hybrid prefilling" (chunk the non-attention ops, run attention unchunked) does not transfer.**
   Unchunked attention over 262K tokens needs several GiB of q/k/v and output, which does not fit. Chunking only the MLP
   saves nothing on this model, because the GDN layer, not the MLP, holds the activation peak (124 vs. 88 KiB/token)
   [EST from SRC]. The transferable part, sub-chunking inside a step, saves ~0.3 GiB at 8K. Lowering the chunk to
   4352 saves more at zero cost.
3. **GPU KV capacity buys QPS at saturation, but mostly not through recompute.** With S3 deferral, EDF ordering and the
   host tier, recompute is already ≤ 2% of prefill in every simulated scenario. Capacity matters through **summary-decode
   stalls**:
   - Each book's 1200-token summary pins the book's full KV for ~900 decode steps.
   - When the next book does not fit, the GPU runs decode-only steps. These take **20–30% of the makespan** at a
     395–474K-token pool [SIM].
   - Pool 474K → 700K: +6–9% QPS. Infinite memory (1M pool): +8–12% [SIM].
   - Lossless realistic gains (+1–2 GiB) are ≈ +2–6%.
4. **Lossy post-prefill KV compression for the decode phase (SnapKV-style) removes most of that stall:** +14–31% QPS
   [SIM, upper bound]. But it compresses exactly the requests where it is least accurate (long summaries).
   - SnapKV's own LongBench GovReport results lose 4.7–9.4% at a 4096 budget on ~13K inputs, and 21–29% at 1024
     [VERIFIED, paper Table 1].
   - Our inputs are 10–20× longer.
   - Compliance: ALLOWED (KV eviction) only if the per-request ≥ 60% and mean ≥ 95% ROUGE gates pass. High risk.
5. **No alternative engine is documented as faster on SM80 for Qwen3.5 long prefill.** SGLang and vLLM both use
   Triton/FLA GDN on SM80. FlashInfer GDN prefill is SM90/SM100(+SM120 in vLLM) only. TensorRT-LLM's Qwen3.5 guide
   targets Blackwell. LMDeploy TurboMind lists Qwen3.5 BF16 + INT8 KV and has a pre-SM90 GDN kernel; it is untested
   by anyone for our case. [VERIFIED docs/source; speed UNVERIFIED]

---

## 1. PrefillOnly (SOSP 2025)

**(1) Bibliography.**
- K. Du et al. (incl. J. Jiang, I. Stoica), "PrefillOnly: An Inference Engine for Prefill-only Workloads in Large
  Language Model Applications", arXiv 2505.07203 (v1, 12 May 2025), SOSP 2025, DOI 10.1145/3731569.3764834.
  https://arxiv.org/abs/2505.07203 [VERIFIED]
- **Code: not public.**
  - No repository is linked from arXiv or the author page (https://5ujinkang.github.io/PrefillOnly/). [VERIFIED]
  - The only GitHub hit, `86MaxCao/nano-vllm-prefillonly` (commit 850d343, 2026-09-21), is an unrelated nano-vllm
    fork for single-pass discriminative tasks. It does not implement hybrid prefilling. [VERIFIED by reading its README
    and grepping its source]
- The paper states it was built on vLLM with "4.6k lines of Python", vLLM version not given. [VERIFIED]

**(2) Mechanism.** The paper covers prefill-only requests (exactly one output token, constrained to an allowed list such
as Yes/No).
- **Hybrid prefilling.**
  - Non-attention layers (QKV/O projections, MLP, norms: "all linear layers, so each chunk can be computed
    independently") run chunk by chunk.
  - Attention runs over the whole sequence in one call.
  - Consecutive linear ops are grouped into one "virtual layer" that is executed chunk-wise. Output tensors are
    preallocated from graph shape information, and inputs are reused in place when shapes match.
  - Because the request never decodes, only one layer's KV needs to be live. The rest is discarded or, per the
    discussion, could be offloaded.
- **Suffix KV discarding.** Prefix KV that fits stays on the GPU for reuse. The suffix KV that does not fit is dropped,
  reusing vLLM's sliding-window abstractions.
- **JCT-aware scheduling.**
  - One request per step, no batching. Pick the lowest `score = JCT(n_input, n_cached) − λ·T_queue`.
  - JCT proxy = cache-miss tokens (`n_input − n_cached`). Pearson 0.987 with measured JCT on A100 / Qwen-32B-FP8.
  - Scores are recomputed for all waiting requests before every decision, so requests whose prefix just landed in the
    cache move up. Default λ = 500. [VERIFIED, paper §§4–5; Algorithm 1 line 11 has a jct/score typo]

**(3) Implementation.**
- Hybrid prefilling is "implemented via torch.compile", a graph transformation that does not touch model code.
- The paper gives no chunk size and no kernel-level detail (no custom CUDA). No CUDA-graph discussion. [VERIFIED; no code
  to cite]

**(4) Fit on SM80 / vLLM v0.34 / our hybrid model.**
- *Unchunked attention is infeasible for us.* One 262K-token full-attention layer with unchunked q (+gate), k, v and
  output in BF16 needs 262,144 × (16 + 2 + 2 + 8) KiB ≈ 7 GiB of transient [EST]. That alone is more than the whole
  KV pool.
- PrefillOnly's own A100-40GB maximum input length with this technique was 87K tokens (Qwen-32B-FP8, Table 2). So the
  "attention unchunked" half does not apply. We must keep chunked prefill with paged attention over the cached prefix.
- *Chunking the linear ops within a chunk-prefill step* is portable. The hook points in v0.34:
  - MLP: `Qwen2MoeMLP.forward` (`model_executor/models/qwen2_moe.py:77,116-124`), used by Qwen3.5 through
    `model_executor/models/qwen3_5.py:77,176`.
  - GDN: the opaque custom op `torch.ops.vllm.qwen_gdn_attention_core`
    (`model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1387`). It calls FLA `chunk_gated_delta_rule`
    (`…/qwen_gdn_linear_attn.py:2058-2072` → `third_party/flash_linear_attention/ops/chunk.py:23-86`).
  - A Python loop over sub-chunks inside a Dynamo-traced region makes the chunk count a symbolic-shape guard. It is
    safer as a custom op with preallocated output, the pattern vLLM already uses for GDN. [SRC]
- *But on this model, the MLP is not the activation peak.* The GDN layer is: §3, ~124 vs. ~88 KiB/token.
  MLP-only chunking therefore lowers nothing. Sub-chunking the FLA core (chained `initial_state`) cuts the GDN peak
  to ~91 KiB/token. After that the MLP becomes the next bound. Both together reach ~40–60 KiB/token [EST].
- *Suffix KV discarding does not apply.* Every request decodes (128–1200 tokens) and needs its KV, and book prefixes
  are reused by 5 other requests.
- *JCT scheduling applies unchanged to non-zero outputs.* Add the decode term: `JCT ≈ miss_tokens·t_tok +
  max_tokens·d_i` (max_tokens is known: 128 vs. 1200). Cache-miss ordering with aging is what our EDF/S3 already
  approximates (`hard_sim` policy `edf` + `defer`).

**(5) Reported results (what they show / do not show).** [VERIFIED]
- 1.4–4.0× QPS at equal or better mean/P99 latency vs. vLLM PagedAttention, chunked prefill (Sarathi), TP and PP.
- Hardware: 2×L4, 2×A100-40GB-PCIe (DeepSeek-R1-Distill-Qwen-32B-FP8), 2×H100. Workloads: post recommendation
  (11–17K-token profiles) and credit verification (40–60K tokens).
- Maximum input length on A100: chunked prefill 17K, PrefillOnly 87K.
- Chunked prefill costs "14%" throughput at 20K tokens with chunk 512.
- *Not shown:* any request that decodes; any context > ~130K; any hybrid/linear-attention model; any comparison with
  SGLang; absolute throughput numbers in the text.

**(6) Accuracy.** Exact for the hybrid-prefill part. Same math, only the op-level batch split changes; GEMM results can
differ in the last bits because of different M-tiling. Suffix discarding changes nothing for a single-token output.
[VERIFIED by construction]

**(7) Compliance.** Sub-chunked linear ops and JCT scheduling: ALLOWED (scheduler / memory manager, exact). Suffix KV
discarding: N/A for us.

**(8) Effect on our saturated QPS [EST].**
- Memory only. At an 8192 chunk, GDN-core sub-chunking frees ~(124−91)·8192 KiB ≈ 0.26 GiB, plus the same share of
  allocator slack. GDN + MLP + projection sub-chunking frees ~0.5–0.65 GiB.
- That is +17–43K FP8 KV tokens (16 KiB/token). [SIM] the pool-size slope near 474K is ~+0.6–1.0% QPS per 10K tokens
  (474K→540K: +0–5%), so **≈ +1–3% QPS**.
- Simply lowering the max chunk to 4352 gives a similar or larger gain with no code (§3). Throughput per FLOP is
  unchanged.
- The scheduling idea is worth +0% in makespan at saturation (work-conserving). It matters for TTFT validity of warm
  requests (cluster A's topic).

**(9) Integration cost.** MLP sub-chunk custom op: 1–2 days, low risk. GDN-core sub-chunking for single-sequence prefill:
2–3 days. Multi-sequence (`cu_seqlens`) batches: +2 days, medium risk (state chaining per sequence). Value is low because
the chunk-size knob gets the same memory back.

---

## 2. Medha ("No Request Left Behind", Sarathi lineage)

**(1) Bibliography.**
- A. Agrawal et al. (Microsoft Research), "No Request Left Behind: Tackling Heterogeneity in Long-Context LLM
  Inference with Medha", arXiv 2409.17264, v5 26 Nov 2025 (earlier titles: "Medha: Efficiently Serving
  Multi-Million Context Length LLM Inference Requests Without Approximations").
  https://arxiv.org/abs/2409.17264 [VERIFIED]
- **Code: not public.**
  - No link in the paper. GitHub search finds nothing.
  - The paper says it "extends the Sarathi-Serve framework" (public: github.com/microsoft/sarathi-serve), with ZeroMQ
    instead of Ray and the critical path in C++ via PyBind.
  - The `project-etalon/etalon` repo is the lineage's evaluation harness, not Medha. [VERIFIED]

**(2) Mechanism.**
- **Adaptive chunking.** Appendix A.2, Algorithm 2:
  - `t_budget = t_target·(1−ρ) − t_current`, where `t_target` comes from the decode TBT SLO (20 ms in the example) and
    ρ is the share yielded to other work.
  - Binary-search the largest prefill chunk whose predicted time fits. Runtime is predicted with the Vidur simulator,
    < 5% error.
  - Effect: large chunks early (MLP-dominated, GEMM needs big M) and smaller chunks late (attention-dominated; small
    chunks cost little because chunked attention stays compute-bound). [VERIFIED]
- **LARS (Length-Aware Relative Slack).**
  - Slack `s_i = a_i + d_i − t − w_i(t)` and relative slack `ρ_i = s_i / w_i^total`.
  - Short requests preempt a long prefill at chunk granularity when their relative slack falls below the long one's.
  - A long prefill yields a share of the budget proportional to its slack, capped at `ρ_max` (example 0.4).
  - At most one long prefill per batch. Multi-prefill batching packs short prefills next to it (up to 1.8× lower
    median latency vs. plain LARS). [VERIFIED; the exact ordering rule is inferred from text]
- **"Space-sharing"** is not SM partitioning or CUDA streams. It is the time budget a long prefill yields inside a mixed
  batch. [VERIFIED: the paper describes no stream/SM mechanism]
- **Multi-GPU parts:** SPP (sequence pipeline parallelism, 1.64× lower latency than context parallelism at 1M) and KVP
  (KV parallelism, ~40% lower TPOT at 10M with degree 2). N/A, one GPU. [VERIFIED]
- **§3.1, the "KV read amplification" myth.**
  - Chunked-attention arithmetic intensity ≈ `c·h_q/h_kv`, independent of context length.
  - ~40-token chunks saturate an H100 (Llama-3-70B, GQA 8). At 1M context, 32-token chunks cost ~11% more than
    2048-token chunks (8×H100).
  - "The MLP component has a significantly lower arithmetic intensity than attention", so it is the chunk-sensitive
    part. [VERIFIED]

**(3) Implementation.** No code. Kernels named: FlashInfer, chosen because it parallelises over both query and KV,
plus FlashAttention-2. [VERIFIED]

**(4) Fit on SM80 / vLLM v0.34 / our model.**
- Medha's main evaluation hardware was A100 (Llama-3-8B on 2×DGX-A100). [VERIFIED]
- For us (GQA 4, head_dim 256), chunked attention intensity ≈ 4c FLOP per KV byte-pair. A100's ridge point is
  312e12 / 1.555e12 ≈ 200 FLOP/B, so c ≳ 100 tokens is compute-bound on BF16 KV. With FP8 KV (half the bytes) the
  threshold halves [EST].
- Our GEMMs: weight-read vs. FLOPs crossover at M ≈ 200 tokens (2·M FLOP per 2-byte weight). At M ≥ 1K the A100 GEMMs
  are well into the compute-bound regime [EST].
- The single-GPU parts already exist in HERMES v2. **S6** is Medha's Algorithm 2 with two differences:
  - the budget is the per-request mean-TPOT credit instead of a fixed TBT;
  - an online ridge regression replaces Vidur, so it self-calibrates without an A100.
- EDF + S3 cover LARS's purpose.
- Medha's "long prefill yields at most ρ_max" is a useful extra rule for TTFT of short requests behind a 262K prefill,
  but not a throughput lever.
- Hook points used by S6: `v1/core/sched/scheduler.py` token budget (`max_num_scheduled_tokens`) and
  `_mamba_block_aligned_split` (`v1/core/sched/scheduler.py:563-660`). [SRC]
- Survives GDN + prefix caching? Yes: chunking is orthogonal to the GDN recurrence, and state is carried across chunks.
  One SM80-specific detail matters here (§3.5).

**(5) Results.** [VERIFIED]
- 30× lower median TTFT than LoongServe at 0.75 QPS; ~5× capacity at 1.25 QPS; abstract: 5.7× throughput, 174× lower
  P99.
- Requests 128K–1M on 16×A100-80GB / 128×H100. Medha-SWE prefill P50 393K, P90 839K.
- *Not shown:* single-GPU operation, memory-capped serving, hybrid models, anything about activation memory.

**(6) Accuracy.** Exact.

**(7) Compliance.** ALLOWED (scheduler).

**(8) Effect [EST].**
- Adaptive chunking: already in S6, no additional gain.
- The §3.1 analysis is the theoretical basis for *lowering* our max chunk (§3): going from 8K to 4K costs
  ≈ t0/(t_step) ≈ 8 ms / 370 ms ≈ +1% step overhead and nothing in attention efficiency. [SIM] shows the memory gain
  outweighs that.

**(9) Integration.** Nothing new to build beyond the chunk-cap change and an optional `ρ_max` rule in S6 (0.5 day).

---

## 3. What limits the prefill chunk under 24 GiB in vLLM v0.34 for Qwen3.5-9B on SM80

### 3.1 How v0.34 sizes the KV cache [SRC]
1. **The profile run skips attention and the GDN core.**
   - `GPUModelRunner.profile_run` (`v1/worker/gpu/model_runner.py:1070-1101`) calls
     `_dummy_run(self.max_num_tokens, skip_attn=True, is_profile=True)` (:1086-1091), with
     `max_num_tokens = max_num_batched_tokens` (:239).
   - With `skip_attn`, no attention metadata is built (:1967-1972, :2019). Mamba groups are also dropped from the
     profile metadata (:2026-2033).
   - The GDN layer then sees `attn_metadata is None` and only runs `_warmup_prefill_kernels` on a **64-token dummy**
     (`model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:1790-1792`, 1517-1657).
   - So the classic profile peak measures the linear layers and the sampler only. GDN-core and attention transients at
     the full chunk are invisible to it.
2. **The extensible KV cache measures the real peak after the profile.**
   - It is enabled by default on CUDA unless `kv_cache_memory_bytes` is set (`config/cache.py:395-400`).
   - `run_kv_cache_sizing_warmup` (`v1/worker/gpu/warmup.py:483-545`) runs a full-budget mixed prefill+decode step:
     "Profiling skipped attention; measure it on the largest possible step" (:493).
   - It records both the allocated transient peak and the growth of torch's reservation (fragmentation)
     (`_measure_sizing_step`, :453-480).
   - `measure_kv_cache_bytes` (`v1/worker/extensible_kv_cache.py:592-620`) then gives KV
     `min(requested − non_kv_used, headroom − margin) − max(transient_peak, torch_reserve_growth)`, with a margin floor
     of 1 GiB (:64-74) and 0.5 GiB kept for non-torch allocations (:71).
   - With our `gpu_memory_utilization` cap, the `requested` term binds. **Every byte of chunk-dependent transient
     comes out of the KV pool, one for one.**
3. **The FlashInfer workspace grows with the chunk.** `_get_workspace_buffer` (`v1/attention/backends/flashinfer.py:1282-1305`)
   allocates `max(VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE = 394 MiB (envs.py:234), max_num_batched_tokens · num_qo_heads ·
   head_dim · 16 B)` (:105-106). For us that is 16·256·16 = **64 KiB per budget token**: 512 MiB at 8K, 1 GiB at 16K,
   2 GiB at 32K. It is allocated once and held. It is independent of context length (the code comment says the temp
   buffers "scale with the prefill chunk … NOT context length").
4. **On SM80 the GDN prefill backend is Triton/FLA.** FlashInfer GDN is enabled only for SM90, SM10x and SM12x
   (`qwen_gdn_linear_attn.py:187-350`, decision at ~318-348).
   - **Our dev measurement (RTX 5080 = SM120) therefore used FlashInfer GDN, not the A100 path.** Its 0.75 GiB
     allocated / 1.41 GiB reserved at 8K (`docs/model_analysis.md` §2) is not the A100 number.
   - The SM80 path can be reproduced on the dev GPU with `--additional-config '{"gdn_prefill_backend":"triton"}'`
     (read at `qwen_gdn_linear_attn.py:223-229`).
5. **Logits are not chunk-dependent.** Only sampled rows (`logits_indices`, one per request) reach `compute_logits`
   (`model_runner.py:1035`). The dummy sampler run uses min(num_tokens, max_num_reqs) = 64 rows × 248,320 × fp32 ≈
   61 MiB per logits tensor, run twice (default and warmup-params passes, :1039-1066). [SRC; size EST]

### 3.2 Per-token transient of one GDN layer on the FLA path (BF16 activations, H_v = 32, K = V = 128, BT = 64)
FLA allocations [SRC]:
- `g` cumsum fp32: `cumsum.py:153/191`
- `A` = `[T, H, 64]` fp32: `chunk_scaled_dot_kkt.py:156`
- `Ai` = same shape in BF16: `solve_tril.py:495`
- `w`, `u` = `[T, H, K/V]`: `wy_fast.py:118-119`
- `h` = `[NT, H, V, K]` in BF16 = one 128×128 state per head per 64 tokens: `chunk_delta_h.py:313`
- `v_new`: `chunk_delta_h.py:318`
- `o` is written into `core_attn_out`: `chunk_o.py:159-165`; the GDN layer preallocates it at `qwen_gdn_linear_attn.py:1377`.

| Live tensor at the peak (inside `chunk_fwd_o`) | KiB / token |
|---|---|
| residual stream (hidden + residual) | 16 |
| `mixed_qkvz` (in_proj output; kept alive because `z` is a view, `:1366`) | 24 |
| conv1d output (`causal_conv1d_fn`, new tensor) | 16 |
| q, k, v after `fused_post_conv_prep` (+g, β fp32) | 16.3 |
| `core_attn_out` | 8 |
| FLA: Ai 4 + w 8 + u 8 + h 16 + v_new 8 + g 0.1 | 44 |
| **GDN layer peak** | **≈ 124** [EST] |
| MLP peak (residual 16 + gate_up 48 + SiLU·mul 24) | ≈ 88 [EST] |
| gated full-attention layer (qkv+gate 20, rope/norm copies ~10, out 8, gate·out 8, residual 16) | ≈ 62 [EST] |

`A` (fp32, 8 KiB) and `Ai` coexist only inside `solve_tril` (12 KiB), which is lower than the `chunk_fwd_o` peak.
Activations are freed layer by layer, so the forward peak is the maximum over layers (the GDN layer), not the sum.

### 3.3 What a chunk costs in KV capacity [EST]
- Activations: 124 KiB × T.
- Fragmentation factor 1.0–1.9×. The upper bound is the dev ratio 1.41/0.75. The A100/FLA ratio is unknown.
- FlashInfer workspace: max(394 MiB, 64 KiB × T).
- 1 GiB = 65,536 FP8 KV tokens (16 KiB/token).

| max_num_batched_tokens | activations alloc. | + fragmentation | FI workspace | total withheld | FP8 KV tokens vs. 8192 |
|---|---|---|---|---|---|
| 4352 (4 × 1088) | 0.51 GiB | 0.51–0.97 | 0.385 | **0.90–1.35 GiB** | **+37K to +63K** |
| 8192 (v1.0.2) | 0.97 | 0.97–1.82 | 0.50 | 1.47–2.32 | 0 |
| 16384 | 1.94 | 1.94–3.65 | 1.00 | 2.94–4.65 | −96K to −153K |
| 32768 | 3.88 | 3.88–7.30 | 2.00 | 5.9–9.3 | −290K to −459K |

The budget left for KV plus transients is ≈ 22.8 GiB (24 − 1.2 margin) − 14.79 (weights, embedding on host) − ~0.5
(CUDA context / non-torch) − 0.12 (graphs) ≈ **7.4 GiB** [EST]. At 32K that leaves 1.5 to −1.9 GiB for KV, so **one
262K context (4 GiB FP8) does not fit**. At 16K, 2.75–4.5 GiB is left: one 262K context at best, never two.

### 3.4 Does a bigger chunk buy throughput? No [EST + SIM]
- Linear layers: M ≥ ~200 tokens is compute-bound on A100 (§2.4).
- Attention: compute-bound at any c ≥ ~100 (Medha §3.1). The causal FLOP total is identical for any chunking (each
  query attends to all earlier keys).
- The remaining per-step cost is the fixed overhead t0 (~8 ms in our model):
  - 2.2% of a 4352-token step (≈ 4352 × 85 µs ≈ 0.37 s);
  - 1.1% at 8192;
  - 0.5% at 16K.
- At saturation the S6 TPOT guard caps chunks far below 4K whenever a decode is active. [SIM]: 15–30% of the time is
  spent in steps with < 1024 prefill tokens. So the max chunk only matters in decode-free stretches.

[SIM] chunk sweep: v2 policy, host tier on, KV pool adjusted for the transient using the allocated-only column (the
optimistic case for large chunks).

| scenario | 2048 | 4096 | **8192** | 16384 | 32768 |
|---|---|---|---|---|---|
| sample-burst (60 req) | 0.2713 | 0.2688 | 0.2650 | 0.2429 | infeasible |
| dist20-burst (120 req, 20 books) | 0.2275 | 0.2258 | 0.2210 | 0.2071 | infeasible |
| long10-burst (books ≥ 180K) | 0.1321 | 0.1322 | 0.1322 | 0.1146 | infeasible |
| long15-burst-interleaved (≥ 200K) | 0.1214 | 0.1214 | 0.1156 | 0.1062 | infeasible |
| dist20 Poisson 1.0/s interleaved | 0.2225 | 0.2209 | 0.2135 | 0.2002 | infeasible |

Read this as: **4096 is +0–5% over 8192, and 16384 is −6 to −13%** [SIM]. The model has no GEMM-efficiency loss below
8K beyond t0, so 2048 is optimistic. 4352 is the safe choice.

### 3.5 An SM80-specific chunk detail: block-aligned splitting [SRC]
- With `mamba_cache_mode="align"`, in-kernel GDN checkpoint export exists only for the FlashInfer GDN backend
  (`qwen_gdn_linear_attn.py:851-860`).
- On SM80 (Triton), `_mamba_block_aligned_split` therefore floors every non-final prefill chunk to a block boundary:
  `aligned_end = end // block_size * block_size` (`v1/core/sched/scheduler.py:634`), with block = 1088 tokens for FP8 KV.
- The per-step budget is shared with decode tokens. With `max_num_batched_tokens = 8192` and d decodes, a lone prefill
  gets ⌊(8192−d)/1088⌋·1088 = **7616** tokens (−7%). A 4096 budget with 3 decodes gives only 3264 (−20%).
- Fix: set the budget to `k·1088 + max_expected_decodes` (e.g. 4352 + 64 = 4416, or 8704 + 64). S6 should round its
  allowance down to whole blocks itself, so it does not plan tokens the scheduler will drop.
- Throughput effect ≈ 0 (fewer tokens per step, same cost per token), but it removes a TPOT-model error source.
- Not visible on the dev box, which runs FlashInfer GDN with in-kernel checkpoints.

### 3.6 Techniques that cut the transient, ranked for us
| Technique | Saves at 8K [EST] | Exact? | Cost | Verdict |
|---|---|---|---|---|
| Lower max chunk to 4352 (+decodes) | 0.6–1.0 GiB (act + slack + workspace 512→394 MiB) | yes | config | **do it** |
| Set `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE` explicitly | 0 at ≤ 6.3K (floor binds); the floor itself is fixed | yes | env | only if FI errors |
| GDN-core sub-chunking (chained `initial_state`) | ~0.26 GiB + slack share | yes (fp32 state carried; same 64-token FLA chunks) | 2–4 days | low value after 4352 |
| MLP sub-chunking (PrefillOnly-style) | 0 while GDN is the peak; ~0.2 GiB after GDN fix | yes | 1–2 days | only together with the above |
| Fragmentation control (fixed activation arena; or `expandable_segments` + `enable_cumem_allocator`) | up to the measured slack (0.66 GiB on dev) | yes | 1–3 days | `expandable_segments:True` is **rejected with any KV connector unless `enable_cumem_allocator`** (`config/vllm.py:1227-1260`), and our host tier is a connector. Risky; measure first |
| In-place SiLU·mul into the gate half | ~24 KiB/token × T only if MLP is the peak | yes | 1 day | no (GDN-bound) |

---

## 4. Does more GPU KV capacity buy QPS at saturation?

### 4.1 Two mechanisms, quantified
**(a) Recompute after eviction.** Cost of re-prefilling a lost book prefix of length L [EST, model constants]:
`t_pf(L) ≈ L·(13.8e9/F_gemm + 10 µs) + 131072·L²/(2·F_attn)`, with F_gemm = 0.7·312 T and F_attn = 0.5·312 T.
- L = 150K: 10.9 s linear + 9.5 s attention ≈ **20 s**, i.e. +100% of that book's prefill.
- Restoring the same prefix from the host tier: 150K × 16 KiB / 22 GB/s ≈ **0.11 s** (plus GDN checkpoint pages,
  49 MiB each).
- With S3 deferral + EDF + host tier, [SIM] recompute is ≤ 0.05M tokens (≤ 2% of prefill) in every scenario below,
  at every pool size.
- Without the host tier, recompute appears only under interleaved Poisson arrival (dist20, 1 req/s): +0.15–0.51M
  tokens (+5–18% prefill), **−2% to −7% QPS**. The host tier removes it.
- **Conclusion: with the host tier, recompute is solved. Extra GPU capacity is not needed for it.**

**(b) Summary-decode stall (the real capacity effect).**
- A book's summary (≤ 1200 tokens; 900 in the model) decodes for ~900 steps, each capped by the TPOT guard. The book's
  full KV stays pinned that whole time.
- If the next waiting book's full KV does not fit next to it, the engine has no admissible prefill and runs
  decode-only steps (~13–18 ms each for one to a few tokens).
- [SIM] these steps take **20–30% of the makespan** at a 395–474K pool, 10–11% at 700K and 4% when decodes need little
  KV (compression, below).
- Capacity reduces the stall by letting several books' summaries decode concurrently (one weight read serves all) and by
  letting the next book prefill alongside.

### 4.2 [SIM] pool-size sweep (v2 policy: EDF + S3 + S6 κ = 4.5, chunk 8192). QPS with host tier / without
| scenario | 330K | 395K | **474K** | 540K | 700K | 1M |
|---|---|---|---|---|---|---|
| sample-burst | 0.2395 | 0.2501 | 0.2650 | 0.2734 | 0.2835 | 0.2861 |
| dist20-burst | 0.1963 | 0.2081 | 0.2210 | 0.2278 | 0.2394 | 0.2450 |
| dist20-burst-interleaved | 0.2003 | 0.2081 | 0.2196 | 0.2273 | 0.2387 | 0.2442 |
| long10-burst (≥ 180K) | 0.1144 | 0.1171 | 0.1322 | 0.1322 | 0.1406 | 0.1422 |
| long15-burst-interleaved (≥ 200K) | 0.1060 | 0.1060 | 0.1156 | 0.1215 | 0.1261 | 0.1298 |
| dist20 Poisson 1/s interleaved, host | 0.1930 | 0.2011 | 0.2135 | 0.2228 | 0.2318 | 0.2370 |
| same, **no host tier** | 0.1788 | 0.1870 | 0.2047 | 0.2152 | 0.2272 | 0.2278 |
| long15 Poisson 1/s interleaved (≥ 180K), host / no host | – | 0.1162 / 0.1108 | 0.1259 / 0.1259 | – | 0.1364 / 0.1364 | – |

BF16 KV (237K pool) is **infeasible** for every scenario with books > ~230K. FP8 KV is a prerequisite, not an option.

Elasticities [SIM]:
- 395K→474K (+1.2 GiB): +6% to +13%.
- 474K→540K (+1 GiB): +0% to +5%.
- 474K→700K (+3.5 GiB): +6% to +9%.
- 474K→1M (infinite memory): +8% to +12%.

**The lossless ceiling of any capacity trick is ≈ +10%. Realistic lossless reclaim (0.5–1.5 GiB) is ≈ +2–6%.**

**Progressive admission ("pause, don't preempt").** I also prototyped this in the model:
- A new book's prefill may start into partially free memory and pauses when its grant runs out; the grant refills as
  decodes finish. One partial request at a time, admitted only if it fits once all current decodes finish.
- Result: +1% to +3% where it ran, but it deadlocked or added recompute in several configurations (interaction with S3
  ownership).
- Inconclusive. It needs a proper design (banker's-style reservation) before any claim.
- Stock vLLM preempts instead (`v1/core/sched/scheduler.py:946-990`: `running[-1]` or lowest priority). With prefix
  caching + host tier, the preempted request's computed full blocks may survive as cache hits.
  UNVERIFIED for GDN checkpoints of a partially prefilled request.

### 4.3 Lossy option: post-prefill KV compression for decode (SnapKV-style)
**(1) Bibliography.** Y. Li et al., "SnapKV: LLM Knows What You are Looking for Before Generation", arXiv 2404.14469
(v2 Jun 2024), NeurIPS 2024. https://arxiv.org/abs/2404.14469 [VERIFIED].
Code: not linked on arXiv. A public repo `FasterDecoding/SnapKV` is commonly cited; UNVERIFIED, not read.

**(2) Mechanism.** [VERIFIED, paper §4.1 listing]
- Take the attention weights of the last `window_size` prompt queries (the "observation window", 32 on LongBench, 64
  on Command-R) over all prefix keys.
- Sum over the window, max-pool 1-D (kernel 7, or 13 on Command-R) to keep clusters.
- Per head, keep the top `max_capacity_prompt − window` prefix positions plus the window.
- Decode then attends only to the kept KV. It is a one-shot, post-prefill eviction. Prefill itself is unchanged
  (exact TTFT).

**(3)/(4) Implementation in vLLM v0.34 and our model [SRC + EST].**
- vLLM v0.34 has no KV eviction for standard attention. The only sparse/hierarchical KV system, HiSparse
  (`v1/hisparse/`), requires MLA ("HiSparse requires its first cache group to contain MLA only", `v1/hisparse/layout.py:105-106`).
- Required pieces:
  - (i) Window scores: a small kernel computing softmax(q_w·Kᵀ) for 64 window queries × prefix length × 16 heads ×
    8 layers. That is 64 × 262K × 16 × 256 × 2 × 8 ≈ 1.1 TFLOP at 262K, ~5–10 ms [EST]. The fused prefill kernels
    (FlashInfer) do not return scores.
  - (ii) Gather of the kept K/V per KV head into freshly allocated private blocks. With GQA 4, the selection must be per
    KV head: aggregate the votes of the 4 query heads.
  - (iii) A per-request block-table swap and a positions offset. vLLM derives positions from `num_computed_tokens`, but
    the kept K already carries original RoPE positions, so new tokens must keep their true positions while seq_len
    shrinks. That is a model-runner patch.
- Only the 8 attention layers have KV. The 24 GDN layers keep exact state, which may make the hybrid more robust than
  the dense models in the paper. UNVERIFIED.
- The shared book prefix must stay intact (other requests reuse it), so compression creates a private compressed copy,
  and the full prefix goes to the host tier.
- FP8 KV: selection and gather work on FP8 pages unchanged.

**(5) Results.** [VERIFIED, Table 1, LongBench ≈ 13K-token inputs, budgets 1024/2048/4096]
- Summarization is the most sensitive task group. GovReport, full KV → 1024 → 4096:

  | model | full KV | 1024 | 4096 |
  |---|---|---|---|
  | LWMChat | 27.97 | 19.79 (−29%) | 25.34 (−9.4%) |
  | LongChat | 30.89 | 23.45 (−24%) | 28.55 (−7.6%) |
  | Mistral-7B | 32.85 | 25.89 (−21%) | 30.74 (−6.4%) |
  | Mixtral | 34.25 | 27.77 (−19%) | 32.64 (−4.7%) |

- QA tasks drop far less.
- Abstract: 3.6× generation speed and 8.2× memory efficiency at 16K inputs; 380K tokens on one A100-80GB with
  "negligible" needle accuracy drop.
- *Not shown:* 100K–260K summarization, ROUGE per sample, hybrid models, serving-engine integration.

**(6) Accuracy evidence for us.**
- Our summaries need global coverage of 100–260K-token books. A 16K budget at 200K is 8% retention, versus 31%
  (4096/13K) in the paper's best summarization setting, which already lost 5–9%.
- "Rethinking KV Cache Compression Techniques for LLM Serving" (MLSys 2025, arXiv 2503.24000; detailed in
  `../sota_2025/D_prefill_kernels_kv_precision.md` W8) adds:
  - per-sample failures are much larger than averages (summarization 31.6 → 24.8 on failing samples);
  - compression "may lead to longer outputs, resulting in increased end-to-end latency" [VERIFIED abstract]. Longer
    summaries also mean more decode, the opposite of what we want.
- The only requests where compression buys memory-time are the long summaries. The short questions (128 max, ~22
  tokens) hold KV for ~22 steps, so compressing them buys nothing. **The technique would be applied exactly where it is
  weakest.**

**(7) Compliance.** KV eviction is on the ALLOWED list *provided the accuracy condition holds*. The input prompt is not
changed (full prefill), and decode reads fewer KV entries. Verdict: **ALLOWED, accuracy-gated, high risk** to the
per-request ≥ 60% floor and the ≥ 95% mean. It must be checked per sample on our own long-summary set, including output
length.

**(8) Effect [SIM upper bound].** Decoding requests keep `budget` tokens and release the book prefix (prefix to the host
tier), pool 474K:

| scenario | v2 | budget 4096 | 16384 | 32768 | 65536 |
|---|---|---|---|---|---|
| sample-burst | 0.2650 | 0.3093 (+17%) | 0.3066 | 0.3026 | 0.2894 (+9%) |
| dist20-burst | 0.2210 | 0.2645 (+20%) | 0.2625 | 0.2596 | 0.2493 (+13%) |
| long10-burst | 0.1322 | 0.1523 (+15%) | 0.1515 | 0.1505 | 0.1479 (+12%) |
| long15-burst-interleaved | 0.1156 | 0.1388 (+20%) | 0.1382 | 0.1374 | 0.1352 (+17%) |
| long15 Poisson 1/s interleaved | 0.1259 | – | 0.1487 (+18%) | – | – |

How to read this:
- The gain exceeds the "infinite memory" ceiling (§4.2) because compressed decodes also read less KV per step (cheaper
  decode steps in the cost model).
- Even 25–50% retention (64K budget at 130–260K) keeps +9–17%, which is the setting with the least accuracy risk.
- The model does not charge the window-score kernel (~5–10 ms per request) or the compaction copy (≤ 1 GB/request
  on-GPU, ~1 ms), so it is optimistic by < 1%.

**(9) Integration cost.** 8–12 days (score kernel, per-KV-head gather, block-table/position patch in the v0.34 model
runner, interaction with prefix caching and the host tier), plus an accuracy campaign. High risk.

### 4.4 Lossless capacity options
| Option | GPU KV gain | Status / cost | [EST/SIM] QPS |
|---|---|---|---|
| FP8 KV (already in v1.0.2) | 2× vs. BF16 | done; prerequisite (BF16 infeasible > ~230K) | baseline |
| Host KV tier (already) | none on GPU; removes recompute | done | 0 in burst; +2–7% under interleaved Poisson |
| Max chunk 4352 (§3) | +37–63K tokens | config | +0–5% |
| GDN/MLP sub-chunking (§1) | +17–43K tokens | 3–6 days | +1–3% |
| Fragmentation control | up to +43K tokens | 1–3 days; connector conflict | +0–3% |
| CPU-side decode attention for pinned summaries (NEO/FastDecode family) | frees a decoding book's whole KV | see below | not viable |

CPU decode attention is lossless and conceptually allowed (no UVM, no hidden GPU memory), but the numbers rule it out:
- Each decode token of a 200K-context summary needs a read of 200K × 16 KiB = 3.2 GB of FP8 KV (6.4 GB if converted
  to BF16).
- At a container-plausible 20–100 GB/s of CPU memory bandwidth, that is 32–160 ms per token per sequence, against a
  10× TPOT bound of ~130–180 ms. Several summaries would decode concurrently.
- It also needs 8 GPU↔CPU synchronisations per step (one per attention layer).

Not viable at our context lengths [EST]. I did not read the NEO/FastDecode code.

---

## 5. Short engine check: SGLang, TensorRT-LLM, LMDeploy on SM80 for Qwen3.5

| Engine | Qwen3.5 dense support | GDN prefill kernel on SM80 | Documented faster long-context prefill than vLLM for Qwen3-Next/3.5? |
|---|---|---|---|
| **SGLang** (main @ 1f4259a, 2026-12-04; our image v0.5.23 runs functionally on the dev GPU) | yes: `python/sglang/srt/models/qwen3_5.py`, `qwen3_5_text.py`; docs page `docs.sglang.io/basic_usage/qwen3_5.html` [VERIFIED] | **Triton**. FlashInfer GDN prefill is used only "for the narrow SM90/SM100 GDN prefill domains we validated … Everything outside these validated domains keeps Triton" (`layers/attention/linear/selection.py:172-210`) [VERIFIED SRC] | **No** documentation found. The cookbook's NVIDIA example targets H200. Community A100 report only for 35B-A3B (Vast.ai) [VERIFIED web; no benchmark] |
| **TensorRT-LLM** | Qwen3-Next added in PR #7892 (Triton FLA kernels). Qwen3.5 deployment guide is titled "Blackwell Hardware" and covers the MoE variants (NVFP4/FP8) [VERIFIED docs] | UNVERIFIED for SM80 | No |
| **LMDeploy** (main @ b5b7936, 2026-12-04) | TurboMind: "Qwen3.5 0.8B–397B, BF16 yes, KV INT8 yes, KV INT4 no, W4A16 yes". PyTorch engine: Qwen3.5 BF16 only (`docs/en/supported_models/supported_models.md:24,87`) [VERIFIED] | TurboMind has its own CUDA delta-rule kernels with a `pre_sm90/chunked.cu` path (HeadDim 128, chunk 16, fp32 smem; `src/turbomind/kernels/linear_attn/kernel/pre_sm90/chunked.cu:18,282-291`), so SM80 is targeted in source [VERIFIED SRC]. Prefix caching for linear-attention state and head_dim-256 attention on SM80: UNVERIFIED | No benchmark found |

The one same-engine number I found is not an engine comparison. A single-author arXiv report (2611.10845, §23.3:
vLLM 0.23, one H100, batch 8) measured Qwen3.5-9B prefill-dominated throughput of 35,114 / 37,055 / 34,835 tok/s at
8K/16K/28K, vs. 93K–180K for Qwen3-8B [VERIFIED text].
- The Qwen3-8B figures imply > 2 PFLOP/s, above H100 dense peak, so that comparison likely included cache hits.
  Treat it as unreliable.
- The Qwen3.5-9B figure (~35K tok/s ≈ 480 TFLOP/s of linear-layer work on H100) scales to ≈ 11K tok/s on A100
  (≈ 90 µs/token) [EST]. That is consistent with our model's ~85–95 µs/token at short context.

Bottom line: **no evidence that switching engines would raise SM80 long-context prefill throughput.** SGLang runs the
same Triton GDN family and FlashInfer attention. Keep vLLM v0.34.

---

## 6. The hardest plausible scenario: recommended memory and scheduling design

Scenario: many distinct books (15–20+), prompts up to ~262K, arrivals faster than service (burst or Poisson ≥ 1 req/s),
6 requests per book (1 summary ≤ 1200 tokens + 5 short ≤ 128).

**Design (all exact unless marked):**
1. **Memory plan under 24 GiB.** Weights 14.79 GiB (embedding on host), FP8 KV, max chunk **4352 + decode slots** with
   S6 rounding to 1088-token blocks. FlashInfer workspace stays at its 394 MiB floor.
   - KV for the hardest case is ≈ 6.0–6.5 GiB ≈ 395–426K FP8 tokens, vs. ≈ 5.1–5.9 GiB at 8192 [EST §3.3].
   - That is one 262K book plus most of a second. Two concurrent 262K books do not fit with any lossless trick. Two
     ~200K books do.
2. **Admission without preemption.** Admit a cold book only when its full prompt + max_tokens fits next to resident
   prefixes and running decodes (reserve-at-admission, as modelled). Never let vLLM preempt-and-recompute a book
   prefill. Followers wait for the owner's prefix (S3) and are admitted by deadline (EDF).
3. **Host tier sized to the full distinct-book working set.** 32 GiB ≈ 2.1M FP8 tokens ≈ 10–14 books. Restore costs
   ~0.1–0.2 s per book, against ~20–45 s to recompute.
4. **Summary-decode stall management.** This is the main remaining loss: 20–30% of the makespan in decode-only steps
   [SIM].
   - Lossless levers: everything that adds pool (items 1 and 6), plus ordering summaries so that two books' summaries
     overlap rather than run back to back. Not yet modelled. ≈ +2–6% [SIM-based EST].
   - Lossy lever: compress only the *summary* request's private KV after prefill to a large budget (≥ 64K, i.e.
     25–50% retention), gated per sample. +9–17% at 64K, up to +15–20% at 4–16K [SIM].
5. **No chunk above ~4–8K.** No PrefillOnly-style unchunked attention (infeasible). Medha-style chunk adaptation stays
   inside S6.
6. **Optional memory reclaim.** GDN-core/MLP sub-chunking (≈ +0.3–0.6 GiB) and fragmentation control (≤ 0.66 GiB), but
   only after measuring the transient on the Triton GDN path.

**[SIM] effect, relative to v1.0.2-like v2 (pool 474K, chunk 8192):**

| scenario | v2 now | items 1–3 (chunk 4096) | + lossless pool +1 GiB (≈ 540K) | + lossy summary compression 64K |
|---|---|---|---|---|
| dist20-burst | 0.2210 | 0.2258 (+2%) | ~0.228–0.23 (+3–4%) | ~0.25 (+13%) |
| long15-burst-interleaved | 0.1156 | 0.1214 (+5%) | ~0.122 (+5%) | ~0.135 (+17%) |
| dist20 Poisson interleaved (host vs. none) | 0.2135 (0.2047 without host) | 0.2209 (+3.5%) | ~0.223 (+4%) | n/a |

Columns 3–4 are read off the separate pool and compression sweeps, not a combined run, so they are approximate. The
compute ceiling (100% MFU) stays far above all of these. The gap to it is dominated by assumed GEMM/attention efficiency
(70%/50%), which this cluster does not address (see clusters on kernels).

**Validity note.** In every burst scenario the model still shows TTFT violations (max TTFT 10–16× single run). A long
queue of distinct cold books cannot stay inside 10× of a ~20 s single-run TTFT. Throughput gains shorten queues and
therefore also improve validity, but no memory design makes a 20-book burst valid. The private scenario must be
arrival-limited for any engine to be eligible.

---

## 7. Top recommendations for HERMES v3 (ranked)

1. **Lower `max_num_batched_tokens` to 4352 + max decode slots (e.g. 4416), and make S6 allocate prefill in whole
   1088-token blocks.**
   - Gain: +0.6–1.0 GiB KV (+37–63K FP8 tokens). [SIM] +0–5% QPS at saturation. Removes the up-to-20% block-flooring
     loss of S6's planned tokens on SM80.
   - Compliance: exact. Risk: low (config + a small S6 change).
   - Measure without an A100:
     - On the dev GPU with `--additional-config '{"gdn_prefill_backend":"triton"}'` (the SM80 code path), compare the
       vLLM log line "Memory after warmup: … kept for transient activations (X allocated at peak, Y torch reservation
       growth); N KV cache blocks" at 8192 vs. 4352.
     - Run `hard_sim.py` with the measured pool.
     - Check with scheduler logs that S6's planned tokens equal the scheduled tokens.
2. **Quantify and attack the summary-decode stall losslessly before touching lossy compression.**
   - Add decode-only-time and per-step prefill-token accounting to `hard_sim.py` and to the plugin's step log.
   - Prototype summary-overlap ordering and a safe progressive admission (banker's-style reservation, pause not preempt).
   - Gain: up to the lossless ceiling ≈ +8–12% (infinite-memory bound). Realistically +2–6% [SIM].
   - Compliance: exact. Risk: medium (deadlock avoidance).
   - Measure: the model first, then on the dev GPU the share of decode-only steps under a 3–5 book burst (functional).
3. **Measure the A100-path activation transient, then decide on GDN-core sub-chunking.** Only if the Triton/FLA
   transient at 4352 exceeds ~0.6 GiB (the §3.2 estimate is 0.51 GiB + slack).
   - Gain: +0.3–0.6 GiB → +1–3% [SIM slope]. Compliance: exact (fp32 state chained across 64-aligned sub-chunks).
   - Cost: 2–4 days, medium risk.
   - Measure: the dev-GPU Triton path, `torch.cuda.max_memory_allocated` around one 4352-token step, plus bit-equality
     of outputs vs. unchunked.
4. **(Research track, accuracy-gated) SnapKV-style compression of the summary request's private KV at a ≥ 64K budget.**
   - Gain: [SIM] +9–17% (up to +20% at smaller budgets).
   - Compliance: ALLOWED as KV eviction only if per-sample ROUGE gates pass. High risk: summaries are where SnapKV is
     weakest (−5 to −9% GovReport at 31% retention).
   - Cost: 8–12 days plus an accuracy campaign.
   - Measure: per-sample ROUGE-Lsum ratio and output length vs. BF16/BF16 on our InfiniteBench long-summary set (dev GPU
     is fine for accuracy). Go only if min ratio ≥ 0.80 and mean ≥ 0.98 (internal targets).
5. **Do not pursue:**
   - chunks > 8K, or PrefillOnly's unchunked attention (memory-infeasible);
   - MLP-only chunking (wrong peak);
   - CPU decode attention (bandwidth);
   - switching to SGLang/TRT-LLM/LMDeploy for prefill speed (no evidence of a gain on SM80).

---

## 8. Could not verify
- PrefillOnly source code (not public), its chunk size and its torch.compile pass. Medha source code (not public).
- The actual activation peak and allocator slack on SM80 with Triton/FLA GDN. §3.2 is a source-derived estimate. The
  dev measurement used FlashInfer GDN (SM120).
- Whether inductor fusions in v0.34's compiled graph remove some of the listed intermediates (e.g. the SiLU·mul
  output, norm copies).
- Whether vLLM v0.34 preemption of a partially prefilled hybrid request keeps its GDN checkpoints, so that resumption
  avoids recompute.
- SnapKV accuracy at 100–260K-token summarization, on hybrid (GDN + attention) models, with FP8 KV, and per-sample
  ROUGE. The `FasterDecoding/SnapKV` code was not read.
- TensorRT-LLM Qwen3.5 dense on SM80; LMDeploy TurboMind head_dim-256 attention and linear-state prefix caching on
  SM80; any measured SGLang vs. vLLM long-prefill comparison for Qwen3-Next/3.5.
- All [SIM] numbers depend on estimated A100 constants (`benchmarks/sim/a100_sim.py::Cost`) and on a
  reserve-at-admission model of memory. The what-if wrapper used here (pool / chunk / compression / progressive
  admission variants on top of `hard_sim.Engine`) lives in the session scratchpad
  (`/tmp/claude-1000/s/294420420801/scratchpad/e_sim.py`) and was not added to the repository.

# C. The non-attention ~61% of prefill: dense GEMMs, GDN kernels, fusion, intra-GPU overlap

Cluster C of the HERMES QPS deep-dive (brief: `scratchpad/brief_common.md`). Written 2026-12-05.

**Hardware labels.** Nothing here was measured on an A100. All A100 times are **[EST]**, built from FLOP and byte
counts plus published A100 GEMM numbers. "VERIFIED" means I read it in code or a paper. "UNVERIFIED" means it is
inferred or second-hand. No GPU jobs were run. The only container command was a CPU-only `import` check in
`vllm/vllm-openai:v0.34.0`.

**Code read.**
- vLLM v0.34.0 installed source. In this file, `vllm/...` means the copy in `scratchpad/src/vllm`, which is the
  installed `vllm` package.
- FlashInfer 0.7.3 (`scratchpad/src/flashinfer`, `_build_meta.py`: commit `775207de`).
- flash-linear-attention upstream @ `faa3c8a3` (2026-12-04).
- NanoFlow @ `f179a907` (2025-09-17).
- Clones are under `scratchpad/repos/`.

**Image facts (VERIFIED, `docker run --network none ... python3 -c 'import importlib.metadata'`).** The image ships:
- torch 2.14.0, Triton 3.8.0, nvidia-cublas 13.1.1.3;
- flashinfer-python 0.7.3, nvidia-cutlass-dsl 4.8.0;
- `from flashinfer.gdn_kernels.delta_rule_dsl import chunk_gated_delta_rule_sm80` imports OK.

---

## 0. Executive summary

| Component (Qwen3.5-9B, BF16, per **1K prefill tokens**, A100-40GB-PCIe) | Today (vLLM v0.34 on SM80) [EST] | Reachable floor [EST] |
|---|---|---|
| Dense GEMMs: 13.84 TFLOP. cuBLAS via `F.linear` at η≈0.70–0.83 of 312 TFLOP/s | **59 ms** (53–63) | 49–53 ms (η≈0.85–0.9: chunk ≥8K, tuned algos) |
| GDN core chain: conv1d → prep → 7-kernel FLA Triton → copy → gated norm (≈256 KB/token/layer HBM traffic) | **6.5 ms** (4.5–10) | 3–4 ms (FlashInfer SM80 fused kernel + conv/prep fusion) |
| Other elementwise: 2× add-RMSNorm, SiLU·mul, qk-norm-rope-gate, output gate, KV write (≈4.9 MB/token) | **4 ms** (3.5–5) | 1.5–2 ms (SwiGLU epilogue fusion) |
| Fixed per step: LM-head weight read 2.03 GB/step, host-embedding H2D, launches | **0.5 ms** at 8K chunks (≈1.2 ms at 2K chunks) | 0.2 ms |
| **Total non-attention** | **≈70 ms / 1K tokens → ≈84 s for 1.2M unique tokens** (74–96 s) | ≈57–62 ms → 68–74 s |

Main findings:
1. **The non-attention part is about 84% dense GEMM, and the GEMMs already run on cuBLAS at large M.** Its total
   headroom is about 10–15% of its own time: about 8–12 s of about 84 s on the sample workload. At the modelled
   saturated 0.29 QPS (T≈207 s), that is **+4–6% QPS [EST]**. Cluster C can at best close a small part of the
   0.29 → 0.69 QPS gap. Most of the gap is attention and scheduling, which belong to other clusters.
2. **There is a ready-made SM80 fused GDN prefill kernel that vLLM does not use (VERIFIED).**
   - FlashInfer 0.7.3 ships `_FullyFusedDeltaRuleSm80` (CuTe DSL, chunk 64, fp32 state, in-kernel state
     checkpoints).
   - vLLM's backend resolver enables FlashInfer GDN prefill only on SM90/SM100/SM120
     (`qwen_gdn_linear_attn.py:318-349`), so on A100 it falls back to the 7-kernel Triton/FLA chain.
   - A one-function monkeypatch from the HERMES plugin can switch the backend.
   - [EST] −2.5 ms per 1K tokens (−1 to −5), i.e. **−3 s (−1.2 to −6) on 1.2M tokens, +1.5% QPS (0.6–3%)**.
3. **Chunk size is the largest lever in this cluster, and it works through GEMM shape efficiency.**
   - Wave-quantization model on 108 SMs: 2K-token chunks cost about 3–10% more GEMM time than 8K chunks, plus
     about 4× the per-step LM-head and fixed cost.
   - The SLO controller (S6) shrinks chunks below 8192 to protect TPOT, so under saturation it pays this tax.
   - [EST] keeping pure-prefill steps at ≥8K saves **2.4–6 s (+1.2–3% QPS)** if chunks would otherwise average
     about 2K.
4. **CUDA graphs and torch.compile are irrelevant to large prefill steps on this model (VERIFIED).**
   - On CUDA, v0.34 runs Qwen3.5 through a new eager model (`vllm/models/qwen3_5/nvidia/`) with hand-fused kernels
     (flashinfer add-RMSNorm, fused qk-norm+RoPE+gate, fused GDN gated norm) and *breakable* CUDA graphs. There is
     no Inductor.
   - Graphs are captured only for batches of ≤512 tokens by default.
   - At 8K tokens, CPU launch cost (about 3–6 ms) is under 1% of an about 600 ms step and is hidden
     asynchronously. **Gain ≈0.**
5. **LM head (VERIFIED):** the v0.34 GPU runner computes logits for exactly one row per scheduled request
   (`model_runner.py:1487`, `input_batch.py:441`). There is no full-prompt LM-head waste. The only cost is reading
   the 2.03 GB LM-head weight once per step (about 1.35 ms per step).
6. **NanoFlow-style intra-GPU overlap has little to work with on one A100 running long prefill.**
   - Its prefill gain came from overlapping network collectives (+7%). We have no network.
   - Its nano-batching alone cost −13.2%.
   - What it could hide for us is the memory-bound GDN chain and elementwise ops (about 10 ms per 1K) behind
     GEMMs, plus decode attention behind prefill GEMMs.
   - [EST] net +0.5–2% QPS for 1–2 weeks of work. **Ranked last.**

---

## 1. What actually runs for one Qwen3.5-9B prefill step on SM80 in vLLM v0.34 (code walk)

### 1.1 Model implementation and graph mode (VERIFIED)

**Model class.**
- `vllm/models/qwen3_5/__init__.py:1-25`: "Only the NVIDIA variant migrates to the new eager + breakable CUDA-graph
  modelling code with explicit fused kernels". On CUDA, `Qwen3_5ForCausalLM` and
  `Qwen3_5ForConditionalGeneration` come from `vllm/models/qwen3_5/nvidia/model.py`.
- The registry points there (`vllm/model_executor/models/registry.py:207,635`).
- This class has no `@support_torch_compile`. The old `vllm/model_executor/models/qwen3_5.py:211` has it, but it is
  used only on non-CUDA platforms.

**Graph mode.**
- `vllm/config/vllm.py:87-96,138-158`: the Qwen3.5 architectures are added to the breakable-cudagraph defaults on
  CUDA. `_maybe_enable_breakable_cudagraph` (`config/vllm.py:810-831`) turns it on automatically.
- `vllm/compilation/breakable_cudagraph.py:1-21`: one capture context drives the whole forward. Attention and
  KV-cache custom ops end the stream capture, run eagerly, and resume.
- Capture sizes (`config/vllm.py:2322-2400`): the default maximum is `min(max_num_seqs*decode_query_len*2, 512)`
  (1024 only on SM100). "If batch size > largest `cudagraph_capture_sizes`, cudagraph will not be used."
- **Every prefill step of more than 512 tokens therefore runs fully eager.**

**Consequences.**
- The brief asks about Inductor fusions: RMSNorm+quant, SiLU-mul, rotary. **They do not apply to this model on
  NVIDIA in v0.34.** They were replaced by explicit kernels:
  - `Qwen3_5RMSNorm` → `flashinfer.norm.gemma_fused_add_rmsnorm` / `gemma_rmsnorm` (`nvidia/model.py:178-211`);
  - `fused_gdn_gated_rms_norm`: z is read strided from the packed qkvz output (`nvidia/model.py:305-318`;
    `nvidia/ops/fused_gdn_gated_norm.py:75`);
  - `fused_qk_rmsnorm_rope_gate` (`model_executor/models/qwen3_next.py:396,427`);
  - fused sigmoid output gate (`qwen3_next.py:480` is the unfused fallback; `nvidia/model.py:328` sets
    `use_fused_output_gate=True`);
  - `SiluAndMul` (custom CUDA op; `model_executor/models/qwen2_moe.py:113,118`).
- All-reduce fusion is N/A at TP=1.

### 1.2 GEMMs (VERIFIED)

- Unquantized linears dispatch to `cuda_unquantized_gemm` → `torch.nn.functional.linear` → cuBLAS/cuBLASLt
  (`vllm/model_executor/layers/utils.py:622-637,861-873`).
- The only alternative BF16 backend is `flashinfer_cutedsl` (`utils.py:149-155`). It is gated by
  `is_flashinfer_cutedsl_bf16_gemm_supported`, which I believe targets newer GPUs (UNVERIFIED for SM80).
- Projections are already merged:
  - GDN: `in_proj_qkvz` (q,k,v,z → N = 2·2048 + 4096 + 4096 = 12288) and `in_proj_ba` (N=64)
    (`nvidia/model.py:470-477`, mapper);
  - attention: `qkv_proj` (q+gate 8192, k 1024, v 1024 → N=10240);
  - MLP: `gate_up_proj` (N=24576).
- `in_proj_ba` is a separate GEMM that re-reads the normed activation. It is overlapped on an aux stream only when
  tokens ≤256 *and* a graph is being captured (`qwen_gdn_linear_attn.py:129,1311-1330`), i.e. never in prefill.

Linear parameters per layer (VERIFIED from the config shapes in `docs/model_analysis.md`):

| Layer | qkvz / qkv | ba | out / o | gate_up | down | Σ params |
|---|---|---|---|---|---|---|
| GDN (×24) | 4096×12288 = 50.3M | 0.26M | 16.8M | 100.7M | 50.3M | 218.4M |
| Attention (×8) | 4096×10240 = 41.9M | – | 16.8M | 100.7M | 50.3M | 209.7M |

Total 6.92e9 parameters, so **13.84 GFLOP/token**. This matches the brief.

### 1.3 GDN layer prefill path on SM80 (VERIFIED)

**Backend choice.**
- `_resolve_gdn_prefill_backend` (`qwen_gdn_linear_attn.py:187-349`) returns `"flashinfer"` only for
  `is_device_capability(90)`, SM10x/SM12x with `head_k_dim==128` and CUDA ≥13, or `"cutedsl"` for SM10x/11x.
- **SM80 falls through to `"triton"`** (line 349), and `ChunkGatedDeltaRule` binds `forward_native` → vendored FLA
  (`:455-483,521-550`).

Per GDN layer, prefill rows (`forward_cuda` `:1296-1418`, `_forward_core` `:1768-2115`):

| # | Op | Code | Kernel(s) |
|---|---|---|---|
| 1 | `in_proj_qkvz` GEMM (M×4096×12288) | `:1315` | cuBLAS |
| 2 | `in_proj_ba` GEMM (M×4096×64) | `:1316` | cuBLAS (memory-bound: re-reads x) |
| 3 | `causal_conv1d_fn` (width 4, SiLU, writes conv state) | `:1880`; `mamba/ops/causal_conv1d.py:17,513` | 1 Triton |
| 4 | `fused_post_conv_prep`: split, L2-norm q/k, g = −exp(A_log)·softplus(a+dt_bias), β = sigmoid(b) | `:1943`; `fla/ops/fused_gdn_prefill_post_conv.py:148-192` | 1 Triton |
| 5 | `gather_initial_states` | `:2052` | 1 |
| 6 | `chunk_local_cumsum` (g) | `fla/ops/chunk.py:37` | 1 Triton |
| 7 | `chunk_scaled_dot_kkt_fwd` → A fp32 [T,H,64] | `chunk.py:40-47` | 1 Triton |
| 8 | `solve_tril`: `zeros_like` + `merge_16x16_to_64x64_inverse` → Ai bf16 | `solve_tril.py:495,503` | memset + 1 Triton |
| 9 | `recompute_w_u_fwd` → w, u [T,H,128] bf16 | `chunk.py:51-59` | 1 Triton |
| 10 | `chunk_gated_delta_rule_fwd_h`: sequential over chunks; stores **h for every chunk** (bf16, [NT,H,V,K]) and v_new | `chunk_delta_h.py:141-268,313,323` | 1 Triton |
| 11 | `chunk_fwd_o` | `chunk_o.py:159-170` | 1 Triton |
| 12 | `scatter_states` (final fp32 state → cache) | `:2073` | 1 |
| 13 | copy `core_attn_out[:n] = o` (FLA was not given the output buffer) | `:2115` | 1 copy |
| 14 | fused gated RMSNorm (z strided) | `:1396-1412` | 1 |
| 15 | `out_proj` GEMM (M×4096×4096) | `:1412` | cuBLAS |

Facts about the FLA chain:
- Chunk size is `FLA_CHUNK_SIZE = 64` (`fla/ops/utils.py:32`).
- The recurrent state is held in fp32 registers: 64-wide K slices `b_h1..b_h4` in `chunk_delta_h.py:79-83`. The
  final state is fp32 (`:314-317`).
- The per-chunk `h` it materializes is bf16 (`k.new_empty`, `:313`): 32·128·128·2 B = 1 MiB per 64 tokens, i.e.
  **16 KiB/token written and read again** by `chunk_fwd_o`.
- The fwd_h grid is `(V/BV, N·H)` (`:320-321`), with BV∈{32,64} autotuned (`:34-44`). For one sequence that is
  64–128 CTAs on 108 SMs, each walking all NT = T/64 chunks serially.
- TMA and Hopper paths are off on A100 (`utils.py:158-171`).
- Kernel count per GDN layer in prefill: 3 GEMMs + about 12 non-GEMM launches.

### 1.4 Logits only for the last token (VERIFIED)

- `vllm/v1/worker/gpu/model_runner.py:1487`: `total_num_logits = num_reqs` when there are no draft tokens.
- `vllm/v1/worker/gpu/input_batch.py:441`: `logits_start = query_end - num_logits`, i.e. the last token of each
  scheduled request's chunk.
- `model_runner.py:1729-1730`: `sample_hidden_states = hidden_states[input_batch.logits_indices]`, then
  `compute_sample_logits`. Logits are taken from those rows only.
- A partial prefill chunk still produces one throw-away logits row. The cost is not FLOPs (2.03 GFLOP/row). It is
  the **weight read**: 248320×4096×2 B = 2.03 GB, about 1.35 ms per step at 1.5 TB/s [EST], paid once per step
  whatever the row count.

---

## 2. Work 1: NanoFlow (intra-device parallelism)

**(1) Bibliography.**
- Kan Zhu, Yufei Gao, Yilong Zhao, et al., *NanoFlow: Towards Optimal Large Language Model Serving Throughput*,
  OSDI 2025. arXiv:2408.12757.
- Code: https://github.com/efeslab/Nanoflow, read @ `f179a907` (2025-09-17).

**(2) Mechanism (VERIFIED, paper §3–4).**
- Serving at a large "dense batch" is compute-bound as a whole, but executing ops one after another leaves compute
  idle during memory-bound (decode attention, GEMV) and network-bound (all-reduce/all-gather) ops.
- NanoFlow splits the batch into 2–4 **nano-batches** and duplicates each op per nano-batch ("nano-operations").
  Nano-ops on different nano-batches have no data dependence, so one bound by compute can run concurrently with one
  bound by memory or network.
- An **auto-search** decides the number, sizes, order and per-op resource share of nano-batches. It is a two-stage
  MILP, with a feasible solution found in about 10 minutes.
- Overlap is allowed only between ops bound by *different* resources (§4.1.2, "Constraints on overlapping").
- The interference model is GEMM-centric. R is the GEMM's achieved fraction while overlapped. A pairwise profile maps
  R to P for GEMV and network kernels. Table 3: GEMV P = 0.2/0.3/…/0.85/0.95 at R = 0.1/0.2/…/0.8/0.9. Example:
  "achieving 0.3 GEMV performance requires sacrificing 0.2 GEMM performance".
- The CPU scheduler is asynchronous: batch i+2 is formed while i+1 runs.

**(3) Implementation (VERIFIED in code).**

*Paper-era C++ runtime.*
- GEMMs are CUTLASS 2.x SM80 templates: `pybind/include/cutlassGemmWrapper.cuh:50-83`, with `SmArch = Sm80`,
  templated CTA/warp tile, split-K and stages, generated by `pybind/src/generate_gemm/genGEMM.py`.
- GEMV and network kernels are limited to 8–128 thread blocks in steps of 8 (paper §4.1.1). That is how their
  resource share is "set". GEMM implementations are picked by tile config.

*Current master: Python runtime.*
- Real SM partitioning uses **CUDA green contexts**:
  - `utils/green_ctx.py:4` imports `flashinfer.green_ctx.split_device_green_ctx_by_sm_count`;
  - `models/llama3_8B_FlashinferKVCache_allreduce.py:121-150` creates stream pairs with SM counts
    (8,120), (16,112), …;
  - cuBLAS is capped with `cublasSetSmCountTarget` via nvmath (`utils/green_ctx.py:12-14`;
    `operations/gemm/gemm_impls.py:26-27`).
- MILP uses gurobipy (`operations/operation_base.py:13,326,421-427`). Nano-batch splitting is in
  `core/nanobatchSplit.py`, and the search in `auto_search/new_search.py`.
- Green contexts work on SM80. FlashInfer's constraint table gives a minimum of 4 SMs and granularity 2 for
  major 8 (`flashinfer/green_ctx.py:38-48`).

**(4) Fit for SM80, head_dim 256, GQA 4, FP8 KV, vLLM v0.34, hybrid model, prefix caching and chunked prefill.**
- NanoFlow is a separate engine. It supports Llama-2/3, Qwen2 and Mixtral (dense attention only), with no GDN, no
  FP8-KV prefill path, and no hybrid prefix caching. It cannot be used as-is.
- What transfers is the *technique*, not the code:
  - per-op SM caps (`cublasSetSmCountTarget`, green contexts, or a grid cap);
  - multi-stream execution of independent nano-ops.
- The v0.34 NVIDIA Qwen3.5 path is eager and already uses an aux stream for `in_proj_ba`
  (`qwen_gdn_linear_attn.py:1311-1330`, comment "Only under CUDA graph capture: eagerly the stream switch costs more
  host time than it saves"). So the hook point exists: `Qwen3_5DecoderLayer.forward`, `nvidia/model.py:399-465`.

**(5) Reported results (VERIFIED, paper).**
- Setup: 8×A100 80GB SXM DGX, LLaMA-2-70B. LLaMA-3-8B on 1×A100 80GB.
- "Profiled peak Compute is 280 TFLOPS for FP16" with CUTLASS at token batch 2048 (§3.5). Optimal throughput is
  1857 tokens/s/GPU.
- Offline, vLLM / DeepSpeed-FastGen / TensorRT-LLM reach 22.0% / 22.9% / 37.8% of optimal (§3.6). **NanoFlow
  reaches 68.5% on average** (50–72% across models), with 1.91× throughput over the best baseline.
- Ablation (§6.4, Fig. 9): **nano-batching alone −13.2%**. Overlapping network-bound kernels in a **prefill-only**
  workload (input 512, output 0) gives ×1.07. Overlapping network plus memory kernels in a decode-heavy workload
  gives ×1.17. KV offload costs −3.0%.
- For the 8B single-GPU pipeline: "splits all operations into two nano-operations, with decode attention overlapping
  with the Up Gate Down projection" (§4.1.3).

*What the results do not show:*
- No long-context prefill. Inputs are at most 1024 tokens.
- No single-GPU prefill-only result.
- No A100-PCIe results.
- No linear-attention layers.

**(6) Accuracy.** Exact computation reordered across streams. No accuracy risk beyond floating-point
non-determinism.

**(7) Compliance.** **ALLOWED.** It is a scheduling and kernel-placement change.

**(8) [EST] effect on our workload.**
- In a saturated prefill on one GPU, compute-bound work is GEMM (about 59 ms per 1K) plus prefill attention (also
  compute-bound). Overlapping those with each other is useless (NanoFlow's own rule).
- Overlappable memory- and latency-bound work: the GDN chain (about 6.5 ms per 1K) and elementwise ops (about
  4 ms per 1K). Total H ≈ 10.5 ms per 1K. If the GDN kernel is fused (§3), H falls to about 7 ms.
- A legal intra-sequence schedule exists. Split a chunk into halves h1 and h2: GDN(h2, layer L) needs
  state(h1, layer L), but GEMMs of h1 at layer L+1 or the MLP of h1 can run under GDN(h2). Two different requests
  are also independent.
- Gain = f·H − overhead, with f the fraction hidden after interference. Using Table 3 shapes, f ≈ 0.3–0.5.
  Overhead is GEMM loss from smaller M (2×4K instead of 8K: about 1–3% of GEMM ≈ 0.6–1.8 ms per 1K).
- Result: about 1.3–4 ms per 1K → **1.5–5 s on 1.2M tokens → +0.7–2.4% QPS**. After the GDN fusion of §3 it is
  about half of that.
- A separate, larger overlap target exists outside "non-attention": **decode attention of co-running decode
  requests over 100K+ contexts** (memory-bound, FP8 KV, ≈1.6 ms per request per step at 150K context) overlapped
  with prefill GEMMs. That is NanoFlow's GEMM‖GEMV case and belongs to the attention/scheduling clusters.

**(9) Integration cost.**
- 7–12 days, high risk: per-layer two-stream schedule inside `Qwen3_5DecoderLayer.forward`, event plumbing, SM caps,
  interference profiling on a real A100.
- It conflicts with the breakable-graph and eager assumptions, so it must be limited to large prefill steps.
- It cannot be tuned without an A100.

---

## 3. Work 2: Gated DeltaNet prefill kernels

### 3.1 Bibliography

- Songlin Yang, Jan Kautz, Ali Hatamizadeh, *Gated Delta Networks: Improving Mamba2 with Delta Rule*, ICLR 2025,
  arXiv:2412.06464.
- Kernels in flash-linear-attention (https://github.com/fla-org/flash-linear-attention, @ `faa3c8a3`). vLLM vendors
  an older copy at `vllm/third_party/flash_linear_attention/ops/` (MIT, "copied from the flash-linear-attention
  project").
- FlashInfer GDN prefill: `flashinfer/gdn_prefill.py`, `flashinfer/gdn_kernels/delta_rule_dsl/delta_rule_sm80.py`
  (FlashInfer 0.7.3 @ `775207de`).
- FlashQLA: Lin et al., *FlashQLA: Efficient Context Parallelism for Gated DeltaNet*, arXiv:2611.32039 (Nov 2026).
  Code: https://github.com/QwenLM/FlashQLA.

### 3.2 Mechanism (chunked WY form)

State per head: S ∈ ℝ^{128×128}, updated as S_t = α_t·S_{t−1}·(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ.

Within a chunk of C = 64 tokens:
1. Cumulative log-gates.
2. A = β·(K Kᵀ)⊙decay, strictly lower-triangular.
3. T = (I + A)⁻¹ (`solve_tril`).
4. WY vectors w = T·(β·K·decay) and u = T·(β·V).
5. **Sequential pass over chunks**: v_new = u − w·Sᵀ, then S ← decay·S + K_chunkᵀ·v_new (`fwd_h`).
6. Output o = Q·Sᵀ + (Q Kᵀ ⊙ mask ⊙ decay)·v_new (`chunk_o`).

Only step 5 is sequential across chunks. The rest is parallel over (chunk, head).

### 3.3 FLOPs and bytes per token per GDN layer (Qwen3.5-9B: H_v = 32, H_k = 16, d = 128, C = 64) [EST from shapes]

**FLOPs:**
- kkt ≈ 32·2·64·128 = 0.5 MFLOP;
- w,u ≈ 32·2·64·256 = 1.0 MFLOP;
- fwd_h ≈ 32·(2·128·128·2) = 2.1 MFLOP;
- chunk_o ≈ 32·(2·128·128 + 2·64·128·2) = 2.1 MFLOP.

That is about 5.7 MFLOP, ×24 layers = **0.14 GFLOP/token, about 1% of the 13.84 GFLOP linear work.** GDN prefill is
therefore *not* FLOP-bound. It is bound by HBM traffic and by serial latency.

**Bytes:**

| Step (Triton path today) | HBM bytes/token/layer |
|---|---|
| `in_proj_ba` re-read of x | 8 KB |
| conv1d (R 16, W 16) | 32 KB |
| post-conv prep (R 16, W q 4 + k 4 + v 8) | 32 KB |
| kkt (R k, W A fp32 32·64·4) | ≈12 KB |
| zeros + solve_tril (W 4, R 8, W 4) | 16 KB |
| recompute_w_u (R Ai 4, k 4, v 8; W w 8, u 8) | 32 KB |
| fwd_h (R k 4, w 8, u 8; W v_new 8, **h 16**) | 44 KB |
| chunk_o (R q 4, k 4, v_new 8, **h 16**; W o 8) | 40 KB |
| output copy (`:2115`) | 16 KB |
| gated RMSNorm (R o 8, z 8; W 8) | 24 KB |
| **Total** | **≈256 KB** |

That is ≈6.1 MB/token over 24 layers, or 6.1 GB per 1K tokens.
- At 1.0–1.3 TB/s achieved (A100-40GB peak 1.555 TB/s), that is 4.7–6.1 ms per 1K, plus the serial fwd_h
  inefficiency (64–128 CTAs, each with 128 dependent steps per 8K chunk).
- **[EST] 6.5 ms per 1K tokens (range 4.5–10).** The brief's "≈10 µs/token" sits at the pessimistic end of this
  range.

### 3.4 Implementations and SM80 status

**a) vLLM-vendored FLA Triton (in use on A100). VERIFIED.**
- Layout described in §1.3.
- Runs on SM80 for any head_dim ≤256 (`chunk_delta_h.py:311`) and handles GQA between q/k and v heads (`Hg` vs `H`).
- fp32 state, bf16 h, chunk 64, 7 GPU launches for the core (cumsum, kkt, memset, solve_tril, wy, fwd_h, o).
- Autotuning: fwd_h BV∈{32,64}, warps∈{2,4}, stages∈{2,3,4} (`:34-44`).
- `chunk_gated_delta_rule` is `@torch.compiler.disable` (`chunk.py:137`).
- Supports the hybrid prefix cache (align mode) through the step-end state scatter (`:2073`). It exports no
  intra-step checkpoints.

**b) Upstream FLA (newer). VERIFIED.**
- `fla/ops/gated_delta_rule/chunk_fwd.py:19-80`:
  - gate cumsum, with optional in-kernel gate (`A_log`, `dt_bias`);
  - `chunk_gated_delta_rule_fwd_intra`, which replaces kkt + solve_tril + wy with **2 kernels**
    (`chunk_fwd_intra.py:499,519`);
  - exp2 gates (`RCP_LN2`);
  - fwd_h, fwd_o.
- Intra-card context parallelism (`fla/ops/common/intracard_cp.py:132-158`) splits long sequences into
  sub-sequences, pre-scans affine state summaries and merges them.
  - For our shape (HV = 32, 108 SMs): `target_splits = max(4, 108 // (2·32)) = 4`, and
    `MIN_SUBSEQ_CHUNKS = 128`. It activates only for chunks of more than 8192 tokens, so it is irrelevant at our
    current chunk size.
- Backporting the 2-kernel intra into the vendored copy saves A, memset and Ai traffic (about 28 KB/token/layer
  ≈ 0.5 ms per 1K) [EST].

**c) FlashInfer 0.7.3 SM80 fully fused CuTe-DSL kernel. VERIFIED present and importable in our image; never
selected by vLLM on SM80.**
- `delta_rule_sm80.py:112-245`: `_FullyFusedDeltaRuleSm80`.
  - BLK_Q = BLK_KV = 64 (chunk 64), D = 128;
  - one 128-thread warpgroup (4 MMA warps of `m16n8k16`);
  - each block owns a 64-row V slice (`_BLK_V = 4·16`), so the grid is seqs × 32 heads × 2 = **64 CTAs per
    sequence**;
  - cp.async loads;
  - acc fp32, state fp32, **inverse in fp16** (`self.inverse_dtype = cutlass.Float16`);
  - in-kernel state checkpoints every N tokens (`needs_checkpointing`, `prefix_lens`, `:837-986`).
- In one kernel it does what (b) does in five, and it never writes A, w, u, h or v_new to HBM.
- API: `delta_rule_prefill_dsl` (`:2677-2710`). Dispatch: `gdn_prefill.py:2196-2227` for `_arch_major == 8`.
- An SM80 context-parallel variant exists (`delta_rule_cp_sm80.py`). Auto-CP fires only when the longest sequence
  is ≥8192 tokens **and** seqs × heads ≤ 16 (`varlen_helper.py:212-229`, "Measured on compute capability 8.0 only").
  With 32 heads we never qualify, so we get the non-CP kernel with 64 CTAs on 108 SMs.
- vLLM side:
  - `fi_chunk_gated_delta_rule` (`qwen_gdn_linear_attn.py:392-452`) and `_forward_flashinfer_prefill`
    (`:2117-2190`, with checkpoint export) already exist;
  - `fused_post_conv_prep(output_g_exp=...)` is keyed on the backend (`:1953`);
  - the metadata builder imports the same resolver (`v1/attention/backends/gdn_attn.py:171-187`, checkpoint
    alignment 64 at `:35`).
  - **The only blocker is `_resolve_gdn_prefill_backend` (`:318-349`).**
- [EST] bytes per token per layer: ba 8 + conv 32 + prep 32 + fused core about 28 (q, k, v, g, β in; o out in
  place) + norm 24 ≈ 124 KB, versus 256 KB.
- Core latency is bounded by 64 CTAs walking 128 chunks per 8K tokens. My rough per-SM estimate is about 5–8 µs per
  chunk-step, i.e. about 1.5–3 ms per 1K tokens over 24 layers.
- **Net [EST] about 4 ms per 1K (2.5–6) versus 6.5 ms for Triton.** No A100 number is published. The FlashInfer
  code only says its SM80 heuristics were "measured on compute capability 8.0".

**d) FlashQLA (Qwen, TileLang). Not usable on A100. VERIFIED.**
- The upstream FLA backend verifier returns `'FlashQLA requires NVIDIA SM90, SM100/SM103 or SM120'`
  (`fla/ops/gated_delta_rule/backends/flash_qla.py:77-78`).
- Paper (arXiv:2611.32039, §7): 1.7–3.1× forward speedup over FLA 0.5.1, d_k = d_v = 128, on an unnamed 8-GPU
  server. Real model (Qwen3.8 MoE, TP8): FLA 2.309 → FlashQLA 0.711 ms at 32K and 4.630 → 1.299 ms at 64K. TTFT
  falls only about 5% "due to the relatively small fraction of TTFT spent on gated delta rule computation".
- This independently confirms that GDN is a small slice of prefill.
- Its "decay-aware truncated preparation" (TOL = e^−10) is an approximation: **GRAY**. It is moot on SM80.

**e) In-tree vLLM CuTeDSL GDN (`mamba/ops/gdn_chunk_cutedsl`).** SM100/SM110 only (`:332-335`). N/A.

### 3.5 Accuracy

- (a) and (c) are both exact algorithms with fp32 accumulation and fp32 state. They differ in rounding: Triton
  stores Ai in bf16; FlashInfer keeps the inverse in fp16 (more mantissa, less range); the h round-trip to bf16
  disappears in (c).
- Expect small logit differences relative to the BF16/BF16 reference, which itself uses FLA Triton on A100. This
  must be checked with `gates.py`. ROUGE impact is expected to be negligible but is UNVERIFIED.
- No long-document or InfiniteBench evidence is published for the SM80 kernel.

### 3.6 Compliance

**ALLOWED** (custom or library kernel, same math, weights untouched). FlashQLA truncation would be **GRAY**, and it
is N/A here.

### 3.7 [EST] effect on the workload

**FlashInfer SM80 kernel.**
- ΔT = 1.2M × (6.5 − 4.0) ms / 1000 ≈ **3.0 s (1.2–6)**.
- ΔQPS/QPS ≈ ΔT/207 s ≈ **+1.5% (0.6–3%)**. Relative to a 150 s total it would be +2%.

Smaller items if we stay on Triton:
- Pass `core_attn_out` into FLA and drop the copy (`:2058` call, `:2115` copy): 0.3 ms per 1K → 0.35 s.
- Fuse conv1d + post-conv prep: 0.6 ms per 1K → 0.7 s.
- Merge `in_proj_ba` into `in_proj_qkvz` (N 12288 → 12352): 0.15 ms per 1K → 0.2 s.

### 3.8 Integration cost

**FlashInfer kernel: 2–4 days, medium risk.**
- Plugin monkeypatch: `qwen_gdn_linear_attn._resolve_gdn_prefill_backend` returns `(backend, "flashinfer")` when
  `capability == (8,0)` and `head_k_dim == 128`. The builder imports it lazily, so a module-attribute patch covers
  both call sites.
- CuTe DSL JIT compiles at first use. Warm-up exists (`_warmup_flashinfer_prefill_variants`, `:1659`).
- Interaction with our align-mode prefix caching: `plan_flashinfer_checkpoints` becomes true when
  `prefill_checkpoint_alignment % 64 == 0`, which changes the checkpoint export path.
- Cannot run on the RTX 5080 (SM120): `_gpu_arch_cached` raises for a non-SM8x device. Correctness tests need any
  SM8x GPU (A10, A6000, RTX 3090 also qualify). Speed claims need an A100.

---

## 4. Work 3: vLLM v0.34 compilation and graph path for prefill

**(1) Sources.**
- `vllm/compilation/breakable_cudagraph.py` (inspired by sgl-project/sglang#19102);
- `vllm/config/vllm.py:87-158,810-831,1050-1070,2322-2400`;
- `vllm/config/compilation.py:735-745`;
- `vllm/models/qwen3_5/nvidia/*`.

**(2,3) Mechanism and implementation (VERIFIED).** See §1.1.
- Qwen3.5 on CUDA = eager PyTorch with explicit fused kernels plus breakable CUDA graphs: capture breaks at
  attention, KV-cache and GDN-core ops.
- No FX split and no Inductor. So the Inductor passes (RMSNorm+quant, SiLU-mul+quant, rotary) are not involved.
  Their BF16 equivalents are hand-written: `gemma_fused_add_rmsnorm`, `fused_qk_rmsnorm_rope_gate`,
  `fused_gdn_gated_rms_norm`, `SiluAndMul`. The quant variants are irrelevant because we have no weight quant.
- Graphs are captured for ≤512 tokens.

**(4) Our deployment.**
- `configs/production/submission.yaml` sets `max_num_batched_tokens: 8192`, `enable_prompt_embeds: true` and no
  compilation override. `launch.py:36,70` forbids `enforce_eager` unless explicitly allowed.
- So decode-only steps (≤512 tokens) replay graphs and prefill steps run eager.

**(5) Elementwise and launch overhead at an 8K chunk [EST].**

Elementwise HBM traffic outside GDN:
- 2 add-RMSNorm = 64 KB;
- SiLU·mul = 72 KB;
- per attention layer: qk-norm-rope-gate ≈ 36 KB, output gate 24 KB, FP8 KV write ≈ 6 KB.

That is 32 × 136 KB + 8 × 66 KB ≈ 4.9 MB/token, i.e. **≈3.8–4.5 ms per 1K** at 1.1–1.3 TB/s.

Together with the GDN chain, non-GEMM non-attention work is ≈10.5 ms per 1K, **≈15% of non-attention time** (≈11%
of all non-attention-plus-GEMM FLOP-time).

Launches:
- About 32 × (3 GEMM + ~6–12 others) ≈ 400–650 per step. At about 5–10 µs of CPU per eager launch that is
  3–6 ms CPU per step, against an [EST] ≈560 ms GPU non-attention time per 8K step plus attention.
- CPU runs ahead asynchronously unless something syncs.

**Graph capture of large prefill steps therefore buys ≈0 (<0.5%)** and costs memory under the 24 GiB cap.

**(6, 7) Accuracy and compliance.** N/A. Allowed.

**(8) [EST] effect.**

| Change | Saving |
|---|---|
| Prefill CUDA graphs | ≈0 |
| SwiGLU fused into the gate_up epilogue (removes 48 KB W + 48 KB R + 24 KB W, adds 24 KB W: 96 KB/token/layer saved) | 3 MB/token → **2.3 ms per 1K → 2.8 s (+1.4% QPS)**, minus any GEMM-efficiency loss of a CUTLASS gated GEMM versus cuBLAS. A 2% slower gate_up (≈27 ms per 1K) costs 0.55 ms, so **net ≈+1%** |
| Fusing residual-add + RMSNorm into the preceding GEMM epilogue | Not practical: RMSNorm needs a full-row reduction across N tiles. Skip |

**(9) Cost.**
- SwiGLU epilogue: 4–6 days. CUTLASS 2.x SM80 GEMM with an interleaved gate/up weight layout and a custom
  epilogue, or a Triton GEMM. Medium–high risk: we must match cuBLAS within 2%, and that can only be confirmed on an
  A100.

---

## 5. Work 4: GEMM efficiency on A100 for our shapes

**(1) Sources.**
- Stas Bekman, *ml-engineering*, `compute/accelerator/README.md` (MAMF/MSMF table, fetched 2026-12-05).
- NVIDIA *Matrix Multiplication Background User's Guide*.
- NVIDIA A100 datasheet.
- NanoFlow §3.5.

**(2) Published A100 numbers (VERIFIED as quoted).**
- *ml-engineering*, BF16:
  - "NVIDIA A100 PCIe | 285 | 258 | 312 | 91.3% | 82.7%": MAMF 285 TFLOP/s, MSMF (sustained at the power limit)
    258. Measured on an **80GB, 300 W** card at 1395 MHz, best shape 18432×1536×30720.
  - "NVIDIA A100 SXM | 271 | — | 312 | 86.9%" at 1024×10240×5120.
- NanoFlow: 280 TFLOP/s FP16 with CUTLASS at batch 2048 on A100-SXM.
- Our card is **A100-40GB PCIe, 250 W TDP** (NVIDIA datasheet), so sustained throughput should be at or below the
  300 W card's 258.
- I found no published sustained BF16 GEMM number for the 250 W 40GB PCIe card. One NVIDIA forum report of 94
  TFLOP/s at an apparent 130 W draw looks like a broken setup and is UNVERIFIED.
- **Working assumption: η = 0.70–0.83 (218–258 TFLOP/s), central 0.75 (234) [EST].**
- The NVIDIA guide confirms that on A100 a wave is 108 tiles ("the quantization effect occurs when the number of
  tiles passes a multiple of 108"). It recommends dimensions that are multiples of 64 elements for FP16/BF16. All
  our K and N (4096, 10240, 12288, 24576, 64) qualify.

**(3) Our shapes, wave-quantization model [EST].** Assumes a 256×128 CTA tile and no stream-K. cuBLAS picks tiles
per shape, so real losses are ≤ these.

| GEMM | FLOP share | M = 2048 | M = 8192 | M = 16384 |
|---|---|---|---|---|
| out_proj / o_proj (N=4096, K=4096) + down (N=4096, K=12288) | 31% | 2.37 → 3 waves: 79% | 9.48 → 10: 94.8% | 18.96 → 19: 99.8% |
| gate_up (N=24576) | 46.5% | 14.2 → 15: 95% | 56.9 → 57: 99.8% | ≈100% |
| qkvz (N=12288) | 17.5% | 7.1 → 8: 89% | 28.4 → 29: 98% | 99% |
| attn qkv (N=10240) | 4.8% | 5.9 → 6: 99% | 23.7 → 24: 98.8% | 99.4% |
| **FLOP-weighted** | | **88.7%** | **97.9%** | **≈99.7%** |

So 2K chunks cost up to ≈10% more GEMM time than 8K chunks in this pessimistic model; with cuBLAS tile choice,
**3–8% [EST]**. 8K → 16K gains ≤2%.

Fused projections (qkvz, gate_up, qkv) already give large N. Merging `in_proj_ba` (N=64) into qkvz removes one
memory-bound GEMM (§3.7).

**(4) LM head.** Last token only (§1.4). There is no 248320-row waste in prefill. Per-step weight read ≈1.35 ms.

**(5) cuBLAS versus CUTLASS.**
- No head-to-head SM80 BF16 numbers for our exact shapes were found. NanoFlow used CUTLASS because it needed
  tile-config control, not because CUTLASS was faster.
- PyTorch TunableOp on CUDA, or explicit cuBLASLt heuristic sweeps, might recover 0–3% on specific shapes
  (UNVERIFIED for torch 2.14 + cuBLAS 13.1). It must be measured on an A100.

**(6, 7) Accuracy and compliance.** Exact. Allowed.

**(8) [EST] effect.**
- Larger or kept-large chunks: see §6, item E.
- GEMM algorithm tuning: 0–1.8 ms per 1K → **0–2 s (0–1%)**.

**(9) Cost.**
- Chunk policy: 1–2 days in S6, low risk, but it trades off against TPOT.
- Tuning: 1 day once an A100 is available.

---

## 6. Per-component estimate and levers on the sample workload (1.2M unique prefill tokens)

**Model.**
- T_nonattn(1K) = 13.84 TFLOP/(η·312) + T_gdn + T_elem + T_fixed ≈ 59 + 6.5 + 4 + 0.5 ≈ **70 ms**, i.e. **84 s**
  for 1.2M tokens.
- For comparison: attention is 10.7 PFLOP. At an assumed 150–200 TFLOP/s for FlashInfer FP8-KV prefill (cluster A
  estimate, not mine) that is 54–71 s.
- QPS gains below use the brief's saturated model T ≈ 60/0.29 ≈ 207 s: ΔQPS/QPS ≈ ΔT/(207 − ΔT).

| # | Change | Mechanism | Δ per 1K tokens | ΔT on 1.2M | ΔQPS [EST] | Compliance |
|---|---|---|---|---|---|---|
| A | FlashInfer SM80 fused GDN prefill (plugin flips the resolver) | 7 kernels + copy → 1; −132 KB/token/layer HBM | −2.5 ms (−1 to −5) | −3.0 s (−1.2 to −6) | +1.5% (0.6–3) | Allowed |
| E | Keep prefill chunks large (≥8K) in pure-prefill or saturated steps instead of S6's shrunken chunks | GEMM wave efficiency + per-step LM-head/fixed cost | −2 to −5 ms vs ≈2K chunks; −0.6 to −1.2 ms for 8K→16K | −2.4 to −6 s; −0.7 to −1.4 s | +1.2–3%; +0.3–0.7% | Allowed (SLO trade-off) |
| D | SwiGLU in the gate_up GEMM epilogue (CUTLASS SM80) | −96 KB/token/layer | −2.3 ms gross, ≈−1.7 net | ≈−2 s | ≈+1% | Allowed |
| C | conv1d + post-conv-prep fusion (one Triton kernel) | −32 KB/token/layer | −0.6 ms | −0.7 s | +0.35% | Allowed |
| B | Pass `core_attn_out` into FLA (only if A is not adopted) | −16 KB/token/layer | −0.3 ms | −0.35 s | +0.2% | Allowed |
| H | Merge `in_proj_ba` into `in_proj_qkvz` | −1 memory-bound GEMM | −0.15 ms | −0.2 s | +0.1% | Allowed |
| I | Skip the LM head on steps where every scheduled request is a partial prefill | −2.03 GB read per such step | ≈−0.17 ms at 8K chunks | ≈−0.2 s | +0.1% | Allowed (sampling of real outputs unchanged) |
| J | cuBLASLt algorithm tuning or TunableOp | better tiles | 0 to −1.8 ms | 0 to −2 s | 0–1% | Allowed |
| F | NanoFlow-style 2-stream overlap of GDN/elementwise with GEMMs | hide memory-bound work | −1.3 to −4 ms net | −1.5 to −5 s | +0.7–2.4% | Allowed |
| G | CUDA graphs for large prefill steps | fewer launches | ≈0 | ≈0 | ≈0 | Allowed |

Combined realistic (A + E + C + D + B/H/I): about −8 to −12 s, i.e. **+4–6% QPS [EST]** on the saturated sample
workload. The hard floor for non-attention is GEMM at MAMF, about 48.6 ms per 1K (58 s).

---

## 7. Top recommendations for HERMES v3 (this cluster)

**1. Enable FlashInfer's SM80 fused GDN prefill (A).**
- *What:* a plugin monkeypatch of `_resolve_gdn_prefill_backend` for capability (8,0) and head_k_dim 128, plus a
  flag to fall back.
- *Gain:* +1.5% QPS [EST] (0.6–3).
- *Risk:* medium.
  - It depends on the CuTe-DSL JIT (installed: nvidia-cutlass-dsl 4.8.0).
  - The fp16 inverse changes rounding relative to the BF16 reference, so the gates must be re-run.
  - The checkpoint-plan path changes for our align-mode prefix cache. Test S3 junction checkpoints.
- *Measure without an A100:*
  - Correctness on any SM8x card (A10, A6000, 3090): compare outputs and final states against FLA Triton over 8K–32K
    sequences with real Qwen3.5 activations.
  - On the 5080, run `ncu --metrics dram__bytes_read.sum,dram__bytes_write.sum` on the Triton chain to validate the
    256 KB/token/layer model, then project to 1.3 TB/s.
  - The A100 speed claim stays [EST] until one is rented.

**2. Chunk policy under saturation (E).**
- *What:* when the queue is prefill-bound (saturation), let S6 schedule prefill-only steps at the full 8192 (or try
  12–16K if activation memory allows: ≈100 KB/token transient [EST], ≈0.8 GB for +8K). Shrink chunks only while
  live decodes are near their TPOT bound. Also avoid chunk sizes just above multiples of 108 tiles. Pure-prefill
  steps are also where item I applies.
- *Gain:* +1.2–3% QPS [EST] versus averaging about 2K chunks. It is ≈0 if S6 already runs 8K under saturation.
  Check the S6 logs first.
- *Risk:* low, but it trades TPOT for co-running decodes, which is a validity gate.
- *Measure:* a cuBLAS micro-benchmark of our 5 GEMM shapes at M ∈ {1K, 2K, 4K, 8K, 16K} on the 5080 shows the
  *shape* trend (functional only). The A100 trend needs an A100. Also count S6's actual chunk-size histogram in
  existing runs.

**3. Cheap GDN-path cleanups (C + B + H) if (1) slips.**
- *What:* fuse conv1d with the post-conv prep, write FLA output in place, merge the ba projection into qkvz.
- *Gain:* +0.6% [EST].
- *Risk:* low. These are exact rewrites, verified bitwise against current outputs on the 5080, where the same
  Triton path runs.

**4. SwiGLU epilogue fusion (D).**
- *Gain:* ≈+1% net [EST].
- *Risk:* medium–high. We must beat or match cuBLAS on gate_up.
- Do it only after an A100 profile confirms the elementwise share.

**5. Not recommended for v3:**
- prefill CUDA graphs (G: ≈0);
- the full NanoFlow runtime (F: 1–2 weeks for ≤2.4%; revisit only for the decode-attention‖prefill-GEMM overlap,
  which is in another cluster's scope).

**Overall:** cluster C can add roughly **+4–6% QPS** on the saturated sample. The 0.29 → 0.69 gap must mostly be
closed elsewhere: attention backend and FP8-KV path, recompute and scheduling waste.

---

## 8. Could not verify

- **Any A100 time.** This covers GEMM η on the 250 W 40GB PCIe card, FLA Triton GDN ms per 1K, FlashInfer SM80 GDN
  speed, elementwise kernel bandwidth, and per-step fixed overheads. All are [EST] from FLOP and byte models.
- Whether the FlashInfer SM80 GDN kernel is actually faster than FLA Triton at 32 heads and 64 CTAs: no published
  benchmark. FlashInfer's comments only say its SM80 heuristics were "measured on compute capability 8.0".
- The hardware used in the FlashQLA paper (an unnamed 8-GPU server). The absolute FLA latencies in its Fig. 5 were
  only read off a chart and are not used here.
- Whether cuBLAS 13.1 uses stream-K or tile selection on SM80 that already removes most wave-quantization loss, so
  my §5 table is an upper bound on the loss. Also whether PyTorch TunableOp is effective on CUDA in torch 2.14.
- Whether our CPU-embedding H2D copy (`embed_on_cpu: copy`, about 8 MB per 1K tokens) overlaps compute. It is
  counted as ≤0.35 ms per 1K in T_fixed.
- The S6 controller's real chunk-size distribution under saturation. Recommendation 2's gain depends on it.
- The ROUGE and accuracy effect of the fp16-inverse FlashInfer kernel versus the BF16 FLA reference.

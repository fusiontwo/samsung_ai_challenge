# D. Exact long-context prefill kernels on SM80, and KV-cache precision vs long-context accuracy

Survey date: 2026-12-04. Scope: Qwen3.5-9B (hybrid: 24 GDN + 8 full-attention layers, 16 Q / 4 KV heads, head_dim 256), BF16 weights, vLLM v0.34.0, one A100 40GB (SM80) with 24 GiB usable, prompts of 70K–262K tokens.

Labels used below:
- **[V]** verified: I opened the page, PDF, or repo and the number appears there.
- **[PV]** partially verified: the page was opened, but some fields were not visible there.
- **UNVERIFIED**: I could not confirm the field.
- **[SRC]** read directly from the local vLLM v0.34.0 tree (`/home/yereum/src-cache/vllm-v0.34.0`) or from FlashInfer v0.7.3 headers. v0.34 pins FlashInfer 0.7.3 in `requirements/cuda.txt:13`.
- **[EST]** my own estimate. These are not measured.

---

## 0. Back-of-envelope for our setting [EST]

- **KV bytes per token (full-attention layers only):** 8 layers × 2 (K, V) × 4 KV heads × 256 × 2 B = **32 KiB/token in BF16** and **16 KiB/token in FP8/INT8**.
  - At 210K tokens that is about 6.4 GiB (BF16) vs 3.2 GiB (FP8).
  - At 262K tokens it is about 8.0 GiB vs 4.0 GiB.
  - Once about 18 GiB of BF16 weights sit inside a 24 GiB budget, BF16 KV for a single 262K request may not fit. **For us, KV quantization is mainly a capacity lever, not a speed lever.**
- **Prefill FLOPs at N = 200K:**
  - Full-attention layers: about 8 × 2·N²·16·256 ≈ 2.6 PFLOP.
  - Dense GEMMs: about 2·9e9·N ≈ 3.6 PFLOP.
  - Attention is about 40% of FLOPs, and its share grows linearly with N.
- **Chunked-prefill attention is compute-bound.**
  - A chunk of c query tokens attending over a cached prefix has an arithmetic intensity of about c·(h_q/h_kv) FLOP per KV element. This is the Medha analysis below, and it is independent of prefix length.
  - With h_q/h_kv = 4 and the A100 ridge at about 200 FLOP/B, any chunk of roughly 64 tokens or more is compute-bound.
  - So **halving KV bytes (FP8/INT8) cannot speed up prefill attention on SM80**. It only adds dequant ALU work, because SM80 has no FP8 MMA.

---

## 1. Works (2025 or later)

### W1. FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving
- **Venue/date:** MLSys 2025. arXiv 2501.01005: v1 2 Jan 2025, v2 21 Apr 2025. [V]
- **Links:**
  - Paper: https://arxiv.org/abs/2501.01005 [V]
  - Code: https://github.com/flashinfer-ai/flashinfer [V]
- **Problem:** A single attention engine for heterogeneous serving batches with paged/sparse KV and variable lengths.
- **Mechanism:**
  - Block-sparse KV format.
  - JIT-customizable attention templates.
  - A load-balanced scheduler that is still CUDA-graph compatible.
  - Appendix F: FP8–FP16 mixed precision, with Q/O in fp16 and KV stored in fp8, dequantized in the kernel by a "fast converter and fragment shuffler". [V]
- **Results/hardware:**
  - Hardware: "NVIDIA A100 40GB SXM and H100 80GB SXM". Experiments use f16 storage and compute. [V]
  - Abstract: 29–69% ITL reduction vs compiler backends, and 28–30% latency reduction for long-context inference. The long-context figure is Vicuna-13B with StreamingLLM, i.e. a fused-RoPE use case, not exact long prefill. [V]
  - Kernel section (batch 16, sequences of about 1K): FlashInfer outperforms FA main on uniform/skewed lengths. No numeric A100 prefill speedup and no head_dim-256 benchmark are given. [PV]
  - Appendix G.4 (vLLM integration): median ITL is 10.92 ms with FlashInfer e4m3, 12.56 ms with the default e4m3 backend, and 10.63 ms with FlashInfer bf16. That is a decode metric. GPU: UNVERIFIED. [V]
- **Fits rules:** Yes. It is exact attention, and FP8 KV is KV quantization.
- **SM80:** Yes. It is the FA2-style template.
- **In vLLM v0.34:** `vllm/v1/attention/backends/flashinfer.py`, selected with `--attention-backend FLASHINFER`.
  - It is auto-selected on SM80 when `--kv-cache-dtype fp8` is set, because FLASH_ATTN rejects FP8 on SM80. See section 2. [SRC]
  - SGLang has a FlashInfer backend. Exact flag: UNVERIFIED.
- **What we can take:**
  - It is the **only** FP8-KV attention path for standard full attention on SM80 in v0.34.
  - It is a viable BF16 alternative to FA2 for head_dim 256 (supported head sizes 64/128/256/512).
  - A/B it against FA2 at our real lengths. The paper has no A100 head_dim-256 prefill number to rely on.

### W2. FlashAttention-4: Algorithm and Kernel Pipelining Co-Design for Asymmetric Hardware Scaling
- **Venue/date:** arXiv 2603.05451, 5 Mar 2026. The arXiv page shows no venue. A search result points to MLSys 2026 proceedings: UNVERIFIED. [V for arXiv]
- **Links:**
  - Paper: https://arxiv.org/abs/2603.05451
  - Code: Dao-AILab/flash-attention, `flash_attn/cute` (per search summary, PV)
- **Problem/mechanism:** Blackwell (B200/GB200) attention. Fully asynchronous MMA, new CTA scheduling and register allocation, written in CuTe-DSL. [V]
- **Results:**
  - Up to 1.3× over cuDNN 9.13 and 2.7× over Triton on B200 with BF16.
  - 1613 TFLOPs/s, which is 71% utilization. [V]
- **SM80:** **No.** Ampere is not mentioned, and FA3 is the Hopper version. [V]
  - vLLM v0.34 `fa_utils.get_flash_attn_version()` picks FA3 only for `major == 9`, FA4 only for `major == 10`, and **falls back to FA2** on everything else, including SM80. [SRC]
- **Fits rules:** N/A on our hardware.
- **What we can take:** Confirms that on A100 we are limited to FA2-class kernels: vLLM-FA2, FlashInfer-fa2 or Triton. Do not spend time on FA3/FA4 flags.

### W3. SageAttention2 (ICML 2025), plus SageAttention2++ and SageAttention3 (NeurIPS 2025)
- **Venue/date:**
  - SageAttention2: ICML 2025 (PMLR 267). arXiv 2411.10958, v7 1 Oct 2025. [V]
  - SageAttention3: "accepted by NeurIPS 2025 as a Spotlight", per the repo README. [V]
  - SageAttention2++: arXiv 2505.21136, no venue listed (README). [V]
- **Links:**
  - Paper: https://arxiv.org/abs/2411.10958
  - Code: https://github.com/thu-ml/SageAttention [V]
- **Problem:** Faster attention through low-precision Q·K and P·V matmuls.
- **Mechanism:** Smooths Q/K/V outliers, then:
  - INT4 or INT8 for QKᵀ (per-thread quantization).
  - FP8 for PV with two-level accumulation.
  - Problematic layers fall back to 8-bit. [V via search summary of paper]
- **Results:**
  - About 3× FA2 OPS on RTX4090.
  - Matches FA3(fp8) speed on Hopper. [V]
- **SM80:** The repo `sageattention/core.py` dispatches `sm80 → sageattn_qk_int8_pv_fp16_cuda(..., pv_accum_dtype="fp32")`, i.e. INT8 QK with FP16 PV. [V]
  - However, the wrappers **reject head_dim > 128**: `raise ValueError(f"Unsupported head_dim: ...")`. [V] Qwen3.5's head_dim 256 is therefore unsupported without changing the kernel.
  - It is a SDPA-style plug-in. The README does not mention paged KV / chunked prefill over a paged cache or vLLM integration. [V]
- **Classification:** This is **not KV-cache quantization**. It **changes the attention compute precision**: Q itself is quantized to INT8/INT4, and P to FP8/FP16.
  - Under our rules it is a grey zone. It is not weight quantization, but it is lossy compute.
  - Accuracy risk: medium. Its long-context LLM evaluations are absent or weak. SageAttention v1 shows only Llama2-7B short-context perplexity [V on v1]. The ≥60% per-request floor at 100K+ is untested.
- **In vLLM v0.34:** Not present. A grep for "sage" finds no attention backend. [SRC]
- **What we can take:**
  - Not usable as is (head_dim 256, no paged KV).
  - The idea, INT8 QKᵀ on A100 INT8 tensor cores (624 TOPS vs 312 BF16 TFLOPS), is the only route to >1× attention speed on SM80. It would need a custom head_dim-256 paged kernel plus an accuracy study. High cost.

### W4. KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference
- **Venue/date:** ICML 2025. arXiv 2502.04420: v1 6 Feb 2025, v5 20 Nov 2025. [V]
- **Links:**
  - Paper: https://arxiv.org/abs/2502.04420
  - Code: https://github.com/cmd2001/KVTuner [V]
- **Problem:** Which layers, and K vs V, need how many bits.
- **Mechanism:**
  - Offline multi-objective search over per-layer (K-bits, V-bits) pairs.
  - Search cost is reduced with intra-layer pruning and inter-layer clustering. [V]
- **Results:**
  - "Nearly lossless 3.25-bit" on Llama-3.1-8B-Instruct, but **4.0-bit is needed for "sensitive models like Qwen2.5-7B-Instruct"**. [V]
  - GSM8K, per-token-asym:
    - Qwen2.5-7B: **KV8 0.7712, KV4 0.0078** (collapse).
    - Llama-3.1-8B: KV8 0.8029, KV4 0.7765. [V]
  - Qwen2.5-7B Wikitext perplexity: KV8 9.56, K8V4 9.39, **K4V8 220.83**, KV4 235.03. [V]
  - LongBench (Qwen2.5-7B, per-token-asym): BF16 0.7956, KV8 0.7971, **K8V4 0.7953, KV4 0.6343**. [V]
  - Keys matter more than values: relative attention error 0.100 for K8V4 vs 0.168 for K4V8. [V]
  - No context above 32K is evaluated. Throughput hardware is not named. [PV]
- **Fits rules:** Yes, it is KV quantization.
- **SM80:** The algorithm is hardware-agnostic. It relies on KIVI-style kernels, which are not in vLLM.
- **In vLLM v0.34:** Only the coarse version exists: `--kv-cache-dtype-skip-layers <idx...>`, which keeps chosen layers in BF16 (`config/cache.py:292`, docs `quantized_kvcache.md`). [SRC] There is no per-layer K/V bit search.
- **What we can take:**
  - Strong prior that **Qwen-family keys are 4-bit-fragile**: avoid any 4-bit K, and 8-bit is near lossless.
  - If we quantize, keep K at 8 bits or more.
  - Use skip-layers to keep the most sensitive of the 8 full-attention layers in BF16.

### W5. TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate
- **Venue/date:** arXiv 2504.19874, 28 Apr 2025. The arXiv page lists no venue; an ICLR 2026 venue is UNVERIFIED. [V]
- **Links:**
  - Paper: https://arxiv.org/abs/2504.19874
  - Code: UNVERIFIED for the authors' repo. A vLLM implementation exists (below).
- **Problem:** Data-oblivious online low-bit vector quantization of KV.
- **Mechanism:** Random rotation, then an optimal per-coordinate scalar quantizer, plus a 1-bit QJL on the residual for unbiased inner products. [V]
- **Results:** Single **A100**, Llama-3.1-8B-Instruct, LongBench-E average:
  - Full 50.06 / TQ 3.5-bit 50.06 / TQ 2.5-bit 49.44 / KIVI-3 48.50.
  - Needle-in-a-haystack to 104K: 0.997. [V]
  - No Qwen results. [V]
- **Fits rules:** Yes (KV quantization).
- **SM80:** Algorithm-level yes.
- **In vLLM v0.34:** Yes, as `--kv-cache-dtype turboquant_k8v4|turboquant_4bit_nc|turboquant_k3v4_nc|turboquant_3bit_nc` (`vllm/config/cache.py`, `vllm/v1/attention/backends/turboquant_attn.py`). [SRC] Behavior from source:
  - First-chunk prefill uses `flash_attn_varlen_func` on the raw BF16 K/V.
  - **Continuation chunks with more than 128 query tokens dequantize the whole cached prefix into an fp16 workspace and then run flash-attn** (`_continuation_prefill`). That is O(prefix) extra HBM traffic and memory per chunk per layer, i.e. O(N²/chunk) in total for chunked long prefill.
  - Boundary-layer protection is **disabled for hybrid models** (`get_boundary_skip_layers`: "boundary protection is disabled — hybrids …"). [SRC]
- **What we can take:**
  - k8v4 (FP8 keys, 4-bit values) matches the KVTuner prior: keys high, values low.
  - The prefill path makes it **slower than BF16 for 100K+ chunked prefill**. Use it only if capacity is binding even with FP8.

### W6. vLLM blog, "A First Comprehensive Study of TurboQuant: Accuracy and Performance"
- **Venue/date:** vLLM blog, 11 May 2026. [V]
- **URL:** https://vllm.ai/blog/2026-05-11-turboquant [V]
- **Problem:** Independent accuracy and performance evaluation of the TurboQuant presets vs FP8 and BF16 in vLLM.
- **Results:** Qwen3-30B-A3B-Instruct-2507, MRCR long-context AUC (up to 256K):
  - BF16 45.8, **FP8 43.1**, **k8v4 43.0**, 4bit_nc 42.3, k3v4_nc 33.5, 3bit_nc 31.2.
  - Qwen degradation is "concentrated at the longest context lengths (128k-256k)". [V]
  - Performance on 2×H100: TQ throughput is 73–80% of BF16 on Qwen3-30B, and TTFT is up to 2× slower at burst. FP8 has negligible overhead. [V]
  - The blog says hybrid attention was "not yet supported" at the time (vLLM 0.20.2). The v0.34 source now handles hybrids (W5). [V]/[SRC]
- **Fits rules:** Yes.
- **SM80:** Not tested; H100 only. [V]
- **What we can take:**
  - At 128K–256K on a Qwen3 model, 8-bit-class KV costs about 2.7 AUC points (≈94% relative) on a hard multi-needle task. 3-bit costs about 30% relative.
  - **Our per-request 60% floor forbids 3-bit.** 4-bit values are borderline.

### W7. vLLM blog, "The State of FP8 KV-Cache and Attention Quantization in vLLM"
- **Venue/date:** vLLM blog, 22 Apr 2026. [V]
- **URL:** https://vllm-project.github.io/2026/04/22/fp8-kvcache.html [V]
- **Problem:** Accuracy and speed of `--kv-cache-dtype fp8` on Hopper (FA3, where QK and PV also run in FP8) and on Blackwell (FlashInfer).
- **Results:** [V]
  - **Long-context failure mode:** FP8 FA3 at 128K needle dropped from **91% to 13%**, caused by FP8 tensor-core accumulation over a huge contraction dimension in softmax·V. Two-level FP32 accumulation fixed it (89%).
  - MRCR recovery:
    - Qwen3-30B-A3B-Instruct about 94% (BF16 model) at 256K on H100.
    - About 93% on B200/FlashInfer.
    - Qwen3.5-27B: MRCR AUC@1M matches baseline, and reasoning loses ≤0.7 points.
  - **head_dim 256 (gemma-4-E2B) on H100:** FP8 prefill TTFT quadratic coefficient 6.93e-07 → 1.12e-06, about **1.6× slower prefill**. For head_dim 64/128 the TTFT was roughly equal or slightly faster.
  - Scales were uncalibrated (scale = 1.0). Calibration through llm-compressor is recommended for some models.
- **Fits rules:** FP8 KV yes. On Hopper it also quantizes Q/P compute, which does **not** happen on SM80 (section 2).
- **SM80:** Not tested. [V]
- **What we can take:**
  - (a) Qwen3.5 tolerates FP8 KV in the vendor tests.
  - (b) Even on FP8-capable hardware, head_dim 256 prefill got slower with FP8. On SM80, with software conversion, expect no prefill gain [EST].
  - (c) The `--kv-cache-dtype-skip-layers` mechanism exists for mixed precision.

### W8. Rethinking Key-Value Cache Compression Techniques for Large Language Model Serving
- **Venue/date:** MLSys 2025. arXiv 2503.24000, 31 Mar 2025. [V]
- **Links:**
  - Paper: https://arxiv.org/abs/2503.24000
  - Code: https://github.com/LLMkvsys/rethink-kv-compression [V]
- **Problem:** Do KV-compression methods help in real serving?
- **Results:** A6000 GPUs, plus some H800 runs. [V]
  - Prefill throughput vs FP16: KIVI-4 1.03–1.09×, GEAR-4 0.80–0.90×.
  - LongBench averages are flat (Llama-3.1-8B: FP16 41.2, KIVI 41.3, GEAR 40.9).
  - **But on the samples that do fail**, the damage is large: summarization 31.6 → 24.8, QA 52.0 → 28.8.
  - Compression causes **longer outputs**: 24.5% (KIVI) of ShareGPT samples were ≥1.5× longer.
  - "Summarization and QA are most fragile." [V]
- **Fits rules:** Quantization methods fit.
- **SM80:** A6000 is SM86 (Ampere), so the results are relevant.
- **In vLLM:** KIVI/GEAR are not in v0.34. [SRC grep]
- **What we can take:**
  - **Averages hide per-sample failures.** Our per-request 60% gate needs a per-sample evaluation of any KV-quant config on our own long summarization/QA set, not a mean.
  - Also check output length, because ROUGE can drop when outputs run on.

### W9. Medha / "No Request Left Behind: Tackling Heterogeneity in Long-Context LLM Inference with Medha"
- **Venue/date:** arXiv 2409.17264. v2 Mar 2025, v3 May 2025, **v5 26 Nov 2025**. Venue not stated. [V]
- **Links:**
  - Paper: https://arxiv.org/abs/2409.17264
  - Code: none linked. [V]
- **Problem:** Serving multi-million-token prefills without approximation.
- **Mechanism:** Adaptive chunking (large chunks early, smaller later), KV-cache parallelism, and the LARS scheduler. [V]
- **Results:** [V]
  - Section 3.1, "Debunking KV-Cache Read Amplification Inefficiency Myth": chunked-attention arithmetic intensity is about c·h_q/h_kv, "independent of total context length".
  - "Chunks as small as 40 tokens" saturate attention (H100, Llama-3 70B).
  - For a 1M-token context, 32-token chunks cost only 11% over 2048-token chunks (8×H100).
  - The MLP is the component sensitive to small chunks.
  - The main evaluations ran on A100 clusters.
- **Fits rules:** Yes, exact.
- **SM80:** The analysis holds.
- **In vLLM v0.34:** Chunked prefill is standard (`--max-num-batched-tokens`). Adaptive chunk size is not present. [SRC: not found]
- **What we can take:**
  - On SM80 with GQA 4, re-reading the 200K prefix for every chunk is **not** a bandwidth problem. So FP8/INT8 KV buys no prefill speed.
  - Chunk size should be chosen for GEMM/GDN efficiency and launch amortization (≥2K–8K tokens) and for activation memory, not for attention.

### W10. POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference
- **Venue/date:** ASPLOS '25 (30 Mar–3 Apr 2025). arXiv 2410.18038. [PV]
- **URL:** https://arxiv.org/abs/2410.18038. Code: not linked on the page. [V]
- **Mechanism/results:** A single kernel co-schedules the prefill and decode attention of hybrid batches on the same SM. Attention up to 59% faster (mean 28%). Hardware: UNVERIFIED on the abstract page. [PV]
- **SM80:** UNVERIFIED.
- **In vLLM v0.34:** Not found. The FlashInfer 0.7.3 `prefill.cuh` mentions "POD, batched-POD … kernels" in comments [SRC], so the kernels exist in FlashInfer. vLLM wiring is not found.
- **What we can take:** Relevant only if we overlap the decode of request A with the prefill of request B. The gain is bounded by decode share, which is small for our workload. Low priority.

### W11. BitDecoding (2025) and BitDecoding-FP4 (2026)
- **BitDecoding:** "Unlocking Tensor Cores for Long-Context LLMs with Low-Bit KV Cache". arXiv 2503.18773, v1 24 Mar 2025, v3 5 Jan 2026. Code: https://github.com/OpenBitSys/BitDecoding. [V]
  - Evaluated on "Blackwell, Hopper, and Ampere". Average 7.5× over FP16 FlashDecoding-v2, and 3× lower single-batch decode latency at 128K on Llama-3.1-8B.
  - **Decode only.** Prefill is not covered. [V]
- **BitDecoding-FP4:** arXiv 2611.09825, 6 Nov 2026. B300 hardware, Qwen3-4B and Qwen3-30B-A3B. Within 0.5 points of BF16 KV with NVFP4. Decode-focused. [PV]
- **Fits rules:** KV quantization, yes.
- **SM80:** BitDecoding yes, for decode. BitDecoding-FP4 no.
- **In vLLM v0.34:** Not present. vLLM has its own `nvfp4` KV, which on SM80 runs through FlashInfer fa2 (section 2). [SRC]
- **What we can take:**
  - Low-bit KV speeds up **decode** (128–1200 output tokens over a 200K cache). Decode at 200K reads 6.4 GiB of KV per step, about 4 ms at 1.55 TB/s [EST]. With 1200 tokens that is about 5 s, a real but secondary share next to tens of seconds of prefill [EST].
  - The prefill bottleneck is not addressed.

---

## 2. On SM80 in vLLM v0.34: BF16 KV + FA2 vs FP8 KV + FlashInfer for long prefill

### Which kernels run (from source) [SRC]

1. **Backend priority on SM80** (`vllm/platforms/cuda.py`, `_get_backend_priorities`, non-MLA branch): FLASH_ATTN, then FLASHINFER, TRITON_ATTN, FLEX_ATTENTION, TURBOQUANT. The first backend whose checks pass wins.
2. **BF16 KV (`--kv-cache-dtype auto`), the FLASH_ATTN path:**
   - `fa_utils.get_flash_attn_version()` returns **FA2** on SM80. It picks FA3 only for major 9 and FA4 only for major 10.
   - `FlashAttentionBackend.supports_head_size` accepts ≤256, so head_dim 256 is fine.
   - Prefill and chunked prefill call `vllm_flash_attn.flash_attn_varlen_func` over the paged BF16 cache with BF16 tensor-core MMAs.
3. **FP8 KV (`--kv-cache-dtype fp8|fp8_e4m3`):**
   - **FLASH_ATTN is rejected**. `fa_utils.flash_attn_supports_kv_cache_dtype()` returns True only for FA3/FA4 on SM90, or FA4 on SM100. `fp8_e5m2` is always False.
   - **TRITON_ATTN raises** on SM80: `triton_attn.py:517` says "FP8 KV cache is not supported by the Triton attention backend … native FP8 (fp8e4nv) requires SM89+".
   - So **FLASHINFER is selected**.
     - Its `supported_kv_cache_dtypes` include fp8, fp8_e4m3, fp8_e5m2, nvfp4 and nvfp4_4over6.
     - `get_supported_head_sizes` = [64, 128, 256, 512].
     - Kernel block sizes on SM80 are [16, 32, 64].
4. **How FP8 is handled in FlashInfer prefill on SM80:**
   - `get_q_data_type()` keeps **Q in BF16** on anything other than SM90/SM100: "Architectures with only fa2 … cannot consume FP8 queries, so keep the model dtype for Q there."
   - Prefill uses `BatchPrefillWithPagedKVCacheWrapper(..., backend="auto")`, which resolves to the fa2 template on SM80. It is called with `q_scale`, `k_scale` and `v_scale` floats. The default scale is 1.0 unless the checkpoint or calibration provides scales.
   - Every token's K/V, including the current chunk's, is written to the FP8 paged cache first and then read back by the paged prefill. **The current chunk also sees FP8-rounded K/V.**
   - FlashInfer v0.7.3 `include/flashinfer/attention/prefill.cuh`:
     - For one-byte KV with `HEAD_DIM_VO <= 256` and `CTA_TILE_Q > 16` (`use_kv_repack`), the kernel loads FP8 tiles into shared memory.
     - It **dequantizes them in-kernel into an extra BF16 staging buffer in shared memory** (`repack_fp8_tile_to_bf16`, `repack_kv_tile_to_16b`) and then runs the normal **BF16 tensor-core** QK and PV MMAs.
     - `vec_dtypes.cuh` enables hardware FP8 conversion only for `__CUDA_ARCH__ >= 900`. On SM80 the conversion is the software `fast_dequant_f8f16x4` (prmt/lop3 bit tricks).
   - So the FP8 path is **"FP8 storage, BF16 compute"**: no separate dequant pass, and no FP8 math.
5. **Other quantized-KV routes on SM80:**
   - **`int8_per_token_head` (and `int4_per_token_head`) via TRITON_ATTN:**
     - Not blocked by the SM89 check, which only matches names starting with "fp8". `fp8_per_token_head` is blocked.
     - The kernel `ops/triton_unified_attention.py` casts INT8 K/V tiles to Q's dtype (`_cast_kv_tile`) and applies the per-(token, head) K scale to the scores after `tl.dot`. That is again BF16 MMA.
     - The scales are dynamic per token and head, so there is no calibration problem.
   - **`turboquant_*`:** chunked continuation does full-prefix dequant plus flash-attn (W5).
   - **`nvfp4`:** goes through FlashInfer fa2 on SM80 (`_nvfp4_kv_on_fa2`), with BF16 Q.

### Relative prefill speed (what source and papers say)

- **No paper or source gives an A100 head_dim-256 prefill number for either path.** FlashInfer (W1) has no A100 head_dim-256 prefill figure. The vLLM FP8 blog (W7) is Hopper/Blackwell only. → UNVERIFIED for our exact case.
- **Structural argument** [EST, from W9 and the source]:
  - Long chunked prefill is compute-bound on SM80. Arithmetic intensity is about chunk × 4 ≫ 200 FLOP/B, so FP8's halved KV bytes give **no speedup**.
  - The FP8 path does strictly more work per tile:
    - software e4m3 → bf16 conversion;
    - an extra shared-memory store and load for the staging buffer;
    - an extra `block.sync()`.
  - At head_dim 256 the larger shared-memory footprint can also lower occupancy or tile size.
- **Expected result** [EST]:
  - **FP8 KV + FlashInfer prefill is somewhere from roughly the same to clearly slower than BF16 KV + FA2.** My guess is 0–25% slower on the attention part. The attention part is about 30–45% of prefill FLOPs at 70K–210K.
  - The nearest measured analogue is W7's head_dim-256 FP8 prefill on H100, which was about 1.6× slower, with FP8 compute.
  - BF16 FA2 vs BF16 FlashInfer: no data for head_dim 256 on A100. Expect within ±15% [EST]. Benchmark both.
- **Where FP8 does help:**
  - **Capacity.** A 262K request needs about 8 GiB of BF16 KV, or about 4 GiB in FP8. That may be the difference between fitting in 24 GiB or not (section 0).
  - **Decode.** It roughly halves KV read time per output token at 200K [EST].
  - If BF16 fits, BF16 + FA2 is the speed- and accuracy-safe default.

---

## 3. KV precision vs long-context accuracy: synthesis

| Format (vLLM v0.34 flag) | SM80 path | Long-context evidence (2025+) | Per-sample risk for us |
|---|---|---|---|
| BF16 (`auto`) | FA2 | baseline | none |
| FP8 e4m3 per-tensor (`fp8`) | FlashInfer fa2, BF16 Q | Qwen3-30B MRCR at 256K about 94% (W6, W7); Qwen3.5-27B matches at 1M (W7); uncalibrated scale = 1.0 | low–medium: uncalibrated scales plus a per-tensor range; check outlier layers |
| INT8 per-token-head (`int8_per_token_head`) | Triton unified | KVTuner KV8 on Qwen2.5 is lossless (LongBench 0.7971 vs 0.7956) (W4); no 100K+ data for this exact kernel (UNVERIFIED) | low on accuracy (dynamic scales); Triton prefill speed unknown |
| K8V4 (`turboquant_k8v4`) | TQ (Triton + FA2 dequant) | Qwen3-30B MRCR 43.0 vs FP8 43.1 (W6); KVTuner K8V4 LongBench 0.7953 (W4) | low–medium on accuracy; **slow chunked prefill** |
| 4-bit K (`turboquant_4bit_nc`, `nvfp4`, `int4_per_token_head`) | various | Qwen2.5 KV4 collapses (GSM8K 0.0078, LongBench 0.6343) (W4); TQ 3-bit about −30% at 128K–256K (W6) | **high**; violates the spirit of the 60% floor |

- **Worst-case evidence:** W8 shows that mean-preserving compression still hurts the specific samples it breaks badly (QA 52 → 29), and summarization/QA are the most fragile. Accept any KV format only after a **per-request min-ratio** evaluation on 150K–260K summarization/QA prompts.
- Qwen3.5 specifics UNVERIFIED: partial RoPE and gated attention may change key-outlier structure vs Qwen2.5, so the KVTuner Qwen2.5 fragility is only a prior.

---

## 4. Top 3 actionable ideas for our setting (ranked)

1. **Keep BF16 KV + FA2 for prefill, and tune the chunk size for GEMM/GDN efficiency, if BF16 KV fits the longest request.**
   - What to do:
     - Use large `--max-num-batched-tokens` (try 8K/16K) subject to activation memory.
     - CUDA graphs only cover ≤512-token batches by default (`config/vllm.py:2402`, `default_max_graph_size` is 512 on non-SM100). Prefill chunks run piecewise-compiled but un-graphed, so larger chunks amortize launch and Python overhead.
     - A/B `--attention-backend FLASHINFER` (BF16) vs FA2 once at 128K/200K.
   - Expected effect: a few % to about 15% prefill time from chunk tuning [EST]. Zero accuracy risk.
   - Cost: low (config sweeps).
2. **If BF16 KV does not fit (about 8 GiB at 262K), use 8-bit KV.** Benchmark `--kv-cache-dtype int8_per_token_head` (Triton) vs `fp8` (FlashInfer).
   - Why: INT8 per-token-head has dynamic scales (safest accuracy); FP8 is near-lossless on Qwen3/3.5 in W6/W7 even uncalibrated.
   - Expected effect: halves KV memory (fits 262K). Prefill is likely 0–25% slower on attention [EST]. Decode is faster.
   - Accuracy risk: low, but verify per request.
   - Cost: low to medium. Needs a per-request eval harness at 200K+.
   - Avoid 4-bit K and TurboQuant for prefill-heavy runs (W4, W5, W6).
3. **Mixed-precision KV with `--kv-cache-dtype-skip-layers`:** keep the 1–3 most sensitive of the 8 full-attention layers in BF16 and quantize the rest.
   - Why: KVTuner's layer-wise finding (W4); the mechanism already exists in v0.34 (`config/cache.py:292`).
   - Expected effect: recovers most of any FP8/INT8 accuracy loss for about 12–37% of the BF16 KV cost.
   - Accuracy risk: lower than uniform 8-bit.
   - Cost: medium. Needs a sensitivity sweep over 8 layers, plus a check that mixed page sizes work with the hybrid GDN cache (`skip_page_size_padded`).

Not recommended: SageAttention2/3 (changes compute precision, head_dim ≤128, no paged KV), FA3/FA4 (not SM80), TurboQuant ≤4-bit or NVFP4 KV for Qwen (W4, W6 accuracy collapse risk).

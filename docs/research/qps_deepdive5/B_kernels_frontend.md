# B. Decode fixed part, decode/prefill kernels, frontend (deep-dive 5, 2026-12-09)

27 sources in 22 rows, each opened by the research agent. Skipped as already covered (literature_matrix,
qps_deepdive3/B, qps_deepdive4): FA2/FA3, FlashInfer paper and cascade, POD, NanoFlow, Lean/FlashDecoding(++),
SageAttention, XQA, Marlin, Hazy megakernels repo, ThunderKittens/TileLang/FlexAttention, cuDNN SDPA, CUTLASS
dual-GEMM, Drift/Bullet/Nexus/green contexts, layered prefill. Basis: A100-SXM pod; in W03, 1 ms per decode-only step
~ 4.4 s ~ 2.0 % of the 216 s makespan; the official sample is arrival-bound (speed-ups there only add SLO margin and
shorten the last request).

| # | work | URL | technique | exactness | SM80 + our stack? | bottleneck | expected effect for us | effort |
|---|---|---|---|---|---|---|---|---|
| 1 | MPK (OSDI'26) | arxiv.org/abs/2512.22219 | compiler -> one persistent kernel, event counters, paged KV | FP order | partly (A100 tested; no GDN, no int8 KV) | decode fixed | A100 Qwen3-8B 14.5 -> 12.5 ms; for us <= -2.4 ms/step (W03 <= +5 %) | high |
| 2 | MegaOps (arXiv'26) | arxiv.org/abs/2611.16248 | dependent kernels on separate streams + tile semaphores; Triton/cuBLAS reuse; CUDA-graph compatible | exact (ordering) | partly (needs tile signals in our kernels) | decode fixed | A100 1.23x vs vLLM, overlap alone 1.10x -> -0.8..-1.3 ms/step | high |
| 3 | FlashFormer (arXiv'25) | arxiv.org/abs/2505.22758 | whole model in one kernel, atomic global syncs | FP order | no (H100, batch <= 4, Llama) | decode fixed | evidence only | — |
| 4 | Mirage (OSDI'25) | arxiv.org/abs/2405.05751 | superoptimizer fuses RMSNorm+MatMul, GatedMLP | FP order | partly (technique ports) | norm/act | -0.3..-0.5 ms/step (106 kernels, 0.43 ms) | med |
| 5 | AutoMegaKernel (arXiv'26); Event Tensor (MLSys'26) | arxiv.org/abs/2606.09682 ; proceedings.mlsys.org/paper_files/paper/2026/hash/53d3f45797970d323bd8a0d379c525aa-Abstract-Conference.html | auto-generated persistent megakernels | FP order | no (trails cuBLAS on A100; Event Tensor GPU UNVERIFIED) | decode fixed | evidence against SM80 megakernels | high |
| 6 | Hazy "No Bubbles" blog (2025) | hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles | per-kernel boundary costs | — | evidence (H100/B200) | decode fixed | graph launch ~1.3 us, ~5 us stall per kernel: our 370 x 5 us sits inside the GPU span | — |
| 7 | gpt-fast (PyTorch blog) | pytorch.org/blog/accelerating-generative-ai-2/ | compile + CUDA graphs + Triton GEMV | exact | evidence (A100) | decode GEMV | our GEMVs at 92 % of spec leave <= 0.3 ms | — |
| 8 | vLLM v0.6.0 performance blog | vllm.ai/blog/2024-09-05-perf-update | multi-step scheduling, async output processing | exact | partly (removed in V1) | host | only for host gap left after EMB-SO | med |
| 9 | SGLang v0.4 zero-overhead scheduler; TensorRT-LLM overlap scheduler | lmsys.org/blog/2024-12-04-sglang-v0-4 ; nvidia.github.io/TensorRT-LLM/1.4.0rc4/features/overlap-scheduler.html | schedule one batch ahead, future tokens, no CPU-GPU sync | exact | yes (vLLM async scheduling does it; our embedding sync defeats it) | host | zero GPU idle across decode batches | low |
| 10 | vLLM Model Runner V2 blog (2026) | vllm.ai/blog/2026-03-24-mrv2 | GPU input preparation, zero sync | exact | yes (v0.34 runs V2) | host | remaining idle = syncs we added | — |
| 11 | DuetServe (ICML'26) | arxiv.org/abs/2511.04791 | SM split when TBT is at risk; k pre-recorded decode graphs without sync | exact | partly (H100; look-ahead ports) | decode / mixed | 1.3x throughput, TBT < 150 ms (Qwen3-8B) | med-high |
| 12 | Blink (arXiv'26) | arxiv.org/abs/2604.07609 | scheduler in a persistent GPU kernel + SmartNIC | exact | no (SmartNIC, rewrite) | host | decode up to 2.1x (GPU UNVERIFIED) | high |
| 13 | CUDA `cudaLaunchHostFunc` docs | docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EXECUTION.html | host function in stream order (must not call CUDA APIs) | exact | yes | sync | enables EMB-SO | low-med |
| 14 | vLLM PR #68576 (open) | github.com/vllm-project/vllm/pull/68576 | SM80 packed GDN decode, fp32 state, V tile 32 -> 8 | bitwise | yes (v0.34 uses 32 on SM80, `fused_recurrent.py` ~L441-462) | GDN decode | A100 kernel 1.125x; Qwen3.5-9B TPOT -0.5..-1.2 % | low |
| 15 | QServe (MLSys'25) | arxiv.org/abs/2405.04532 | memory-bound quantized-KV decode: 2-op dequant, simple control flow, async prefetch of KV + scales | exact subset (drop its FP16 math) | yes (same A100 ALU-vs-BW limit) | decode KV slope | exact steps 0.48 -> ~0.34 ms | med |
| 16 | FlashInfer intro blog (2024) | flashinfer.ai/2024/02/02/introduce-flashinfer.html | tensor-core decode for GQA | exact | yes (target) | decode KV slope | ~100 % BW on long single decodes; we are at 50-72 % | — |
| 17 | Medha (arXiv v5 2025) | arxiv.org/abs/2409.17264 | adaptive chunk size as context grows; preemption | exact | partly (I-02 uniform mixing lost 31 %; details UNVERIFIED) | mixed small chunks | unclear | med |
| 18 | FFPA (GitHub) | github.com/xlite-dev/ffpa-attn | split-D tiling, O(1) SRAM | exact | partly (sm_80 builds d=256, no d=256 results; LSE output UNVERIFIED) | prefill attention (hd256 at 58 %) | probe; +10 % attention ~ +2.4 % W03 | low |
| 19 | GitHub `bpe` blog (2024); quicktok (2026) | github.blog/ai-and-ml/llms/so-many-tokens-so-little-time-introducing-a-faster-more-flexible-byte-pair-tokenizer/ ; discuss.huggingface.co/t/quicktok-a-faster-tokenizer/176845 | linear-time backtracking BPE, token-identical to tiktoken | exact once re-verified on Qwen | partly | frontend | 0.11-0.25 s -> ~0.01-0.03 s (FE-TOK already 4.8x) | med |
| 20 | BlockBPE (ICML'25 ws) | arxiv.org/abs/2507.11941 | GPU BPE without regex pre-tokenization | **not exact** | no | frontend | — | — |
| 21 | vLLM #67153 (v0.35) bounded detokenizer priming; v0.34 Rust frontend | github.com/vllm-project/vllm/pull/67153 ; github.com/vllm-project/vllm/tree/v0.34.0/rust | prime the incremental decoder with a 4-6-token tail | same text, different timing | **no (harmful)** | frontend / TPOT | 4-5-token answers would stream at decode pace -> TPOT > 10x reference | — |
| 22 | vLLM prefix-cache `xxhash`; HF tokenizers 0.23 / 1.0-rc | docs.vllm.ai/en/latest/design/prefix_caching/ ; github.com/huggingface/tokenizers/releases | faster block hashing; tokenizer upgrades | xxhash: collision risk; 1.0 changes some encodings | partly / no | frontend | ~0; pin the tokenizers version | low |

## Top ideas (agent ranking; see the README for our checks)

1. **EMB-SO**: async D2H of ids into pinned memory -> C gather via `cudaLaunchHostFunc` -> async H2D into the graph's
   embedding buffer. Same rows and bytes, explicit copies only (no UVA). Expected bubble ~30-60 us per step (callback
   latency UNVERIFIED). The agent's -1.0..-1.9 ms per decode step is an upper bound not supported by the prof-prod
   trace (README); the size needs the nsys window.
2. **Decode attention at >= 75 % of HBM BW**: GC6 kernel + QServe-style exact steps (`cp.async` K/V/scale stages,
   branch-free page loops). Slope 1.61 -> ~1.1 ms/100K; W03 +1.8..3 %; risk: fixed part creeping up (dec2 +0.64 ms).
3. **#68576 backport** (one-line tile selection, bitwise): -0.06..-0.16 ms/step; JIT prewarm must compile the variant.
4. **GEMV prologue/epilogue fusion** (RMSNorm prologue, SiLU-mul before down_proj, residual epilogue, merge
   in_proj_ba into in_proj_qkvz): ~100-130 of 370 kernels; -0.4..-0.8 ms/step; must match cuBLAS's 92 % BW.
5. **MegaOps-style tile signalling, later an MPK-style persistent decode kernel**: -0.8..-1.3 ms (ceiling -2.4 ms);
   high risk (own GEMVs, deadlocks, cross-SM sync on A100).

Prefill attention: no new exact hd256 lever beyond FFPA as a probe. Frontend: do not adopt bounded priming; pin
tokenizers; the per-prompt CPU time left after FE-TOK (~1-2 us/token) is not tokenization: py-spy the API server next.

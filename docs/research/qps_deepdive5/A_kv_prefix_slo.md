# A. Exact KV capacity, hybrid prefix checkpoints, SLO scheduling (deep-dive 5, 2026-12-09)

26 sources in 22 rows, each opened by the research agent (abstract-only where noted; gaps UNVERIFIED). "src" = read
in vLLM v0.34.0 (`~/src-cache/vllm-v0.34.0`, commit 62d4bc3). Working numbers: KV 16,640 B/token (2,080 B per
attention layer); PCIe 4.0 ~25 GB/s = 66.6 ms per 100K tokens of KV; 1 GiB of pool = 64.5K tokens; prefill ~70 us +
0.72 us x (context/1K) per token; TPOT cap of a 150K summary ~146 ms. Skipped as already covered: NEO, FastDecode,
APEX, LayerKV, CachedAttention, InferCept, Andes, SLOs-Serve, Llumnix, HiState, TideCache, FrontierReplay, BSR.

| # | work (venue/yr) | URL | technique | exactness | applies? | RCR | expected effect for us | effort |
|---|---|---|---|---|---|---|---|---|
| 1 | OrbitFlow (VLDB'26) | https://arxiv.org/abs/2601.10729 (code github.com/omnia-postech/OrbitFlow) | ILP per request/layer GPU-vs-host residency under a token-SLO cap; offloaded layers prefetched one layer ahead; pause-resume fallback | exact | yes (PCIe 4.0 tested) | 1 | 4 of 8 layers of a 150K summary off-GPU: frees 75K tokens (21 % of the pool) for 50 ms PCIe per step, hidden in mixed steps >= 100 ms | high |
| 2 | DualPace (arXiv 2610.33501, 2026) | https://arxiv.org/abs/2610.33501 | CPU decode engine (AVX512-BF16 paged attention over host KV) + GPU dense assist | dense; accuracy not reported (UNVERIFIED) | partly (AMX Xeons; pod CPU quota) | 1 | frees the summary's KV; CPU reads 2.5 GB/step at 150K -> 25-50 ms < 146 ms cap | high |
| 3 | ConServe (arXiv 2410.01228v2) | https://arxiv.org/abs/2410.01228 | side-stream copy of each step's new KV to host; preemption drops the GPU copy; resume prefetches | bit-exact | yes (host tier already holds prompt blocks) | 1, 6 | near-free preemption; resume 2.5 GB ~100 ms vs ~19 s recompute | med |
| 4 | eLLM (DAC'26) | https://arxiv.org/abs/2506.15155 | virtual tensors pool activations and KV elastically; CPU overflow buffer | exact | partly (no code; v0.34 VMM KV only grows) | 1 | +64.5K tokens (+18 % pool) per GiB lent while page-starved | med-high |
| 5 | Elastic KV (arXiv 2608.23658) | https://arxiv.org/abs/2608.23658 | lend the prefill activation reserve to KV during decode; negative result: smaller max_num_batched_tokens recovers more KV at ~1 % TTFT | exact | yes (hardware not stated) | 1 | cheap sim test: chunk 7616 -> 3264, freed memory to KV | low |
| 6 | FastSwitch (arXiv 2411.18424) | https://arxiv.org/abs/2411.18424 | coarse block groups, async multithreaded swap, KV reuse to skip re-swaps | bit-exact | partly (our 1088-token pages are already large DMA units) | 6 | small | med |
| 7 | CacheOPT (arXiv 2503.13773) | https://arxiv.org/abs/2503.13773 | length-bounded allocation, proactive reservation, preempt loose-SLO/long-remaining/cheap victims, swap-vs-recompute by latency | exact | yes (policy) | 6, 1 | victim = the summary; reload 0.1 s << recompute | low-med |
| 8 | Stream2LLM (MLSys'26) | https://arxiv.org/abs/2604.16395 (code github.com/rajveerb/stream2llm) | overlap incremental context arrival with prefill; LCP reuse; cost-model preemption (UNVERIFIED detail) | exact | partly (prompts arrive whole) | 8 | overlap host-tier prefix reload with tokenization of the tail: <= 0.1-0.4 s on the last request | med |
| 9 | vLLM KV offloading connector blog (2026-01) + src | https://vllm.ai/blog/2026-01-08-kv-offloading-connector | cudaMemcpyAsync DMA of contiguous all-layer blocks (~50 GB/s on H100); v0.34 flushes pending stores on preemption | exact | yes (in use; hybrid "not optimized") | 1, 6 | ~20-25 GB/s on PCIe 4.0 (UNVERIFIED on the pod) -> 150K reload ~0.1 s | low |
| 10 | TensorRT-LLM KV cache docs + tuning guide | https://nvidia.github.io/TensorRT-LLM/features/kvcache.html ; https://nvidia.github.io/TensorRT-LLM/1.4.0rc4/legacy/performance/performance-tuning-guide/useful-runtime-flags.html | partial-block reuse by copy; priority-gated host offload; token-range retention priorities; Mamba snapshot boundaries; GUARANTEED_NO_EVICT | exact | partly (policies portable) | 6, 8 | pin the document prefix through the sibling window, evict decode tails first | low-med |
| 11 | SGLang PrefillAdder (main) | https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/schedule_policy.py | reserve future decode tokens (new_token_ratio x min(remaining, clip)); lock matched prefix nodes; retract decodes when full | exact | yes | 6 | token reserve tiny for us (20 MB); missing piece = reserve for per-request GDN state pages | low |
| 12 | SCORPIO (WISE'26) | https://arxiv.org/abs/2505.23022 | TTFT guard (least-deadline-first + rejection), TPOT guard (admission + credit batching) | exact | partly (no rejection allowed) | 6 | EDF of siblings by TTFT deadline | low |
| 13 | BatchLLM (MLSys'26) | https://arxiv.org/abs/2412.03594 (code github.com/microsoft/MixLLM/tree/batchllm_vllm_064) | global shared-prefix grouping, group scheduling, decode-heavy first | exact | yes (6 requests per document) | 1, 6 | finish a group before the next document frees pages sooner; vs S3 unclear | low-med |
| 14 | Jaillet et al. (arXiv 2502.07115v5); Ao et al. WAIT / Nested WAIT (arXiv 2504.11320v4) | https://arxiv.org/abs/2502.07115 ; https://arxiv.org/abs/2504.11320 | online batching under a KV limit; fluid-model admission thresholds with an overflow buffer | exact | partly (theory + Vidur/A100 sim) | 1, 6 | threshold rule for admitting the next document | med |
| 15 | vLLM PR #46384 (2026-07, in v0.34) | https://github.com/vllm-project/vllm/pull/46384 | `prefix_match_unit`: prefix hits inside a physical block with CoW; Mamba state only at the final prompt boundary | exact up to FP order | partly (siblings diverge before the prompt tail: no hit as is) | 8 | ~0 as is | — |
| 16 | vLLM v0.34 junction checkpoint (src) | `scheduler.py` ~L649, `config/cache.py` ~L322, `qwen_gdn_linear_attn.py` ~L849, `chunk_delta_h.py` ~L313 | Marconi-style junction (`shared_prefix_boundary`) truncates the producer's chunk; state saved inside a block only with EAGLE; 64-token GDN checkpoint export only on FlashInfer (SM90+); FLA Triton keeps fp32 state across 64-token chunks, stores intermediates in bf16 | exact up to FP order | yes (needs a patch) | 8, 2 | JCK (README): last request -0.13..-0.20 s, W03 +1-2 % | low-med |
| 17 | vLLM RFC #55697 + PRs #55873/5/6 (open) | https://discuss.vllm.ai/t/rfc-pr-stack-application-directed-prefix-checkpoints-for-hybrid-gdn-mamba-up-to-7-6x-speedup-on-l40s/2949 | marker-token checkpoints, producer chunk truncation, grouped GDN prefill for 1 producer + N consumers (1.39-7.58x kernel microbench, L40S) | exact | partly (the marker changes the prompt: forbidden; scheduler/kernel parts reusable) | 8, 2 | grouped prefill of sibling suffixes: small | med |
| 18 | SGLang PR #14792 (2025-12) | https://github.com/sgl-project/sglang/pull/14792 | `extra_buffer` Mamba state slots: overlap scheduler + checkpoints at radix branch points (FLA only) | exact | reference design | 8 | — | — |
| 19 | Tail-Replay (NeurIPS'26 ws); SuffixReplay (arXiv 2609.33477) | https://neurips.cc/virtual/2026/179013 ; https://arxiv.org/abs/2609.33477 | rebuild state by replaying a short suffix (91.4-100 % quality) | approximate | **no** | — | excluded | — |
| 20 | PrefixChain (arXiv 2611.40264); HybridCache (NeurIPS'26) | https://arxiv.org/abs/2611.40264 ; https://neurips.cc/virtual/2026/poster/151555 | low-rank residual state chains; per-head reuse with quantized states | lossy (HybridCache UNVERIFIED) | **no** | — | excluded | — |
| 21 | Async KV prefetch to L2 (arXiv 2504.06319v2) | https://arxiv.org/abs/2504.06319 | prefetch KV into L2 during compute (H20: 2.15x attention-kernel efficiency vs FA3) | exact | partly (our decode reads KV at ~67 % of HBM BW) | 5 | 1.6 -> ~1.3 ms per 100K: -1 ms on a 300K-context step (~6 %) | med |
| 22 | MPK megakernel (arXiv 2512.22219v2) | https://arxiv.org/abs/2512.22219 (code github.com/mirage-project/mirage) | whole model in one persistent kernel; A100 Qwen3-8B batch 1: 14.5 -> 12.5 ms/token | FP order (bitwise not stated) | partly (no GDN / int8 KV) | 5 | -2 of our 4.4 ms overhead per step ~ -4 % span | high |

## Five most promising (agent ranking, estimates EST)

1. **Layer-wise host streaming of a lone summary** (1, 3, 9; CPU-attention variant 2): when page-starved and a
   document's only live request is its summary, release m of its 8 attention layers' pages (the host tier already
   holds the prompt blocks; decode growth 20 MB is written through) and stream them back one layer ahead into a ring
   (~0.27 GB) in each mixed step; split-KV decode + LSE merge. Same int8 bytes, only the merge order changes. C=150K,
   m=4: 1.25 GB/step (12.5 GB/s at 100 ms steps), frees ~59K tokens (17 % pool), summary TPOT ~100 ms < 146 ms cap.
   If 25-50 % of RCR-1 (~58 s) turns into prefill progress: span -15..-29 s, QPS +7..15 %. Risks: per-layer prefetch
   deadlines, 30 % TPOT margin, PCIe contention with sibling reloads.
2. **64-token junction checkpoints** (15-17) = JCK in the README.
3. **Activation memory -> KV** (4, 5): static first (chunk 7616 -> 3264, freed memory to the pool); dynamic only if
   the static trade pays. +64.5K tokens per GiB; RCR-1 -15..-25 %, QPS +4..7 % minus some GEMM efficiency.
4. **Reload instead of recompute on preemption with a TPOT-credit pause budget** (1, 3, 7, 9): victim = the summary
   with the most slack; flush its tail block + GDN state (~50 MB), resume through the connector's prefix-hit load
   (2.5 GB ~100 ms vs ~19 s recompute). Safe pause after k tokens: T <= k x 126 ms. Net QPS unclear: simulate first.
5. **Start-up page reserve for queued siblings + prefix pinning** (10-14): GDN state ~54 MB (x2 in align mode) + one
   18 MB attention page per sibling; EDF by TTFT deadline; WAIT-style admission threshold. Cost 22-38K tokens of pool
   (6-11 %); should remove the 9.99x TTFT stall.

UNVERIFIED: DualPace and HybridCache exactness; MPK venue and bitwise claims; Elastic KV hardware; Stream2LLM
swap-vs-recompute rule; connector DMA rate on PCIe 4.0.

# Source notes: exact numbers with provenance

Compiled 2026-12-04. Each bullet is paraphrased from the URL given. "Derived" marks our own arithmetic, not a source claim. "Source-verified" means checked in the local vLLM v0.34.0 tree at `/home/yereum/src-cache/vllm-v0.34.0` (tag v0.34.0, commit 62d4bc3c7e33b1b6c906e233e6af2d3506c482ca).

## Strata (OSDI'26)
Sources: https://www.usenix.org/conference/osdi26/presentation/xie-zhiqiang and https://www.usenix.org/system/files/osdi26-xie-zhiqiang.pdf
- Throughput up to 5x over vLLM-LMCache and 3.75x over TensorRT-LLM, with no short-context regression.
- Llama-8B on LooGLE, higher throughput at equal TTFT versus SGLang-HiCache, vLLM-LMCache and TRT-LLM-HiCache:
  - Llama-8B: 3.2x / 2.6x / 1.9x
  - Qwen-14B: 3.9x / 2.1x / 1.9x
  - Llama-70B: 5x / 5x / 3.75x
- ReviewMT with Llama-8B: 1.7x over SGLang-HiCache, 2.3x over vLLM-LMCache, 2.3x over TRT-LLM-HiCache.
- Warm-cache NarrativeQA: up to 2.3x, 2.6x and 2.5x throughput versus vLLM-LMCache (per model).
- Page size 32: transferring KV for 8192 tokens reaches only about 22% of theoretical PCIe 5.0 bandwidth.
- Even at 75% of theoretical PCIe bandwidth, I/O stalls are up to 24% of prefill time.
- GPU-assisted I/O with 2 CUDA blocks of 1024 threads: 48 GB/s on H200, with <5% prefill and <10% decode slowdown. `cudaMemcpyBatchAsync`: 38 GB/s.
- Hierarchical caching systems reach about 95% cache hit rate using CPU memory (LooGLE).
- DeepSeek-V3 on 8x H20, decoupled layout: 2.1x TTFT and 1.3x throughput over a large page size.
- Testbeds:
  - 8x H200 (PCIe 5.0 x16, 64 GB/s unidirectional), Sapphire Rapids, 1.6 TB DRAM, 1 TB pinned.
  - 8x H20 with Intel P5510 NVMe (7 GB/s).
  - GH200 (H100 + Grace 64-core, 464 GB LPDDR5X, 384 GB/s; 400 GB pinned).
- Concurrency cap of 128 in-flight requests. Models: Llama-8B, Qwen-14B (Qwen2.5-14B), Llama-70B (TP4).

## SGLang HiCache blog (2026-10-19)
Source: https://www.sglang.io/blog/hicache
- GPU-assisted I/O kernels: up to 3x GPU-to-host throughput versus `cudaMemcpyAsync`. Page-first layout plus zero-copy: up to 2x host-to-storage throughput.
- DeepSeek-V4-Flash, multi-turn, TP4 on 4x H200, L3 = 500 GiB Mooncake:
  - Effective input throughput: L1 9.4K tok/s; L1+L2 14.3K; L1+L2+L3 145.5K (about 15.5x).
  - Hit rate about 98%; average TTFT under 9 s.
- Inkling-Small (FULL+SWA+MAMBA):
  - Effective input throughput: L1 15.5K; L1+L2 21.1K; L1+L2+L3 67.1K tok/s.
  - Hit rate 96.8%; average TTFT 1.23 s.
- DeepSeek-R1, LooGLE, 8x H20-3e, L3 = 3FS:
  - TTFT: GPU-only 8.61 s; +L2 4.84 s; +L3 1.83 s; prepopulated L3 1.43 s (-78.7% with L3).
  - Input throughput 51,168 tok/s (76,322 with prepopulated L3).
- Hybrid branch-checkpoint backup (6.4K-token shared prefix):
  - Full recovery went from 1/10 to 10/10 requests.
  - Token hit rate went from 15.74% to 64.00%.
- Relevant PRs: #21259 (recurrent/aux state storage, 2026-04-14), #33639 (incremental branch-checkpoint backup, 2026-08-10).

## Sarathi-Serve (OSDI'24)
Sources: https://www.usenix.org/conference/osdi24/presentation/agrawal and https://github.com/microsoft/sarathi-serve
- Serving capacity versus vLLM:
  - Mistral-7B on 1x A100: 2.6x.
  - Yi-34B on 2x A100: up to 3.7x.
  - Falcon-180B with pipeline parallelism: up to 5.6x.
- The repo README says it was tested with CUDA 12.3 on H100 and A100.

## InfiniGen (OSDI'24)
Sources: https://www.usenix.org/conference/osdi24/presentation/lee and https://www.usenix.org/system/files/osdi24-lee.pdf
- Up to 3.00x over prior KV management methods, and up to 32.6 percentage points better accuracy.
- OPT-13B (1920 input tokens, 128 output, batch 20): 1.63x-32.93x speedups over baselines.
- Hardware: RTX A6000 48GB, Xeon Gold 6136, 96 GB DDR4-2666, PCIe 3.0 x16.
- Offline Q/K weight skewing via SVD (orthogonal A, Q·K^T unchanged). Without skewing, OPT-6.7B accuracy drops a lot; Llama-2 drops a little.

## Mooncake (FAST'25)
Source: https://www.usenix.org/conference/fast25/presentation/qin
- 59%-498% more effective request capacity under SLOs (real traces).
- Kimi production: +115% requests on A800 clusters, +107% on H800 clusters. More than 100B tokens per day across thousands of nodes.

## KIVI (ICML'24)
Sources: https://arxiv.org/abs/2402.02750 and https://arxiv.org/html/2402.02750
- 2.6x lower peak memory (including weights), up to 4x batch size, 2.35x-3.47x throughput. Throughput measured on 1x A100-80GB.
- Settings: residual window R=128, group size G=32.
- LongBench average, 16-bit vs KIVI-2:

  | Model | 16-bit | KIVI-2 |
  |---|---|---|
  | Llama2-7B | 44.52 | 44.27 |
  | Llama2-13B | 44.85 | 44.69 |
  | Llama2-7B-Chat | 45.95 | 45.67 |
  | Llama2-13B-Chat | 45.96 | 45.52 |
  | Mistral-7B | 46.58 | 45.85 |
  | Llama-3-8B-Instruct | 45.21 | 44.37 |
  | Mistral-7B-Instruct-v0.2 | 43.54 | 42.43 |

- Summarization ROUGE, baseline / KIVI-2 / KIVI-4:

  | Model | GovReport | QMSum | MultiNews |
  |---|---|---|---|
  | Llama-3-8B-Instruct | 30.03 / 29.98 / 30.22 | 22.67 / 22.07 / 22.44 | 27.79 / 27.77 / 27.97 |
  | Mistral-7B-Instruct-v0.2 | 32.59 / 32.55 / 32.97 | 23.99 / 23.65 / 24.06 | 27.09 / 26.54 / 26.89 |
  | LongChat-7B-v1.5 | 30.85 / 30.47 / 31.40 | 22.84 / 22.59 / 22.84 | 26.55 / 26.28 / 26.52 |

- Outliers among base models, MultiNews 16-bit to KIVI-2: Llama2-7B 3.51 to 1.14; Mistral-7B 19.99 to 17.92.
- Derived: every summarization ratio for instruct models with KIVI-2 is at least 0.97 of baseline, and KIVI-4 is at least 0.99. That is well above our ≥95% mean floor, though not tested at 200K tokens or on Qwen3.5.

## TurboQuant (Google Research blog, 2026-03-24)
Source: https://research.google/blog/turboquant-redefining-ai-efficiency-with-extreme-compression/
- KV quantized to 3 bits with no reported accuracy loss. At least 6x KV memory reduction on needle-in-a-haystack tasks.
- 4-bit TurboQuant: up to 8x faster attention-logit computation than 32-bit keys on H100 (sequence lengths 16K to 1M).
- LongBench (Llama-3.1-8B-Instruct) chart range: KIVI-5.0 50.16 (highest), KIVI-3.0 48.50 (lowest). The exact TurboQuant score is not in the text.
- Papers: arXiv 2504.19874 (ICLR 2026), 2502.02617 (PolarQuant, AISTATS 2026), 2406.03482 (QJL).

## vLLM TurboQuant analysis (2026-05-11)
Source: https://vllm.ai/blog/2026-05-11-turboquant (vLLM 0.20.2, commit 6ec9bbec3; 2x H100 for Qwen3-30B, 4x H100 for Llama-3.3-70B)
- Bit widths:

  | Variant | Keys | Values | Norm correction |
  |---|---|---|---|
  | `k8v4` | FP8 | 4-bit | no |
  | `4bit_nc` | 4-bit | 4-bit | yes |
  | `k3v4_nc` | 3-bit | 4-bit | yes |
  | `3bit_nc` | 3-bit | 3-bit | yes |

- KV capacity versus BF16: FP8 2x, k8v4 about 2.4x, 4bit_nc up to 3.4x, 3-bit variants 2.3-3.7x.
- MRCR AUC:
  - Qwen3-30B-A3B-Instruct-2507, to 256K: BF16 45.8, FP8 43.1, k8v4 43.0, 4bit_nc 42.3, k3v4_nc 33.5, 3bit_nc 31.2. The drop concentrates at 128K-256K.
  - Llama-3.3-70B, to 64K: k8v4 and 4bit_nc about 52; k3v4_nc 48.6; 3bit_nc 50.3.
- Reasoning:
  - Qwen3-30B-Thinking: FP8 and k8v4 recover >98% of BF16; 4bit_nc 96%; 3-bit variants about -20 points.
  - MiniMax-M2.7: FP8 and k8v4 recover >99%.
- Throughput: Qwen3-30B 80% (k8v4) to 73% (3bit_nc) of BF16; Llama-70B 75% to 66%.
- Latency overhead: +10-60% (Qwen3-30B), +10-68% (Llama-70B). Burst TTFT up to 2x slower.
- Llama-70B P99 TTFT at burst: BF16 about 17 s (memory saturation), TurboQuant under 3.5 s, FP8 about 1.3 s.
- Blog limitation: no sliding-window or hybrid support as of 0.20.2. In v0.34.0 hybrids are handled (source-verified: `vllm/model_executor/layers/quantization/turboquant/config.py::get_boundary_skip_layers`).

## UltraQuant (arXiv 2606.20474, v3 2026-09-11, EMNLP 2026 Industry)
Source: https://arxiv.org/abs/2606.20474
- Qualified-request throughput versus BF16 (adaptive-SLO replay of Claude Code traces): MiniMax-M2.5 2.71x; Qwen3-235B 4.38x.
- Claims to match or beat hardware FP8 KV at half the KV bytes.
- Data formats: FP8 queries, FP4 KV, UE8M0 group scales. Hardware: AMD CDNA4.
- Source-verified (v0.34.0):
  - `ULTRAQUANT` is listed only in `vllm/platforms/rocm.py`, not the CUDA priority list.
  - The FlyDSL kernel is gfx950-only (`flydsl_ultraquant_decode.py::is_ultraquant_flydsl_available`).
  - The Triton fallback loads Q as `tl.float8e4nv`. Triton 3.3.1 (`backends/nvidia/compiler.py`) enables `fp8e4nv` only for capability >= 89.

## SemKV (arXiv 2608.28911, 2026-08-28)
Source: https://arxiv.org/abs/2608.28911
- Llama-3.1-8B-Instruct matches FP16 KV down to 2.322 bits per value and collapses at 2.0 bits.
- SemKV: 6.0x storage reduction with no detectable quality difference (n=900, 3 seeds). With a TurboQuant-MSE base: 7.9x.
- Outperforms FP16 token pruning given a 1.5x larger memory budget.

## FlashOffloading (arXiv 2611.07542, 2026-11-05)
Source: https://arxiv.org/abs/2611.07542
- Under a 30 ms TPOT constraint: prefill throughput up to 1.38x, decode up to 1.91x.
- Setup: GLM-5.2 with MTP3 on Ascend 910C, P/D disaggregated.
- Code: https://github.com/vllm-project/vllm-ascend/tree/releases/v0.30.0

## vLLM Qwen3.5 25K TPS blog (2026-08-06)
Source: https://vllm.ai/blog/2026-08-06-qwen35-25k-tps
- Throughput: 25,000 TPS per GPU (Qwen3.5-397B-A17B-NVFP4, GB200 NVL72, ISL/OSL 8192/1024, concurrency 64-5120).
- Accuracy: GSM8K 88% in all 5 configurations.
- GDN prefill:
  - FlashInfer Blackwell kernel: 1.02x-5.78x versus FLA/Triton.
  - vLLM integration (8x B200): up to 5.92x kernel, 1.13x end-to-end prefill, -12% mean TTFT.
- HMA+NIXL descriptors: 4,284 to 1,650, up to about +7% throughput (H100).
- `--max-num-batched-tokens 16384` with 4-6 prefill endpoints: about +8% TPS per GPU.
- Without the hybrid async-scheduling race fixes (PRs #48481, #45357), accuracy fell to zero with async scheduling on.

## Marconi (MLSys'25)
Sources: https://arxiv.org/abs/2411.19379 and https://arxiv.org/html/2411.19379v3 (repo https://github.com/ruipeterpan/marconi)
- Average token hit rate versus vLLM+: 4.5x (LMSys), 7.3x (ShareGPT), 34.4x (SWEBench).
- Hit-rate gain versus SGLang+ (FLOP-aware vs LRU eviction): 19.0%-219.7%.
- P95 TTFT reduction:

  | Workload | vs vLLM+ | vs SGLang+ |
  |---|---|---|
  | LMSys | up to 36.1% (275.4 ms) | up to 17.2% (131.1 ms) |
  | ShareGPT | up to 71.1% (103.3 ms) | up to 12.8% (18.5 ms) |
  | SWEBench | up to 46.8% (617.0 ms) | up to 24.7% (325.7 ms) |

- Gains over SGLang+ across cache sizes 60-140 GB: 24.3%, 51.5%, 68.3%, 30.0%, 10.0%. The largest gain is at moderate contention.
- Block size 32: 25.0% of KV blocks reused versus 0.4% of SSM states (65.3x gap). A 7B hybrid with a 10K-token sequence uses 17.4 GB, 3.3x a same-size Transformer.
- Policy:
  - At most 2 SSM states admitted per sequence.
  - Eviction utility = recency + α · (FLOPs saved per byte).
  - α is grid-searched after a bootstrap of 5-15x the requests seen before the first eviction.
- Hardware: AWS p4d.24xlarge (8x A100-40GB, 96 vCPU, 1152 GB RAM). Jamba-1.5-Mini on 4x A100-40GB (vLLM, FP16).

## Brief sources
- PagedAttention: 2-4x throughput versus FasterTransformer/Orca. https://arxiv.org/abs/2309.06180
- SGLang/RadixAttention: up to 6.4x throughput. https://arxiv.org/abs/2312.07104
- LMCache: up to 15x throughput with vLLM; context truncation can roughly halve the prefix hit ratio. https://arxiv.org/abs/2510.09665
- FlashInfer: 29-69% ITL reduction versus compiler backends; 28-30% long-context latency reduction; 13-17% for parallel generation. https://arxiv.org/abs/2501.01005
- FlexGen: OPT-175B at about 1 token/s, effective batch 144 on one 16GB GPU. https://arxiv.org/abs/2303.06865
- ShadowKV: up to 6x batch and 3.04x throughput on A100. https://arxiv.org/abs/2410.21465
- CacheGen: 3.5-4.3x KV size reduction; 3.2-3.7x lower fetch+process delay. https://arxiv.org/abs/2310.07240
- LayerKV: up to 69x TTFT reduction; 28.7% fewer SLO violations. https://arxiv.org/abs/2410.00428

## Derived numbers for our setting (our arithmetic, not from sources)
- Qwen3.5-9B full-attention KV per token: 8 layers × 4 KV heads × 256 dims × 2 (K, V) × 2 bytes = 32 KiB per token at BF16.
  - 70K tokens: about 2.1 GiB. 200K tokens: about 6.1 GiB. 210K tokens: about 6.4 GiB.
  - Roughly halved with `int8_per_token_head`; about 3.4x smaller with `turboquant_4bit_nc` (per the vLLM blog capacity ratio).
- GDN state: about 48 MiB per sequence (given). That is about 0.75% of a 200K-token BF16 KV, so checkpointing GDN state at prefix boundaries is cheap.
- PCIe 4.0 x16 is about 32 GB/s theoretical. Strata saw only about 22% utilization with naive paged copies on PCIe 5.0. If we reach about 20-25 GB/s, reloading 6.4 GiB takes about 0.3 s; at 22% of PCIe 4.0 (about 7 GB/s) it takes about 1 s.
  - Either is far below the time to recompute a 200K-token prefill of a 9B model on one A100, which is O(10 s); we have not measured it.
- TurboQuant continuation prefill on a 200K cached prefix dequantizes K and V to fp16 per layer: 200K × 4 × 256 × 2 × 2 B ≈ 0.8 GB transient (`vllm/v1/attention/backends/turboquant_attn.py::_continuation_prefill`).

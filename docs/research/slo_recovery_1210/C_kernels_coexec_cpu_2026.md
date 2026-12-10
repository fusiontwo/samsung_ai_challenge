# C. Kernels, prefill/decode co-execution and per-step CPU cost: 2025-2026 literature (2026-12-10)

Scope: single-GPU serving of a fixed hybrid model (24 Gated-DeltaNet layers + 8 full-attention layers, GQA 4 KV heads,
head_dim 256, int8 per-token KV, BF16 weights) on an A100 40GB (SM80), 70K-210K-token prompts, decode batches 1-8.
Question: what in the 2025-2026 literature changes a decision on (1) protecting decode steps from prefill chunks,
(2) mixed prefill+decode steps, (3) per-step fixed cost, (4) GDN layer kernels, under exact computation.

Method: web search, then the page / arXiv abstract / HTML / PDF / repo page of every listed item was opened on
2026-12-10. `verified` = page opened and the fields below come from it; `partially verified` = abstract (or an index
page) only. Items already in `docs/research/**` (172 arXiv IDs and the named systems there: NanoFlow, POD-Attention,
Drift, Nexus, Bullet, semi-PD, layered prefill, FlowPrefill, MPK, FlashFormer, Hazy megakernels, FlashQLA, FLA, ...)
are not repeated, except where a new detail changes a decision (rows 5, 28). Counts: **48 items, 33 verified,
15 partially verified**. Several pages are longer than the 100,000 characters one fetch returns
(rows 2, 3, 5, 7, 10, 12, 13, 16, 17, 25): the tail (appendices, later review threads) and all figure data of those
were not read. Rows 6, 7, 18, 22, 43, 46 are listed under their short system names; the full titles are on the
pages.

Quotation marks = text copied from the opened page. Everything under "Inference" and all of section 3 is ours and
NOT MEASURED.

Our numbers used for the mapping (all from `docs/research/bubble_1210/README.md`, A100 80GB PCIe pod, 24 GiB rule):

| quantity | value |
|---|---|
| decode-only step | 15.6-15.7 ms p50 with one row and with two; profiled 2-row step 17.4 ms wall = 14.4 busy + 3.1 idle, 448 kernels, GEMM/GEMV 10.6 ms, decode attention 3.5 ms |
| weight-read floor | 10.54 ms (M=1) / 10.10 ms (M=4) for 15.86 GB = 84-88% of the read bandwidth |
| full chunk (7,616 tokens) | 0.588 s + 0.516 s per 100K tokens of cached context, 98% GPU-busy, ~800 kernels |
| small prefill-carrying step | fixed ~20 ms + ~0.25 ms per 1000 cached tokens; GDN FLA chunk path 80-89% idle below ~2K tokens (24 layers -> 24-28 ms); whole-context dequantisation 60-90 ms at 196K |
| sibling step with 4 prefill requests | 47% idle (per-request Python between the GDN chunk kernel and the state scatter), 4-23 such steps per run |
| two-stream overlap test | prefill 1.315x slower, net 8.5% saved |
| W03 burst (staged v1.3.0) | 154 s prefill-carrying, 85 s decode-only (~5,400 steps, 1.75 rows), of which 52-58 s capacity-blocked |

## Bottom line (ours)

- No 2025-2026 successor makes same-GPU concurrent prefill + decode cheap on a bandwidth-bound decode: the best
  measurement study (row 1) puts the decode-side cost of a second kernel at 1.19x-1.3x on an H100 before any
  head-of-line effect (2.2x), and the newest batching paper (row 2) finds that *separating* prefill and decode beats
  mixing exactly on bandwidth-poor GPUs. This agrees with our 8.5% two-stream result.
- The one mechanism with new, favourable evidence for the TPOT problem is **layer slicing of a wide prefill batch**
  (row 4): measured slicing overhead "none" at 4,096-token batches, slices sized for 30-60 ms preemption.
- For per-step cost the consistent message of rows 8, 9, 34, 35 is: CUDA-graph replay removes the host part only;
  the rest scales with the *number of kernels* (our 3.1 ms / 448 kernels = 6.9 us per kernel), so only fusion helps.
- For GDN layers, three independent 2026 sources (rows 24, 25, 27) show the small-chunk path is launch-bound and
  fuses into one launch (1.4x at 1-2K tokens on H100; 1.5-2.5x for the Mamba-2 analogue on A100; 7.58x when 17
  requests are packed in one call). Nothing published targets SM80 GDN at head_dim 256.
- Nothing found for: kernel preemption inside a long attention kernel, an A100 head_dim-256 attention tile study,
  per-token detokenisation / SSE cost, a NanoFlow successor.

## 1. Table

Column 7 = "exact + single GPU + SM80 applicable?".

### A. Co-execution, interference, mixed steps, determinism under sharing

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + single-GPU + SM80? | What it would change for us |
|---|---|---|---|---|---|---|---|
| 1 | Elvinger, Strati, Enright Jerger, Klimovic, "Understanding GPU Resource Interference One Level Deeper" | arXiv 2501.16909, v1 28 Jan 2025, v3 16 Feb 2026 | https://arxiv.org/abs/2501.16909 , https://arxiv.org/html/2501.16909v3 | verified | Per-mechanism interference study (block-scheduler head-of-line blocking, SM sharing, L2 capacity, memory bandwidth) with LLM decode as victim; H100 NVL + RTX 3090, modified vLLM | Measurement only; mechanisms generic, numbers H100 | Quantifies the gate of a concurrent decode lane: 1.19x TBT on under half the SMs, up to 1.3x from bandwidth contention, 2.2x behind a long-block kernel (section 2.3) |
| 2 | Zhang, Nie, Pang, Ma, Wu, "Threshold-Based Exclusive Batching for LLM Inference" | ICML 2026; arXiv 2606.00516, 30 May 2026 | https://arxiv.org/abs/2606.00516 , https://arxiv.org/html/2606.00516v1 | verified | Batches are prefill-only or decode-only; closed-form threshold decides when to switch; mixed batches lose on bandwidth-poor GPUs | Exact; single GPU; no A100 (H200, RTX PRO 6000, B300, L40S) | Supports full-chunk banking as the right default on a 1.5 TB/s card; gives a closed form for the switch point instead of a tuned constant (section 2.2) |
| 3 | Yang, Zheng, Li, Chen, "Determinism-Preserving GPU Spatial Sharing with Vitamin-E" (earlier title DetShare) | arXiv 2603.15042, v1 16 Mar 2026, v4 5 Aug 2026 | https://arxiv.org/abs/2603.15042 , https://arxiv.org/html/2603.15042v4 | verified | Launch geometry kept immutable while the physical width (green context) changes; pre-created hierarchical pool of green contexts; TPOT-First policy | Exact by construction; single H200; green contexts exist on SM80 but not tested | A decode lane must not let libraries re-plan by SM count: emulated reshaping flipped the greedy token in "five of 100 repetitions"; pool cost +0.7% p95 |
| 4 | Guo et al., "PipeAxes: Decoupling Compute and Communication Granularities for Pipeline-Parallel LLM Serving" | arXiv 2611.34615, 25 Nov 2026 | https://arxiv.org/abs/2611.34615 , https://arxiv.org/html/2611.34615 | verified | Wide prefill batch run a few layers at a time (LayerSpool), decode graphs scheduled between slices, slice depth from latency slack | Slicing itself is a reordering (exact, our reading); evaluated only on 2-4 GPU pipelines (A800, RTX 4090 / 3090), vLLM v0.23.0 | New measured evidence for layer-sliced prefill: overhead "none" at 4,096 tokens, token chunking +25-134% (section 2.1) |
| 5 | FlashInfer `flashinfer.pod` API documentation | docs, opened 2026-12-10 | https://docs.flashinfer.ai/api/pod.html | verified (new detail on a known work) | `PODWithPagedKVCacheWrapper.run()` = one single-request prefill + one batch decode "concurrently in one launch"; `plan()` covers the decode side only | Exact; SM80 yes; but FP16/BF16 KV only | Confirms POD cannot be adopted as is: one prefill request, graph needs fixed batch size, `return_lse_p` "is not currently returned to the caller" (no LSE for our segment merge), no int8 path |
| 6 | CoRun (system name) | arXiv 2608.14376, 14 Aug 2026 | https://arxiv.org/html/2608.14376 | verified | Position-invariant kernels + fixed-shape execution: each prefill request is its own batch, decode padded to one fixed size, decode-time split-KV off | Exact; hardware not stated; vLLM 0.25.0 | Cost table for any "same bits under load" option: batch-invariant kernels 2.12-36.2x slower; fixed-shape decode 19.4 -> 32.6 ms; no split-KV costs 15-41% |
| 7 | Vosti (system name) | arXiv 2609.38981, 30 Sep 2026 | https://arxiv.org/html/2609.38981 | verified | Kernel specialisations and tile parameters fixed per deployment, cached KV tied to its logical token prefix | Exact; single H200 NVL; GDN explicitly future work | Shows chunk boundaries and prefill-vs-decode paths change logits even in vLLM's batch-invariant mode (0/90 matched pairs in one case): explains our load-dependent tie flips, no fix for hybrids |
| 8 | Wenhao Chen, Hong Zhang, "ConfluxServe: Reconciling Resource Utilization and Parallelism Efficiency across Prefill and Decode" | arXiv 2610.37810, 27 Oct 2026 | https://arxiv.org/abs/2610.37810 | partially verified (abstract) | "Conflux Parallelism": prefill and decode in one batch with different per-operator batching / parallelism | Unknown (hardware and parallelism type not in the abstract; goodput is cluster-level) | None until the paper is read; candidate reference for operator-level mixed steps (1.26-1.62x goodput claimed) |
| 9 | Zhao, Georgantas, "ML Inference Scheduling with Predictable Latency" | MAIoT @ Middleware 2025; arXiv 2512.18725 | https://arxiv.org/abs/2512.18725 | partially verified (abstract) | Argues coarse / static interference predictors mispredict co-located latency | Qualitative | None (low value) |

### B. Decode-side kernels, roofline and SM-level analyses

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + single-GPU + SM80? | What it would change for us |
|---|---|---|---|---|---|---|---|
| 10 | Josef Chen, "Memory-Bound but Not Bandwidth-Limited: The Physical AI Inference Gap in Batch-1 LLM Decode" | arXiv 2605.30571, 28 May 2026 | https://arxiv.org/abs/2605.30571 , https://arxiv.org/html/2605.30571v1 | verified | Measures the fraction of spec bandwidth a batch-1 decode step achieves; H100, **A100-80GB SXM4**, L40S, L4; 7-8B models, ctx 2K-16K, eager PyTorch | Measurement; A100 included | External yardstick: eager A100 decode reaches a median 0.275 of spec bandwidth (ours: 84-88% in the GEMV part); graphs give 1.259x on H100, only 1.028x on L4 |
| 11 | Siavashi, Maguire, Kostic, Chiesa, "Dissecting GPU Utilization for LLM Inference on Nvidia Hopper" | arXiv 2609.12923, 11 Sep 2026 | https://arxiv.org/abs/2609.12923 , https://arxiv.org/html/2609.12923 | verified | SM-level accounting of vLLM + FA3 + cuBLASLt on H100: tensor-core fragment fill, wave quantisation, tile selection, launch overhead; cold vs warm prefill | Measurement; fragment mechanism is SM90-specific, wave / tile findings generic | "Warm prefill behaves more like decode than cold prefill": ready followers belong in light steps; decode GEMM waste is tile / wave selection, not fixable by a persistent kernel (section 2.4) |
| 12 | "How Much Parallelism Is 'Free'?" (near-free parallelism of decode forwards; title as recorded from the abstract page) | arXiv 2605.30851 (May 2026 by its identifier) | https://arxiv.org/html/2605.30851v1 | verified | N_max(eps) = largest row count with T(N) <= (1+eps) T(1); dense FFN bound N ~ rho*s/(2b), attention bound = query-tile granularity; A800 / H800 / H20, BF16 | Model + measurement; A800 listed with 312 TFLOP/s, 2.039 TB/s, rho 153.0 | Sizing rule for rows riding on a decode step: the dense part allows O(100) rows by the formula, the attention tile and the kernel granularity decide in practice (section 2.4) |
| 13 | Yi et al., "PAT: Accelerating LLM Decoding via Prefix-Aware Attention with Resource Efficient Multi-Tile Kernel" | ASPLOS 2026; arXiv 2511.22333 v3, 16 Mar 2026; code github.com/flashserve/PAT | https://arxiv.org/abs/2511.22333 , https://arxiv.org/html/2511.22333v3 | verified | Decode queries packed by shared prefix (prefix tree + profit model), per-pack tile (m,n) from 11 A100 configs, one CUDA stream per config, online-softmax merge kernel | Exact (online softmax); single GPU; **A100-SXM4-80GB**; head_dim 128, FP16 only | Sibling decodes over one book could read the book's KV once per pack; needs a head_dim-256 int8 port (section 2.7) |
| 14 | Wang et al., "CoDec: Prefix-Shared Decoding Kernel for LLMs" | arXiv 2505.17694, v1 23 May 2025, v2 28 Mar 2026 (DOI 10.1145/3802028) | https://arxiv.org/abs/2505.17694 | partially verified (abstract) | Shared-prefix decode attention kernel + cost-based workload balancing over the prefix tree | Exact; hardware not in the abstract | Same direction as row 13: 1.9x attention, 120.9x fewer memory accesses vs FlashDecoding, 3.8x TPOT vs vLLM (abstract) |
| 15 | Muhammad Ahmed, "PersistentKV" | arXiv 2606.26666 v2, 1 Jul 2026 (workshop paper) | https://arxiv.org/abs/2606.26666 | partially verified (abstract) | Policy picks FlashInfer / sequence splitting / a work-queue kernel per decode shape | Exact; RTX 3060, head_dim 128, FP16 | Batch-1 long-context split 1.40x, batch-8 work queue only 1.04-1.08x (launches per step 16 -> 2): our split-KV kernel already covers the useful part |
| 16 | Ringlein, van Lunteren, Stoica, Parnell, "The Anatomy of a Triton Attention Kernel" | arXiv 2511.11581, 7 Oct 2025 | https://arxiv.org/abs/2511.11581 , https://arxiv.org/html/2511.11581 | verified | History of vLLM's `triton_attn`: Q-blocks, GQA, parallel tiled softmax for small-batch long decode, autotune distilled into if-else trees; H100 + AMD | Exact; no A100 | Launch cost of a Triton kernel "in the order of 100 us to 300 us", "around 80 us" with the JIT cache, outside graphs; graphs force a static launch grid |
| 17 | Ruiz et al., "FlashSampling" | arXiv 2603.15854 v4, 12 Nov 2026; code github.com/FlashSampling/FlashSampling | https://arxiv.org/abs/2603.15854 , https://arxiv.org/html/2603.15854v4 | verified | Sampling fused into the LM-head matmul: per-tile logits stay on chip, Gumbel noise + per-tile max + reduction, logits never written to memory; Triton | Distribution-exact for temperature > 0 (other random numbers than the stock sampler); greedy not discussed; H100 / B200 only | LM head = 2.03 GB of our weight pass; kernel 1.20-1.34x at batch 1 on that part (idea N8) |
| 18 | "InnerQ" | arXiv 2602.23200 v2, 20 May 2026 | https://arxiv.org/abs/2602.23200 | partially verified (abstract) | KV quantised in groups along the inner dimension so dequantisation aligns with the vector-matrix product | Not exact for us (another quantiser than our int8 per-token) | None; confirms fused dequantisation as the latency lever (1.3x vs earlier KV quantisation) |
| 19 | NVIDIA blog, "Co-Designing AI Model Attention for Fast, Interactive Long-Context Inference" | 31 Jul 2026 | https://developer.nvidia.com/blog/co-designing-ai-model-attention-for-fast-interactive-long-context-inference/ | verified | Design-space study of dense attention: decode "memory-bound by KV cache reads", "Doubling G doubles decode arithmetic intensity" | Analysis; FP8, newer GPUs | "A partially filled tile costs as much as a full tile": row counts of riding prefill slices should be whole query tiles |
| 20 | NVIDIA blog, "Tuning Flash Attention for Peak Performance in NVIDIA CUDA Tile" | 5 Mar 2026 | https://developer.nvidia.com/blog/tuning-flash-attention-for-peak-performance-in-nvidia-cuda-tile | verified | Autotuned tiles (64x64 -> 256x128: 1.60-1.66x) and K-loop splitting (masked tiles skipped, interior tiles without mask code: up to 32%) | Exact; cuTile lists compute capability 8.x, numbers B200 / head_dim 128 only | Check that our prefill kernel runs mask-free code on every cached-context tile and tune tiles for head_dim 256 at the capped clock |
| 21 | AMD ROCm blog, "Accelerating LLM Inference on AMD GPUs with Low-Latency GEMMs" | 29 Jun 2026 | https://rocm.blogs.amd.com/software-tools-optimization/accelerating-llm-inference-on-amd-gpus-with-low-latency-gemms/README.html | verified | Small-M GEMM: "a small M produces too few output tiles" -> split-K grid [mn_tiles, split_k], K-slices inside a CTA, ring prefetch | Exact; AMD MI355X only | Design reference for a decode GEMV / GEMM that fills all SMs at M <= 8 (1.79x avg there vs their baseline; ours is already at 84-88%) |
| 22 | "LIMINAL" (analytical limits of LLM decode) | arXiv 2507.14397 | https://arxiv.org/abs/2507.14397 | partially verified (abstract) | Analytical decode performance model, MAE 7.6% | Model | None (we have a measured floor) |
| 23 | "Mind the Memory Gap: Unveiling GPU Bottlenecks in Large-Batch LLM Inference" | IEEE CLOUD 2025; arXiv 2503.08311; code github.com/FerranAgulloLopez/vLLMBatchingMemoryGap | https://arxiv.org/abs/2503.08311 | partially verified (abstract) | Large-batch decode stays DRAM-bandwidth-bound | Measurement | None new for batch 1-8 |

### C. Linear attention / Gated DeltaNet / Mamba-2 kernels

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + single-GPU + SM80? | What it would change for us |
|---|---|---|---|---|---|---|---|
| 24 | PyTorch blog, "Accelerating Mamba2 with Kernel Fusion" | last updated 4 May 2026 | https://pytorch.org/blog/accelerating-mamba2-with-kernel-fusion/ | verified | Five SSD prefill kernels fused into one Triton kernel; inter-chunk state passing ordered with atomics; "also applies directly to linear attention" | Exact dtypes 99.696% bit-identical; **A100 and H100**; single GPU | Template for a one-launch GDN chunk path: 1.50-2.51x kernel, ~20% end to end at 1K context (section 2.6) |
| 25 | Eric Alcaide blog, "Accelerating GDN inference" + FLA PR #797 | March 2026; PR opened 28 Mar 2026, closed, no merge shown | https://hypnopump.github.io/blog/accelerating-gdn-inference , https://github.com/fla-org/flash-linear-attention/pull/797 | verified | Gated coupling matrix as a similarity transform of the ungated one; inference kernel fuses kkt + solve + WY ("the `A` matrix stays in registers, never hits HBM") | Algebraically exact; H100 only; review left equivalence checks open and flagged a same-head-count assumption | 1.39-1.40x per GDN layer call at 1-2K tokens for Dh 128 and Dh 256; nothing above 8K: a small-chunk path only (section 2.6) |
| 26 | Veitner blog, "Simple math to speed up GDN prefill" | 14 Mar 2026 | https://veitner.bearblog.dev/simple-math-to-speed-up-gdn-prefill | verified | N = G M G^-1 -> N^-1 = G M^-1 G^-1: one inverse reused (credits arXiv 2506.02475) | Exact algebra; hardware not stated | ~18% in a PyTorch implementation; the derivation behind row 25 |
| 27 | vLLM RFC #55697 / PRs #55873, #55875, #55876, "Application-Directed Prefix Checkpoints for Hybrid GDN/Mamba" | issue opened 7 Sep 2026, open; Discourse thread 9 Sep 2026 | https://discuss.vllm.ai/t/rfc-pr-stack-application-directed-prefix-checkpoints-for-hybrid-gdn-mamba-up-to-7-6x-speedup-on-l40s/2949.md , https://github.com/vllm-project/vllm/issues/55697 | verified | Batched two-phase grouped GDN prefill: all producers in one packed call, consumers copy the checkpoint rows and run their suffixes in a second packed call | Kernel part exact; marker token changes prompts (not usable); L40S | Packed multi-request GDN call: 1 producer + 16 consumers 12,698.95 -> 1,674.81 us (7.58x); 1 + 1: 1.39x (section 2.6) |
| 28 | Liou et al., "ReplaySSM" | arXiv 2610.13778, 9 Oct 2026; code github.com/Johnny-Liou/ReplaySSM | https://arxiv.org/abs/2610.13778 , https://tridao.me/blog/2026/replayssm/ | verified (new detail on a known work) | Decode buffers the last inputs and replays them instead of updating the state every token; GDN variant buffers corrected u, k and gate | "mathematically equivalent ... up to floating-point error"; gains at batch 256 (kernel 1.43-1.64x) | No decision change: no batch-1-8 gain reported; exclusion stands |
| 29 | NVIDIA cuDNN documentation, LinearAttention | docs, opened 2026-12-10 | https://docs.nvidia.com/cudnn/latest/operations/LinearAttention | verified | Library GDN / KDA / Mamba-2 ops with paged state pool (`state_indices`), `batch_invariant` option, plan levels | "Requires an SM100 / SM103 / SM107 GPU" (SM90 via another backend): not usable on SM80 | Two ideas to copy: launch "from C++" after 16 identical calls; `batch_invariant` = no split-K load balancing |
| 30 | NVIDIA Megatron-Core developer guide, "GDN elementwise fusion" | docs 0.20.0 | https://archive.docs.nvidia.com/megatron-core/developer-guide/0.20.0/developer/gdn_ew_fusion.html | verified | Two fused ops around the delta rule: pre (causal conv, SiLU, layout, Q/K L2 norm, head expansion, beta / decay prep) and post (output RMSNorm + SiLU gate) | Not bitwise ("correctness tests do not establish bitwise equivalence"); no numbers | The list of elementwise stages worth fusing around our GDN chunk kernel |
| 31 | NVIDIA blog, "Accelerating Mamba-2 with high-performance forward-pass kernels in NVIDIA CUDA Tile" | 19 Oct 2026 | https://developer.nvidia.com/blog/accelerating-mamba-2-with-high-performance-forward-pass-kernels-in-nvidia-cuda-tile/ | verified | Three kernels; "the sequential dependence stays inside a single grid point"; intra-chunk matrix kept in registers | Exact; B300 only | 1.14-1.82x vs the Triton reference; same structure as row 24 |
| 32 | "Technical Report: AI-Assisted Gated DeltaNet Optimization on NVIDIA Blackwell" (team MSInfer) + UW SyFI contest post | arXiv 2607.16831, 18 Jul 2026; blog 28 May 2026 | https://arxiv.org/html/2607.16831 , https://syfi.cs.washington.edu/blog/2026-05-28-mlsys-kernel-contest/ | verified | MLSys 2026 FlashInfer contest, GDN decode + chunked prefill on B200: gate pre-scaling (q^T(gS) + delta (q^T k)), vectorised state loads, warp-local reductions; winners used a chunked WY rewrite | Exact algebra; sm_100 only | Negative results worth keeping: CUDA-graph replay and async prefetch regressed decode; "a step-change would require a chunked WY rewrite"; public kernel repos (github.com/kamahori/mlsys-contest-syfi-*) not read |
| 33 | "Tiled Flash Linear Attention" | NeurIPS 2025; arXiv 2503.14376; code github.com/NX-AI/mlstm_kernels | https://arxiv.org/abs/2503.14376 | partially verified (abstract) | Second level of sequence parallelism inside a chunk -> arbitrarily large chunks | Exact; training-oriented | None for inference at our chunk sizes |

### D. Per-step fixed overhead, CPU, front end

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + single-GPU + SM80? | What it would change for us |
|---|---|---|---|---|---|---|---|
| 34 | Vellaisamy et al., "TaxBreak" | IEEE ISPASS 2026; arXiv 2603.12465, 12 Mar 2026 | https://arxiv.org/abs/2603.12465 , https://arxiv.org/html/2603.12465v1 | verified | Splits host overhead into framework translation, CUDA-library translation and kernel launch path; null-kernel launch floor | Measurement; H100 / H200, eager PyTorch 2.10, no graph experiments | Floor per launch 4.707 us (H100) / 4.503 us (H200): our 6.9 us idle per kernel in graph mode is already near a floor, only fewer kernels help (section 2.5) |
| 35 | vLLM blog, "Keeping Agents Fast: High-Interactivity Decode with FlyDSL MonoKernels in vLLM" | 18 Nov 2026 | https://vllm.ai/blog/2026-11-18-flydsl-monokernels | verified | One persistent launch per group of dependent operator stages, tagged mailboxes, later weights prefetched during earlier work | Bit-exact over 300 graph replays (their test); AMD Instinct only | Evidence that graphs leave "GPU-side startup, drain, and completion costs": decoder layer 32 kernels (320 us) -> 2 (115 us) (section 2.5) |
| 36 | vLLM blog, "vLLM x TileRT: Specialized Decode for Latency-Critical Serving" | 14 Jul 2026 | https://vllm.ai/blog/2026-07-14-vllm-tilert-pd | verified | Separate TileRT decode node behind a KV connector, one in-flight request per node | No: second server, 8x B200, requires MTP | None |
| 37 | Yadav, Zhao, "Hybrid JIT-CUDA Graph Optimization for Low-Latency LLM Inference" | COMPSAC 2026 (per file name); code github.com/uwm-se/cuda-graph-llm | https://boyang.cs.uwm.edu/publication/compsac2026_CudaGraph.pdf | verified (PDF, 9 pages) | Static ops replayed from a graph, dynamic ops JIT; graphs re-captured asynchronously on a second stream | Exact; H100, LLaMA-2 7B, contexts <= 500 tokens | None at our context lengths (low value) |
| 38 | Ghosh, Nayak, Panwar, Basu, "PyGraph: Robust Compiler Support for CUDA Graphs in PyTorch" | arXiv 2503.19779, v3 22 Dec 2025 | https://arxiv.org/abs/2503.19779 | partially verified (abstract) | Compiler passes that widen graph coverage, remove parameter copies of graphed kernels, deploy graphs by cost-benefit | Exact; hardware not in the abstract | Method reference if small prefill shapes are graphed (idea N3): "more than doubles" the graph benefit over PyTorch 2 on 25 workloads |
| 39 | vLLM documentation, "Fusion torch.compile passes" | docs, opened 2026-12-10 | https://docs.vllm.ai/en/latest/design/fusions/ | verified | `enable_qk_norm_rope_fusion`: split QKV -> Q/K RMSNorm -> RoPE in one kernel; CUDA sm80+, "tested only on sm90 and sm100", off by default | Exact; SM80 untested | 2-3% end to end claimed; the docs' own remark that Inductor can generate a faster fused kernel points at `combo_kernels` first |
| 40 | PyTorch blog, "Portable vLLM Model Inference Kernels in Helion" | 10 Jun 2026 | https://pytorch.org/blog/portable-vllm-model-inference-kernels-in-helion/ | verified | `combo_kernels: True` fuses independent Inductor kernels into one launch; `max_cudagraph_capture_size` raised to 8192 so every path is graph-captured | Exact; H100 / B200, FP8 model | Recipe for graph-capturing prefill shapes; without graphs "tens of microseconds of CPU overhead per kernel launch"; gain there ~1.05x |
| 41 | TensorRT-LLM tech blog, "Tuning CUDA Graph Batch Sizes for Higher Output Throughput" | page updated 8 Dec 2026 | https://nvidia.github.io/TensorRT-LLM/latest/blogs/tech_blog/blog20_Tuning_CUDA_Graph_Batch_Sizes_for_Higher_Output_Throughput.html | verified | Cost model of captured sizes: ~10 MB per graph, 23 graphs in 10.77 s, padding to the next size wastes up to 50% | Exact; GB200 | Budget for N3: every extra captured shape costs memory against our 24 GiB margin and start-up time |
| 42 | PyTorch blog, "SMG: The Case for Disaggregating CPU from GPU in LLM Serving" | 2 Jun 2026 | https://pytorch.org/blog/lightseek-smg/ | verified | Tokenisation / detokenisation moved to a Rust gateway (gRPC, tokens in / tokens out), two-level tokenizer cache incl. prefix-aware level | Exact; H100 | Prefix-aware tokenizer cache for sibling prompts; no per-token detokenisation numbers |
| 43 | "TokTier" | arXiv 2607.29678 v3, 6 Aug 2026; code github.com/asu-idi/toktier | https://arxiv.org/abs/2607.29678 | partially verified (abstract) | Exact stateful tokenisation: incremental repair around the append point | Exact ("zero divergence" over 17 tokenizer families, abstract) | 0.5-1.1 ms per request for 100K-3M characters vs our 91 ms per 120K-token prompt (idea N10) |
| 44 | "Characterizing CPU-Induced Slowdowns in Multi-GPU LLM Inference" | IISWC 2026; arXiv 2603.22774 | https://arxiv.org/abs/2603.22774 | partially verified (abstract) | CPU starvation delays kernel launches and tokenisation; persists with CUDA graphs | Measurement | Check the evaluator-like CPU allotment: adequate CPU cut TTFT 1.47-7.11x there |
| 45 | "Characterizing and Optimizing LLM Inference Workloads on CPU-GPU Coupled Architectures" | ISPASS 2025; arXiv 2504.11750 | https://arxiv.org/abs/2504.11750 | partially verified (abstract) | SKIP profiler, kernel-launch-queue-time metric; A100 / H100 PCIe vs GH200 | Measurement | None new |
| 46 | "SIMPLE" | arXiv 2512.00719 | https://arxiv.org/abs/2512.00719 | partially verified (abstract) | Sampling moved to a CPU-side decision plane (for TP / PP deployments) | Multi-GPU focus | None |

### E. Prefill chunk size

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + single-GPU + SM80? | What it would change for us |
|---|---|---|---|---|---|---|---|
| 47 | "GLM-5 Serving Parameter Tuning for OpenClaw" | arXiv 2607.02518 (the page lists a submission date of 27 Apr 2026) | https://arxiv.org/abs/2607.02518 | partially verified (abstract) | Empirical tuning of chunked-prefill size for 28-30K-token inputs on 16 GPUs | Exact; multi-GPU | Chunk size is not monotonic: 3072 beat 2048 and larger (0.43 -> 0.48 req/s, TTFT 8.98 -> 6.69 s) |
| 48 | Zhang, Zhu, Luo, Anandkumar, "MOM: Memory-Efficient Offloaded Mini-Sequence Inference" | arXiv 2504.12526, 16 Apr 2025 (submitted to COLM) | https://arxiv.org/abs/2504.12526 | partially verified (abstract) | Memory-critical layers processed in "mini-sequences" + KV offloading; identical outputs; single A100 80GB | Exact; A100 | Memory only (155K -> 455K context); chunk-size timing data not in the abstract |

## 2. The most applicable items in detail

### 2.1 PipeAxes (row 4): layer slicing of a wide prefill batch -> decode step protected from prefill chunks

**Claim (paper).** Token chunking couples three things to one knob (chunk size): stall length, GPU batch width and the
size of what is moved between stages. PipeAxes separates them: the scheduler admits a bulk prefill batch of N* tokens
(aligned to 64, capped at 4,096 on local PCIe) and each stage runs it a few layers at a time. The slice depth is
chosen from a GPU time budget B_gpu = min(0.35 ITL_SLO, 0.5 min(S, 0.5 ITL_SLO - T_cyc)), S = ITL_SLO - a_max - T_cyc,
with slices that "target preemption within 30-60 ms" (nine layers per slice on an RTX 4090, four on an RTX 3090).
Between slices the batch keeps two N* x H BF16 tensors (hidden state and residual; 64 MiB for an 8B model at 4,096
tokens); decodes run on their own CUDA graphs between slices. Measured cost of token chunking (their eq. 4:
tax = (k-1) / (1 + N/N_knee)): 128-256-token chunks add "25.2%-63.8%" compute on Qwen3-8B / 32B; on Qwen3-30B-A3B
(fixed 33.19 ms, 0.034 ms per token, knee 966 tokens) 512-token chunks add 133.6% and 128-token chunks turn 173.9 ms
into 1,202.6 ms. For slicing the 4,096-token test reports "Layer slicing adds none". End to end (two A800 80GB on
PCIe Gen4, Qwen3-32B, 15 short requests + eight 56-63K prompts, vLLM v0.23.0): p95 TTFT of the short requests
129.8 s (native vLLM) -> 512 ms. The paper does not claim bit-identical outputs (its quality test runs with an INT4
activation codec that is specific to the pipeline links).

**Inference (ours).** Our chunk model has the same shape: a prefill-carrying step costs a fixed ~20 ms + 0.25 ms per
1000 cached tokens (plus dequantisation), so cutting a 7,616-token chunk into k token chunks pays that k times
(I-02 measured -31%; I-19 banking exists to avoid it). Layer slicing pays it once per chunk. A full chunk at 200K
context is 0.588 + 1.03 = 1.62 s; by our fit about 1.03 s of it is the 8 attention layers (~129 ms each) and
0.59 s the token-linear part (~18 ms per layer). With slices of one attention layer or a few GDN layers the longest
uninterruptible piece is ~130-150 ms instead of 1.6 s, and a decode step (15.7 ms) or a light step for a ready
follower can be placed after any slice. The number of decode-only weight passes needed for a given TPOT budget does
not change (the decode row still needs its own weight pass unless it rides on the chunk), so this is
throughput-neutral: what changes is the *worst gap* and the end effects that banking cannot amortise (last tokens
of an answer, short answers, followers that become ready while a chunk runs: findings D3-D6 of the v1.3.0
forensics). Slicing is a reordering of the same per-row operations, so we expect the prefill rows to be unchanged
(to be tested bitwise). Evidence gap: the paper only runs 2-4 GPU pipelines; single-GPU benefit is untested there.
The local recommendation "layer-sliced prefill" (from the layered-prefill paper) now has a measured overhead figure
and a budget formula.

### 2.2 Threshold-Based Exclusive Batching (row 2): when mixed steps lose

**Claim (paper).** Per-iteration time is modelled as alpha + beta * n_tok with separate coefficients for prefill-only,
decode-only and mixed batches. In mixed batches GEMM time is "largely invariant to r" (decode ratio) while attention
time "grows with r"; "co-locating prefills and decodes intensifies bandwidth contention and disproportionately
inflates Attention latency". The marginal cost of a mixed batch exceeds the pure-decode cost at r ~ 20% on an RTX PRO
6000 (1.792 TB/s, 252 TFLOPS) but only at r ~ 80% on an H200 (4.8 TB/s). Exclusive batching (EB) runs either a
prefill batch or a decode batch and switches to prefill when k decode slots are idle; the base threshold solves
theta0 / (1 - theta0) + ln(1 - theta0) = p0 alpha_p / alpha_d. Results (vLLM, BF16): up to +41.9% throughput (L40S,
WildChat, Qwen3-8B: 14.70 vs 10.36 RPS); RTX PRO 6000 Qwen3-8B +7.9% on average (LongBench +3.7%); H200 +1.5% /
-2.9%. Goodput at concurrency 512 (TTFT < 10 s, TPOT < 100 ms): EB+ 80.3%, EB 77.3%, mixed 5.8%. During a prefill
batch "no tokens are generated"; SLO-aware switching is left as future work.

**Inference (ours).** By absolute bandwidth the RTX PRO 6000 (1.792 TB/s) is the closest published analogue of the
A100 40GB (1.555 TB/s). By compute-to-bandwidth ratio it is not (252 TFLOPS / 1.792 TB/s = 141 FLOP per byte
against 312 / 1.555 = 200 for the A100), so the transfer of the r ~ 20% crossover to our card is an assumption to
be measured, not a result. With that caveat the paper supports two of our choices rather than overturning them:
full-chunk banking (prefill phases without paying mixed-step inflation every step) and decode-only steps as a
first-class step type. What it adds is (i) a closed form for the switch point in
place of a tuned banking constant and (ii) a concrete thing to measure: the marginal cost of a decode row riding on
a full chunk (their attention-inflation term). Our decode rows are 1-8 against 7,616 prefill rows (r ~ 0.1%), far
below their crossover, so riding should stay cheaper than a separate 15.7 ms step; if the measured marginal cost
exceeded that, chunk steps should carry no decode rows at all. EB as published is not SLO-safe for us (a 1.6 s chunk
is 100 decode steps); it needs the per-request allowance we already keep.

### 2.3 Elvinger et al. (row 1) and Vitamin-E (row 3): what a concurrent decode lane costs

**Claim (row 1).** On an H100 NVL (132 SMs), Llama3.1-8B decode at batch 8 with 16,384-token prompts: P90 TBT 16.9 ->
22 ms as a co-located copy kernel grows from 34 to 136 thread blocks ("up to 1.3x"); restricting decode to under
half of the SMs costs "a 1.19x" TBT slowdown (full-GPU baseline 14.2 ms). Block-scheduler head-of-line blocking:
Llama3-8B P90 TBT 7.53 -> 16.56 ms next to a kernel with long-running blocks, because "decode execution is delayed
until the sleep kernel completes". "Simply scheduling two kernels on the same GPU does not ensure colocation"; MPS
"does not enforce mutual exclusion of SMs between MPS clients"; kernels on disjoint SMs "can still contend for L2
capacity and L2 and global memory bandwidth"; "Achieved occupancy can be misleading". L2 pollution peaks at 2.15x for
a 16 MB footprint. Recommendations: per-kernel scheduling, colocation-friendly kernel variants, kernel
preemptibility. Time slicing and preemption were not measured.

**Claim (row 3).** A physical context is a green context plus streams; a pre-created buddy-style pool avoids
set-up on the dispatch path (p95 of a BF16 GEMM on H200: native 404 us, on-demand creation 2.069 ms, hierarchical
pool 407 us; pool memory 1,163 MiB GPU at the largest configuration). Emulated resource-driven reshaping of the
work decomposition changed the greedy token in "five of 100 repetitions"; with immutable launches the logits were
bitwise identical. TPOT-First (standing exclusive context for decode) cut TPOT SLO violations by 21.2-46.1% on
SGLang + Llama-3.1 but "may delay prefills" (TTFT violations 4.33% -> 6.37% on BurstGPT).

**Inference (ours).** Three consequences for the open item "concurrent decode stream" (I-05). (1) Plain streams
are not a decode lane: a prefill attention kernel with long-running blocks reproduces the 2.2x head-of-line case,
which fits our two-stream result (prefill 1.315x slower, 8.5% net). (2) With green contexts the decode step would
be expected at ~1.2-1.3x of 15.7 ms (19-20.5 ms) *if* the H100 ratios transfer; our decode step is more
bandwidth-bound than theirs (10.6 of 14.4 busy ms is weight streaming) and a long-context prefill also streams KV,
so the A100 number may be worse. The TPOT ratio would then be ~1.3x instead of chunk-sized stalls, at the price of
slower prefill. (3) The lane must keep the launch geometry of every decode kernel fixed (our split-KV decode
already fixes its launch per batch size; cuBLAS under a smaller SM count is not under our control), otherwise the
tie questions (held-out ratio 0.2) get one more source of load-dependent flips. Memory for a second context
competes with the 24 GiB margin (the paper's 1,163 MiB is for a whole pool; a two-context figure is not given).

### 2.4 Hopper utilisation study (row 11) and near-free parallelism (row 12): rows per weight pass, warm prefill

**Claim (row 11).** vLLM + FlashAttention-3 + cuBLASLt on an H100 NVL, BF16. Decode: the 64-row tensor-core fragment
is filled 1.56 / 3.12 / 6.25 / 12.5% at batch 1 / 2 / 4 / 8; dense decode GEMMs keep ~9.4% of SMs busy at ~7.9% of
the compute speed of light and ~64% of the DRAM one; wave quantisation wastes ~19.5% of SM-slots in decode (0.2% in
cold prefill); for Llama-3-8B the QKV GEMM leaves 36 of 132 SMs idle and none of 59 producible tile configurations
fills the 132 SMs evenly; "cuBLASLt selects kernels stably, and the selected kernels remain inefficient". Launch
overhead is estimated at ~30% of decode time. Cold prefill is 73-97% SM-busy (mean 92%); **warm prefill (cached
prefix) only 8-73% (mean ~33%)**: "Warm prefill behaves more like decode than cold prefill". A persistent decode
kernel "leaves eta_M unchanged, because it adds no token rows"; the batch at which decode stops being
bandwidth-bound is B* ~ 25-49. Recommendations: raise the row dimension; schedule decode and warm prefill
separately from cold prefill.

**Claim (row 12).** N_max(eps) = max{N : T(N) <= (1+eps) T(1)}, reported at eps = 0.2. Dense FFN: N ~ rho * s / (2b)
with rho = peak FLOP/s over bandwidth (A800: 312 TFLOP/s, 2.039 TB/s, rho 153.0), s bytes per element, b batch.
"Attention NFP is governed by backend query-tile granularity" and is nearly constant in the cached length; the
idle-compute intuition "can over-predict by up to 23x".

**Inference (ours).** (1) Our decode GEMV path (84-88% of the read bandwidth, M=4 as fast as M=1) is far above the
stock numbers of row 11, so the remaining decode GEMM headroom is what our measurement says (10.5 ms against 8.9 ms
at 100%), not the paper's 64%. (2) Rows are the only legal way to get more tokens per weight pass: for BF16 on the
A100 40GB the formula gives rho * s / (2b) ~ 200 rows before the dense part leaves the bandwidth-bound regime, the
measured Hopper crossover is 25-49, so the honest expectation for our kernels is tens of rows, to be measured as
T_gemm(M) for M = 8 ... 256. That is the row budget of a light step. (3) The "warm prefill" finding is the kernel-
level reason behind `READY_FIRST`: a follower whose book prefix is cached has a few hundred to a few thousand new
rows and behaves like decode (launch- and bandwidth-bound), so it belongs with the decode rows in a light step, not
behind a banked chunk. (4) The fragment-fill mechanism is SM90 GMMA and does not apply to SM80 `mma.sync` tiles;
wave quantisation and tile selection do (108 SMs).

### 2.5 MonoKernels (row 35), TaxBreak (row 34), batch-1 decode gap (row 10): per-step fixed cost

**Claim (row 35).** A MonoKernel "combines multiple dependent operator stages inside a single GPU kernel launch".
DeepSeek-V4.1-Flash decoder layer: 32 kernels (320 us) -> 2 (115 us). GLM-5.2 decode step in graph mode: ~2,459 ->
~210 kernels; batch 1 13.70 -> 5.92 ms (2.31x), batch 8 17.33 -> 11.44 ms (1.51x) on 8x MI350X. "HIP graphs reduce
CPU launch overhead but not GPU-side startup, drain, and completion costs." Bit-exact over 300 graph replays. AMD
Instinct only.

**Claim (row 34).** Null-kernel launch floor 4.707 us (H100 host) / 4.503 us (H200 host); per-family residuals
0.32-1.88 us (cuBLAS GEMM highest); ~13.7 us host orchestration per kernel for GPT-2 on H200 in eager mode; 847.5
to 9,305.3 kernels per output token depending on the model; a faster host CPU cuts orchestration by 10-29% and end
to end by up to 14%. No CUDA-graph experiments.

**Claim (row 10).** Eager batch-1 decode reaches a median 0.275 of spec bandwidth on an A100-80GB SXM4 (28.20 ms per
step for Qwen-2.5-7B at 8,192 context), 0.260 on H100, 0.694 on L4. CUDA graphs on H100: 14.83 -> 11.78 ms (1.259x,
~3.05 ms of host overhead per step, ~281 kernels per step); on L4 1.028x. Caveat: two tables of the paper disagree
on one A100 figure (27.4% vs 0.312), and the A100 was not run with graphs.

**Inference (ours).** Our decode-only step idles 3.1 ms across 448 kernels = 6.9 us per kernel *in graph mode*,
i.e. already the GPU-side per-kernel cost that row 35 says graphs cannot remove and of the size of the launch floor
of row 34. The only lever left is the kernel count. The step has 32 layers and ~14 kernels per layer; fusing the
stages between the weight GEMVs (norms, residual adds, activations, RoPE, the GDN decode state update, gather /
scatter) is the SM80-feasible subset of a MonoKernel. A full persistent kernel with weight prefetch is not needed
for the bound: halving the kernel count would return ~1.5 ms of 15.7. The same reasoning says graph-capturing the
~800-1,100 kernels of a full chunk is worth ~0 (98% busy), while the *small* prefill-carrying step (80-89% idle in
the GDN path) is where graphs or fusion pay.

### 2.6 GDN / Mamba-2 chunk kernels (rows 24, 25, 26, 27, 29, 30): the small-chunk GDN path

**Claim (row 24).** The five Mamba-2 SSD prefill kernels (chunk cumsum, BMM, chunk state, state passing, chunk scan)
fused into one Triton kernel: **1.50x-2.51x on A100 and H100** at kernel level; 8-13% end to end for Mamba-2 2.7B at
batch 1 and 128K tokens; ~20% at 1K context, "likely due to the reduced kernel launch overhead". Technique: one
thread block per chunk runs the three large steps; the sequential state passing across chunks is ordered with
atomics (< 3% of warp stalls); blocks are launched chunk by chunk so that all heads of a chunk start before the
next chunk; the chunk-size optimum moves 256 -> 128 after fusion; the fused kernel is "effectively L2-bound rather
than DRAM-bound". With exact dtypes 99.696% of the elements are bit-identical; a relaxed variant (fp16
intermediates, ~16% faster) only 67.3%. It "also applies directly to linear attention, since the SSD formula reduces
to the linear attention update when A = 1".

**Claim (rows 25, 26).** The gated coupling matrix is a similarity transform of the ungated one (N = G M G^-1), so
one triangular solve is reused and the per-chunk exponentials go into a diagonal scaling; the inference kernel
("fusemaxxed") fuses kkt + solve + WY. H100, bf16, B = 1, FLA commit f52529e as baseline. Dh = 256, H = 8 (our head
shape): 1K tokens 0.453 -> 0.323 ms (1.40x), 8K 0.717 -> 0.641 ms (1.12x), >= 16K about 1.00x / 0.95x. Dh = 128,
H = 16: 1.39x / 1.40x / 1.32x / 1.08x at 1K / 2K / 4K / 8K, 0.94x at 128K. Auto-dispatch to the fused kernel for
T <= 8K. PR #797 is closed without a merge shown; automated review found a normalisation that cancelled only on one
path (fixed by the author), left the equivalence checks of the test plan unticked, and flagged that the fused paths
assume equal key and query head counts.

**Claim (row 27).** Batched two-phase grouped GDN prefill (PR #55876, open): 1 producer + 16 consumers (1,536
tokens) 12,698.95 -> 1,674.81 us (7.58x); 1 + 1: 2,146.41 -> 1,548.13 us (1.39x); latency grows 8.4% from 1 to 16
consumers. Qwen3.5 35B-A3B on an L40S, kernel microbenchmark; the end-to-end figures of the RFC (5.9 -> 12.4 or
13.8 QPS) depend on the marker token and are not transferable. A maintainer raised concerns on the kernel PR; the
stack is waiting for architectural alignment.

**Claim (rows 29, 30).** cuDNN's LinearAttention launches "from C++" once a call with the same shapes "has run 16
times", offers a `batch_invariant` mode ("Each sequence's results are bitwise independent of the batch
composition") and a paged state pool; it requires SM100-class GPUs. Megatron-Core fuses the elementwise stages
before (causal conv, SiLU, layout, Q/K L2 norm, head expansion, beta / decay preparation) and after (output RMSNorm
+ SiLU gate) the delta rule, without bitwise equivalence.

**Inference (ours).** Our measurement (7 FLA kernels of 18-30 us separated by Python, ~1.0-1.2 ms per layer whatever
the chunk below ~2K tokens, 24 layers -> 24-28 ms per step) says the small-chunk GDN path is ~95% launch / Python
time. The kernel-time gains above (0.13 ms per layer at 1K tokens in row 25) are therefore the small part; the
large part is one launch per layer (or per group of layers) without Python in between: a fused chunk kernel in the
style of row 24 (state passing inside the kernel), the pre / post elementwise stages of row 30 folded in, all
requests of the step packed in one call as in row 27, and no per-request Python between the chunk kernel and the
state scatter (the 47% idle of a 4-request sibling step). Above 8K tokens none of the sources shows a gain, which
matches our full-chunk steps being 98% busy: this is a light-step item (ready followers, sibling steps, micro
slices), not a full-chunk item. Row 25's code is not adoptable as is (unmerged, open equivalence checks); the
algebra of row 26 is.

### 2.7 PAT (row 13), CoDec (row 14): shared-prefix decode attention for sibling decodes

**Claim (row 13).** On an **A100-SXM4-80GB**, as a vLLM v0.9.0 backend (~3k lines CUTLASS / CuTe): queries are packed
by shared prefix (block table -> prefix tree, split / merge by a profit model); each pack runs with a tile (m, n)
out of 11 valid A100 configurations (m = smallest feasible >= query count, n from an offline decision tree on KV
length), each configuration on its own CUDA stream, long packs split, partial results merged by an online-softmax
kernel in FP32. Attention latency -53.5% on average; -67.8% vs FlashAttention and -52.1% vs FlashInfer on
shared-prefix configurations; without shared prefixes +1.6%; a fixed tile size costs +39%, serial instead of
multi-stream execution +4.8%; TPOT -17.0-93.1%. head_dim 128, FP16, paged KV, GQA. Exactness is argued from online
softmax; no equivalence test is reported. Row 14 (abstract): 1.9x decode attention and 120.9x fewer memory
accesses vs FlashDecoding.

**Inference (ours).** Decode rows of the same book (questions of one prefix family decoding together) read the
same ~100-200K-token KV once per row and layer today. In the profiled 2-row decode-only step attention is 3.5 ms of
14.4 busy ms, and the step p50 is the same with one row and with two, so at <= 2 rows the gain is bounded by
~1-1.5 ms per step and may be invisible; it grows with the number of sibling rows (4-8 short answers of one family
sprinting together). A port needs head_dim 256, int8 records with fused scales and our LSE-merge convention; PAT's
A100 tile table is for head_dim 128 and does not transfer.

## 3. Ideas we have not implemented, ranked

All predictions are for the A100 under the 24 GiB rule and are falsifiable by the named measurement. Risk =
implementation risk (size, engine intrusion, exactness exposure). None is measured; several refine items that are
already OPEN locally (marked).

### Idea list

- **N1. Layer-sliced full chunks with decode / light steps between slices** (rows 4, 2; refines the local
  "layer-sliced prefill" recommendation). A banked 7,616-token chunk runs as slices of one attention layer or a few
  GDN layers; hidden state and residual stay on the GPU; the controller may insert a decode graph step or a
  ready-follower step after any slice, from the same per-request allowance.
  Prediction: (i) with zero inserted steps a sliced chunk costs <= 2% more than the unsliced chunk (0.588 s +
  0.516 s per 100K context); falsified if > 5%. (ii) The largest gap between two tokens of a running decode during a
  prefill-carrying phase at 200K context falls from >= 1.6 s to <= 0.2 s. (iii) W03 makespan within +-2% of the
  banked build at equal kappa; worst TPOT and TTFT ratios of the burst drop by >= 2x (the end effects of banking).
  Risk: high. Re-entrant model forward (per-layer generator), a chunk that is "in flight" across engine steps in the
  scheduler and the KV / GDN state bookkeeping; ~1-1.5K lines in the runner and controller; prefill rows must be
  bit-identical to the unsliced chunk (test). The paper's evidence is multi-GPU only.
- **N2. One-launch, request-packed GDN path for small chunks** (rows 24-27, 29, 30). Fused chunk kernel (WY form with
  the similarity-transform algebra, state passing inside the kernel), elementwise pre / post stages fused, every
  request of the step in one packed call, state scatter as one indexed operation.
  Prediction: GDN time of a prefill-carrying step below 2K new tokens falls from 24-28 ms to <= 8 ms (24 layers x
  <= 0.33 ms, the kernel time of row 25 at Dh 256); idle share of a 4-request sibling step from 47% to <= 15%;
  no change (+-2%) for full chunks. Falsified if the small step stays above 15 ms of GDN time.
  Risk: medium. Custom Triton / CUDA kernel on SM80 at Dh 256 (no published SM80 reference), fp32 state layout
  unchanged, equivalence to FLA within floating-point reassociation must be shown on all 24 layers; fallback to FLA
  on failure keeps exactness.
- **N3. Light step = decode rows + ready-follower / micro-slice rows under a row budget, graph-captured** (rows 11,
  12, 19, 38, 40, 41; needs N2 and the packed q-tail dequantisation path). Capture CUDA graphs for a handful of
  small prefill shapes (row counts in whole query tiles) so that a decode step can carry M* extra rows; M* = largest
  M with T_gemm(M) <= 1.2 T_gemm(1).
  Prediction: T_gemm(M) stays <= 12.7 ms up to M >= 32 (formula says ~200, Hopper measurement 25-49); a light step
  with 64 follower rows at 100K context costs <= 25 ms (decode-only 15.7 ms); TTFT of a ready follower <= 2 light
  steps after it becomes ready, without waiting for a banked chunk. Falsified if T_gemm(32) > 12.7 ms or the light
  step exceeds 35 ms.
  Risk: medium-high. Each captured shape costs memory (row 41: ~10 MB per graph for another model) against a margin
  of ~0.5-1 GiB and start-up time; our prefill attention path is not graph-safe today; padding waste.
- **N4. SLO-bounded exclusive switching rule** (row 2). Replace the tuned banking condition by the threshold of row 2
  extended with the per-request slack we already track; chunk steps carry decode rows only if the measured marginal
  cost of a riding row is below a separate decode step.
  Prediction: marginal cost of one decode row on a full chunk at 200K context <= 6 ms (attention + dequantisation),
  i.e. riding stays right; the closed-form threshold reproduces the tuned banking point within 10% and removes
  >= half of the 3.6-4.7 s "policy" decode-only time. Falsified if the marginal cost is > 15.7 ms (then strip
  decode rows from chunk steps) or the policy time does not move.
  Risk: low (controller only, measurement first).
- **N5. Kernel-count reduction of the decode step** (rows 34, 35, 10, 39, 40). Fuse the non-GEMV stages per layer
  (`combo_kernels` first, hand-written kernels where Inductor does not fuse; QK-norm + RoPE fusion on the 8
  attention layers).
  Prediction: 448 -> <= 224 kernels gives a decode-only step of <= 14.2 ms (from 15.7); W03 decode-only time 85 ->
  <= 77 s (+3% QPS), and every TPOT / TTFT ratio that is paced in decode steps gains ~10% margin. Falsified if the
  idle time per kernel rises as the count falls (idle not proportional to launches).
  Risk: medium. Touches the compiled graph of every layer; bit changes in elementwise fusion are possible (row 30
  says so for the NVIDIA fusions) and would need the accuracy gates and the tie questions re-run.
- **N6. Decode lane on a green context** (rows 1, 3; refines I-05).
  Prediction: with 25-35% of the SMs reserved for decode, the decode step is <= 1.3 x 15.7 = 20.5 ms while a full
  chunk runs, the chunk slows by <= 1.35x, and the saturated makespan changes by -5% ... +5%. The item is worth
  building only if the decode step stays <= 20.5 ms *and* the chunk slowdown is <= 1.2x; our two-stream result
  (1.315x) predicts it fails the second condition.
  Risk: high. Second context in the engine process, graphs per context, extra memory, library kernel selection
  under a smaller SM count (row 3: geometry changes can flip a greedy token).
- **N7. Shared-prefix decode attention for sibling rows** (rows 13, 14).
  Prediction: decode attention of a step with b >= 4 rows of one book falls by >= 40% (PAT: -52.1% vs FlashInfer on
  an A100); at b = 2 the step changes by < 1 ms. Falsified if the 1-row vs 2-row attention time already differs by
  < 0.5 ms (then nothing to share).
  Risk: medium (head_dim 256 int8 port, merge convention, graph-safe launch).
- **N8. Fused LM head + argmax** (row 17). The 2.03 GB head is read once and only the arg max leaves the kernel.
  Prediction: <= 0.3-0.5 ms per decode step (2-3%); falsified if the current head + sampler time is < 1.6 ms.
  Risk: medium for little gain: exact only in the greedy form (same arg max up to summation order, ties exposed);
  for temperature > 0 the fused sampler draws other random numbers than the stock one, i.e. other outputs.
- **N9. Mask-free interior tiles and tile retune of the prefill attention at head_dim 256** (rows 20, 16, 11).
  Prediction: if any cached-context tile still executes mask code, removing it gives up to the 32% of row 20 on the
  attention part; otherwise ~0. A retune at the capped clock is worth <= 5% of the attention time (0.516 s per 100K
  per chunk). Risk: low-medium (kernel variant + bit-identity test).
- **N10. Prefix-aware incremental tokenisation for sibling prompts** (rows 42, 43).
  Prediction: tokenisation of a follower whose book prefix was tokenised drops from ~91 ms to <= 5 ms; burst TTFT of
  the last-arriving followers improves by <= 0.1-0.3 s; makespan unchanged. Risk: low-medium (must be token-exact at
  the splice; prompts arrive templated, the cache key is the raw prefix string).
- **N11. Fixed launch geometry independent of load for the answer-deciding steps** (rows 3, 6, 7, 29). Same tile /
  split-KV plan and chunk boundaries for a request whatever else runs.
  Prediction: repeated runs of the held-out tie question give the same first token in 10 of 10 runs at different
  loads (today it flips). It does not predict agreement with the reference (a tie stays a coin toss against another
  engine). Cost bound from row 6: fixed-shape decode 19.4 -> 32.6 ms at batch 32; disabling split-KV 15-41%.
  Risk: medium; throughput-negative; no accuracy gain against the reference can be promised.

### (a) Ranked by effect on the decode stall caused by prefill (TPOT ratio; ready-follower TTFT)

1. **N1** layer-sliced chunks: bounds the stall at one slice (~0.15 s at 200K) at no throughput cost by the paper's
   and our cost model.
2. **N3 + N2** cheap light steps: make "ready first" and short-answer sprints cost a ~20-25 ms step instead of a
   24-28 ms + dequantisation step or a wait behind a chunk.
3. **N6** green-context decode lane: removes the stall entirely if it passes its gate; the evidence (rows 1, 2 and
   our 8.5%) says it probably does not pay on a bandwidth-bound decode.
4. **N4** switching rule: fewer and better-placed policy waits; small.
5. **N5** shorter decode step: ~10% more margin on every paced ratio.

### (b) Ranked by effect on saturated throughput (W03-like burst)

1. **N5** kernel-count reduction: ~3% at half the kernels (upper bound 3.1 ms x ~5,400 steps = 17 s, ~7%, if all
   idle went away).
2. **N9** prefill attention tiles: <= ~2-4% (attention is ~45% of a full chunk, kernel at ~66% of the capped peak).
3. **N7** shared-prefix decode attention: 0-2% (needs >= 4 sibling rows to matter; W03 averages 1.75 rows).
4. **N8** fused LM head: <= ~1%.
5. **N3 / N2**: ~0-2% in W03 (52-58 s of the decode-only time is capacity-blocked and cannot carry prefill rows;
   sibling steps are 4-23 per run), larger where decode steps run with free KV pool.
6. **N1, N4, N10**: ~0 (validity items). **N6**: sign uncertain. **N11**: negative.

Not changed by this survey: ReplaySSM (no gain at batch 1-8), TileRT-style decode nodes (second server, MTP),
InnerQ (another quantiser), POD-Attention as shipped in FlashInfer (row 5), cuDNN LinearAttention (no SM80),
CUDA-graph capture of full chunks (98% busy already).

## 4. Looked for but not verified

| Item | Why it is not in the table |
|---|---|
| A 2025-2026 successor of NanoFlow (operator-level co-scheduling on one GPU) | Searches returned only the systems already in the local docs; none found |
| Kernel preemption / cooperative yield inside a long attention kernel | Only a search snippet for "Valve" (arXiv 2604.07874); page not opened |
| A100 / SM80 attention kernel study at head_dim 256 (tile sizes, split-KV) | None found; PAT and the NVIDIA posts are head_dim 128 |
| Measured A100 40GB decode GEMV bandwidth benchmark | Only datasheet-level pages found; row 10 is the 80GB SXM4 card in eager mode |
| Per-token detokenisation / SSE cost measurement; 2026 per-step CPU profile of vLLM | None found beyond the 2024 vLLM blog already in the local docs; row 42 has throughput only |
| Free-threaded Python for the vLLM engine core | None found |
| vLLM Triton unified attention: NVIDIA decode segment rule and int8 scale placement | The API index page was opened (https://docs.vllm.ai/en/latest/api/vllm/v1/attention/ops/triton_unified_attention/) but shows docstrings only (AMD split-KV helpers, quantisation modes 0-3); source not read |
| MLSys 2026 FlashInfer contest winning GDN kernels (WY-form, tile sizes) | The team post and the MSInfer report were opened (row 32); kernel internals are only in the repositories, not read |
| TileRT internals (github.com/tile-ai/TileRT) | Repository not opened; blog (row 36) does not describe kernels |
| DuoPD (2610.26131), EAServe (2609.31551), LLM-42 (2601.17768), MpFA (2609.33135), SketchSSM (2609.33051), VecInfer (2510.06175), INT8 KV study (2601.04719), Qrita (2602.01518), PAPI (2502.15470), FPGA GDN decode (2603.05931), "Harness Engineering for LLM-Driven GPU Kernel Generation" (2607.17979), "God Does Not Play Dice" (2610.36623), kernel-free Mamba-2 (2603.09555), SLIM (2607.29575), Gated DeltaNet-2 (2605.22791), Momentum DeltaNet (2605.05838), Long-Context Attention Benchmark (2510.17896, training-oriented) | Seen in search results only, or opened and found off-topic; not read far enough to cite a number |
| Mamba-3 (2603.15569) kernel details | Abstract has no kernel content; appendix not read |
| RWKV-7 serving kernels | Only the model paper (2503.14456) in snippets; no serving-kernel work found |
| NVIDIA TensorRT-LLM chunked-prefill post; SARATHI (2308.16369) chunk-size figures | Search snippets only |
| Vitamin-E "4% token mismatch" and row 9 "151.66% at P95" | Search-snippet figures that the opened pages do not contain; not used (the opened Vitamin-E page says five of 100 repetitions) |
| ConfluxServe hardware and mechanism details (row 8), CoDec hardware (row 14), PyGraph speedups (row 38) | Abstract only; full text not read |
| Figure-only data: latency vs row count in row 12, drift magnitudes in row 3 | In figures / appendices beyond the fetched text |

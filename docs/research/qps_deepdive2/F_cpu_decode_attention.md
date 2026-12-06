# F. CPU-assisted (heterogeneous) decode attention: lossless release of GPU KV held by long-output decodes

Track F of deep-dive round 2, written 2026-12-06. Question: can a summary request, which decodes 600-1200 tokens over a
100-209K-token book, keep its attention-layer KV in host DRAM and compute its decode attention on the CPU (8 attention
layers only; the GDN state stays on the GPU), overlapped with GPU prefill, so that its book stops occupying the 24 GiB
pool *without* K3's accuracy loss?

**Labels.** VERIFIED = I read it in the code or paper. UNVERIFIED = not confirmed. [SRC] = local source, vLLM v0.34.0
at `~/src-cache/vllm-v0.34.0`. [DEV] = measured on the dev box (Ryzen 7 9800X3D, Zen5; **CPU microbenchmark only,
relative/functional, not an EPYC or A100 number**). [EST] = my estimate, formula given. [SIM] = the project model
`benchmarks/sim/hard_sim.py` as quoted in `docs/design/hermes_v3_design.md` §7-8. Nothing here ran on an A100 or an EPYC.
Cloned code (shallow, read as data) is under `/tmp/claude-1000/trackF/`: NEO @ 33e4a0f, MagicPIG @ ac9aa36.

---

## 0. Summary

1. **The technique fits our case better than it fits the papers' own cases.** NEO, FastDecode and APEX overlap CPU
   attention for *many short* decodes with GPU decode work. That overlap is fragile: NEO loses to the baseline when
   outputs are short, and APEX's gains level off past ~600 output tokens. Our case is different: a few very long
   decodes running beside a **GPU prefill chunk**. Inside one attention layer, the GPU's prefill attention for an
   8192-token chunk at context p takes **≈0.86 µs·(p+4096)**, i.e. 3.5 ms at p=0, 31 ms at 32K and 90 ms at 100K
   [EST from the brief's 5.1 s/110K-book]. The CPU needs 3.6 ms per layer for one 209K summary and 14 ms for four
   [EST]. The CPU therefore fits inside the **same layer's** GPU prefill-attention window from the second chunk of a
   book onward. No cross-layer or sub-batch pipelining is needed.
2. **The CPU cost is set by bandwidth.** Per decoded token and summary, the CPU reads N×16 KiB of FP8 KV: 1.64 GB at
   100K, 3.42 GB at 209K. One Zen3 socket at an achievable ~120 GB/s gives **13.7 ms/token (100K) and 28.5 ms/token
   (209K)**; four 209K summaries take 114 ms/token; two sockets halve these [EST]. The ~120 GB/s comes from
   FastDecode's measured 68% of the bandwidth of an EPYC 7452 (Zen2) [VERIFIED paper text].
3. **FP8→FP32 on AVX2 is affordable but not free.** I wrote and checked (max abs error 1.3e-6 vs an FP64 reference) an
   AVX2+FMA+F16C kernel with no AVX-512 instructions (0 zmm in the binary), for GQA 16/4 and head_dim 256 over
   E4M3. It decodes with the same pseudo-FP16 + `vcvtph2ps` trick as vLLM v0.34's own CPU backend.
   - It runs at **9.3 GB/s per Zen5 core at 5.2 GHz**, ≈0.56 cycles per KV byte [DEV].
   - The FP8 bit manipulation is **~17%** of kernel time: a variant without it runs at 11.2 GB/s [DEV].
   - Scaled to Zen3 at ~3.1 GHz, that is **~4-5.5 GB/s per core** [EST]. A socket is memory-bound only with
     **≥24-28 cores**: 16 cores give ~65 GB/s and 8 cores ~35 GB/s.
   - **The container's CPU allotment is the deciding unknown.**
4. **Sync without blocking the launch thread, compatible with v0.34 piecewise graphs.** Attention is a splitting op
   (`unified_attention_with_output` ∈ `CompilationConfig._attention_ops`, `vllm/config/compilation.py:925`) and mixed
   batches run PIECEWISE. At op time:
   - Enqueue on a side stream: event-wait(Q ready) → D2H(Q rows) → `cudaLaunchHostFunc`(CPU attention on a private
     NUMA-pinned pool) → H2D(O, LSE) → event.
   - The main stream runs prefill and tail attention, then waits on that event and runs `merge_attn_states`.
   - Neither the Python thread nor the GPU stalls unless the CPU is late.
   - Decode-only steps that have CPU rows are moved from FULL to PIECEWISE in `CudaGraphManager.dispatch`
     (`vllm/v1/worker/gpu/cudagraph_utils.py:558`).
5. **The design is K3-exact.** K3 already builds per-row decode views and releases blocks. Here the GPU keeps only the
   tail (the last prompt blocks plus generated tokens), the CPU covers *exactly* the released blocks, and the two
   partial results are merged with an exact log-sum-exp (LSE) merge. That is the dense half of MagicPIG's
   GPU-window + CPU + LSE pattern. Attention stays exact (FP32 accumulation), so **no accuracy loss and no per-request
   60% floor risk**.
6. **[EST/SIM] QPS on sample-burst: ≈0.30.** That is +6% vs the current K3 setting (max(64K, 50%), 0.2832 [SIM]),
   ≈+16% vs v3 (0.2603), and about equal to K3 keep-20% (0.3013) but lossless. The gain is mostly accuracy headroom:
   it can stay on under constant pressure, where K3 cannot. The estimate assumes **≥16 GPU-local physical cores**;
   below ~8 cores the gain falls to ~0, and at ≤4 cores the feature must turn itself off.
7. **Compliance: ALLOWED.** Host KV + CPU compute is "CPU offload of KV" (matrix row 7), and only explicit
   `cudaMemcpyAsync` is used. Not allowed in the design: GPU reads of host memory, `cuStreamWaitValue` on host-mapped
   flags (row 9 UNCLEAR), and managed memory.

---

## 1. Problem in numbers (our model)

| quantity | value | basis |
|---|---|---|
| FP8 KV per token per attention layer | K 4×256 B + V 4×256 B = **2 KiB** | 4 KV heads, hd 256, e4m3 |
| per token, 8 attention layers | **16 KiB** | brief |
| FLOPs per KV token per layer (decode) | QK 16·256·2 + PV 16·256·2 = 16.4 KFLOP → **8 FLOP/byte** | GQA 4:1 reuse |
| Q D2H per decode row per layer | 16·256·2 B = 8 KiB | BF16 Q after RoPE / q-norm |
| O+LSE H2D per row per layer | 16·256·4 B + 64 B ≈ 16 KiB (FP32) | |
| host KV of a summary | 1.64 GB (100K) … 3.42 GB (209K) | N×16 KiB |
| GPU KV that stays (tail) | ≤ 2-3 blocks × 1088 tok × 16 KiB ≈ **34-51 MiB** per summary | last prompt block(s) + ≤1200 generated |

Release per summary: 1.6-3.4 GB of the ~7.2 GiB (474K-token) pool. Under K3 keep-50% the GPU keeps 50-100K tokens per
summary (0.8-1.6 GB); here it keeps ≤3.3K tokens.

---

## 2. Works

### 2.1 NEO (Jiang, Zhou, Cao, Stoica, Yu; MLSys 2025). Code: github.com/NEO-MLSys25/NEO @ 33e4a0f. VERIFIED (code + paper)

**Mechanism.** NEO offloads part of decode attention and the KV for those requests to the host CPU, so the GPU can run
larger batches. It uses **asymmetric two-sub-batch pipelining**. Batch-0 holds the prefills, the GPU decodes and a few
CPU decodes. Batch-1 holds most of the CPU decodes. For each layer, the GPU runs batch-0's post-projection and next-layer
pre-projection while the CPU runs batch-1's attention, then the roles swap. The paper's per-layer cost is
`T = L·(max{Tpo0+Tpr0, Tca1} + max{Tpo1+Tpr1+Tga0, Tca0})`. A load-aware scheduler builds both a GPU-only and a
two-batch plan each iteration and picks the higher estimated throughput, using offline-profiled tables (`swiftllm/perfpredictor.py`).

**Implementation (read).**
- CPU kernel, `pacpu/pacpu.ispc` + `pacpu/core.h`:
  - Written in ISPC, called from a Torch C++ op `torch.ops.pacpu.paged_attention_cpu` (`pacpu/pacpu.cpp`).
  - `HEAD_DIM 128`, `BLOCK_SIZE 16` and the model shape are **compile-time constants** (`pacpu/dtype.h`). KV is FP16
    (`data_t`), with FP32 intermediates and output.
  - Layout `k_cache[layer][block][kv_head][16][128]`.
  - Three passes per segment, not flash-style: `qk_product` writes a full score buffer `a[seq_len][16 heads]`, then
    `softmax`, then `av_product` (pacpu.ispc:5-154). QK is tiled 2 tokens × all q-heads-per-kv-head, with a `reduce_add`
    per (token, head).
  - Threads: `ispc_attention_tasks` (core.h, after line 215) splits the total blocks evenly over OpenMP threads,
    flash-decoding style. Each task writes partial `o` + log-sum-exp, and `gather_output_one_seq` merges them.
    Appending the new token's K/V is a CPU `memcpy` (`brute::store_kv`).
  - Build: ISPC `-O3 --opt=fast-math`, C++ `-Ofast -march=native` (pacpu/CMakeLists.txt). The ISPC target is
    commented out (avx2 or avx512spr-x16).
- GPU/CPU sync, `swiftllm/worker/layers/transformer_layer.py:156-356`:
  - `_transfer_qkv` issues non-blocking D2H copies of the CPU rows' q/k/v on `cpu_communication_stream` and records
    `qkvtr_e`.
  - `_attention` launches the GPU work for the other sub-batch, then **blocks the Python thread** on
    `qkvtr_e.synchronize()`.
  - It then runs the CPU op synchronously on the Python thread, queues the H2D copy of `o` on the comm stream, and
    calls `default_stream().wait_stream(comm)`.
  - Overlap exists only because the other sub-batch's GPU kernels were enqueued beforehand.
  - Prefilled KV of CPU-decoded requests is swapped out layer by layer (`_swap_out_blocks`, the "cprf" path).
  - Eager execution only: no CUDA graphs (the paper replaced Triton kernels with CUDA C++ to cut launch overhead).

**Results (paper).** "Up to 7.5×, 26%, and 14% higher throughput" on T4 / A10G / H100 at equal latency. 79.3% on A10G
with more CPU cores (g5.nxlarge, 2n EPYC 7R32 cores). Workloads: OSC summarization (Llama-2-7B, T4), Azure code
(Llama-3.1-8B, A10G; 70B on 2×H100). The paper reports **no** CPU attention bandwidth. It concedes that NEO "may perform
slightly worse" with short outputs and that gains shrink as outputs lengthen. No long-context evaluation. Lossless (exact
attention), so no accuracy study is needed.

**Fit to us.** The kernel is not reusable as is: it is hard-coded to hd128 and block 16, has no FP8, and its 3-pass
score buffer costs N×16×4 B (13 MB at 209K) of extra traffic per layer. The sync pattern (host-blocking Python
thread) conflicts with vLLM's single launch thread. Two things transfer: the split-KV task partition and the
layer-wise swap-out idea. **Gotcha:** `-Ofast` / `--opt=fast-math` in a shared library loaded into Python can set
FTZ/DAZ for the whole process (crtfastmath, older GCC). That would flush E4M3 subnormals decoded via FP16 subnormals,
and it changes torch's CPU numerics. Build without fast-math.

**Compliance.** ALLOWED (KV CPU offload, exact). **[EST] effect.** N/A as a system (different regime). As a pattern,
see §3.

### 2.2 FastDecode (He & Zhai, arXiv 2403.11421, 2024). Paper read (PDF text). No public code found. Code UNVERIFIED

**Mechanism.** The model is split into an "S-part" (all weight GEMMs, on the GPU) and an "R-part" (KV-cache attention,
on CPUs near the data, including **remote** CPU nodes over InfiniBand). Only Q/K/V/O vectors cross the link. A
token-level **two-mini-batch pipeline** alternates A and B: the GPU runs S-part(B) while CPUs run R-part(A). A
*sequence-level load-stabilizing schedule* staggers sequence starts so the total R-part length (Σ context) stays
roughly constant. The paper says this cuts peak per-token latency by ~50%, with up to 20% lower total latency.

**Implementation (paper §5.1).** The R-worker is C++. "Mixed-precision CPU attention": FP16 KV is read from memory and
converted to FP32 in registers with the **AVX2 (F16C) one-instruction FP16→FP32 conversion**. FP16 FMA (AVX-512) is
avoided "for compatibility". Quantized KV is supported through user hooks, with "4-bit … likely 4× speed up".
Hardware table: EPYC 7452 1.2 TFLOP/s, 205 GB/s. "A dual-socket AMD Epyc server can achieve **68% of its memory
bandwidth**." Each R-worker is bound to a socket. Strong scaling from 1 to 8 sockets: 72.8% (7B) / 84.1% (13B)
efficiency.

**Results.** A10 24 GB + up to 4 dual-EPYC nodes. Llama-7b/13b, Opt-175b, with *reduced layer counts* and throughput
*estimated* for the full models. **1.88-5.04× vLLM** throughput. FP16, lossless.

**Fit.** The most relevant data point for us is the measured 68% of DRAM bandwidth on a Zen2 EPYC with AVX2-only
FP16→FP32. That sets our planning value for EPYC 7543 (DDR4-3200 ×8 = 204.8 GB/s/socket) at **~120-140 GB/s per
socket**. The load-stabilizing idea maps to capping Σ(context of CPU-resident decodes) per step (§3.4). **ALLOWED.**

### 2.3 APEX (Fan, Zhang, Li, Nikolopoulos; arXiv 2506.03296 v4, 2025). Paper read. No code released. Code UNVERIFIED

**Mechanism.** APEX extends NEO, not vLLM. It adds a profiling-driven predictor that picks between NEO's asymmetric
pipelining and **Asynchronous Overlap**. In Asynchronous Overlap, linear layers run once on a unified GPU batch and the
offloaded rows' Q/K/V go to pinned host buffers. The CPU attention result for layer *i* is **deferred**: it is
synchronized just before that layer's post-attention ops in the next batch cycle, and the GPU re-checks readiness rather
than stalling. It uses a two-thread model, with the C++ CPU compute called through pybind11 under
`gil_scoped_release`. CPU attention kernels come from **llamafile** (ISA not stated). APEX offloads only when there are
at least 8× more CPU requests than GPU requests, to amortize Python overhead.

**Results.** T4 (dual Xeon 6130) and A10 (dual Xeon 6342). Up to 72% (T4; the conclusion says 49%) and 37% (A10) over
NEO. 84-96% (T4) and 11-89% (A10) over GPU-only vLLM. Input ≈1000 tokens. Gains level off past ~600 output tokens.
Version inconsistencies are noted in the paper itself.

**Fit.** The deferred, non-blocking join is the right pattern for our engine. Our version is simpler: the join is in
the *same* layer, because the overlapping GPU work is the prefill attention of that layer. The one-iteration lag is not
applicable: vLLM cannot skew layers per row inside one forward. **ALLOWED.**

### 2.4 MagicPIG (Chen et al., ICLR 2025). Code: github.com/Infini-AI-Lab/MagicPIG @ ac9aa36. VERIFIED (code)

**Mechanism.** The GPU holds the attention sink plus a local window and computes dense attention over them
(FlashInfer `run_return_lse`). The CPU holds the rest and computes **LSH-sampled** (importance-sampled) attention. The
two partial results are merged with `flashinfer.merge_state` (`models/attnserver.py:262-308`). There is also a dense
`full_attention` CPU path (`sparse_attention.cc:988`).

**Implementation (read).**
- `library/sparse_attention/sparse_attention.cc`:
  - **AVX-512 only**: `setup.py` hard-codes `-mavx512f`; BF16→FP32 via FBGEMM `Bfloat16ToFloat_avx512`; optional
    `_mm512_dpbf16_ps`.
  - The README requires "Intel CPUs supporting AVX512". **It will not run on Zen3.**
  - `ATTENTION_THREADS 64` (OpenMP).
  - Per-(batch×kv-head) contiguous `[max_length][head_dim]` layout (HND-like); the wv kernels hard-code hd128.
  - QK does a `_mm512_reduce_add_ps` per (token, q-head), a horizontal reduction on every dot product.
  - Hand-written polynomial `avx512_exp_ps`.
- Sync: the Python thread copies Q into a pinned buffer with a blocking copy (implicit device sync). It launches the GPU
  window attention, runs the CPU kernel synchronously, issues a non-blocking H2D of O and LSE, then calls `merge_state`.
  The GPU is idle during CPU work unless other kernels are queued.

**Results.** "Decoding throughput 1.76-4.99× vs GPU-only attention" (L20 + Xeon 8563C, Llama-3.1-8B, up to ~96K
context). Accuracy is near Quest at 2-2.5% compute. **The sampling is lossy.**

**Fit / compliance.** The LSH part is approximate attention (ALLOWED* accuracy-gated, as K3 is). It does not solve
K3's per-book failures in principle, and the code is AVX-512-only. **What we take:** the dense tail-on-GPU + bulk-on-CPU
+ LSE-merge structure, made exact.

### 2.5 vLLM v0.34 CPU attention backend (engine code). VERIFIED [SRC]

Not a paper. This is the most directly reusable code for the FP8/AVX2 question.
- `csrc/cpu/cpu_types_x86.hpp:269-288`, AVX2 path of `BF16Vec32(const uint8_t*, fp8_e4m3_tag)`. The E4M3 byte goes to
  a "pseudo-FP16": `(b&0x80)<<8 | (b&0x7F)<<7`, giving the true value × 2^-8. It is converted with F16C to FP32, and
  `scale·2^8` is applied to the logits / output later (`scale_on_logits = fp8_kv`, `cpu_attn_vec.hpp:159`). That is 6
  integer ops + 2 `vcvtph2ps` per 16 values, with no LUT and no gather. E4M3 subnormals become FP16 subnormals, which
  convert exactly as long as DAZ is off.
- `csrc/cpu/cpu_attn_vec.hpp:36-130` `TileGemm82`: an 8×32 register-tiled micro-GEMM with 8 A rows, 2 B registers and
  16 accumulators. It works because the **K cache is stored column-major within a block** (`reshape_and_cache_fp8_vec_impl`,
  `csrc/cpu/cpu_attn_fp8.hpp:147-178`), so QK needs no horizontal reductions. V is row-major.
- `csrc/cpu/cpu_attn_impl.hpp:425-520` scheduler:
  - GQA packing (all q heads of a KV head in one iteration).
  - KV split across threads with a reduction buffer (`enable_kv_split`, `min_split_kv_len`).
  - Tile size from the L2 size.
- `generate_cpu_attn_dispatch.py`: head dims include **256**; FP8 KV is supported on ISA `VEC` (AVX2), `AMX`, `AMX_FP8`.
- Built **only** when `VLLM_TARGET_DEVICE=cpu` (`CMakeLists.txt:174` → `cmake/cpu_extension.cmake`), so it is not in
  the CUDA image. It is Apache-2.0 and can be vendored. Its block layout (K^T per block) differs from the GPU page
  (FlashInfer NHD/HND). Reuse therefore needs either a K transpose when blocks are copied to the host (cheap, done by
  the CPU during copy-in) or our own kernel over the GPU page layout (§3.1).

### 2.6 Short entries (paper level)

- **HGCA** (arXiv 2507.03153, 2025): dense attention on the GPU over a circular buffer of recent blocks; **sparse**
  CPU attention over host entries chosen per head by moving-average attention weight (keeps <1% to 30% of tokens);
  exact LSE merge. CPU side is Python (`torch.fork` per head group). Outputs come back through a "shared pinned
  buffer", **zero-copy** (would be row 9 for us). Built on FlexGen/HF. Accuracy is WikiText perplexity only, with visible
  degradation in some configs (e.g. LLaMA-2-13B 227→341). **Lossy, Python CPU path: not for us.**
- **ScoutAttention** (arXiv 2603.27138, 2026; SGLang-based):
  - Quest-style block digests; top-k blocks from a **predicted next-layer query** (Wq^(i+1)·X^i, cosine 0.93-0.97).
  - CPU attention starts **one layer ahead** on the non-resident top-k blocks (IPEX worker); periodic recall.
  - Reported: "a 36-core CPU can achieve an attention computation throughput of approximately **100 GB/s**". GPU idle
    6% vs 57% for HGCA. LongBench −2.1 to −2.5% at budget 1-2K. **Lossy (top-k), and the query prediction is
    approximate.**
  - Useful to us only as a bandwidth data point and for the "start CPU attention early" idea, which we do not need
    (§3.2). No code found.
- **Lamina** (arXiv 2405.01814): model-attention disaggregation onto memory-optimized GPUs (H20) over RoCE, not a CPU.
  Rotational staggered pipelining across n−1 model replicas. Per-layer sync via **GPU-side polling of a seqno in device
  memory**, written by RDMA (FHBN: 33 µs ping-pong vs 66.6 µs with NCCL). The paper says CPU DRAM bandwidth would
  call for sparse attention. Relevant only as the precedent for the device-memory-flag sync variant (§3.3, design B).
  16.1-90.1% throughput over vLLM (estimated). Not lossy, not applicable as a system.

---

## 3. Our setting: answers (a)-(f)

### 3.1 (a) CPU decode-attention time

**Kernel evidence [DEV].**
- I wrote a scratch-only kernel, `/tmp/claude-1000/trackF/bench/cpu_attn_fp8_v2.cpp` (not in the repo). Build:
  `g++ -O3 -mavx2 -mfma -mf16c -mno-avx512f`; the binary contains no zmm instructions.
- Design:
  - Input: one query (16 heads), E4M3 K/V in the GPU's NHD page order `[tok][4][256]`.
  - Token-split across threads, each split processing all 4 KV heads per 64-token tile, so DRAM is streamed once.
  - QK tiles of 2 tokens × 4 q-heads (8 accumulators) with an hsum per token. Online softmax per tile.
  - PV in 16-dim chunks × 4 heads (8 accumulators). Split-KV LSE merge at the end.
- Correctness: max abs error **1.3e-6** vs an FP64 scalar reference.

| measurement (dev Zen5 @5.2 GHz) | result |
|---|---|
| 1 thread, KV in L2/L3 (N = 1K-16K) | **9.1-9.4 GB/s** of FP8 KV (≈0.56 cycles/byte), compute-bound |
| same, FP8 bit manipulation removed (timing-only variant) | 11.2 GB/s → the E4M3 decode is **~17%** of time; FMA, reduction and softmax dominate |
| 1→8 threads, L3-resident | 8.2 → 62 GB/s (linear) |
| 8 threads, 410 MB from DRAM | 21-28 GB/s, vs a 51 GB/s plain read on the same box. **Contended:** a vLLM engine was running on the dev box, so this is a functional number only |

**Zen3 translation [EST].**
- Per core: 9.3 GB/s × (3.1/5.2 GHz) / (Zen5:Zen3 IPC ≈1.15-1.3) ≈ **4.3-5 GB/s per core**. Use **4-5.5**.
- Kernel headroom: storing K transposed per block (vLLM's TileGemm82 layout, which removes the hsums) and a
  vectorized exp should reach ~6-7 GB/s per core.
- Socket ceiling: about 120-140 GB/s (FastDecode's 68% of 204.8 GB/s; ScoutAttention ~100 GB/s on 36 Intel cores).
- Effective per-socket throughput T ≈ min(130, 0.9·cores·4.7):

| threads (GPU-local socket) | T [EST] |
|---|---|
| 8 | ~35 GB/s |
| 16 | ~65 GB/s |
| 28-32 | **~120 GB/s** (memory-bound) |
| 2 sockets, KV split by NUMA node | ~230 GB/s |

**FP8 vs BF16 on AVX2.** BF16 decode costs one shift per 8 values, but it reads twice the bytes. Once memory-bound
(≥24-28 cores), FP8 is ~1.9× faster per token. At 8-16 cores (compute-bound) the two are within ~15%, with FP8 still
ahead. Keep FP8 host KV: it is also what the GPU pages and the host tier already hold.

**Time per decoded token (all 8 layers) = Σ N_i·16 KiB / T.** Per attention layer = /8.

| CPU-resident summaries | KV bytes/token | T=35 (8c) | T=65 (16c) | **T=120 (1 socket)** | T=230 (2 sockets) |
|---|---|---|---|---|---|
| 1 × 100K | 1.64 GB | 47 ms | 25 ms | **13.7 ms** (1.7/layer) | 7.1 ms |
| 2 × 100K | 3.28 GB | 94 | 50 | **27.3** (3.4/layer) | 14.2 |
| 4 × 100K | 6.55 GB | 187 | 101 | **54.6** (6.8/layer) | 28.5 |
| 1 × 209K | 3.42 GB | 98 | 53 | **28.5** (3.6/layer) | 14.9 |
| 2 × 209K | 6.85 GB | 196 | 105 | **57.1** (7.1/layer) | 29.8 |
| 4 × 209K | 13.7 GB | 391 | 211 | **114** (14.3/layer) | 59.6 |

Fixed overhead per attention layer: D2H Q (8 KiB/row) + H2D O/LSE (16 KiB/row) ≈ 2×~10 µs PCIe latency, host-function
wake-up ~10-20 µs, pool fork/join ~5 µs. About **40 µs/layer, 0.3 ms/step** [EST]. Host DRAM is shared with the host
KV tier's DMA traffic (≤ ~22 GB/s while it stores or loads) and with the embedding-row gather, so plan for T −10-15%
during heavy tier traffic.

### 3.2 (b) Hiding it

**Mixed step, one attention layer L.** Q for layer L exists only after layer L's QKV GEMM, and O is needed by layer L's
`o_proj`. The free window is therefore the GPU attention of layer L for the other rows. In a step with a cold-book
prefill chunk of c tokens at context p, that is the SEG-FA2 prefill attention:
`t_win(p,c) ≈ k·c·(p + c/2)`, with `k = 5.1 s / (8 layers · 110K²/2) = 1.05e-10 s` [EST from the brief's per-book
attention cost]. For c = 8192: **3.5 ms (p=0), 17.7 ms (16K), 31 ms (32K), 90 ms (100K), 176 ms (200K)**.

```
S0 (main):  QKV GEMM ─ev_q─▶ SEG-FA2 prefill attn (t_win) ─▶ FlashInfer tail decode (+LSE) ─▶ wait ev_o ─▶ merge ─▶ o_proj ...
S1 (side):            wait ev_q ▶ D2H Q ▶ hostFunc: CPU attn (t_cpu,L) ▶ H2D O,LSE ▶ ev_o
exposed_L = max(0, t_cpu,L + ~40 µs − t_win(p,c))
```

- **1 × 209K at T=120 (3.6 ms/layer):** hidden in every chunk. Exposure is at most ~0.1 ms/layer on the first chunk of a
  book.
- **4 × 209K at T=120 (14.3 ms/layer):** hidden from p ≥ 12K, i.e. the second chunk on. First-chunk exposure is
  (14.3 − 3.5)·8 ≈ 86 ms per cold book.
- **4 × 209K at T=35 (58 ms/layer):** hidden only from p ≥ ~60K. Exposure is ~1 s per cold book, still <1% of a
  ~0.5 s/chunk × 13-25 chunk book.
- **Smaller chunks** (the S6 budget shrinks them under TPOT pressure) scale t_win with c. At c = 2048, p = 100K the
  window is 21 ms, still larger than 14 ms.
- **Steps that carry only warm-prefix suffixes** (next-sentence or blank questions over a cached book, a few hundred
  tokens) have small windows, so CPU time is exposed there. Under saturation S6 usually co-schedules these with a cold
  chunk. If not, the exposure is `8·t_cpu,L` per such step.

**Cross-layer pipelining is not needed.** NEO's sub-batch pipelining or APEX's one-iteration lag would require per-row
layer skew inside one forward, which vLLM does not support. ScoutAttention's next-layer-query prediction is approximate.
The prefill window already exceeds CPU demand.

**Decode-only steps** have no window. The step time becomes t_gpu (~15-20 ms) + Σ_L t_cpu,L, e.g. 15 + 28.5 = 44 ms
for one 209K summary at T=120, or 15 + 114 = 129 ms for four. The SLO is 10× the single-run TPOT, i.e. **150-250 ms**,
and it is a per-request *mean*. Single-run TPOT is unaffected, because no offload happens without pressure. So the SLO
holds, but these steps burn S6's TPOT credit. Policy:
1. **Pressure-only.** Offload only when a waiting request does not fit; K3's existing trigger (§8.3 of the design doc)
   is reused. By construction there is then a prefill to overlap with.
2. **Reload at drain.** When nothing is waiting and the pool has room, prefetch the summary's blocks back to the GPU
   (3.4 GB at ~22 GB/s ≈ 155 ms, asynchronous through the host tier's load path) and switch the row back to full-GPU
   decode. This keeps the final ~17 s summary tail at GPU speed.
3. **Cap.** Admit a row to the CPU only if the decode-only worst case `Σ N_i·16 KiB / T_measured ≤ B_cpu` holds
   (e.g. 60 ms ⇒ ≈ 440K resident tokens at T=120). Otherwise fall back to K3 selection for that request.

### 3.3 (c) Synchronization in vLLM v0.34

**Facts [SRC].**
- `unified_attention_with_output` (`vllm/model_executor/layers/attention/attention.py:800-830`) is registered as a
  custom op and is listed in `CompilationConfig._attention_ops` (`vllm/config/compilation.py:925-947`), which becomes
  `splitting_ops` (`:1343`). In PIECEWISE runtime mode it therefore executes **eagerly between captured pieces**, so
  arbitrary host-side enqueueing is allowed there.
- The default is `FULL_AND_PIECEWISE` (`compilation.py:707-722`): FULL graphs for uniform decode batches, PIECEWISE for
  mixed batches. `@eager_break_during_capture` (`vllm/compilation/breakable_cudagraph.py:80-130`) runs the op *inside*
  the graph when the mode is FULL.
- Runtime mode is chosen in `CudaGraphManager.dispatch` (`vllm/v1/worker/gpu/cudagraph_utils.py:558`) and used in
  `vllm/v1/worker/gpu/model_runner.py:2118-2139`.
- The exact merge kernel exists: `vllm/v1/attention/ops/merge_attn_states.py:71`
  (`merge_attn_states(output, prefix_output, prefix_lse, suffix_output, suffix_lse, …)`). The FlashInfer backend already
  calls its wrappers with `return_lse=True` on cascade paths (`vllm/v1/attention/backends/flashinfer.py:395-534`).

**Design A (recommended): host function on a side stream, fully enqueued at op time.**
1. In our attention-impl wrapper (the same place K3's decode view and SEG-FA2 hook in):
   `ev_q.record(S0)`; `S1.wait_event(ev_q)`; D2H of the offloaded rows' Q into pinned `q_buf[slot]`;
   `cudaLaunchHostFunc(S1, cpu_attn_cb, &job[slot])`; H2D of `o_buf[slot]`, `lse_buf[slot]` into device staging;
   `ev_o[slot].record(S1)`.
2. On S0: run the normal GPU attention. Offloaded rows see only their tail blocks (K3's per-row block table / seq_len
   machinery) and produce (o_tail, lse_tail). Then `S0.wait_event(ev_o[slot])` and
   `merge_attn_states(out_rows, o_cpu, lse_cpu, o_tail, lse_tail)`. Watch the LSE base: FlashInfer returns log2-scaled
   LSE, while the vLLM merge expects natural log in some paths. Convert explicitly.
3. `cpu_attn_cb` runs on CUDA's callback thread and makes **no CUDA calls** (a rule for host functions). It posts the
   job to a private, persistent pthread pool pinned to GPU-local-NUMA physical cores (spin-then-futex) and waits.
   `job[slot]` (host block addresses, N, k_scale·2^8, v_scale·2^8, softmax scale) was written by the Python thread
   before enqueueing. Slots form a ring of ≥ 2×8 entries and are reused only after their `ev_o` completes.
4. The Python launch thread never blocks. S0 blocks only if the CPU is late (exposure as in §3.2). The callback thread
   serializes layers, so layer L+1's job cannot overtake layer L's.
5. Decode-only steps with CPU rows: patch `CudaGraphManager.dispatch` to return PIECEWISE for them (a cheap flag from
   the K3/CPU state). FULL capture would put a host node in the graph, which is legal, but it is more to validate. K3
   already had a FULL-graph padded-row defect, so avoid FULL here.

**Design B (if FULL-graph capture is ever wanted): device-memory flag.**
- A worker thread polls `cudaEventQuery(ev_q)`, computes, then enqueues on S1: H2D(O), H2D(LSE), H2D(flag ← seq).
- S0 enqueues `cuStreamWaitValue32(dev_flag, seq, GEQ)` at op time.
- The flag lives in **device** memory and is written by an explicit copy, so no host memory is mapped (Lamina's FHBN
  uses the same "poll a seqno in GPU memory" idea). Stream wait ops are capturable as graph mem-op nodes.
- Needs a runtime check of `CU_DEVICE_ATTRIBUTE_CAN_USE_STREAM_WAIT_VALUE_NOR` / stream-mem-op support in the
  container driver. Fallback: design A.

**Rejected.**
- (i) `cudaStreamWaitEvent` on an event that a CPU thread records *later*: a wait binds to the most recently
  *enqueued* record, so it would not wait. A classic bug.
- (ii) NEO/MagicPIG-style `event.synchronize()` + synchronous CPU op on the Python thread. It stalls the only launch
  thread for t_cpu per layer, so GPU kernels after the attention op are not even enqueued. It also breaks vLLM's async
  scheduling overlap.
- (iii) `cuStreamWaitValue` on host-mapped memory, or any GPU kernel reading pinned host memory: zero-copy UVA, matrix
  row 9, UNCLEAR.

**Where the host KV comes from.**
- (v1, recommended) At K3 selection time, copy the to-be-released blocks of the 8 attention layers D2H into a private
  pinned, NUMA-bound CPU-attention buffer. Optionally transpose K per block for the TileGemm layout. The copy is 1.6-3.4
  GB at ~22 GB/s = 75-155 ms, asynchronous. Release the GPU blocks only after its event, which fits K3's existing
  "≥2 compacted steps and 3 s" rule.
- (v2) Read the blocks directly from the OffloadingConnector host tier. They are byte copies of GPU pages, one pinned
  tensor per KV tensor (`vllm/v1/kv_offload/cpu/gpu_worker.py:781-845`). Zero extra copy, but it needs ref-pinning
  against the tier's LRU eviction and a block-hash → host-chunk lookup. UNVERIFIED that every released block of every
  attention layer is resident.

**What stays on the GPU.** The GDN state (24 layers), the tail blocks, and all weights. The new token's K/V is written
by the unchanged slot mapping into the GPU tail. The CPU never writes KV: the host copy is immutable.

### 3.4 (d) CPU-quota risk and runtime self-check

**Risks.**
- The evaluator's container CPU limits are unpublished. A cgroup **CFS quota** (`cpu.max`, e.g. 8 CPUs) with a
  32-thread spinning pool would burn quota and get *throttled for the rest of each 100 ms period*. That means tens of
  milliseconds of stall in the middle of a layer, worse than having no offload.
- A `cpuset` limit just lowers T (8 cores ≈ 35 GB/s).
- Cross-NUMA placement (buffer on node 0, threads on node 1) costs ~2× in bandwidth.
- vLLM's own threads need cores: engine core, API server process, tokenizer, host embedding gather, offload
  connector, Python GC.

**Startup self-check (in `launch.py` / plugin init; pass all or disable the feature, falling back to K3).**
1. Read `/sys/fs/cgroup/cpu.max`, `cpuset.cpus.effective` and `sched_getaffinity`. Usable =
   min(quota/period, affinity count) − 3 reserved. Disable if usable < 8 physical cores.
2. Find the GPU's NUMA node from `/sys/bus/pci/devices/<bdf>/numa_node`. Bind the pool and buffer (mbind or a
   first-touch thread) to that node, provided the affinity includes it.
3. Check the ISA: `avx2`, `fma` and `f16c` in `/proc/cpuinfo`. Do not compile with `-march=native` on the build host;
   pin `-mavx2 -mfma -mf16c`. **No -ffast-math** (DAZ would flush the decoded FP16 subnormals).
4. Microbenchmark ~100 ms: decode attention over a 128 MB synthetic E4M3 buffer with the chosen pool, checked against a
   scalar reference on 1K tokens. Record T_meas. Disable if T_meas < 30 GB/s. Set `B_cpu` and the residency cap from
   T_meas.
5. Pool threads use a bounded spin (~50 µs) and then futex-sleep, so they do not burn quota between layers.

**At runtime.**
- Measure the CPU time of every layer job and feed the EWMA into the S6 step-time model.
- Watch `cpu.stat` `nr_throttled` / `throttled_usec`. If either rises, or T_meas drops >30%, stop admitting rows to
  the CPU and reload the resident ones at the next drain opportunity.
- Watchdog: a job taking more than 1 s means the pool is assumed dead. The callback returns with an error flag, and the
  rows are recomputed from the GPU-resident tail plus a host-tier reload. This is a correctness fallback, not a
  retry/dummy answer, and the stream must never hang.

### 3.5 (e) [EST] QPS effect vs K3 (sample-burst, n = 60, the brief's/design-doc numbers [SIM])

Makespan `M = T_prefill_steps + T_decode_only + E_cpu`, QPS = n/M.

| policy | T_prefill | T_decode_only | E_cpu | M | QPS | Δ vs current K3-50 |
|---|---|---|---|---|---|---|
| v3 [SIM] | 174 s | 56.5 s | 0 | 230.5 s | 0.2603 | −8.1% |
| K3 max(64K, 50%) pressure-only (current) [SIM] | ≈179 | ≈33 | 0 | 211.9 | 0.2832 | 0 |
| K3 keep 30% [SIM] | 179 | 25.8 | 0 | 204.4 | 0.2936 | +3.7% (lossy) |
| **CPU-exact (this)** [EST] | **179** | **17-22** (final tail only, reload-at-drain) | **0.7** (first chunks + 40 µs/layer) | **≈197-202** | **≈0.30 (0.296-0.305)** | **+5-8%, lossless** |

Inputs. T_prefill is K3's value: the same conservative modelling, where the released prefix is no longer a GPU cache
hit and siblings restore it from the host tier. The decode-only floor is the ~17 s end-of-run summary tail that already
exists after K3. E_cpu = 10 books × ≤86 ms first-chunk exposure (4×209K worst case at T=120) + ~500 steps × 0.3 ms.

Other scenarios, scaled from §8.1:
- dist20-burst: K3-50 0.2408 → **~0.25-0.26**.
- long10-burst: 0.1428 → **~0.147**.

These are within the spread of K3-20/30, but they **do not depend on the accuracy gate**. K3's measured cost is −4.5%
ROUGE on summaries and a worst request at 0.66-0.70× of v3. It is pressure-only for exactly that reason, which is a
liability in a heavier private workload where pressure is constant. The main value is that the K3 trigger can stay on
under permanent pressure with zero accuracy risk.

With ≤8 usable cores (T ≈ 35): first-chunk exposure grows to ~1 s per book. M ≈ 211 s, roughly break-even with K3-50
but still lossless. With ≤4 cores: disabled by the self-check, falling back to K3.

### 3.6 (f) Compliance

**ALLOWED.**
- Host KV + CPU attention compute is "KV cache management … CPU offload" (matrix row 7). Attention backends are free.
- Attention stays exact: same keys/values (the same FP8 bytes the GPU would read), FP32 accumulation, exact LSE merge.
  Outputs are not bit-identical to the FlashInfer path (summation order). That is the same class of difference as
  choosing a kernel, and greedy outputs can flip only at near-ties.

Conditions to keep it ALLOWED:
- GPU↔host data moves only via `cudaMemcpyAsync` on pinned buffers (DMA).
- No GPU kernel dereferences host memory.
- No `cudaHostGetDevicePointer`.
- No stream-wait on host-mapped memory (row 9 UNCLEAR).
- No managed memory (UVM prohibited).
- All CPU work runs inside our server process (nothing hidden in other processes).
- Host memory comes from the container budget: worst case 4×209K = 13.7 GB, shared with or carved from the 32 GiB
  host-tier allowance.

Note: pinned allocations are UVA-addressable by default on 64-bit CUDA, exactly as the existing host tier is. What
matters is that the GPU never reads them directly. Add a guard to `launch.py` that refuses `cpu_offload_gb` /
zero-copy flags (already present for row 9).

---

## 4. Integration in vLLM v0.34 (files, risk, failure modes)

**Files to add or change.**
- **New C++ extension** `src/hermes/csrc/cpu_decode_attn.cpp`, ~700-900 LOC:
  - AVX2 kernel over the GPU page layout, or vendored `cpu_attn_vec.hpp` + K transpose.
  - Pool, job ring, `cudaLaunchHostFunc` glue, NUMA allocation, self-check microbenchmark.
  - Built in `docker/hermes` with fixed `-mavx2 -mfma -mf16c -O3`, no fast-math. The build stage needs g++. Check that
    the base image has a toolchain, or use a multi-stage build.
- `src/hermes/engine/kv_compress.py` (K3): new mode `exact`.
  - Keep set = last prompt blocks + generated tokens.
  - On selection: start the D2H copy of the released blocks into the CPU buffer, record per-request host block
    addresses, and release only after the copy event.
  - Reload-at-drain path.
- Attention wrapper (K3 decode builder + `seg_fa2_patch.py` for mixed steps): run tail decode with LSE for CPU rows,
  enqueue design A, merge.
- `vllm/v1/worker/gpu/cudagraph_utils.py:558` `CudaGraphManager.dispatch` (monkeypatch from the plugin): PIECEWISE when
  CPU rows are present.
- `src/hermes/scheduler/slo_controller.py`: step-time model + exposure term `Σ_L max(0, t_cpu,L − t_win,L)`, the
  `B_cpu` cap, and a reload trigger.
- `src/hermes/server/launch.py`: self-check, thread/NUMA config, compliance guard.

**Effort / risk.** ~4-6 engineer-days to a dev A/B. Medium-high risk: new native code in the forward path.

**Failure modes and mitigations.**
- Callback deadlock or stream hang: watchdog plus bounded waits.
- Stale reads if a host slot is reused early: per-slot `ev_o` gating, plus an extension of K3's audit mode (compare a
  CPU row against a full-GPU recompute on sampled steps).
- LSE base mismatch (log2 vs ln): unit test against a full-GPU decode on a 64K synthetic context.
- NUMA misplacement (2× slower): self-check.
- CPU throttling: `cpu.stat` monitor.
- Async scheduling: the CPU part has a fixed N (the released set never grows), so it does not depend on
  `seq_lens_cpu_upper_bound`. The GPU tail handles the growing part.
- Host-tier contention for DRAM bandwidth.
- Dev-box validation: the RTX 5080 runs the same path (Zen5 is AVX2-compatible). Numbers there are functional only.

---

## 5. Ranked recommendations

1. **K3-exact (CPU complement attention).**
   - Mechanism: keep only the tail of pressure-selected long-output requests on the GPU. Compute attention over the
     released blocks exactly on the CPU (AVX2 FP8 kernel, GPU-local NUMA pool), with design-A host-function sync on a
     side stream, LSE-merged into the FlashInfer tail result.
   - Policy: pressure-only trigger, reload-at-drain, `B_cpu` cap, PIECEWISE for CPU-row decode-only steps.
   - [EST] **≈+6% QPS vs the current K3-50 on sample-burst (0.283 → ~0.30), +4-8% on dist/long bursts, with K3's
     accuracy loss removed** (worst request 0.66× → 1.0×). ALLOWED.
   - Prerequisite: the container exposes ≥ ~16 GPU-local physical cores.
2. **Self-check + governor first** (§3.4). It is cheap (~1 day) and makes item 1 safe to ship, because it turns itself
   off where the CPU is small or throttled.
   - Do this before the full integration. It also measures the evaluator-like CPU budget on any host we get, and the
     result decides whether item 1 is worth its 4-6 days.
   - Also run the scratch kernel (§3.1) on any Zen3 / EPYC host we can access, to replace the [EST] per-core numbers.
3. **Hybrid fallback: CPU-exact up to the cap, K3 selection beyond it.** When `Σ N·16 KiB / T_meas` would exceed
   `B_cpu` (many concurrent long summaries, or few cores), the extra requests use today's K3 (lossy, accuracy-gated).
   - Later, if both sockets are in the container: split each request's host blocks by NUMA node and give each node its
     own pool, with an LSE merge on the CPU. That roughly doubles T and halves first-chunk exposure.
   - **Not recommended:** NEO/APEX sub-batch pipelining (vLLM cannot skew layers per row, and we do not need it); the
     sparse CPU attentions of MagicPIG / HGCA / ScoutAttention (lossy, AVX-512 or Python, nothing over K3).

## 6. Could not verify

- **The evaluator container's CPU allotment** (cgroup quota or cpuset, SMT, which socket(s)) and the A100's NUMA node.
  This decides between ~+6% and 0.
- EPYC 7543 numbers:
  - per-core throughput of this kernel on Zen3, and achievable socket bandwidth with 8 CCDs × 4 cores.
  - Extrapolated from a Zen5 dev box under contention from a running vLLM, from FastDecode's Zen2 figure (68%), and
    from ScoutAttention's ~100 GB/s claim (36 Intel cores, CPU unnamed).
- `cudaLaunchHostFunc` wake-up latency and jitter under vLLM's async scheduling, and whether anything else in the
  process relies on host callbacks that a blocking callback would delay (none found by grep in vLLM `csrc/`/`vllm/`).
- Driver support for `cuStreamWaitValue32` inside the evaluator's container (design B only).
- Whether the OffloadingConnector host tier holds every released attention-layer block at the time of release, and
  whether those blocks can be pinned against its LRU eviction. This decides between v2 and v1 (v1 does its own D2H
  copy and does not depend on it).
- The LSE convention of the K3 decode wrapper's FlashInfer call (log2 vs ln) when merging with `merge_attn_states`.
- Whether `vcvtph2ps` honours MXCSR.DAZ for FP16 subnormal inputs. If it does, E4M3 subnormals would flush under a
  fast-math build. The kernel was verified only without fast-math.
- Code for FastDecode, APEX, HGCA and ScoutAttention: none found. Their mechanisms are from the papers only. NEO's paper
  gives no CPU-attention bandwidth, and APEX's numbers differ between its own versions (49% vs 72%).
- The QPS figures are [EST] layered on [SIM]: the A100 cost-model constants, plus my exposure and decode-only-floor
  assumptions. Nothing was measured on an A100.

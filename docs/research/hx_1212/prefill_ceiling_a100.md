# T8 critical path, two ceilings and the remaining exact headroom on one A100 (2026-12-12, q67-q69)

Status: **MEASURED** on one A100 80GB PCIe (RunPod secure, pod `02caejxe12eqzb`, power limit 300 W fixed: min 150 /
max 300, no root), image toolchain of golden v1.3.5 (torch 2.14 cu130, cuBLASLt 13.1.1, Triton 3.8, FlashInfer 0.7.3,
vLLM 0.34 FA2). Raw: `results/a100pod/20261212-prefill-micro/micro/` (`prefill_kernels.json`, 148 rows;
`prefill_kernels_tunableop.json`, 12 rows; `tunableop_results0.csv`). Every row is a steady-state loop of >= 1 s
(0.5 s for TunableOp) with the SM clock and the board power sampled every 20 ms during that loop. Nothing here was
measured on the 40GB evaluator card (250 W board limit: everything below that is power-bound gets slower there).

Questions asked (user, 2026-12-12 12:30 and 13:10-13:50): is prefill GEMM / full attention the biggest remaining gain;
why does decode average 1.27 rows; what do mixed batching and hybrid prefill/decode execution really give on a
power-capped card; where is the decode step's overhead; what is the QPS ceiling. Short answers (details below):

- **Existing-kernel ceiling:** the dense GEMMs run at 88-92 % of the peak the 300 W limit allows (no room); FA2 at
  68 % of its clock-limited peak (<= ~18 s on T8, only from a new SM80 kernel). **New-structure ceiling:** no exact
  restructuring removes GEMM FLOPs without reuse; the board is power-capped in prefill AND decode, so time ~ energy /
  300 W and only work or data-movement reduction counts.
- **Mixed batching already rides every eligible chunk** (219 of 219 chunks with a live decode carry it; an earlier
  "0 of 398" was a trace-labelling error, fixed). Finer mixing costs more than it saves; co-running decode and
  prefill on two streams saves 6-14 ms per chunk (A100, power-bound): <= 2.5-5.4 s on T8.
- **1.27 rows is structural** (8 summaries over 336 s of serialized cold prefill, a pool that fits two long requests):
  pairing by deferral is worth ~5.6 s (MODEL). The decode step's overhead above the weight read is decode attention
  (2.70 of 14.5 ms), not launch or host time.
- **Ceiling (joint model, exact, this card):** ~0.060 QPS on T8 (0.062 with MTP); 0.08 needs less engine time than the
  GEMM + attention FLOPs take at 300 W; 0.1 is out of reach.

## 1. Dense GEMM: power-bound, not kernel-bound

Every prefill GEMM pins the board at 300 W and the SM clock drops to 1075-1110 MHz (the clock tables allow 1410).
Peak at the clock actually reached = 108 SMs x 2048 BF16 FLOP/clk x f.

| GEMM (M = 7,616 rows, one chunk) | N x K | per forward | cuBLAS ms | TF/s | SM MHz | W | % of peak at that clock | best other backend |
|---|---|---:|---:|---:|---:|---:|---:|---|
| MLP gate_up | 24576 x 4096 | 32 | 6.944 | 220.8 | 1107 | 300 | 90.2 | cuBLASLt 6.926 (-0.3 %) |
| MLP down | 4096 x 12288 | 32 | 3.436 | 223.1 | 1092 | 299 | 92.4 | cuBLASLt 3.417 (-0.6 %) |
| GDN in_proj_qkvz | 12288 x 4096 | 24 | 3.496 | 219.3 | 1107 | 299 | 89.6 | cuBLASLt 3.489 (-0.2 %) |
| GDN out_proj | 4096 x 4096 | 24 | 1.174 | 217.6 | 1108 | 301 | 88.8 | none faster |
| attention qkv | 10240 x 4096 | 8 | 2.951 | 216.5 | 1111 | 301 | 88.1 | cuBLASLt 2.948 (-0.1 %) |
| attention o_proj | 4096 x 4096 | 8 | 1.178 | 217.0 | 1106 | 300 | 88.7 | none faster |

- On T8 (22 requests, 2,756,743 prompt tokens) these six GEMMs are 3.81e16 FLOP = **172.8 s at the production
  rates; the best backend per shape gives 172.3 s (-0.5 s)**. Triton (8 SM80 tile configurations, autotuned) is
  2-4 % slower at every shape >= 2,176 rows.
- TunableOp (cuBLAS + cuBLASLt algorithm search) picks cuBLASLt tiles for the large shapes from **short tuning
  bursts** (gate_up 5.88 ms during tuning) that do not survive the steady state (7.09 ms, slower than cuBLAS 6.94):
  the tuning burst runs before the power limit pulls the clock down. Steady-state gain only at 1,088 rows for the
  4096 x 4096 shapes (split-K 3: 0.2345 -> 0.2057 ms, -12 %); T8 has few such steps (< 0.5 s in total).
- The remaining 8-12 % to the clock-limited peak is the usual SM80 GEMM efficiency. The clock itself is set by the
  300 W limit: a kernel can only get faster by spending less energy per FLOP, and every backend tried lands at the
  same 1.08-1.11 GHz.
- **Fused gate_up + SiLU x mul** (one Triton kernel, two accumulators): bit-identical to production in the exact
  variant (0 mismatches), but 9.61 ms vs 7.39 ms for production (cuBLAS 6.94 + `silu_and_mul` 0.34 ms). The
  activation it removes is 0.34 ms per 7,616-row chunk and layer = 4.0 s on T8 even if the fusion were free;
  the Triton GEMM loses more than that. **Rejected on the A100** (it won on the dev RTX 5080: wrong proxy).

## 2. Full attention (SEG-FA2 tile calls, head dim 256, GQA 16/4)

| Shape (query rows x keys) | FA2 (production) | FlashInfer 0.7.3 | cuDNN SDPA | cuDNN, KV expanded |
|---|---|---|---|---|
| 7,616 x 32,768, non-causal (context segment) | **21.85 ms, 187.2 TF/s**, 1239 MHz | 26.76 ms, 152.8 | 45.44 ms, 90.0 | 46.75 ms, 87.5 |
| 7,616 x 7,616, causal (chunk diagonal) | **2.91 ms, 163.5** | 3.36 ms, 141.4 | 5.51 ms, 86.2 | 5.78 ms, 82.2 |
| 1,088 x 32,768, non-causal | **4.43 ms, 131.9** | 5.39 ms, 108.4 | 7.28 ms, 80.2 | 8.34 ms, 70.0 |
| 1,088 x 1,088, causal | 0.114 ms, 85.3 | 0.113 ms, 85.9 | 0.158 ms, 61.6 | 0.207 ms, 47.0 |

- FA2 is the fastest at every shape that matters (FlashInfer ties only on the tiny causal block). Outputs agree
  within one BF16 step (FlashInfer LSE converted from base 2), so a swap would not have been exact anyway.
- FA2 holds a **higher clock than the GEMMs at the same 300 W** (1239 vs ~1100 MHz) because its tensor cores are idle
  ~32 % of the time: 187.2 TF/s = 68 % of the 274 TF/s peak at 1239 MHz. With 16 query rows per warp, head dim 256
  costs 1/16 B of shared memory per FLOP (each warp reads the whole K and V tile), which equals the SM80 shared-memory
  rate of 128 B/clk against 2048 FLOP/clk: FA2's hd256 kernel is co-limited by shared memory and tensor cores, and
  the register file (16 x 256 fp32 accumulators = 128 registers/thread) forbids more rows per warp.
- Ceiling for a better kernel: if attention reached the GEMMs' energy efficiency it would run at <= ~215-220 TF/s at
  300 W (the clock falls as the tensor cores fill). On T8 attention is 2.22e16 FLOP = **~119 s at 187 TF/s, >= ~101 s
  at 220 TF/s**: at most ~18 s (4 % of the T8 makespan), only with a new SM80 kernel (CUTLASS/CuTe, not a library
  swap), multi-day and with numerics that differ from FA2 in the summation order.

## 3. The golden T8 critical path (q67 trace, q68 kernel profile)

Golden v1.3.5 (image sha256:31a9730e...), A100 80GB PCIe 300 W, T8 (22 requests, 2,756,743 prompt tokens, Poisson
0.1/s, no reuse): 0.0502 QPS, 22/22, 0 errors, 0 runtime compiles, pool 286,261 tokens / 273 blocks, 0 preemptions.
Raw: `results/a100pod/20261212-prefill-micro/base-nr-trace/` (step trace re-analysed with the riding fix below);
profile: `results/a100pod/20261212-decode-anatomy/base-anatomy/` (observation run, 0.050 QPS with the profiler).

| Part | Seconds | Steps | Note |
|---|---:|---:|---|
| Before the first send | 26.5 | | first Poisson arrival of the scenario: not engine time |
| Prefill-only chunks | 167.0 | 179 | |
| Mixed chunks (chunk + 1-2 decode rows) | 169.3 | 219 | every chunk with a live decode carries it |
| Decode-only, kv-paced | 45.8 | 2,949 | the running prefill has no free blocks: decode work, **not idle** |
| Decode-only, policy (banking) | 19.8 | 1,401 | I-19: decode-only until the TPOT allowance covers a full chunk |
| Decode-only, nothing waiting | 9.2 | 587 | tail and gaps |
| Idle | 0.3 | 5 | |
| **Client makespan** | **438.4** | | engine span 411.3 s; GPU busy throughout |

**Prefill-carrying steps, 336.3 s**, per kernel family (profiled chunks of 2,178-7,618 tokens, median 6,530; linear
parts scaled per token, attention as the remainder): GEMM ~171 s (61.6 us/token; FLOP model 172.8 s) | FA2 ~119-135 s
(FLOP model at 187 TF/s 119 s) | other kernels ~21 s (act_and_mul 9.2, GDN chunk kernels ~25, add-RMSNorm 7.9, conv1d 4.8,
elementwise / index ~7 ms per chunk) | merge + dequant + riding decode attention ~4 s | idle ~5 s (8-15 ms per chunk,
~24 host syncs per step: a Device->Pinned then Pinned->Device copy pair per GDN layer; not vLLM's FLA chunk indices,
which v0.34 precomputes; source not yet pinned).

**Decode-only steps, 74.8 s**: 3,589 one-row steps (p50 14.5 ms) + 1,348 two-row steps (16.7 ms); every decode row
carries 2 tokens (n-gram k=1, 11.8 % acceptance). Profiled step, exclusive ms: weight GEMVs 10.3 (incl. 0.54 split-K
reduce; 15.86 GB at ~1,540 GB/s) | decode attention 2.70 (split 2.08 + merge 0.62) | GDN 0.46 | norm / act / rope /
cache write 0.6 | idle ~0.4 in CUDA-graph mode (unprofiled 14.5 ms vs busy 14.1). The ~4.5 ms above the weight read
is therefore mostly KV traffic, not launch or host time.

### 3.1 Correction: decode rows do ride the chunks

The step line (`vllm_plugin.py`, `[hermes] step`) books any request with more than one scheduled token as a prefill
row, and an n-gram decode row schedules 2 tokens. `critical_path.spec_rows_as_decode` relabelled such rows only in
steps without a chunk, so every chunk looked prefill-only ("0 of 398 chunks carry a decode row", reported and then
withdrawn on 12-12). `critical_path.rides_from_requests` now moves rows of requests already past their first token
(from the engine's req lines) to the decode fields: 219 mixed chunks. Raw check: in the 24 chunks the token-count rule
cannot classify, the request windows decide; in the 374 others, 206 carry 1-2 rows of 2 tokens and **every chunk with a
live decode carries it (206 of 206)**. A riding row costs -5 ms (95 % CI -20 to +10 ms; 267 full chunks, controlled
for context): free within noise, as expected for 2 rows on a 7,616-row forward.

## 4. Why decode averages 1.27 rows

Decode-only time by what else existed at that step (request windows from the engine's req lines):

| State during the decode-only step | Seconds | Steps |
|---|---:|---:|
| 2 rows decoding | 22.4 | 1,348 |
| 1 row; another summary still waiting for / in its prefill, would fit in the pool beside it | 27.0 | 1,891 |
| 1 row; another summary waiting, does not fit beside it | 14.4 | 993 |
| 1 row; nothing else pending | 8.5 | 542 |
| 1 row; short answer alone (sprint) | 2.4 | 163 |

- 7,022 of the 7,282 generated tokens belong to the 8 summaries (633-1,107 tokens each). Their prefills are serialized
  behind 14 other cold ~125K-token prompts, so consecutive summaries reach their first token 17-127 s apart while a
  summary decodes for 28-70 s. Rows come only from summaries that happen to overlap.
- The pool (286K tokens) holds at most two long requests, so summary decode can never reach 3 rows; +~1.4 GiB would be
  needed for a third, and only ~0.8 GiB is left (own peak 22.76 GiB + the provider's 0.41 GiB blip under 24 GiB).
- TPOT slack exists: the summaries ran at 1.9-3.8x their reference TPOT (one at 5.7x) against a 7x internal limit.
  Deferring the earlier summary of the pairs (82,142), (147,39), (86,5) by <= 32 s and decoding each pair together:
  68.9 s instead of 74.5 s of decode-only steps, **-5.6 s (MODEL)**; (112,28) would need a 127 s wait. The runs that
  overlap by chance already give 1,348 two-row steps, which is why the gain is small.
- GDN state is per request (fixed size) and never limits the batch here; KV capacity and arrival structure do.

## 5. Sequential, mixed, finer-mixed and co-run execution on a power-capped card

Both phases run at the 300 W limit: prefill chunks 307 W / 1,155 MHz, decode-only steps 295-306 W / 1,305-1,320 MHz
(nvidia-smi samples aligned to the trace, n = 39 / 7), and the weight-only decode step of the q69 micro 300 W with
the power-cap throttle in 100 % of the samples (1,283 MHz, 1,579 GB/s, 10.04 ms for 15.86 GB). Time is energy / 300 W.

| Execution | T8 effect vs golden | Basis |
|---|---:|---|
| Sequential (no riding) | +3.1 s | 217 riding rows x 14.5 ms; a ride costs ~0 (section 3.1) |
| **Mixed batching at 7,616-token chunks (golden)** | 0 | rides every eligible chunk |
| Finer mixing (1,088-token steps so every decode token rides), even with CUDA graphs, no host syncs, split-KV attention | **>= +1 ms per extra ride** | q67 steady state at 300 W: GEMM +12.1 % per token at M = 1,088 (+7 % at 2,176); per-step dequant 1.8 ms; one 7,616 chunk -> 7 steps costs >= ~79 ms for 6 rides = +13 ms per ride vs 11.8 ms saved (a decode step minus its own 2.7 ms attention) |
| Co-run on two streams (decode graph on a high- or equal-priority stream during the chunk) | **-2.5 to -5.4 s at most** | q69 A100: 6.3 ms per GEMM-only chunk, 13.6 ms per chunk with FA2; the same per chunk with 4 or 12 decode steps co-run: power-bound, not unit-bound |

Weight sharing between prefill and decode is bounded by the number of prefill-carrying steps (each visits each
layer's weights once); golden already shares in all of them, and making steps smaller costs more GEMM efficiency
than the decode weight reads it removes. A two-forward engine (separate persistent batches, separate cuBLAS
workspaces: two graphs captured on one workspace deadlock when replayed concurrently, found on the dev GPU) would buy
<= 1.3 %: not worth building now.

## 6. Two ceilings and the QPS bound (one joint model; savings are not summed)

| Component | Golden | Existing kernels, best scheduling | New structures, exact |
|---|---:|---:|---:|
| Dense GEMM | ~171 | 171 | 171 (no exact FLOP removal without reuse; a layer-0 projection table from the embedding saves ~1.3 s but is not bit-identical) |
| Full attention prefill | ~119-135 | 119 | >= 101 (custom SM80 hd256 kernel at GEMM-like energy efficiency) |
| Other prefill kernels + idle | ~30 | 25 (host syncs removed) | ~15 (fusion of the memory-bound kernels) |
| Decode-only | 74.8 | 69 (pairing) | ~55 (pairing + GEMV at ~1,750 GB/s + attention at ~75 % of HBM) |
| Engine span | 411 | ~384 | ~342 |
| T8 QPS (incl. the 26.5 s before the first send) | **0.0502** | **~0.0536** | **~0.060** (~0.062 with MTP, which is RULE_UNCERTAIN) |

- 0.08 QPS needs 275 s in total = 248.5 s of engine time; the GEMM + attention FLOPs alone take >= 272 s at 300 W.
  Not reachable with exact computation on this card; 0.1 even less. The 250 W evaluator card is more power-bound.
- KV waits are counted as the decode work that fills them (GPU busy), never as idle.

## 7. Candidates by expected T8 seconds (exact unless stated)

| # | Candidate | T8 seconds | Evidence | Cost |
|---|---|---:|---|---|
| 1 | Decode attention: CONV=1 (8-13 % per layer) + fused split/merge + launch config | -4 to -5 (-8 with a restructured kernel) | CONV: A100 micro, bit-identical 9/9; merge 0.62 ms per step profiled; config sweep NOT MEASURED (q69 packaging error) | small; bit-identical for CONV and tile-64 configs |
| 2 | Remove the ~24 per-GDN-layer host syncs of prefill steps | -3 to -5 | q68 profile, source not pinned | small once located |
| 3 | Pair summary decodes by deferral (controller) | -5.6 | MODEL from the trace | medium; TPOT margin of short summaries |
| 4 | Fuse prefill memory-bound kernels (act_and_mul, add-RMSNorm, elementwise / index) | <= -10 | profile shares | medium; exactness per kernel |
| 5 | Custom SM80 hd256 prefill attention | <= -18 | q67 FA2 at 68 % of the clock-limited peak | multi-day; summation order differs |
| 6 | Decode GEMV for M = 2 at ~1,750 GB/s | <= -6 | 1,540-1,579 GB/s measured | medium; not bit-identical to cuBLAS |
| 7 | Two-stream co-run engine | <= -5.4 | q69 A100 | multi-day; deprioritized |
| 8 | MTP-W | -18 (measured, T8 +4.5 %) | A100 12-11 | parked: RULE_UNCERTAIN |
| - | Rejected: aligned SoA KV layout (+-3 % on A100), fused gate_up+SiLU (slower), library swaps, TunableOp, finer mixing | | | |

Joint estimate of 1-4 (the decode items share the decode-only steps, so they are applied in sequence, not summed):
~-20 s -> ~0.0527 QPS (+5 %); with 5 and 6, ~0.055. Next: build 1 + 2 (+ 3 behind a flag) as one candidate and
compare it with golden on T8 and the release workloads on the same pod; continue the prefill-structure research
(attention kernel, GDN chunk kernels, memory-bound fusion), since prefill stays ~82 % of the engine time.

## 8. Afternoon cycle (12-12, after the critical-path directive): P1-P4 root causes and corrections

### 8.1 P1 prefill host synchronization: smaller than estimated

- What "24 host syncs per step" counted: `step_prof` summed `aten::item`, `aten::_local_scalar_dense` and
  `cudaStreamSynchronize` events, so one `.item()` counts up to three times (now split: `stream_syncs`). GPU gaps in
  a profiled 6,532-token chunk: 16 gaps > 100 us = 4.05 ms (largest 1.25 ms: Device->Pinned then Pinned->Device, the
  pattern of EMB-SO's host round trip of the input ids: D2H ids, CPU gather of the embedding rows, H2D; others
  0.3-0.4 ms index / elementwise -> H2D metadata copies), all gaps 7.9 ms (the rest: < 100 us launch gaps of ~1,240
  eager kernels). Profiled steps add the profiler's own overhead and two device syncs.
- Scope difference: the 0.3 s engine idle counts time with no step scheduled; the 8-15 ms are gaps inside a step's
  wall time and are part of the 336.3 s of prefill-carrying steps.
- vLLM 0.34 already precomputes FLA's chunk indices (gdn_attn.py "avoids GPU->CPU sync in prepare_chunk_indices"),
  and pth_seg uses host-side `query_start_loc_cpu` / `seq_lens_cpu_upper_bound` (no sync per attention layer).
- **Estimate: ~1 s on T8 removable** (398 chunks x ~2-3 ms), below the 1 s experiment threshold; source attribution
  by stack is now in `step_prof` (`HERMES_STEP_PROF_STACK=1`), to be read in the next profiled run before any change.

### 8.2 P2 decode attention (A100 sweep, q70 micro, 180 rows, T8-weighted 55 % 1 x 125K / 30 % 150K + 120K / 15 % 70K)

| Configuration | ms / layer 125K / 150+120K / 70K | Weighted speedup | Bit-identical |
|---|---|---:|---|
| production (tile 64, warps 4, stages 2, waves 8) | 0.386 / 0.663 / 0.265 | 1.00 | - |
| + CONV | 0.351 / 0.586 / 0.241 | 1.11 | yes |
| + CONV + page-scalar block table | 0.322 / 0.530 / 0.220 | 1.21 | **yes** |
| + CONV + merge tiled over D (DB 32 / 64 / 128) | 0.296 / 0.587 / 0.189 | 1.26 | no (<= 7.6e-6) |
| tile 128, waves 4 / 16, stages 3-4, warps 8 | | <= 1.10 | mostly no |

SM80 correctness: 18/18 (`test_pth_decode_conv.py`: all 256 int8 values, CONV in both kernels, page scalar, early V,
tiled merge within one bf16 ulp). The combination page-scalar + tiled merge was not in the sweep. The merge is the
spill / low-parallelism kernel described in section 3; page-scalar reads the block table once per KV tile.

### 8.3 P3 I-19 banking (19.8 s): mandatory decode work, not a removable bubble

- The 1,401 policy steps produce output tokens at the TPOT pace; a request's token t+1 needs token t, so at most one
  token per request rides a chunk (golden rides all 219 eligible chunks). Banking decides when decode work runs, not
  how much: the decode-only time falls only with more rides, more rows per step, or fewer forwards.
- Slower pacing gives more rides per decode window: decode-only steps per chunk k = (chunk / tau - 1) / (1 - step / tau)
  (chunk 0.85 s, step 14.5 ms): ~28 at tau = 3 x 14.3 ms, ~14 at 5 x. Over the policy phases only (the KV-paced phases
  have no chunk to ride) this is <= 1-3 s, and longer decode windows hold KV longer (more KV-paced time). Measured in
  q70 arm `dec-k45-t8` (kappa floor 4.5) instead of modelled; on W03 (12-09) uniform kappa 6/4 was worse.
- Q2 (misprediction): over-banking produces tokens earlier, which shortens the window (slightly fewer rides): second
  order. Q3 (full-chunk policy blocks mid-size chunks): by design; section 5 shows finer chunks lose. Q4: no (one token
  per request per chunk). Q5: see the arm.

### 8.4 P4 decode pairing: the -5.6 s estimate violated the TPOT guarantee

The controller keeps every request's mean TPOT within tau at every possible stopping point, because the output length is
unknown at runtime (max_tokens 1,200 vs 128 separates summaries from short answers, but not their length). Deferring a
summary's decode by 20-32 s right after its first token, as the section 4 estimate assumed, would give an early-EOS
request a huge TPOT. A TPOT-safe hold needs banked slack first; with chunks interleaved, slack accrues at ~30 ms per token
at kappa 6, so a 20 s hold needs ~630 tokens decoded first (summaries have 633-1,107). **SLO-safe pairing: ~0-2 s.
Not built.** (Section 4's -5.6 s is withdrawn.)

### 8.5 Exact kernel items built this afternoon (flags, default off)

| Item | Flag | Exactness | Micro | T8 expectation (MODEL) |
|---|---|---|---|---|
| CONV (int8 -> bf16 by PRMT + packed FMA) | `HERMES_PTH_DEC_CONV=1` | bit-identical (SM80 18/18) | decode attn 1.11x (A100) | with page scalar ~-2.3 s |
| Page-scalar block table | `HERMES_PTH_DEC_PAGE_SCALAR=1` (existed, off) | bit-identical | with CONV 1.21x (A100) | (in the line above) |
| Split-KV merge tiled over D | `HERMES_PTH_DEC_MERGE_DB=64` | within 1 bf16 ulp | with CONV 1.26x (A100) | ~-0.3 s more than the line above; accuracy-gated |
| GDN solve_tril, 4 substitutions interleaved | `HERMES_GDN_TRIL_ILP=1` | bit-identical per launch config (36/36 dev; whole chunk_gated_delta_rule_fwd equal) | dev RTX 5080 1.37x; A100 stock 9.3 ms per 7,616-token chunk | ~-0.9 s |

A100 per-kernel breakdown of a profiled 7,616-token chunk (q68, 5 steps, ms): GEMM 128x256 361.0 + 256x128 106.3, FA2
hd256 122.7 (16 calls), act_and_mul 10.8, GDN chunk_h 10.2, solve_tril 9.3, fused add-RMSNorm 9.2, chunk_o 8.0,
causal_conv1d 5.7, pth_seg merge 5.1 (32 calls), index_elementwise 5.0, elementwise 4.4, recompute_w_u 4.3, post-conv
4.0. GEMM at M = 7,616 runs at ~225 TF/s over ~6.9 B linear parameters: ~88 % of the bf16 peak at the power-capped
1,155 MHz (255 TF/s); GEMM time falls only with less energy per FLOP, not with a better schedule.

## 9. Bubble table (golden T8, A100 80GB PCIe 300 W, q67 trace + q68 profile; engine span 411.3 s)

Wall-clock accounting (classes are disjoint, sum = engine span); kernel sums are per step and never added to it.

| Component | Current cost | Mandatory | Removable (exact) | Critical-path gain | Evidence |
|---|---:|---|---:|---:|---|
| Scenario's first arrival (before first send) | 26.5 s | yes (workload) | 0 | 0 | client timestamps; not removable by rule |
| Prefill GEMM (inside chunks) | ~169 s | yes: ~88 % of the clock-limited bf16 peak | ~0 | 0 | 2,756,743 prompt tokens x 61.4 us (q68: 467 ms / 7,616 tokens); 225 TF/s at 1,155 MHz |
| Prefill attention FA2 + seg merge + dequant | ~131 s | mostly: ~2.4e16 causal FLOPs at ~175 TF/s = 69 % of the clock-limited peak | <= 2 s exact (merge passes); <= 18 s with a new SM80 hd256 kernel | <= 2 / <= 18 s | remainder of the 336.3 s prefill-carrying time after GEMM, the other kernels and idle |
| GDN chunk chain (incl. conv1d, post-conv) | ~15 s | mostly | ~1 s (solve_tril ILP, built) | ~0.9 s | q68 9.3 ms solve_tril / chunk; dev 1.37x |
| Memory-bound prefill (act_and_mul, norms, elementwise, index) | ~11 s | partly | ~3-4 s with GEMM-epilogue / conv fusion (not built; not bit-identical) | 3-4 s | q68 |
| In-chunk GPU idle (launch gaps, syncs, H2D) | 3-6 s | partly (eager launches) | ~1 s | ~1 s | q68 gaps: 16 > 100 us = 4 ms / chunk |
| Decode rows riding chunks (219 chunks) | ~0 | - | 0 | 0 | riding -5 ms (CI -20..+10) |
| Decode-only, KV-paced | 45.8 s | yes at this pool size (2 long requests fit) | 0 without more KV | 0 | critical_path blocked_reason |
| Decode-only, policy / banking | 19.8 s | yes: required tokens at the TPOT pace | <= 1-3 s by slower pacing (arm `dec-k45-t8`) | <= 1-3 s | section 8.3 |
| Decode-only, nothing waiting | 9.2 s | yes (tail) | 0 | 0 | |
| Decode step itself (all decode-only steps) | 14.5 ms (1 row) | GEMV 10.3 ms at 1.58 TB/s | attention 2.7 -> ~2.2 ms (CONV + page scalar, bit-identical) | ~2.3 s | q68 profile, q70 sweep |
| Engine idle | 0.3 s | - | 0 | 0 | 5 steps |

Why 0.3 s versus 8-15 ms: the 0.3 s is time with no step at all; the 8-15 ms are gaps between kernels inside a step.

Waterfall (MODEL until measured; exact items first): golden 411.3 s -> decode attention -2.3 -> GDN-TRIL -0.9 -> host
syncs -1 -> merge passes -1..-2 -> pacing -1..-3 -> memory-bound fusion -3..-4 -> co-run overlap -2.5..-5.4 (needs a
second stream in the engine). Exact and built today: ~3.2 s (0.8 %). All items: ~12-19 s (3-5 %): T8 0.0502 ->
0.052-0.053. Section 6's ceiling (0.0536 with existing kernels) stands.

### 9.1 KV-paced phases: the free blocks are the decode growth reserve

Golden T8 step trace v2 (free blocks, partial prefills, outstanding blocks), decode-only steps with a waiting request
(4,350 steps, 84.1 s incl. policy steps): 2,031 steps have exactly 5 free blocks (5,440 tokens) and one admitted
partial prefill that still needs 51-162 blocks. 5 blocks = the growth the running summaries may still need at
max_tokens 1,200 (output length unknown at runtime), so a 7-block chunk cannot start and nothing is idle by policy.
Option (Track B, not built): let a partial chunk borrow the reserve and roll it back (free its trailing blocks,
rewind num_computed_tokens) when a decoder needs a block; ~one 5-block chunk per KV-paced episode with the decode rows
riding: <= ~5 s on T8 (MODEL), with a recompute risk of ~0.6 s per rollback and vLLM block-table surgery.

## 10. q70 (A100 80GB PCIe, one pod, 14:27-15:04 KST, $1.27): what was run and what it shows

Run: golden v1.3.5 (A), CONV + tiled merge DB 64 (C, hermes:v1.3.6-rc4-dec), C + kappa floor 4.5 (D). **CONV + page
scalar (B) was NOT MEASURED end to end** (only in the micro sweep). All three on T8 with the step trace, in that order.

| Metric | A golden | C CONV + merge | D C + kappa 4.5 |
|---|---:|---:|---:|
| Client makespan / raw QPS | 434.1 s / 0.0507 | 436.3 s / 0.0504 | 437.2 s / 0.0503 |
| SLO vs 12-11 cold T8 reference (other pod: diagnostic) | 22/22, TTFT 7.66x, TPOT 5.66x | 22/22, 7.72x, 5.40x | 22/22, 7.74x, 5.34x |
| Accuracy mean / min | 0.998 / 0.876 | 1.002 / 0.910 | 1.013 / 0.985 |
| Generated tokens | 6,697 | 6,988 (+4.3 %) | 7,367 (+10.0 %) |
| Engine span | 407.1 s | 409.3 s | 410.1 s |
| Decode-only step, 1 row: n / p50 | 3,305 / 14.5 ms | 3,906 / **13.7 ms** | 3,611 / 13.7 ms |
| Decode-only step, 2 rows: n / p50 | 1,235 / 16.7 ms | 1,036 / **16.1 ms** | 1,370 / 16.1 ms |
| Decode-only steps / mean time | 4,540 / 15.18 ms | 4,942 / 14.29 ms | 4,981 / 14.43 ms |
| Prefill-carrying time (mixed + prefill-only) | 337.9 s | 338.5 s | 338.1 s |
| Decode-only kv-paced / policy / nothing waiting | 38.6 / 21.1 / 9.2 s | 37.0 / 24.3 / 9.3 s | 40.0 / 22.6 / 9.4 s |
| KV pool | 273 blocks | 289 blocks | 289 blocks |
| Own peak device memory | 22.705 GiB | 22.701 GiB | 22.73 GiB (23.11 incl. the host's foreign blip) |

1. **E2E:** not resolvable. Output length differs by +4 % / +10 % between arms (golden itself: 7,259 tokens on the q67
   pod, 6,697 here, -7.7 %): load-dependent numerics change answers' lengths, so one T8 run per arm cannot resolve
   0.5-3 % effects. No QPS gain is claimed.
2. **Same row count, same pod:** decode-only step -0.8 ms at 1 row (-5.5 %), -0.6 ms at 2 rows; per decode-only step on
   average -0.9 ms. Prefill-carrying time unchanged (as expected: the change is in the decode kernel).
3. **Length-normalised model (analysis only, not a QPS):** -0.9 ms x 4,540 decode-only steps = **-4.1 s** on T8 at
   golden's output length (~1.0 %).
4. **KV pool 273 vs 289 blocks is not caused by the code:** golden's JIT warmup compiled Triton kernels on a cold cache
   (6.75 s), the rc4 arms found theirs compiled by the micro sweep (0.08 s); "Memory after warmup" shows 0.27 GiB less
   free memory after a compiling warmup, and vLLM sizes the pool from it. Peak memory is the same. The evaluator starts
   cold (273 blocks). Release comparisons must start every arm from the same cache state.
5. **kappa 4.5** (S8 floor of the TPOT pacing target, tau = kappa x predicted batch-1 step; production 3.0, raised to
   6.0 under TTFT pressure): spends TPOT margin, removes no redundant work; policy time -1.7 s but kv-paced +3.0 s and
   10 % more tokens: no measurable gain. **Rejected.**
6. Tiled merge vs page scalar: C's 0.8 ms per step is the merge + CONV; the bit-identical CONV + page scalar was 1.21x
   vs 1.26x in the micro, i.e. ~85 % of C's gain without a numerical difference. **Adopt CONV + page scalar (exact) for
   the next candidate; keep the tiled merge off** (its extra ~0.1 ms per step does not pay for an accuracy question).

## 11. Work amplification audit: required work vs executed work (golden v1.3.5, T8, q70 pod, 12-12)

Required work = what this model must compute for this workload with exact semantics: every prompt token through all 32
layers except the last layer's query / attention / o_proj / MLP for rows whose output is never read (LL-DCE: only k/v
of layer 31 are needed for non-final rows), causal attention over every (query, earlier key) pair, one LM-head row per
request at the end of its prompt and one per committed output token. Sources: safetensors headers of the checkpoint
(exact parameter counts), the 22 prompt lengths of the run, vLLM counters, the step trace, nvidia-smi samples (5 s).

| Quantity | Required | Executed | Amplification |
|---|---:|---:|---:|
| Prefill tokens | 2,756,743 unique | 2,756,744 computed (+1 warm-up token); prefix hits 0, preemptions 0, recomputed 0 | **1.000** |
| Dense GEMM | 6,717 M params/token (6,918.5 M linear minus LL-DCE's 201.3 M) -> 37.04 PFLOP | the same GEMMs (no padding: chunks of 7,616 rows > the largest CUDA-graph size 64) | **1.00** |
| LM head | 22 rows + decode rows | + 1 row per scheduled partial prefill (398 x 2 GFLOP = 0.8 TFLOP) | ~1.00 |
| Attention pairs (7 layers on all rows) | 1.9343e11 causal pairs -> 22.18 PFLOP | 1.9537e11 pairs in 128 x 64 tiles (diagonal + segment ends) | **1.010** |
| KV staging (SEG-FA2) | 0 (an int8-direct kernel needs none) | gather + dequant ~5.0 ms and LSE merge ~5.1 ms per 7,616-row chunk (q68) -> ~4 s on T8 | removable ~2-4 s |
| Decode query tokens | 6,719 committed | 6,001 target row-forwards + 5,978 n-gram draft tokens verified (718 accepted, 12 %) | 1.78 tokens per committed |
| Decode weight passes | - | 4,540 decode-only steps (1.27 rows mean), ~96 % of the row-forwards; ~4 % ride on prefill chunks | 0.68 passes per committed token |

Time at the clock the card actually sustains (median 1,147 MHz at 299 W of 300 W, 248 busy samples; power is the limit;
peak at that clock 108 x 2,048 x f = 254 TF/s):

| Component | Time | Achieved | Of clock-adjusted peak | At 100 % of it | Of nominal 1,410 MHz (312 TF/s) |
|---|---:|---:|---:|---:|---:|
| Dense GEMM | 169 s | 219 TF/s | 86.3 % | 146 s | 70.2 % |
| Full attention | 131 s | 169 TF/s | 66.7 % | 87 s | 54.3 % |

**Answer to "why ~300 s and no tens of seconds removed":** there is no redundant prefill work to eliminate: tokens,
GEMM FLOPs and attention pairs are executed 1.000 / 1.00 / 1.010 times what the model requires. The 300 s are
mandatory FLOPs at a clock the 300 W cap holds at 1,147 MHz. What can be removed is efficiency, not work:

| Bottleneck | Actual cost | Mandatory cost (100 % of clock peak) | Redundant cost | Efficiency gap | Removable time (estimate) | Root cause | Proposed architecture |
|---|---:|---:|---:|---:|---:|---|---|
| Full attention | 131 s | 87 s | ~1.3 s (tiles) | 44 s | 9-25 s (MODEL) | FA2 hd256 shared-memory bound: 5,120 smem vs 4,096 tensor cycles per KV block (every warp reads all of K and V) | HX-PV2 (PV on 4 x 2 warps, ceiling 91 %; A100 micro in q72), then QK + PV split (ceiling 100 %) |
| Dense GEMM | 169 s | 146 s | 0 | 23 s | <= 5 s | cuBLAS at 86 % of the power-capped clock; FLOPs per joule fixed by BF16 tensor cores | none today (precision changes are forbidden); fusion only around it |
| GDN + memory-bound prefill ops | ~26 s | not FLOP-bound | 0 | - | 5-10 s (MODEL) | ~40 small kernels per chunk (chunk_h 10.2, solve_tril 9.3, chunk_o 8.0, norm 9.2, act 10.8 ms ...) | fusion of conv / gate / norm; GDN-TRIL (~1 s, A100 in q72) |
| KV staging + LSE merge | ~4 s | 0 | ~4 s | - | 2-4 s | int8 -> bf16 scratch per segment, pairwise merges | direct int8 tile loads in the attention kernel |
| Decode-only steps | 69 s | weight read 8.3 ms/step at HBM peak (16.2 GB) | n-gram drafts: 5,260 rejected verify tokens | step 15.2 ms vs 8.3 ms | CONV + PS -4 s (measured per step); more tokens per forward needs MTP (row 4; draft prefill cost) | TPOT pacing makes ~1 forward per output token with 1.27 rows; long chunks cannot carry the decodes | decode kernels (done), allowed native MTP with its prefill cost measured |
| Before the first arrival | 26.5 s | 26.5 s | 0 | - | 0 | the client's schedule | - |

The largest removable cost is the attention efficiency gap (44 s at 100 %), then GEMM efficiency (power-bound) and the
GDN / memory-bound tail. A 40 s critical-path saving therefore needs a much better attention kernel AND the GDN /
memory-bound tail AND decode; no single redundant-work item of that size exists. Power note: at the cap, less
energy per FLOP (fewer shared-memory and register-file accesses per MMA) also raises the clock; HX-PV2 cuts
shared-memory reads per KV block by 12.5 % (640 -> 560 KB).

## 12. q72 early micro (A100 80GB PCIe, pod tdw5zvcqhy1gzr, 15:43 KST): HX-PV2 is exact and 8-10 % slower

| Shape (HQ 16 / HKV 4 / d 256) | vLLM FA2 | HX-PV2 | FA2 2.7.4 own build | Bit identity |
|---|---:|---:|---:|---|
| 7,616 x 16,384 segment | 11.025 ms, 185 TF/s at 1,230 MHz (68 %) | 11.932 ms (x0.924) | 11.043 ms | HX = vLLM = FA2 2.7.4 |
| 7,616 x 6,000 segment | 4.061 ms (68 %) | 4.503 ms (x0.902) | 4.079 ms | yes |
| 7,616 causal chunk | 2.905 ms (58 %) | 3.211 ms (x0.905) | 2.904 ms | yes |
| 7,616 x 23,232 causal | 13.974 ms (65 %) | 15.204 ms (x0.919) | 13.981 ms | yes |
| 2,048 x 16,384 | 3.467 ms (55 %) | 3.811 ms (x0.910) | 3.453 ms | yes |
| 4 x (512 x 4,096) packed | 0.903 ms (54 %) | 0.987 ms (x0.915) | 0.898 ms | yes |
| T8-weighted SEG-FA2 attention (7 layers, model) | 120.6 s | 130.9 s (x0.921) | - | - |

- HX-PV2 is exact (bit-identical to vLLM's FA2 on SM80 at every shape, 13/13 tests vs FA2 2.7.4 with the a100 tile) and
  8-10 % slower everywhere (this table: three heavy kernels interleaved at equal clocks; section 13 explains why the
  many-variant probe bench shows +4.6-5.4 % in ms and +9.2-9.6 % in cycles).
- **Correction (q73 / q74, section 13):** the first reading written here ("the shared-memory model is not the binding
  limit"; "a third barrier phase-locks the warps and exposes the softmax") is **refuted**. An extra barrier in FA2 costs
  ~0 % and HX-PV2 without its third barrier is still +3.6-4.0 %: warps already run in lock step (skew 2 cycles per
  block). Shared-memory bandwidth IS the binding resource (FA2 at ~84 % of its 640 KB-per-block floor); HX-PV2 loses
  because the 12.5 % fewer V reads (about -2.5 to -4 %) are outweighed by the P store to shared memory (+3.7 to +6.3 %)
  and the acc_o rescale moved into the PV phase (+3.4 to +7.1 %).
- vLLM's FA2 is the stock 2.7.x kernel: our FA2 2.7.4 build is bit-identical and as fast (+-0.6 %).
- GDN-TRIL (A100): 37/37 bit-identical; solve_tril 0.220 -> 0.175 ms at 6,530 tokens (1.26x, 4 warps; 8-warp configs
  0.67x, the autotuner avoids them); 1.09 ms per chunk of 24 layers ~ 0.4 s on T8: below the 1 s bar, NOT adopted.
- Candidate for the release core of this session: rc6-exact (CONV + page scalar), chosen by hx_decide.py.

## 13. Attention gap, PROFILE -> ISOLATE -> EXPLAIN (q73 / q74 probes, A100 80GB PCIe, 12-12 16:04 / 16:15 KST)

Instrument: `csrc/hx_attn/attn_probe.h` (FA2 2.7.4's hd256 loop copied with compile-time ablation bits; per-warp
clock() phase laps; per-CTA SM id + globaltimer) and HX-PV2 with a Probe parameter; `benchmarks/micro/attn_probe_bench.py`;
attribution `benchmarks/analysis/attn_gap_attribution.py`. Nsight Compute: **BLOCKED** (the provider denies counter
access in the container: ERR_NVGPUCTRPERM), so stall reasons per SASS instruction are not available; the static SASS
(cuobjdump of the same cubins) and the ablations stand in for them. Every ablation removes work, so its output is wrong
by design: these are cost probes, never serving numbers. All variants ran interleaved under the SW power cap (throttle reason 0x4, 1,215-1,335 MHz at ~300 W).

**Measurement caveat found while explaining HX (do not read the ms column alone):** in this 16-19-variant interleave, the
light ablations (no softmax, MMA only, no MMA) draw less power, and the variant that runs after them inherits a higher
clock from the slow power controller. Per-variant ms therefore carries a neighbour bias of up to ~5 points at seg16k
(FA2 copy sampled at 1,230 MHz, most ablations at 1,275-1,335 MHz). Cycles per block at the NVML clock sampled during
the variant's window remove most of it, but NVML reports 15 MHz steps (1.2 %), so they carry their own +-2 points. Every
effect below is therefore a RANGE over {ms, cycles} x {q73, q74}. Cross-check: q72's 3-kernel bench (vLLM FA2, HX, FA2
2.7.4; all heavy, all sampled at 1,215-1,230 MHz) gives HX +8.2 % at seg16k and +10.9 % at seg6k, which matches the cycle
column (+9.2 / +9.6 %), not the ms column (+4.6 / +5.4 %). The probe HX and the shipped HX are the same SASS (2,640
instructions; only two prologue S2UR reads are swapped), so the bench difference is measurement, not code. Future probe
rounds: two kernels per interleave (variant vs FA2 copy), with long windows.

Bit identity vs vLLM's FA2 on all shapes, for each of: FA2 copy, FA2 copy with timers, HX, HX with timers, stock FA2
64 x 64 x 4 at 1 and 2 CTAs per SM (per warp the same 16 rows x 64-key blocks), FA2 with the exact lazy rescale (q75).

| Probe (FA2 hd256, 7,616 queries) | seg16k effect (range) | seg6k effect (range) | Reading |
|---|---:|---:|---|
| FA2 copy vs vLLM FA2 | -0.3 to +0.9 % | +0.7 to +1.9 % | the copy is the same kernel |
| no softmax (max, exp2, sum, rescale) | -2.5 to -6.1 % | -4.3 to -9.2 % | exposed softmax |
| no in-loop K/V copies | -3.1 to -8.9 % | -8.9 to -9.4 % | 64 KB of cp.async smem writes per block |
| no softmax + no copies | -8.9 to -16.1 % | -13.6 to -14.9 % | super-additive: each hides behind the other |
| MMA only (+ no ldmatrix) | -26.9 to -30.3 % | -26.5 to -27.8 % | ~95 % of the MMA floor |
| one extra CTA barrier | -0.4 to +4.6 % | -1.5 to -2.6 % | unresolved by this bench (sign flips with the measure) |
| no ldmatrix alone | +2.8 to +7.8 % | +3.0 to +5.5 % | removing smem reads alone exposes the copies' latency |
| HX-PV2 | +4.6 to +9.6 % (q72: +8.2 %) | +3.6 to +5.5 % (q72: +10.9 %) | |
| HX without barrier 3 | +3.6 to +10.4 % | +2.9 to +6.1 % | barrier 3 is at most ~2 points of HX's loss |
| HX without the acc_o rescale | +1.2 to +2.5 % | +0.1 to +1.3 % | the rescale in the PV phase costs ~3.4-7.1 points |
| FA2 + HX's P store and barrier (PV from registers) | +3.7 to +6.3 % | +3.6 to +4.8 % | the P round trip |
| stock FA2 64 x 64 x 4, Q in registers, 2 CTAs / SM | +18.3 to +19.8 % | +15.6 to +18.3 % | two CTAs per SM lose to 140 B of spills |
| stock FA2 64 x 64 x 4, 1 CTA / SM | +12.6 to +14.0 % | +10.8 to +13.5 % | 4 warps per SM hide too little latency |

**Why HX-PV2 is ~8-10 % slower at the T8 shapes (EXPLAIN, measured, ranges as above):**
- the P store to shared memory: +3.7 to +6.3 % (16 STS.32 per thread, 16 KB of smem writes per block, on a kernel that
  shared memory already binds);
- the acc_o rescale moved into the PV phase: +3.4 to +7.1 % (hx minus hx_norescale). In SASS the compiler interleaves the
  128 FMUL with the first HMMAs, but each HMMA waits for its rescaled accumulator after an LDS of the row factor; in FA2
  the same FMULs fill FP32 issue slots in the softmax phase, next to MUFU's exp2;
- partly paid back by reading V four times instead of eight in the 4 x 2 PV (derived as the remainder, about -2.5 to -4
  %, not measured on its own);
- barrier 3: at most ~2 points;
- ruled out: occupancy (1 CTA x 8 warps for both), registers (255 vs 254, no spill in the loop), instruction issue (+51
  instructions per block, ~1,460 of 4,096 issue slots), power (same power envelope: equal clocks in q72's 3-kernel bench).
Phase laps (timer build, +16 % overhead, read as shares only): FA2 QK 42 %, softmax 16 %, PV 31 %, barriers 10 %. In HX the
PV phase is +500 cycles per block, which matches the P store plus the rescale.

**Where FA2's gap goes (ISOLATE):**
- FA2 runs at 68 % of the clock-adjusted tensor peak; the MMA floor at the capped clock is ~66.5 % of its time.
- Shared memory carries 640 KB per 64-key block per SM: Q reload 64 KB, ldmatrix of K 256 KB and of V 256 KB, plus 64 KB of
  cp.async writes. At 128 B/clk that is 5,000 cycles, against 4,096 tensor cycles. FA2 takes 5,950 cycles per block, so it
  already uses ~84 % of the shared-memory bandwidth.
- Exposed costs above the MMA floor (NOT additive):
  - K/V copies, i.e. smem write bandwidth: 3-9 %;
  - softmax: 2.5-6 % (4-9 % at seg6k);
  - both together: 9-16 %;
  - smem operand reads: ~14 % once those are gone;
  - barriers: unresolved, -2 to +4.6 %.
- CTA tail: SM busy 0.984 on segments and 0.881 on causal chunks (~2.7 s on T8).
- Power: every variant runs under the 300 W cap at ~1,250 MHz.
- In T8 seconds (attention 120 s): softmax + copies would be worth 11-19 s if both were hidden completely (MODEL upper bound,
  not removable by a known exact design yet).

**What follows for REDESIGN (no kernel built yet):**
- The binding resource is shared-memory bandwidth, then the exposed softmax. A restructure that keeps exact per-warp math
  can at best reach the smem floor (5,000 cycles, -16 %) unless it cuts smem bytes; FA2 is at 84 % of that floor.
- Cutting bytes needs data reuse across warps; each measured mechanism for it costs 3.4-7 % (P through smem, rescale
  in PV), so HX-type layouts net a loss unless those overheads are designed away.
- Hiding the softmax under the other warps' MMA (warp-group ping-pong with SM80 named barriers, bit-identical by
  construction) attacks the 2.5-6 % exposed softmax and part of the interaction (~3-7 s on T8, MODEL), not the bandwidth.
- A 15-20 % attention cut is therefore at or beyond the shared-memory floor of hd256 on SM80 for exact BF16 attention:
  it would need both a byte cut of >= 20 % AND overheads below ~1 %. MODEL, to be tested only with a design whose
  measured overheads are known (P store, rescale) before it is built.

## 14. REDESIGN candidates for hd256 SM80 attention (MODEL; nothing built; decided by the q76 premise probe)

Constraint set, all measured: exact BF16 (bit-identical to FA2 is the bar, so serving output stays as today); 1 CTA x 8
warps per SM is forced by registers (acc_o of 16 rows x 256 dims = 128 fp32 per thread; FA2 uses 254 registers);
the 164 KB of shared memory holds Q (64 KB) + one K and one V tile (32 KB each), so the K/V copy pipeline is one tile deep;
shared memory moves 640 KB per 64-key block (5,000 cycles at 128 B/clk) against 4,096 tensor cycles; FA2 takes ~5,950.
Two levers follow from section 13, and the probes show they are coupled (removing every ldmatrix made FA2 SLOWER: the
copies' latency then sits on the critical path):

**A. Cut shared-memory operand bytes, same MMA count: key-split QK + dim-split PV warp pairs ("KS-DS").**
Each pair of warps owns 32 query rows. For QK, warp A computes S for the 32 rows over keys 0-31 and warp B over keys 32-63
(K read once per pair instead of twice). For PV, warp A accumulates output dims 0-127 and warp B dims 128-255 (V read once
per pair). Per block: Q 128 KB (doubled), K 128, V 128, copies 64, P exchange 16 + 16 = **480 KB (-25 %)**. That is
3,750 cycles, below the 4,096-cycle MMA floor, so shared memory would stop being the binding resource. HMMA count per warp
is unchanged (128 + 128), and so are acc_s (32 fp32) and acc_o (128 fp32) per thread.
- Exactness argument (to be proven by the bit-identity tests, as for HX-PV2):
  - every S element uses FA2's k-step order over d;
  - the row max is order-independent;
  - the row sum must keep FA2's sequential chain (old x scale, then n-tiles 0..7), so warp B continues from warp A's
    partial sum (4 floats per thread per block through shared memory);
  - PV must keep FA2's key k-step order (keys 0-15 ... 48-63), so the warp holding the later keys waits for the earlier
    half of P.
- Risks:
  - P needs 32 registers instead of 16 per thread, at 254 registers today (spill risk; mitigations: PV in two key halves,
    or one P half staged through shared memory);
  - per-block pair synchronisation (max, row-sum handoff, P halves) puts latency on the softmax path;
  - the P round trip cost +3.7-6.3 % in FA2's probe.
- Ceiling (MODEL): MMA-bound at ~4,300-4,600 cycles per block, i.e. -23 to -28 % of attention, only if those latencies
  hide. HX-PV2 (-12.5 % of bytes, P store + rescale overheads) shows how quickly the overheads eat it.

**B. Hide the copies: a deeper K/V pipeline with FA2's per-block math unchanged (bit-identical by construction).**
- Copies at 32-key granularity into a 3-slot ring (Q 64 KB + 3 x 32 KB = 160 KB), so K(j+1) and V(j+1) are in flight
  during block j's QK, softmax and PV, not just one phase.
- Optionally two 4-warp groups in ping-pong with SM80 named barriers, so one group's softmax runs under the other's MMA.
- Targets the copies + softmax interaction (no copies + no softmax: -9 to -16 %).
- Leaves the 640 KB of smem traffic in place, so its floor stays at 5,000 cycles (-16 %).
- Ceiling (MODEL): -8 to -16 % of attention.

**Decision rule (q76, A/B pairs against the FA2 copy at equal power history):**
- FA2 with half of the K fragment loads (-128 KB/block, no spill) and with half of K + V (-256 KB, 52 B spill) measure
  the time-vs-bytes slope with the copies and the softmax intact.
- If -20 % of bytes buys >= ~8 %, A is the structure to build: it is the only exact lever with a 15-20 %+ ceiling.
- If it buys < ~3 %, bytes are not the lever while the copy pipeline is one tile deep: build B first, then re-probe A on
  top of B.
- Both candidates, if built, are measured against FA2 at the same shape, work and power: interleaved A/B pairs, with
  cycles at the sampled clock.

**T8 translation:** attention (SEG-FA2) 120 s. -10 % = 12 s; -20 % = 24 s. At T8's ~430 s makespan, 24 s would be ~5.9 %
of valid QPS (MODEL, linear in the attention share; prefill-carrying time is 98 % GPU-busy).

## 15. q76: the deciding probe (A100 80GB PCIe, 12-12 16:57-17:01 KST, A/B pairs at equal power history)

Method: every variant alternated only with the FA2 copy, 6 rounds of ~250 ms windows, NVML clock sampled during each window
(`attn_probe_bench.py --pairs`). The FA2 copy equals vLLM's FA2 within -0.8 to +0.8 %. Static metrics are from the
same cubins (`results/a100pod/20261212-p2-attn-probe/probe_static_sass.json`: main-loop instruction classes, registers,
spills). Probe outputs are wrong by design except the copy, the timers and the lazy rescale: cost analysis only.

| Probe (vs FA2 copy) | seg16k ms / cycles | seg6k ms / cycles | loop LDSM / HMMA | regs / spill B | T8 s (segments) |
|---|---:|---:|---|---|---:|
| FA2 copy | 10.96-11.16 ms | 4.12-4.18 ms | 144 / 256 | 254 / 0 | - |
| **half K loads (-128 KB / block)** | **-8.6 % / -10.9 %** | **-8.8 % / -11.0 %** | 112 / 256 | 252 / 0 | **+9.7** |
| half V loads (-128 KB) | +2.8 % / +4.1 % | +2.2 % / +3.5 % | 112 / 256 | 255 / 32 | -3.2 |
| half K + V (-256 KB) | -6.8 % / -6.8 % | -7.4 % / -6.3 % | 80 / 256 | 255 / 52 | +7.7 |
| lazy rescale (exact on normal data) | -1.2 % / -1.2 % | -1.3 % / -1.3 % | 144 / 256 | 250 / 0 | +1.3 (+0.1 causal) |
| no softmax | -4.0 % / -2.9 % | -7.4 % / -2.8 % | 144 / 256 | 246 / 0 | +4.6 |
| no in-loop copies | -8.3 % / -5.0 % | -8.5 % / -5.1 % | 144 / 256 | 255 / 0 | +9.4 |
| no softmax + no copies | -12.2 % / -9.0 % | -16.0 % / -8.7 % | 144 / 256 | 242 / 0 | +13.7 |
| MMA only | -28.9 % / -25.5 % | -31.5 % / -24.7 % | 21 / 256 | 253 / 0 | +32.6 |
| extra CTA barrier | +1.2 % | +0.4 % | 144 / 256 | 254 / 0 | -1.3 |
| HX-PV2 | +7.2 % / +9.8 % | +6.0 % / +8.7 % | 120 / 256 | 255 / 4 | -8.1 |
| HX without the rescale | +0.6 % / +3.0 % | +0.4 % / +1.7 % | 120 / 256 | 255 / 0 | |
| FA2 + P store + barrier | +5.0 % / +7.6 % | +5.2 % / +6.5 % | 144 / 256 (+16 STS) | 255 / 0 | |
| FA2 64 x 64 x 4 | +13.6 % | +12.8 % | 144 / 256 | 254 / 0 | -15.4 |
| timer build (instrumentation) | +13.1 % / +17.2 % | +13.1 % / +18.7 % | 144 / 256 (+69 instr.) | 255 / 24 | phase laps = shares only |

Occupancy is 1 CTA x 8 warps per SM for every variant: smem (FA2 128 KB, HX 144 KB) and registers allow no second CTA.
Shared-memory traffic per 64-key block per SM (computed from the loop's LDSM / LDGSTS counts and widths): FA2 640 KB,
half K 512 KB, half V 512 KB, half K + V 384 KB, HX 576 KB + 16 KB of STS.

**What this shows (EXPLAIN):** per warp and block, QK reads Q 8 KB + K 32 KB for 128 HMMA (320 B per HMMA), while PV reads
V 32 KB for 128 HMMA (256 B per HMMA). At 128 B/clk of shared memory and 0.5 HMMA m16n8k16 per clock per SM, the budget is
256 B per HMMA, so QK is shared-memory-bound and PV is balanced. Per block per SM, QK needs 2,560 smem cycles vs 2,048 tensor
cycles, and PV needs 2,048 vs 2,048. That matches the phase laps (QK 2,916 = 2,560 + K/V copies; PV 2,136). It also explains
why fewer K bytes pay (-8.6 to -8.8 %) and fewer V bytes do not (+2-3 %, with a small spill). So shared-memory bandwidth IS
a dominant bottleneck, but **only in the QK phase**. The second one is the copies + softmax interaction (-12 to -16 % when
both are removed).

**Lazy rescale:**
- Skip rate (counted in the kernel, random inputs): seg16k 0.80, seg6k 0.62, causal chunk 0.55. Edge inputs:
  - scores rising with the key index: 1.00 (FA2 walks the key blocks backwards, so its first block holds the max);
  - attention sink at key 0: 0.68;
  - causal: 0.49-0.50.
- Lanes whose own factors were all 1.0: 0.83-0.96, so the warp-uniform condition costs ~10-30 % of the possible skips.
- Bit-identical to vLLM's FA2 on every input EXCEPT V near 1e-38 (76 % subnormal in bf16). There FA2's x * 1.0f under FTZ
  flushes subnormal accumulators to zero and the skip keeps them. Real V never comes near that, but "bit-identical on
  every input" is FALSE: it is exact attention whose bit identity is conditional on no subnormal accumulator.
- Gain -1.2 to -1.4 % (~1.4 s on T8). Kept as an add-on; it needs the E2E accuracy gate.

**Decision (per the rule: -20 % bytes bought >= 8 %): Design A, refined to its QK half, "KSQ".**
- The PV half of Design A is dropped: halving V reads does not pay.
- KSQ = key-split QK pairs, with FA2's PV and softmax ownership kept:
  - QK TiledMMA with warps 4 (M) x 2 (N) over the 128 x 64 tile. Warp w = m + 4n computes S for rows {16m, 16m + 64} x keys
    [32n, 32n + 32): Q 16 KB + K 16 KB per 128 HMMA = 256 B per HMMA, so QK becomes balanced (2,000 smem cycles per block).
  - PV TiledMMA is FA2's (8 warps along M). Warp w owns rows 16w..16w+15, which is exactly one of its two QK row atoms. It
    keeps that atom's P (keys of its half) and receives the other key half of the same rows from its partner w ^ 4 through
    shared memory: 1 KB per warp per block, 8 KB per CTA, half of HX's P store. PV keeps FA2's key order, so the warp with
    keys 0-31 starts PV at once and its partner starts after the exchange.
  - Row max: each warp's quad-reduced max over its 32 keys, swapped with the partner (4 floats per lane), then max(a, b).
    Order-independent, so the result equals FA2's.
  - Row sum: FA2's per-lane chain covers n-atoms 0-7 in order. Warp n = 0 holds atoms 0-3 and warp n = 1 holds atoms 4-7 for
    the same lane and rows. So warp 0 computes (old x scale + its 8 values) and hands the partial to warp 1, which finishes
    the chain and returns the new sum. The return is not needed before the next block's softmax: off the critical path.
  - The acc_o rescale stays in the owning warp's softmax phase (HX's +6 % failure mode avoided). Registers per thread:
    acc_s 32, acc_o 128, P 16, as FA2.
- Expected (MODEL): QK -560 cycles minus ~16 KB of exchange traffic and pair syncs, about -5 to -8 % of attention (6-10 s on
  T8). Success = >= 5 % faster than FA2 in A/B pairs and bit-identical on the test set; failure = < 3 % or not
  bit-identical, and then stop.
- Next on top of KSQ (Design B, bit-identical): a 3-slot K/V ring (Q 64 KB + 3 x 32 KB = 160 KB) and two-group ping-pong for
  the copies + softmax interaction, bounded by shared memory at 592 KB per block (4,625 cycles, -22 % vs today).

## 16. KSQ implemented (12-12 evening): what it is, static facts, prediction BEFORE the A100 run

`csrc/hx_attn/ksq_fwd.h`, probe kinds `ksq`, `ksq_lazyrs` (exact) and `ksq_noxchg` (diagnostic, wrong output).
Simplified relative to section 15. The partner's row atom is exchanged as raw fp32 scores, 2 KB per warp, written
before and read after FA2's existing post-QK barrier: no new barrier, no named barriers. After the exchange every
warp holds FA2's S fragment of its own 16 rows and runs FA2's softmax, P conversion, PV and epilogue verbatim.
There is no row-sum handoff and no P round trip, so it is bit-identical by construction.

| Check (no GPU) | Result |
|---|---|
| host CuTe check `tests/cpu_harness/ksq_layout_check.cu` (golden image headers) | PASS: half-tile views = FA2 addresses (also through both ldmatrix copy partitions vs CuTe's `local_tile`), 8,192 register coordinates after the exchange = FA2's, mask offsets reproduce every element |
| ptxas sm_80 | 0 spills in all 5 builds; registers 247 (ksq), 242 (ksq_lazyrs), 254-255 (causal), 254 (noxchg); 1 barrier; smem 147,456 B (1 CTA / SM, as FA2) |
| main loop SASS (`benchmarks/analysis/sass_loop_stats.py`) | 755 instr. vs FA2 731: HMMA 256 = 256, LDSM 128 vs 144, + 4 STS.128 + 4 LDS.128 (exchange), + 32 FSEL (lo / hi key-half select by warp) |
| CPU harness of the bench (`tests/cpu_harness/attn_probe_bench_cpu.py`, q77 call) | PASS (code paths only) |

Shared-memory model per CTA and 64-key block:
- QK: FA2 has Q 64 + K 256 + V copy 32 = 352 KB (2,750 cycles); KSQ has Q 128 + K 128 + V copy 32 + exchange write 16
  = 304 KB (2,375 cycles). The tensor floor is 2,048.
- Softmax phase: + 16 KB exchange read (~125 cycles) + 32 FSEL per warp.
- PV: unchanged.

**Prediction (MODEL, registered before q77): -2 to -5 % vs the FA2 copy at equal power history (seg16k / seg6k).**
That is below section 15's first estimate (-5 to -8 %), which had not counted the exchange read and the selects.
`ksq_noxchg - ksq` measures the exchange directly.

Decision rule:
- `ksq` >= 3 % faster in pairs AND bit-identical on every exact / edge input: keep it, add lazy rescale and E2E-validate.
- < 3 %: KSQ alone does not pay. The exchange numbers then decide between the KS-QK + DS-PV form (section 15) and
  Design B.

## 17. q77 result: KSQ is exact and 0 % faster; the exchange costs what the reuse saves. Next: PPG

q77: A100 80GB PCIe, pod vixsmjktmw8oot, 17:30:30-17:32:25 KST (~2 min). Results in `results/a100pod/20261212-p4-attn-probe`.

**Exactness:** KSQ and KSQ + lazy rescale are bit-identical to vLLM's FA2 on all 12 irregular inputs (one block,
1-/5-row causal sequences, ragged varlen, causal q < k, tail rows, prefix-causal; 2 seeds each) and on the 3 timing
shapes. KSQ is also bit-identical on all 6 edge inputs, including subnormal V. KSQ + lazy rescale fails only on
subnormal V, as FA2 + lazy rescale does.

**Timing (A/B pairs vs the FA2 copy, ms; cycles at the sampled clock where it differed):**

| Variant | seg16k | seg6k | causal chunk |
|---|---:|---:|---:|
| vLLM FA2 (control) | -0.26 % | -0.20 % | +0.08 % |
| FA2 + lazy rescale | -1.43 % | -1.16 % | -1.20 % |
| FA2 half K loads (q76 anchor) | -9.06 % (cyc -10.2 %) | -8.53 % (-9.7 %) | - |
| **KSQ (exact)** | **-0.12 %** | **+0.12 %** | **-0.14 %** |
| KSQ + lazy rescale | -0.12 % | +0.13 % | +0.15 % |
| KSQ without the exchange (diagnostic, wrong output) | -4.69 % (cyc -5.9 %) | -5.14 % (-6.3 %) | - |

The registered prediction (-2 to -5 %) is **refuted**: measured ~0 %.

**EXPLAIN:**
- The key-split pairs remove 64 KB of Q + K ldmatrix traffic per CTA and block. Without the exchange that is worth
  -4.7 to -5.1 %.
- The exchange moves 16 KB through shared memory and reads it back right after the CTA barrier (another 16 KB). It
  costs the same ~5 %, about 290 cycles, at ~1 cycle per 128 B because it sits on the critical path behind the
  barrier.
- So in this kernel every shared-memory byte costs time, including bytes that move between warps. On SM80 a warp
  cannot read another warp's registers, so any cooperative-reuse design pays its savings back in exchange traffic.
  The exact variant of section 15 (P + row-max + row-sum exchange) moves 26 KB instead of 32 KB: <= 1 % better on this
  evidence.
- **Design A is closed for exact hd256 on SM80.** The full KS-QK + DS-PV form saves V reads in PV, which is balanced
  (q76: half V +2-3 %). Net MODEL ~-2 %, so it is not built.
- Lazy rescale adds nothing on top of KSQ (+-0.15 %). KSQ's softmax phase already waits on the exchange read, so the
  saved multiplies are not on its critical path.

**Next (decision rule of section 16: < 3 %, so Design B): PPG, two ping-pong warp groups** (`csrc/hx_attn/ppg_fwd.h`,
probe kinds `ppg` and `ppg_free`).
- Every warp's arithmetic is FA2's (same rows, same instruction order per block): exact by construction.
- Only the synchronization changes: G0 = warps 0-3, G1 = warps 4-7. Four named barriers replace FA2's two CTA-wide
  barriers in the loop and enforce the tensor-pipe turn order G0 QK -> G1 QK -> G0 PV -> G1 PV. So G0's softmax runs
  under G1's QK and G1's softmax under G0's PV.
- G1 issues all in-loop K/V copies. The single K and V buffers stay, so shared memory is FA2's 128 KB. `ppg_free`
  keeps only the data dependencies.
- Static: 0 spills, 255 registers, 6 barriers. Per warp and block 256 HMMA as FA2; the compiler duplicates the PV code
  for the two groups.
- **Prediction (MODEL, registered before q78): `ppg` -5 to -15 % vs the FA2 copy (bound: shared memory 5,000 of
  ~5,950 cycles per block = -16 %); `ppg_free` between FA2 and `ppg`.** Risk: only one warp per SM sub-partition
  issues GEMM work at a time. q74's 64 x 64 x 4 kernel (one warp per sub-partition) suggests the per-warp GEMM keeps
  the shared-memory pipe nearly busy.
- Decision: >= 5 % and bit-identical, then integrate behind a flag, E2E-validate, then lazy rescale on top. < 3 %,
  then analyse the turn waits. Not exact, then stop.

## 18. q78 result: PPG is exact and not faster; hd256 attention on this card is power-capped (energy-bound)

q78: A100 80GB PCIe, pod m9kyhfxsl49w5f, 17:43:06-17:45:10 KST (~2 min). Results in `results/a100pod/20261212-p5-attn-probe`.

- **Exact:** `ppg` and `ppg_free` are bit-identical to vLLM's FA2 on all 12 irregular inputs, the 3 timing shapes and
  all 6 edge inputs (subnormal V included). No deadlock in any shape.
- **Timing (A/B pairs vs the FA2 copy):**
  - `ppg` (turn order): +2.23 % ms / +6.0 % cycles (seg16k), +3.39 % / +4.7 % (seg6k), +2.44 % / +3.7 % (causal).
  - `ppg_free`: -0.68 % / +0.07 % / -1.27 %.
  - KSQ again: -0.17 % / +0.65 % / -0.05 %.
  - FA2 + lazy rescale: -0.80 % / -0.50 % / -1.01 %. (q77 gave -1.43 / -1.16 / -1.20 %: the lazy gain is ~1 %, with
    ~0.4 % run-to-run spread.)
- **The registered prediction (-5 to -15 %) is refuted.**

**EXPLAIN: the kernel runs at the board power limit, so time follows energy, not idle cycles.**
- Every variant of q76-q78 draws 290-315 W against the 300 W limit, with clocks of 1,215-1,320 MHz and throttle reason
  0x4 (software power cap) in `clock_power.csv`.
- Under the cap the clock settles where power = 300 W, so time ≈ energy per block / 300 W.
- Variants that remove energy got faster:
  - half the K loads -9 %;
  - KSQ without the exchange -5 %;
  - MMA only -29 %;
  - lazy rescale ~-1 %.
- Variants that only rearrange the same work did not:
  - KSQ: the same bytes moved elsewhere, 0 %.
  - PPG: the turn order made the HMMA/ldmatrix stream of one warp per sub-partition wait on its partner group. Cycles
    rose 4-6 %, but each cycle drew less power, so the clock rose 2-3 % (1,260 vs 1,230 MHz) and time rose only 2-3 %.
  - `ppg_free`, which lets the groups drift, is within noise of FA2.
- q73's `noldsm` fits the same picture: cycles +7 %, time 0 %. Section 1 found the same for dense GEMM.
- So the idle-time and overlap reasoning of sections 13-14 (softmax phase "not overlapped", ~900 cycles, -16 %
  bound) does not hold on this card. The softmax phase's low power lets the clock run higher; it is not lost time.
- The evaluator's A100 40GB PCIe has a 250 W limit, so this applies there at least as strongly (NOT MEASURED on 40GB).

**Consequences for exact attention on SM80 hd256 (power-capped):**
- The only levers are energy per useful FLOP: fewer shared-memory bytes, fewer instructions, fewer L2/DRAM bytes. HMMA
  energy is fixed by the FLOPs; lower precision is forbidden.
- FA2's per-warp tile is already the byte-optimal one for the register file (section 15 derivation). Cooperative reuse
  pays its savings back in exchange bytes (q77). Overlap does not pay (q78).
- Remaining exact headroom found: lazy rescale ~1 % (bit-identical except for subnormal accumulators, so E2E-gated),
  and the SEG-FA2 staging / merge kernels (~2-4 s on T8, section 11) via an int8-direct kernel. Its K/V smem bytes
  would halve, but each element then needs a conversion instruction: energy NOT MEASURED.
- In T8 seconds: attention ~120 s. Kernel-level exact gain demonstrated today: ~1 % (≈ 1.2 s, lazy rescale, in
  micro). KSQ and PPG: 0.

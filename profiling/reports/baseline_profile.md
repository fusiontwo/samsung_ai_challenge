# Baseline profile — HERMES v1.2.2 on W03 (A100-SXM4-80GB, 24 GiB cap)

Status labels: **MEASURED** (raw log in the repo), **MODEL** (fit or arithmetic on measured data),
**NOT MEASURED**, **HYPOTHESIS**. Manifest: `profiling/manifests/v122_baseline.md`. Machine-readable summary:
`profiling/critical_path.json`. Figure: `figures/fig5_profile_v122.{pdf,png,svg}` (script
`figures/scripts/fig5_profile_v122.py`).

Level coverage (directive §4): **L0/L1 done** from the window 4-5 runs (step trace v1 `HERMES_STEP_TRACE=1`, memory
trace 0.5 s, client timings). **L1 v2** (`HERMES_STEP_TRACE=2`: free blocks, S3-held, partial prefills, overcommit
credit, head need/hit, per-request lifecycle) is implemented and unit-tested (commit 8470be0) but **NOT MEASURED** on
A100: campaign 18 was blocked at 16:22 KST by the RunPod balance (HTTP 402) after the window-5 pod was lost.
**L2 (nsys)** and **L3 (ncu / microbenchmarks: `hw_ceiling.py`, `decode_scaling.py`)**: implemented, **NOT
MEASURED**. Overhead of L1: NOT MEASURED directly. Indirect check: the v1 runs reproduce (216.3 / 218.5 s, VALID
0.2768 vs 0.2742), and the per-step cost does not depend on the waiting-queue length (decode-step regression).

## 1. Result being profiled

| run | req/s | makespan | mean acc | worst acc | SLO viol | worst TTFT x | peak (NVML) | errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `w03-v122oc` (v1.2.2) | 0.2768 | 216.7 s | 0.9999 | 0.841 | 0 (VALID) | **9.992** (en_sum_next/86/0) | 23.76 GiB | 0 |
| `w03-v122-r2` (v1.2.2 repeat) | 0.2742 | 218.8 s | 1.0023 | 0.936 | 3 (INVALID) | 10.097 (same request) | 23.775 GiB | 0 |
| `w03-v122-dec2` (+ split-KV launch config) | 0.2766 | 216.9 s | 0.9976 | 0.857 | 16 (INVALID) | 18.36 | 23.74 GiB | 0 |

v1.2.2's W03 validity rests on 0.08 % of TTFT margin: the same request decides VALID / INVALID in two runs of the same
build (section 6).

## 2. Where the makespan goes (exclusive, sums to the engine span)

Per-step classes from `critical_path.py` (MEASURED); the prefill work line is a MODEL (section 3).

| component (v1.2.2, `w03-v122oc`) | seconds | share |
|---|---:|---:|
| prefill work, each book alone in 7616-token chunks (MODEL) | 125.1 | 57.8 % |
| mixed-step overhead (decodes riding prefill steps, paced / small chunks, sibling suffixes) = prefill-bearing wall 140.2 - model | 15.1 | 7.0 % |
| decode only, prefill blocked, KV pool >= 90 % used | 39.6 | 18.3 % |
| decode only, prefill blocked, KV < 90 % (includes the book-86 sibling stall, 7.1 s) | 18.2 | 8.4 % |
| decode only, nothing waiting (tail: last book's 1141-token summary) | 18.4 | 8.5 % |
| idle | 0.0 | 0 % |
| **engine span** | **216.3** | 100 % |

The same decomposition for every run is in `profiling/critical_path.json`. Repeat r2 differs by +2.2 s (kv-full
+3.0 s, tail -2.7 s); kappa 6 / 4 add 14 / 35 s (mixed +19 s; k4 also kv-free blocked +22 s).

Extra prefill tokens beyond the longest prompt of each book: 44.4K of 1,243.8K (3.6 %) — sibling suffixes; no large
re-prefill happened in the v1.2.2 runs (MEASURED token counts).

## 3. Prefill (compute-bound, MODEL from measured steps)

First book's consecutive 7616-token chunks, nothing else running (16 chunks per run, `prefill_chunk_model.json`):

    t_chunk(7616 tokens, context s) = 0.49 s + 0.475 s * s / 100K     (max abs error 0.06 s, all five runs agree +-2 %)

| part | FLOPs per chunk | time per chunk | effective rate | of 312 TFLOPS BF16 dense |
|---|---|---:|---:|---:|
| context-independent (GEMMs 13.8 GFLOP/token + GDN chunk kernels + norms) | 1.05e14 | 0.49 s | ~214 TFLOPS | 69 % |
| prefill attention over the prefix (7 of 8 layers, LL-DCE) | 8.7e13 per 100K context | 0.475 s per 100K | ~182 TFLOPS | 58 % |

For W03 (sum L = 1.199M, sum L^2 = 1.63e11 tokens^2): ~77 s context-independent + ~50 s attention = ~125-128 s.
Split of the 0.49 s (window-4 profiler trace, config-independent kernels of prefill-bearing steps, shares only):
cuBLAS GEMMs 85 %, GDN chunk kernels 7 %, norm / act / rope 5 %, other 3 %; the GEMMs therefore run at ~250 TFLOPS
(~80 % of peak). The unprofiled GEMM ceiling (hw_ceiling `gemm` section) is NOT MEASURED. Prefill steps are ~95 % GPU-busy in the profiler trace (`prof-v122/bubble.json`: idle 5.1 % within
prefill steps), so prefill is kernel-bound, not launch- or host-bound (MEASURED, profiler on).

## 4. Decode

Decode-only step time, least squares over 3454-3778 decode-only steps per run (of 4248-4393) whose live set is
unambiguous (`decode_step_model.py`, MEASURED inputs, MODEL fit, residual p50 0.09-0.25 ms, p90 0.51-0.57 ms):

| run | fixed (ms) | ms per 100K decoding context | implied KV read rate | fixed - weight floor |
|---|---:|---:|---:|---:|
| v1.2.2 (`w03-v122oc`) | 12.16 | 1.61 | 1.03 TB/s | 4.4 ms |
| v1.2.2 (`w03-v122-r2`) | 12.57 | 1.30 | 1.28 TB/s | 4.8 ms |
| + split-KV launch config (`dec2`) | 12.80 | 1.13 | 1.47 TB/s | 5.0 ms |

Weight floor: 15.87 GB of BF16 weights read per step (lm_head included, embedding on CPU) / 2.039 TB/s = 7.8 ms.

Kernel composition of a batch-1 decode step (torch-profiler trace `results/a100pod/20261208/prof-prod`, window 4,
CUDA graphs on, **config with FlashInfer fp8 attention, not v1.2.2's int8 split-KV path**; GEMM and small-kernel
rows are config-independent; `kernels_prof_prod_20261208.csv`):

| category | ms / step | kernels / step |
|---|---:|---:|
| GEMM / GEMV (cuBLAS, BF16 weights) | 8.48 | 168 |
| attention (that config) | 2.55 | 15 |
| norm / act / rope | 0.43 | 106 |
| GDN (conv1d update, recurrent, gating) | 0.31 | 69 |
| copy / cache / other | 0.06 | 12 |
| GPU span (median) | 11.93 | 370 |

The decode GEMMs stream 15.87 GB in 8.48 ms = **1.87 TB/s, 92 % of the HBM spec** (MEASURED with the profiler
on; the unprofiled ceiling for this access pattern is the `hw_ceiling.py gemv` case, NOT MEASURED). The weight
GEMVs are therefore near the roofline; the excess of the fixed part over the floor is attention-independent small
kernels (~0.8 ms) plus ~1-2 ms not attributed (**HYPOTHESIS**: per-step host work not hidden by async scheduling,
split-KV merge launches, sampling; needs nsys). Note: the v1.2.2 profiler trace (`prof-v122`) shows 34 ms decode
steps vs 15.5 ms unprofiled, so it is not used for absolute decode times.

First-order sensitivity: the W03 run has 4393 decode-only steps; 1 ms per decode-only step = 4.4 s of makespan
(2.0 %), and because blocked phases end when a summary finishes (section 5), they shorten with the step time.

## 5. KV capacity and the blocked phases

Pool: 330 pages x 1088 tokens = 350,232 tokens (5.56 GiB, int8 per token-head, 16,640 B/token). The W03 books are
71K-209K tokens, so the pool holds ~2.4 books; whole-ISL admission (plus the I-13 overcommit credit) admits the next
book only when its prompt fits free + credit.

`blocked_phases.py` (MEASURED step + client timings): of the blocked phases >= 1 s, the share that ends within
0.25 s of a summary (`en_sum`) completion, after a per-run clock offset:

| run | blocked total | phases >= 1 s | released by a summary completion | by a short request | unmatched |
|---|---:|---:|---:|---:|---:|
| v1.2.2 | 57.8 s (84 phases) | 42.6 s (9) | **40.7 s (96 %)** | 0 | 1.9 s |
| v1.2.2 r2 | 61.8 s (80) | 46.4 s (12) | **42.2 s (91 %)** | 2.0 s | 2.2 s |
| dec2 | 58.3 s (58) | 45.8 s (12) | 26.3 s | 3.2 s | 16.3 s (clock offset -0.65 s, poorer alignment) |
| kappa 6 | 55.2 s (110) | 34.6 s (9) | 32.4 s | 0 | 2.2 s |
| kappa 4 | 82.4 s (394) | 37.2 s (9) | 32.6 s | 0 | 4.7 s |

Pool use during these phases: 97-99 % (memory trace, figure 5b). The schedule cycles: a book prefills while 2-3
summaries decode -> the pool fills -> decode-only until a summary ends and returns its book's pages -> the next
book starts. A summary (641-1141 output tokens in `w03-v122oc`) keeps its book's pages for 18-55 s after its first
token (and for the whole prefill before it).

Which admission rule blocked each step (S3 hold / kv-admission / kv-paced / policy) needs the v2 trace: **NOT
MEASURED**.

## 6. Sibling stall (validity)

Gap between a book's summary first token and its last sibling's first token (`critical_path.md`, MEASURED):

| run | stalled books (gap > 5 s) | worst TTFT x |
|---|---|---:|
| v1.2.2 | 86: 32.6 s | 9.992 |
| v1.2.2 r2 | 86: 30.5 s | 10.097 (3 violations) |
| dec2 | 134: 87.6 s, 39: 75.5 s, 114: 92.8 s, 48: 8.6 s | 18.36 (16 violations) |
| kappa 6, kappa 4 | none | — |

In both v1.2.2 runs the siblings of book 86 (3 x `en_sum_next`) were scheduled only after the book's summary finished
(136.2 / 137.6 s). **HYPOTHESIS** (I-16, `prefix_defer.py`): at 97-99 % pool use the junction's GDN-state pages (ref 0
once the leader decodes) are evicted first; without a state at the junction the hybrid prefix hit collapses and the
siblings wait for pages. Fix implemented (junction pin, `HERMES_PREFIX_PIN=1`, unit tests); A100 validation **NOT
MEASURED** (pin runs lost with the pod).

## 7. Memory (peak of `w03-v122oc`, GiB)

| item | GiB | source |
|---|---:|---|
| driver reservation counted by NVML | 0.749 | memory plan / NVML baseline (MEASURED) |
| torch live allocations (weights 15.07 + persistent buffers 0.26) | 15.325 | memtrace `live` at the peak sample |
| torch allocator cache (transient activations freed but reserved) | 1.058 | memtrace `reserved - live` |
| KV pool (cuMem, outside the torch allocator) | 5.564 | 330 x 1088 x 16,640 B |
| other device memory (CUDA context, loaded modules, library workspaces) | 1.064 | memtrace device_used - reserved - KV |
| **NVML peak** | **23.76** | gpu_mem.json (= process 23.011 + driver 0.749) |

Transient activation peak 0.98 GiB (engine log, 8192-token steps); CUDA graphs 0.26 GiB (inside torch reserved).
The "other" 1.06 GiB is not broken down (**NOT MEASURED**: needs a per-module accounting); fragmentation inside the
allocator cache is not separated from activation reuse (**NOT MEASURED**).

## 8. What is not measured yet (campaign 18, blocked by budget)

Pod manifest (clocks, power limit, PCIe link, library versions); L1 v2 blocked-step reasons; junction-pin A/B (x3);
`hw_ceiling.py` (HBM, PCIe, GEMV per shape, prefill GEMM); `decode_scaling.py` P01-P05/P08; nsys of a W03 window
(decode-step gap attribution); ncu of the split-KV decode kernel and the SEG-FA2 prefill kernel; calibrated
counterfactual simulator (the existing `benchmarks/sim/hard_sim.py` is not calibrated to these numbers).

# HERMES NEXT — round 1 (2026-12-09)

All numbers below are A100-SXM4-80GB (RunPod, 24 GiB cap enforced by the launcher) unless marked; the evaluator is an
A100 40GB PCIe (1.555 TB/s HBM vs 2.039), so absolute speeds here are slightly optimistic. NOT MEASURED = not run.

## 0. Stable baseline (kept): v1.2.2
- commit 7665adf, image `hermes:v1.2.2` sha256:1fd1ed17…, config `configs/production/submission.yaml` (name v1.2.2-i14-oc).
- W03 (official books, burst 60): 0.2768 req/s VALID (0 SLO violations, min accuracy ratio 0.841, mean 0.9999,
  peak 23.76 GiB) — `results/a100pod/20261209/w03-v122oc`.
- Official sample (Poisson 0.1, cold gate): 0.1082 VALID twice (`v122-official`, `v122oc-official`; worst TPOT 3.57x).
- Reproducibility on a second host (window 5, driver 595.112.07): see §5.

## 1. Ceiling audit (claim: "0.6 req/s is impossible with exact computation")
**Official sample**: arrivals are Poisson 0.1, seed 20261201; the last request arrives at 554.0 s, so
`req_throughput = 60 / (last_done - start) <= 60 / 554.0 = 0.1083`. v1.2.2 measures 0.1082 (99.9 %). No system can
exceed 0.1083 on this sample; the ranking workload's rate is unknown.

**W03** (`benchmarks/analysis/w03_floor.py` on the v1.2.2oc trace):

| quantity | value |
|---|---|
| prompt tokens / engine-prefilled / cache hits | 7.190M / 1.2438M / 5.946M |
| q-k pairs (full attention, 8 layers) | 86.78 G |
| FLOPs: dense proj+MLP / attention (LL-DCE) / GDN core | 17.21 PF / 9.95–11.37 PF / 0.157 PF |
| prefill floor at 312 TFLOPS (dense bf16 peak) | 87.6 s |
| decode tokens / weight bytes per step | 9484 / 15.87 GB (7.8 ms @2.039 TB/s, 10.2 ms @1.555 TB/s) |
| longest output (sequential decode floor) | 1141 tokens -> 8.9 s |
| measured wall (216.1 s) | mixed 114.1 s (448 steps), decode-only 76.2 s (4396), prefill-only 25.8 s (28) |

0.6 req/s needs 100 s for the 60 requests. Even at 100 % of peak with perfect prefill/decode overlap and infinite KV
the exact floor is ~96.5 s; at a realistic 75 % prefill MFU (FA2 hdim 256 on A100 tops out near 70 %; our measured
S6 fit is 71-73 %) it is ~117 s -> <= 0.51 req/s, before any KV-capacity stall. KV capacity is fixed by the 24 GiB cap:
weights 15.07 GiB + activations 0.98 + CUDA graphs 0.26 + context ~0.75 leave 5.58 GiB = 330 pages = 350K tokens
(~2.4 books); measured peak 23.76 GiB, 0.24 GiB below the cap.

**Profile** (`results/a100pod/20261209/prof-v122`, torch profiler, 300 steps in a W03 burst, 13.55 s window):
GPU busy 95.3 % (idle 4.7 %: 6 gaps >= 10 ms = 94 ms, 35 gaps 1-10 ms = 60 ms); kernel time: weight GEMMs ~54 %,
prefill attention (FA2 on dequantized segments) 24 %, split-KV int8 decode attention 10.3 %, GDN 4 %, norms/act
1.4 %, copies 1.2 %, sampling 0.06 %. The build is compute-bound; there is no large bubble left to remove.

Remaining exact headroom (estimates): decode attention kernel -13 % (measured kernel-level, §2.6) -> ~1.4 %;
full last-layer DCE ~1 %; sibling recompute (~46.9K tokens, ~7G pairs) ~1.5 %; GEMM/attention MFU +5 pts -> ~5 %.
Together < ~10 % -> W03 ~0.30, far from 0.6. Larger gains need less work per request (sparse prefill, speculation)
-> RULE UNCERTAIN (below).

## 2. Grand challenges — status
| # | technique | rule status | what was done | result |
|---|---|---|---|---|
| GC1 | adaptive sparse prefill (MInference / XAttention / FlexPrefill; HERMES SPA) | **RULE UNCERTAIN** (matrix 13b: changes attention math) | SPA implemented earlier (dev/candidate only); keep-ratio sweep 100/90/75/50/25 % | NOT MEASURED this round (EXP-047: rare catastrophic summary drift, ratio 0.26) — excluded from submission |
| GC2 | CPU-GPU split decode attention (NEO-style, LSE merge) | allowed (host memory, no UVM) | `benchmarks/cpu/int8_decode_attn.cpp` (AVX2+FMA, int8 per-token-head records, exact) | dev Ryzen 9800X3D 41.3 GB/s; **pod EPYC 7742 under a 13.6-CPU cgroup quota: 16.1 GB/s** (150K ctx: 19.3 ms per layer call vs ~1.9 ms budget per full-attention layer) -> <= ~15K tokens hideable per long decode -> < +2 % (sim). Evaluator CPU (2x EPYC 7543) quota unknown. Not a win |
| GC3 | cascade / in-flight prefix coalescing / prefix families | allowed | measured sibling recompute ~938 tokens each (block-aligned GDN checkpoints) | ~1.5 % upper bound; found a validity bug instead (§4.1) |
| GC4 | native MTP; n-gram / prompt-lookup speculation | MTP **RULE UNCERTAIN** (matrix 4); n-gram **RULE UNCERTAIN** (new row 4b, needs `speculative_config`) | offline acceptance study `benchmarks/analysis/ngram_accept.py` on W03 outputs | summaries 1.11-1.16 accepted tokens per forward (n 2-4, k 4), short answers 1.75-3.53 -> <= 13 % fewer summary forwards before verification cost. Excluded |
| GC5 | memory architecture | allowed | breakdown above; GDN state pages (fp32, 2.146 MB/layer) are real state, not waste; bf16 SSM state would halve them but changes numerics (RULE UNCERTAIN) | no exact capacity gain left under 24 GiB |
| GC6 | decode kernel (split-KV int8) structure | allowed (exact) | page-scalar tiles, early V loads, more splits; 101-config sweep on A100 | kernel sum over 6 shapes 4.115 -> 3.568 ms (-13 %, max abs diff 4.9e-4, 10 tests pass); single 120K seq 0.413 -> 0.300 ms. W03 with it: 0.2766 (= v1.2.2) but INVALID by §4.1; official INVALID by §4.2 -> not adopted |

## 3. What the evaluator-like runs taught us (validity, not speed)
1. W03 burst — sibling stall (§4.1), timing dependent.
2. Short answers (4-6 tokens) — TPOT lottery (§4.2).
3. Fresh container — kernels JIT-compiled while serving (§4.3).
4. JIT prewarm skipped when the Triton cache holds unrelated entries (§4.4).

## 4. Findings and fixes
### 4.1 Sibling stall under KV pressure (W03, w03-v122-dec2)
Books 134, 39, 114: the leader (summary) got its first token at 41/56/76 s, its siblings (same book, short answers)
only at 128-169 s (TTFT 18x), although the leader kept the book's KV on the GPU while decoding until 79 s. In the
v1.2.2oc run the siblings followed within 0.2-1.5 s. vLLM stops admitting waiting requests at the first allocation
failure, and on a hybrid model a prefix hit also needs the GDN state page at the junction, which is evictable (ref 0)
as soon as the leader moves on. Fix candidate **I-16 junction pin** (`HERMES_PREFIX_PIN=1`): when a held sibling is
released, take one reference on all pages of its GPU hit until it is scheduled / leaves / 30 s (cap 15 % of the pool);
diagnostics log the waiting time and the hit at scheduling. Results §5.

### 4.2 Short-answer TPOT (official sample)
"The answer is Vijay" (5 tokens): first-text-to-end 1.6 ms (reference), 1.9 ms (v1.2.2), 29.4 ms (dec2 run). The API
process primes its incremental detokenizer with the whole prompt (O(prompt), 15-50 ms) on the first token; if the
answer is complete by then, all tokens leave in one chunk (TPOT ~0.4 ms), otherwise they spread (~7 ms). The reference
itself is bimodal (0.35-8.6 ms), so a 10x limit of 4 ms can be missed by a run that generates at normal speed.
Worst TPOT ratio on the official sample across builds: 2.3x-24.9x. v1.2.2: 3.57x twice. Mitigation is only real
generation speed for short requests (S6 sprint, I-12); stream timing is never altered (forbidden).

### 4.3 Runtime JIT in a fresh container
Every A100 run JIT-compiles `_merge_kernel` + `kernel_unified_attention` (first long prefill chunk) and
`_fused_gdn_gated_rms_norm_kernel` (a later mixed step) while serving; with a warm disk cache that is a load, in a
fresh container a multi-second stall inside a measured request. Fix candidate: `jit_prewarm_mode: full` — after the
profiling-pass prewarm, start the identical server on 127.0.0.1, drive synthetic long-prefill + concurrent decode +
prefix-hit + burst requests, stop it, then the real start (unit-tested with a stub server; A100 NOT MEASURED).

### 4.4 Prewarm skipped
First W03 start of window 5 failed (3.61 GiB KV < 4.16 GiB needed for 262144): kernel tests had put 307 unrelated
entries into the Triton cache, so "cache empty" was false. Fixed: prewarm keyed on a per-build marker (35200ae).
The v1.2.2 image ships no Triton cache, so the evaluator's fresh container prewarms as before.

## 5. Window-5 results (A100 SECURE, driver 595.112.07)
Ledger: `results/a100pod/20261209/ledger.tsv` (window-5 lines reconstructed from the live stream: the pod disappeared
before the last results were pulled, most likely when the account balance ran out; a later start returned HTTP 402).
Measured: CPU-attention bench (GC2), split-KV decode kernel v2 (10 tests pass, bench 4.115 -> 3.568 ms), W03 dec2
0.2766 INVALID, official dec2 INVALID, prof-v122, W03 v1.2.2 repeat 0.2742 INVALID (§5.1). **Junction pin (I-16) runs
pin-1/pin-2: NOT MEASURED** (lost with the pod). Full-stack profile of these runs: `profiling/reports/`.

### 4.1b How often (all 60-request W03 runs on record)
Max intra-book TTFT gap (leader vs siblings of the same book) >= 30 s in 13 of 27 runs (b1 51 s, kvi8 60, kvtq 288,
prod 76, uni8 40, v105m8 103, v107 36, v120b 55, v121 82, v121b 101, v122-dec2 93, **v122oc (VALID) 33 s on book
86**); the other runs stay <= 22 s, most <= 5 s. The sibling stall is the dominant cause of W03 TTFT failures, not a
property of one build.

### 5.1 v1.2.2 reproducibility (W03, window 5)
`w03-v122-r2`: 0.2742 req/s **INVALID** (3 TTFT violations: en_sum_next/86/0-2 at 141.8 s vs limits 140.4-140.8 s,
10.097x; min accuracy 0.936, mean 1.002, peak 23.775 GiB). Steps: mixed 114.3 s, decode-only 77.6 s, prefill-only
26.5 s (first run 114.1 / 76.2 / 25.8). The only failing book is 86, whose siblings waited 30.5 s after the leader's
first token; the VALID first run had the same stall (32.6 s, siblings at 140.3 s vs 140.4 s limit). v1.2.2's W03
verdict is decided by this stall alone (QPS reproduces within 1 %).

### 5.2 Critical path of the window 4-5 runs (profiling/, 2026-12-09 evening)
Exclusive per-step classes for v1.2.2 (216.3 s): prefill work ~125 s (chunk model 0.49 s + 0.475 s per 100K context
per 7616 tokens), mixed-step overhead 15 s, decode-only with the next book blocked by KV 57.8 s (96 % of the >= 1 s
phases end at a summary completion), tail 18.4 s. Decode-only step = 12.2 ms + 1.61 ms per 100K decoding context
(weight floor 7.8 ms; GEMV at 92 % of the HBM spec in the window-4 trace). Root-cause records and the ranked backlog:
`profiling/reports/bottleneck_root_causes.md`, `profiling/analysis/{bottleneck_rank,optimization_backlog}.csv`;
figure `figures/fig5_profile_v122.pdf`.


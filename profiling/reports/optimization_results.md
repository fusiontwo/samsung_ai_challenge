# Optimization results after the v1.2.2 baseline profile (2026-12-09)

GPU for every MEASURED number: A100-SXM4-80GB (RunPod), 24 GiB cap enforced, used as a proxy for the evaluator's
A100 40GB. MODEL = calibrated simulator (`benchmarks/sim/calibrate_w03.py`, `profiling/analysis/sim_calibration.json`),
never a substitute for a measurement. Failed and slower variants are listed with the rest; no run was dropped.

## 1. Every variant tried or ranked since the baseline

| id | change (exact?) | evidence | result vs v1.2.2 | decision |
|---|---|---|---|---|
| v1.2.2 | production (S6 kappa 9 / 9.5, sprint, overcommit, S3, LL-DCE, int8 per-token-head KV, SEG-FA2 + split-KV decode) | W03 x2, official x2 (MEASURED) | W03 0.2768 VALID / repeat 0.2742 INVALID (TTFT 10.097x); official 0.1082 VALID x2 | submission candidate (approved for 2026-12-09 ~23:00) |
| dec2 | split-KV decode launch config: waves 16, stages 3, page-scalar tiles, early V (exact, reduction order differs) | W03 + official (MEASURED) | W03 0.2766 INVALID (16 violations, TTFT 18.36x); official INVALID (short-request TPOT 18.5x); decode slope 1.13 vs 1.61 ms/100K but fixed part +0.6 ms | rejected as is |
| kappa 6 | TPOT target 6 (exact) | W03 (MEASURED) | 0.2597, SLO PASS, makespan +14.4 s (1054 vs 476 prefill steps) | rejected (slower) |
| kappa 4 | TPOT target 4 (exact) | W03 (MEASURED) | 0.2380 INVALID, makespan +35.4 s | rejected |
| KV-pressure kappa (I-15) | kappa drops when the next document does not fit (exact) | W03 window 5 (MEASURED, earlier) | worse | discarded (AGENTS.md 2026-12-09 12:45) |
| I-16 junction pin | released siblings keep a ref on their GPU hit pages (exact, scheduling) | unit tests only; MODEL: no effect (the model has no RCR-6 stall, see §2) | NOT MEASURED (window-5 pin runs lost with the pod) | campaign 19, x3 |
| EASY backfill | move a short request that fits ahead of a cold head that does not (exact, scheduling) | unit tests only | NOT MEASURED | campaign 19 (with the pin), x3 |
| POOL+8 | max_num_batched_tokens 8192 -> 4096 for ~27 more KV pages (exact) | MODEL | -1.0 % (27 pages at chunk 7616 alone: 0.0 %) | dropped |
| fused short-chunk int8 prefill | split-KV prefill kernel for small chunks instead of SEG-FA2's per-segment dequant (exact up to order) | MEASURED chunk sizes + MODEL | v1.2.2 runs only 36 mixed steps with chunks <= 512 tokens (2.5 s); MODEL +1.7 % for halving the per-step prefill overhead | deprioritized (the 7-10 s estimate came from the kappa-4/6 runs) |
| decode fixed part -1 / -2 ms | (target) | MODEL | +2.3 / +4.7 % | needs the nsys window of campaign 19 to attribute the ~1.9 ms not explained by kernels |
| decode KV-read slope -30 % | (target; dec2 showed the slope is reachable) | MODEL | +2.6 % | needs a launch config without dec2's fixed-cost and short-request TPOT penalty |
| prefill attention -15 % / linear -10 % | (target) | MODEL | +3.8 / +3.7 % | needs the hw-ceiling GEMM numbers of campaign 19 |
| pool x2 (int4 KV) | lossy | MODEL | +8.5 % | research only (accuracy risk); never in a submission without full accuracy gates |
| FE-TOK | exact parallel tokenization of long prompts + 4 renderer workers (ids identical) | dev CPU + image hook (MEASURED: 0.154 -> 0.032 s per sample prompt; 0 mismatches on 206 texts); calibrated sim (MODEL) | official: last-request latency -0.15..-0.25 s expected (estimate; 0.65 s today); W03: no change (MODEL) | campaign 19 step 7b; candidate for the next release only if official + W03 are VALID and not slower |
| EMB-SO | stream-ordered CPU embedding gather: async D2H ids -> C host function -> async H2D (exact: same rows, DMA only) | dev GPU tests 20/20 (exactness, stream order); A100 NOT MEASURED | EST decode step -0.15..-0.5 ms (prof-prod idle chain 0.78 ms per decode step, profiler on); MODEL W03 +0.35..1.15 % from the calibrated sensitivity (decode fixed -1 ms = +2.3 %) + the prefill-gather bubble | implemented (flag `HERMES_EMB_SO`); campaign 19 step 7c |
| GDN-BV8 | vLLM PR #68576 backport: SM80 FP32-state GDN decode tile 32 -> 8 (bit-identical) | dev GPU tests 6/6 (bitwise BV 8 vs 32); A100 NOT MEASURED (upstream A100: kernel 1.125x, Qwen3.5-9B TPOT -0.5..-1.2 %) | EST decode step -0.05..-0.15 ms; MODEL W03 +0.1..0.35 % (calibrated sensitivity 2.3 % per ms) | implemented (flag `HERMES_GDN_BV8`); bundled in exp_v122_next |
| incremental (kv-paced) admission | admit a cold document when its first chunk fits, allocate its prefix per chunk, pause (not preempt) while the pool is full; <= 2 partial documents (exact, scheduling) | MODEL (calibrated, `calibrate_w03.simulate(policy(incremental=True))`; low confidence for balance-changing policies: the model under-predicted kappa 4's span by 11 %) | W03 -3.1 % QPS (0.2684), worst TTFT 10.23x -> 8.80x, worst TPOT 4.19x -> 3.39x (max_partial 1: -6.2 %, 10.12x) | candidate for TTFT margin under bursts only; needs a vLLM change (`scheduler_reserve_full_isl=False` preempts, it does not pause) and an A100 A/B |
| DSP (pause a decoding summary, prefill, restore) | exact | MODEL | -2.3 s but worst TPOT 14x (INVALID in the model); with incremental admission +5.6 s | not pursued (same conclusion as hermes_v3_design.md section 7) |

No exact change was validated on the A100 after v1.2.2 (the pod budget ran out during window 5; RunPod returns 402
"balance too low" since 2026-12-09 ~16:20 KST). The best valid build is still v1.2.2.

## 2. Validity margins of v1.2.2 (MEASURED, ratio to the cold BF16 single run `ref-single-cold`)

| run | worst TTFT x (request) | next | requests > 9x / > 8x | worst TPOT x |
|---|---|---|---:|---|
| W03 `w03-v122oc` | 9.99 (en_sum_next/86/0) | 9.97, 9.96, 9.87 (book 86), 8.87 (en_sum_blank/147/0) | 4 / 10 of 60 | 6.28 (en_sum_next/86/0) |
| W03 `w03-v122-r2` | 10.10 (same request: INVALID) | 10.08, 10.07, 9.98 (book 86), 8.99 (book 147) | 4 / 11 | 6.50 |
| W03 kappa 6 | 9.82 (en_sum_next/147/0) | book 147 siblings 9.75-9.77 | 6 / 14 | 4.60 |
| official `v122oc-official` | 1.43 (en_sum/32/0) | 0.93 | 0 / 0 | 3.57 (en_sum_blank/14/1) |
| official `v122-official` | 1.45 | 0.93 | 0 / 0 | 3.57 |

Reading: on the arrival-bound official sample v1.2.2 has a wide margin (TTFT 1.45x, TPOT 3.57x). Under the W03
burst the margin is structural: the late books' short requests wait for ~130-200 s of work ahead of them against a
10x single-run TTFT of ~130-140 s for 117-121K-token books. Book 86's stall (RCR-6) takes it from ~8x to 9.99-10.10x;
the pin targets exactly that, and after it the next request is at 8.9-9.0x (book 147). The calibrated model matches
the size of the tail (worst 10.23x) but not its mechanism: its worst request is a book-147 sibling queued behind the
burst (10.09-10.38x over a +-3 % cost grid; measured book 147: 8.87-8.99x), and it has no RCR-6 release/eviction
stall, so the pin added to the model changes nothing (`benchmarks/sim/pin_whatif.py`, 27/27 cells identical,
`results/sim/pin_whatif.json`). Correction 2026-12-09 20:28 KST: an earlier version of this paragraph said the model
"agrees"; it agrees on the number only. The pin can be ranked only by the A100 A/B (campaign 19 steps 1-2).

## 3. What the next A100 window decides (campaign 19, `scripts/runpod/pod_campaign19.sh`)

* Pin vs pin + EASY vs v1.2.2 (x3 each, two v1.2.2 runs already on record): a candidate replaces v1.2.2 only if every
  one of its W03 runs is VALID, its mean QPS is not below v1.2.2's, and the official sample and held-out h10 runs pass
  the same gates (h10 accuracy; its SLO is against a burst reference and informative only).
* nsys window inside a W03 run: attribution of the decode fixed part (~1.9 ms above the kernel sum) and of the 15.1 s
  mixed-step overhead; hardware ceilings (GEMM, GEMV, HBM): headroom of prefill linear / attention.
* Cost: about 2.8 pod-hours at $1.39/h (COMMUNITY A100 80GB) = about $4, hard-capped by `pod_watch.sh`.

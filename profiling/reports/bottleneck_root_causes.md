# Bottleneck root-cause records — v1.2.2 on W03 (A100-SXM4-80GB, 24 GiB cap)

Inputs: `profiling/reports/baseline_profile.md`, `profiling/critical_path.json`, `profiling/analysis/*`.
Status labels: NOT MEASURED / HYPOTHESIS / ROOT CAUSE CONFIRMED / ELIMINATED / REDUCED. Costs are seconds of the
216.3 s engine span of the VALID v1.2.2 run (`w03-v122oc`); the exclusive classes sum to the span, and the
cross-cutting decode-step cost (RCR-5) lies inside RCR-1 and RCR-3 and is not added again.

Bottleneck families used here: **A** compute-bound kernels, **B** bandwidth-bound decode, **C** KV capacity / memory
budget, **D** scheduling and admission policy, **E** host / CPU overhead, **F** PCIe / host tier, **G** prefix cache
and GDN-state management (hybrid model), **H** validity margin (SLO tail).

W03 targets (directive): 0.30 req/s = 200 s (-16.3 s), 0.35 = 171.4 s (-44.9 s), 0.40 = 150 s (-66.3 s),
0.50 = 120 s (-96.3 s). With current kernels the prefill work alone is ~125-128 s (RCR-2) and the last summary needs
~15-18 s of decode (RCR-3), so **~145 s (~0.41 req/s) is the exact-computation floor for this build's kernels**
(MODEL); 0.50 and above need faster prefill kernels or fewer FLOPs, i.e. not reachable by scheduling alone.

---

## RCR-1 — KV-capacity blocking: decode-only steps while the next book waits  (C + D)

* **Cost:** 57.8 s (26.7 %): 39.6 s with the pool >= 90 % used + 18.2 s below 90 % (the latter includes RCR-6's
  7.1 s). Repeat r2: 61.8 s.
* **Evidence (MEASURED):** 96 % (v1.2.2) and 91 % (r2) of the blocked time in phases >= 1 s ends within 0.25 s of a
  summary (`en_sum`) completion (`blocked_phases.py`); pool use 97-99 % in those phases (memory trace, fig 5b);
  repeats agree within 4 s.
* **Mechanism:** pool = 350,232 tokens (~2.4 W03 books). A book's pages stay until its summary (641-1141 tokens)
  ends. The summary advances one token per engine step; a W03 book's prefill is only ~10-27 full-chunk steps, so
  most summary tokens are produced in decode-only steps after the next book's prefill. Whole-ISL admission (with
  the I-13 overcommit credit) cannot start book i+2 until summary i returns its pages, and meanwhile the GPU runs
  batch 2-3 decode steps of ~15-16 ms (bandwidth-bound, compute idle).
* **Status:** ROOT CAUSE CONFIRMED on the release side (what ends a blocked phase). Which admission rule blocks each
  step (S3 hold / kv-admission / kv-paced / policy): NOT MEASURED (step trace v2 ready).
* **Already tried:** kappa 6 and 4 (faster summaries, smaller mixed chunks): makespan +14 / +35 s, prefill rate
  9.1K -> 8.0K tok/s at kappa 4. KV-pressure kappa (I-15): worse (AGENTS.md 2026-12-09 12:45). Overcommit (I-13):
  in v1.2.2.
* **Alternatives (>= 2, not yet measured):**
  1. *Continuous kv-paced prefill* — keep a prefill chunk sized to the free pages in every step instead of
     decode-only steps (Sarathi-style); the counter-evidence is kappa 4 (small chunks cost prefill efficiency), so this
     needs the calibrated simulator before an A100 run.
  2. *Host-streamed prefill* — prefill the next book while its earlier KV sits in the host tier and is streamed back
     segment by segment for prefill attention (explicit H2D copies, no UVA). PCIe need at 100K context: 1.66 GB per
     7616-token chunk = ~70 ms at ~24 GB/s against ~0.97 s of compute (MODEL; PCIe NOT MEASURED on the pod). Converts
     blocked decode-only time into prefill. Exact. Large engine change (KV manager + attention path).
  3. *More pool from the activation budget* — `max_num_batched_tokens` 8192 -> 4096 frees ~0.5 GiB (MODEL) = ~27
     pages (+8 %), at the cost of smaller chunks. Needs the simulator plus an A100 A/B.
  4. *Research only:* lower-precision KV for cold prefixes (int4): 2x capacity, accuracy risk; not exact, never in
     a submission without full accuracy gates.

## RCR-2 — Prefill compute  (A)

* **Cost:** ~125 s (57.8 %) of prefill work in the MODEL `t_chunk = 0.49 s + 0.475 s x context/100K` (fit on 16
  chunks per run, max error 0.06 s, five runs agree within 2 %); prefill-bearing wall time 140.2 s.
* **Evidence:** context-independent part ~214 TFLOPS effective (69 % of the BF16 dense peak, GEMM + GDN + norms);
  prefix attention ~182 TFLOPS on 7 of 8 layers (58 %); prefill steps are 95 % GPU-busy (profiler trace).
* **Status:** MEASURED as a whole. Split of the context-independent part, from the window-4 profiler trace
  (`kernels_prof_prod_20261208.json`, prefill-bearing steps, kernels that do not depend on the attention config,
  profiler on, shares only): cuBLAS GEMMs 85 %, GDN chunk kernels 7 %, norm / act / rope 5 %, other + copies 3 %.
  Implied GEMM rate: 1.05e14 FLOP per 7616-token chunk in ~0.42 s = ~250 TFLOPS = **~80 % of the BF16 dense peak**,
  i.e. close to cuBLAS's practical ceiling; the unprofiled GEMM ceiling (`hw_ceiling.py gemm`) is NOT MEASURED.
  Consequence: the "prefill linear -10 %" what-if of the calibrated model is not reachable through the GEMMs (at most
  a few %); the attention part (58 %) has more headroom.
* **Alternatives:** SEG-FA2 / FA2 tile tuning for head_dim 256 on SM80 (ncu); GDN chunk kernel tuning (FLA
  `chunk_gated_delta_rule` at T=7616); larger chunks are capped by the activation budget (RCR-7).
* **Ceiling:** every 10 % of attention efficiency is ~5 s; every 10 % of context-independent efficiency is ~7.7 s.

## RCR-3 — Tail: last summary decodes alone  (B + D)

* **Cost:** 18.4 s (8.5 %): book 14 (208.7K tokens, last in deadline order) emits its 1141-token summary at
  ~15.6 ms per token with nothing left to prefill.
* **Status:** ROOT CAUSE CONFIRMED (MEASURED; the step trace shows one decoding request and an empty queue).
* **Alternatives:** faster decode steps (RCR-5). Output lengths cannot be known ahead, so ordering cannot pick a
  short last summary; speculative decoding is RULE UNCERTAIN (n-gram, compliance row 4b) and excluded.

## RCR-4 — Mixed-step overhead  (D)

* **Cost:** 15.1 s (7.0 %) = prefill-bearing wall 140.2 s - model 125.1 s (r2 12.6 s, dec2 15.8 s).
* **Status:** HYPOTHESIS: kv-paced chunks smaller than 7616 tokens, decode rows and their attention inside prefill
  steps, and ~50 sibling-suffix steps (each pays the weight read and a 70K-209K-token attention for a few hundred
  rows). Split NOT MEASURED (needs v2 `pf_out` / chunk sizes).
* **Chunk sizes of the 448 mixed steps (MEASURED, `steps.csv` pf_tok, 2026-12-09 evening):**

  | chunk tokens | steps | wall | median step |
  |---|---:|---:|---:|
  | <= 512 | 36 | 2.5 s | 62-66 ms |
  | 513-1024 | 102 | 10.2 s | 91 ms |
  | 1025-2048 | 165 | 22.2 s | 131 ms |
  | 2049-4096 | 64 | 13.0 s | 188 ms |
  | 4097-7615 | 11 | 5.8 s | 434 ms |
  | 7616-8192 | 70 | 60.4 s | 844 ms |

  The paced chunks are mostly 0.5-4K tokens, where prefill compute (linear ~60 us/token plus attention over the
  prefix) dominates the step; the tiny-chunk steps that motivated a fused short-chunk int8 kernel (k4/k6 runs: 958-1256
  steps under 2049 tokens) are rare at kappa 9 (36 steps). The kappa runs give the marginal cost of an extra
  prefill-bearing step: k6 +578 steps / +19.1 s (33 ms per step), k4 +886 / +14.5 s (16 ms). A fused short-chunk path
  is therefore worth ~1-2 % on v1.2.2 (MODEL, below), not the 7-10 s estimated from the k4/k6 steps.

## RCR-5 — Decode step above the weight floor  (B + E), cross-cutting

* **Cost:** fixed part 12.2-12.8 ms vs 7.8 ms floor = 4.4-5.0 ms per decode-only step; 4393 decode-only steps, so
  ~19-22 s inside RCR-1 + RCR-3. Context part 1.1-1.6 ms per 100K tokens (KV read 1.03-1.47 TB/s).
* **Evidence:** window-4 trace, batch-1 decode in CUDA graphs: GEMM/GEMV 8.48 ms for 15.87 GB (1.87 TB/s, 92 % of
  spec, near the roofline); norm / act / rope 0.43 ms in 106 kernels; GDN 0.31 ms in 69 kernels; GPU span 11.9 ms.
* **Status:** GEMV share ELIMINATED as a target (near roofline). Unattributed ~1-2 ms per step: HYPOTHESIS (host work
  not hidden by async scheduling, split-KV merge launches, sampling); NOT MEASURED until nsys. The split-KV launch
  config (`dec2`) lowered the context slope 1.61 -> 1.13 ms/100K but raised the fixed part +0.6 ms; W03 makespan was
  unchanged (217.5 vs 216.3 / 218.5 s, one run).
* **Alternatives:** fuse act_and_mul / residual-norm chains into GEMM epilogues (<= 0.4 ms); decode-attention
  launch config per context bucket (keep dec2's slope without its fixed cost); remove per-step host work found by
  nsys.

## RCR-6 — Sibling stall at high pool use  (G + H), validity

* **Cost:** 7.1 s of the critical path (kv-free blocked phase 128.9-136.0 s) and, mainly, validity: worst TTFT
  9.992x (VALID) and 10.097x (INVALID) for `en_sum_next/86/0` in two runs of the same build; dec2: four books stalled
  8.6-92.8 s, 16 violations.
* **Evidence (MEASURED):** in both v1.2.2 runs the three `en_sum_next/86/*` got their first token only after the
  book's summary finished (136.2 / 137.6 s) although their prefix KV was resident; extra prefill tokens stayed at
  3.6 %, i.e. no large re-prefill.
* **Status:** HYPOTHESIS (I-16): at 97-99 % pool use the junction's GDN-state pages (ref 0 after the leader moves
  on) are evicted first, the hybrid hit collapses, and the siblings wait for pages.
* **Fix:** junction pin (`HERMES_PREFIX_PIN=1`, implemented, unit-tested): A100 A/B NOT MEASURED (runs lost with the
  pod). Second alternative: evict GDN junction states last (LRU order) instead of pinning.

## RCR-7 — Memory outside the KV pool  (C)

* **Cost:** indirect; each 0.1 GiB returned to the pool = 5.9 pages = 6.4K tokens (1.8 % of the pool).
* **Evidence (MEASURED at the NVML peak 23.76 GiB):** driver 0.749, torch live 15.325 (weights 15.07), allocator
  cache 1.058 (transient activations, 0.98 GiB at 8192-token steps), KV 5.564, other device memory 1.064.
* **Status:** "other 1.064 GiB" breakdown NOT MEASURED; fragmentation vs reuse in the allocator cache NOT MEASURED.

---

## Amdahl ranking (W03, v1.2.2)

| rank | record | critical-path cost | max gain if removed | realistic exact gain (MODEL / estimate) | effort | status |
|---:|---|---:|---:|---:|---|---|
| 1 | RCR-1 KV blocking | 57.8 s | 57.8 s | 15-45 s (host-streamed prefill, design estimate); pool +8 %: ~0 (MODEL, below) | high / low | ROOT CAUSE CONFIRMED (release side) |
| 2 | RCR-2 prefill compute | 125 s | — | 5-15 s (kernel efficiency) | high | MEASURED, split NOT MEASURED |
| 3 | RCR-5 decode step excess | (19-22 s inside 1 and 3) | ~20 s | 3-9 s | medium | HYPOTHESIS |
| 4 | RCR-3 tail | 18.4 s | ~4 s (via RCR-5) | 1-4 s | — | ROOT CAUSE CONFIRMED |
| 5 | RCR-4 mixed overhead | 15.1 s | 15.1 s | 2-4 s (MODEL: fused short-chunk path +1.7 %) | medium | HYPOTHESIS |
| 6 | RCR-6 sibling stall | 7.1 s + validity | validity | 0-7 s, VALID margin | low (implemented) | HYPOTHESIS |
| 7 | RCR-7 memory outside the pool | indirect | — | feeds RCR-1 | low | NOT MEASURED |

Ranked backlog with owners, flags and measurement plans: `profiling/analysis/optimization_backlog.csv`.

## Calibrated simulator what-ifs (MODEL, 2026-12-09 evening)

`benchmarks/sim/calibrate_w03.py` replays the measured W03 requests (prompt and output lengths, books, burst order)
in `hard_sim.py` with the measured chunk and decode-step models, S3 + EDF + TPOT guard (kappa 9) + the short-tail
sprint, whole-ISL admission. Fitted on `w03-v122oc` (+ the kappa-6 span): effective pool 285 of 330 pages (GDN state
pages and allocator slack are not modelled token by token), 5 ms + 1e-7 s per context token per prefill piece and
step. Fit: span 216.7 s vs 216.3 s measured, prefill-bearing 141.3 vs 140.2 s, blocked 57.6 vs 57.8 s, tail 17.8 vs
18.4 s. **Limitation:** the controller's kappa sensitivity is underestimated 5-7x (kappa 6: +2.1 s vs +14.4 s
measured; kappa 4: +6.7 s vs +35.5 s), so what-ifs that change pacing are not trusted; the step-cost and pool what-ifs
below are. Output: `profiling/analysis/sim_calibration.{json,txt}`.

| change (one at a time, SLO reference fixed) | span | QPS change | status of the change |
|---|---:|---:|---|
| v1.2.2 (calibrated baseline) | 216.7 s | — | — |
| decode-only step fixed part -1 ms / -2 ms | 211.9 / 207.0 s | +2.3 / +4.7 % | needs NSYS-dec attribution first |
| decode KV-read slope -30 % (split-KV kernel at ~1.5 TB/s) | 211.2 s | +2.6 % | DEC-bucket (dec2 reached 1.47 TB/s but +0.6 ms fixed) |
| prefill attention -15 % | 208.9 s | +3.8 % | kernel work, not started |
| prefill linear -10 % | 208.9 s | +3.7 % | unlikely: GEMMs already ~80 % of peak (RCR-2); GDN is 7 % of the part |
| prefill-step overhead -50 % (fused short-chunk path) | 213.0 s | +1.7 % | design only |
| pool +27 pages at chunk 7616 / with chunk 4096 (POOL+8) | 216.7 / 218.9 s | 0.0 / -1.0 % | **POOL+8 dropped** |
| pool x2 (int4 KV) | 199.8 s | +8.5 % | research only (accuracy risk) |
| no sprint | 206.8 s | +4.8 % | not an option: the sprint carries short-request TPOT validity |
| decode -2 ms + pool +27 + attention -15 % | 199.1 s | +8.8 % | combination |

Reading: no single exact change is worth more than ~5 % on W03 at kappa 9; the decode step (both its fixed part and
the KV read) and prefill kernel efficiency are the largest exact levers, and they need the nsys / hw-ceiling data of
campaign 19 before implementation. KV capacity matters (pool x2: +8.5 %) but the only way to double it (int4 KV) is
lossy.

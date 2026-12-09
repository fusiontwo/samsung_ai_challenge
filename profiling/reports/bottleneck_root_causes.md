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
* **Candidate host-work source (code read 2026-12-09, size NOT MEASURED):** `embed_on_cpu: copy` does a blocking
  `input_ids.to("cpu")` right before the FULL-graph replay (`vllm_plugin.py` embed_input_ids; vLLM
  `model_states/default.py` ~L121, `model_runner.py` ~L2051-2085). Every step then exposes the CPU tail after the
  sync (index_select + H2D + `cudaGraphLaunch`) as GPU idle; profiler gap attribution: `aten::index_select` 148 ms in
  136 gaps and `cudaGraphLaunch` 93 ms in 215 gaps (prof-v122, profiler-inflated). The prof-prod decode GPU span equals
  its kernel sum, so the sync is not the whole ~1.9 ms. Fix candidate EMB-SO (stream-ordered C gather,
  `docs/research/qps_deepdive5`).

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
* **Margin trade-off (calibrated sim, MODEL):** the NVML peak is 0.24 GiB under the 24 GiB cap (official 23.70, W03
  23.76). Giving KV back for a larger margin costs W03 throughput and TTFT margin: -0.20 GiB (-12 pages) -0.5 % QPS;
  -0.40 to -0.81 GiB -2.6 % QPS with the worst TTFT ratio 10.23 -> 10.62. The arrival-bound official sample does not
  depend on the pool size. How the evaluator measures the cap is not published (docs/competition_rules.md, open
  question 3): a user decision for the next release.

## RCR-8 — Arrival-bound tail: per-prompt-token CPU work on the last request  (F), official sample

* **Why it matters:** in the official sample QPS = 60 / (last done - start) and the last request arrives at 553.98 s
  (Poisson schedule, seed 20261201, recomputed from the client code). v1.2.2: duration 554.64 s = 553.98 + **0.65 s**
  latency of `en_sum_blank/147/1` (120,730 prompt tokens, 4 output tokens) -> 0.10818 (shown 0.1082). Every 0.5 s of
  that latency is ~0.0001 QPS; <= 0.29 s would show 0.1083. All three A100 official runs end the same way (0.65-0.67 s).
* **Evidence (MEASURED, existing A100 logs, `v122oc-official`):** clock offset engine-monotonic minus client time
  fitted on 37 idle transitions (spread -0.046..+0.013 s). For the 27 cached-prefix requests that arrived at an idle
  engine, send -> end of their first prefill step = -0.071 + 0.342 s per 100K prompt tokens + 0.224 s per 1000
  recomputed tokens (least squares, rms 0.026 s; 71K prompt: 0.29 s, 180K: 0.64-0.66 s; `benchmarks/analysis/
  arrival_tail.py`, which also drops requests sent < 2 s after the previous one: -0.075 + 0.352 + 0.221, n 22, rms
  0.019 s). The cold first requests of each book (first chunk 7616 tokens, no prefix, ~0.49 s of GPU work) show the
  same per-prompt-token growth before their first chunk ends (76K: 0.80 s, 105K: 0.87 s, 121K: 0.94 s, 180K: 1.09 s),
  so the ~3 us/token is CPU work before the first step, not attention. Last request: 0.576 s to the
  end of its 1050-token prefill step, then 4-5 decode steps (~0.07 s). The 1050 recomputed tokens come from the
  1088-token page floor of the hybrid prefix cache (the summary request cached its GDN state at its last full block,
  119,680; siblings recompute ~1,000-1,200 tokens).
* **Root cause, tokenization part (MEASURED on the dev CPU, pod NOT MEASURED):** vLLM v0.34 tokenizes each prompt with
  one `tokenizer(prompt)` call on one renderer thread (`renderer_num_workers` = 1): 0.113 s for this prompt on the
  dev Ryzen 9800X3D (0.95 us/token; 0.154 s per sample prompt through vLLM's tokenizer wrapper inside the image);
  the pod's EPYC 7742 is ~2-2.5x slower per thread (estimate) -> ~0.25 s of the 0.342 s/100K-token term. In the W03
  burst the engine's waiting queue grows by one request per ~0.28 s for ~15 s (MEASURED, step trace) = serialized
  tokenization of 60 prompts. vLLM's `arrival_time` is taken after tokenization, so the EDF deadlines do not see this.
  The remaining ~1 us/token: NOT MEASURED on the pod. **Per-prompt CPU steps of vLLM v0.34 for this prompt (MEASURED on
  the dev CPU inside hermes:v1.2.2, 120,730 tokens, medians):** HF tokenizer 101.6 ms (0.84 us/token);
  JSON body 0.4 ms; pydantic 0.35 ms; list -> numpy 1.9 ms; msgpack encode + decode < 0.1 ms; `Request` + 110 block
  hashes (sha256, 1088) 2.0 ms (1886 hashes at 64: 3.8 ms); detokenizer `DecodeStream(ids=prompt)` + first step
  18.6 ms (24-token suffix: 0.01 ms; `benchmarks/analysis/request_cpu_path.py`). Besides tokenization these add ~25 ms (dev CPU), so most of the unexplained
  ~1 us/token is elsewhere (pod CPU factor, renderer/async hand-offs, model-runner request setup: NOT MEASURED).
  The detokenizer priming runs in the API process at the first output token: it overlaps the next decode steps (a
  4-token answer ends ~0-5 ms later) and it is **not** a target: it bunches a short answer's first tokens into one
  SSE chunk in the reference single run too (I-12), so removing it would raise our measured TPOT of short answers
  against a reference that has it.
* **Effect of the burst drain on W03 (calibrated sim, MODEL):** none on the span (216.7 vs 216.8 s with 0.28 s vs
  0.07 s per request) and on the worst TTFT ratio (10.27 vs 10.28 measured from the client send); the controller's own
  view (from vLLM's arrival) understates the worst TTFT ratio by ~1.3 (8.92 vs 10.27).
* **Alternative implemented (FE-TOK, flag `HERMES_FE_TOK`, dev/candidate):** exact parallel tokenization (split only
  where the pre-tokenizer must start a new pre-token, one `encode_batch`, ids concatenated; `src/hermes/engine/fe_tok.py`)
  + `--renderer-num-workers 4`. Last request alone (dev CPU, hermes:v1.2.3-rc2, `request_cpu_path.py`, 16 CPUs):
  HF tokenizer 108.1 ms -> FE-TOK 23.9 ms, ids identical (2026-12-09 20:44 KST); the same measurement on the pod CPU is
  campaign 19 step T2. Exactness: unit tests (adversarial texts, all 60 sample prompts), 206 InfiniteBench
  texts and a random-Unicode fuzz (8,081 texts, 24,243 split checks; all 0 mismatches), and the real vLLM v0.34 renderer hook inside the image (60/60 identical prompts, also through
  the thread-pool tokenizer). Dev CPU: 0.154 -> 0.032 s per sample prompt (4.8x). Expected on the pod: -0.15..-0.25 s
  on the last request (estimate; with the unexplained ~1 us/token left the latency stays above the 0.29 s needed for
  0.1083). A100 check scripted (campaign 19 step 7b).
* **JCK (design, MODEL):** the last request recomputes 1,050 tokens because its book's GDN state exists only at the
  last 1088-token page (119,680). With 64-token junction checkpoints (vLLM v0.34 has them, gated on EAGLE) an earlier
  sibling leaves a state at the junction (120,640) and the last request recomputes 154 tokens: about -0.13..-0.20 s
  (`benchmarks/analysis/junction_recompute.py`, real prompts; cache residency assumed). Stock v0.34 does not get
  there: `prefix_match_unit: 64` alone only adds each request's own tail checkpoint, which every sibling's shared
  prefix falls short of (last request: 120,621 vs tail 120,640): 1.5 % fewer recomputed tokens over the sample, none
  for the last request. JCK needs interior 64-token registration of the attention tail block + the junction
  checkpoint without EAGLE (docs/research/qps_deepdive5/README.md): deferred (accuracy risk).
* **Status:** ROOT CAUSE CONFIRMED for the tokenization share on the dev CPU; pod split NOT MEASURED; FE-TOK effect on
  the pod NOT MEASURED.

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
| (official) | RCR-8 arrival-bound tail | 0.65 s of the official duration | 0.65 s (= 0.0001 QPS per 0.5 s) | 0.15-0.25 s (FE-TOK, estimate) | low (implemented) | tokenization share CONFIRMED (dev CPU), pod NOT MEASURED |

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

### Arrival-rate robustness of v1.2.2 (MODEL, 2026-12-09 evening)

The private workload's rate is not published. `benchmarks/sim/rate_sweep.py` runs the calibrated model on the 60
official-sample requests with Poisson arrivals (10 seeds per rate; seed 0 at 0.1 req/s is the official schedule and
gives 0.1083, the arrival-bound maximum; the model leaves out the ~0.45 s of per-prompt CPU work of RCR-8, hence
0.1083 instead of the measured 0.1082). Output `results/sim/rate_sweep_v122.json`.

| rate (req/s) | QPS (10 seeds) | worst TTFT ratio, median / max | worst TPOT ratio, median / max | seeds over 10x |
|---:|---|---:|---:|---:|
| 0.10 | 0.082-0.123 (arrival-bound) | 1.01 / 1.18 | 2.33 / 2.83 | 0 / 10 |
| 0.15 | 0.122-0.184 | 1.02 / 1.38 | 2.83 / 3.53 | 0 / 10 |
| 0.20 | 0.160-0.241 | 1.56 / 4.26 | 2.85 / 3.32 | 0 / 10 |
| 0.25 | 0.197-0.276 | 3.14 / 6.00 | 3.32 / 3.77 | 0 / 10 |
| 0.30 | 0.231-0.280 | 5.53 / 7.16 | 3.58 / 3.83 | 0 / 10 |
| 0.40 | 0.270-0.280 | 6.77 / 7.09 | 3.58 / 3.76 | 0 / 10 |
| 0.50 | 0.272-0.283 | 6.91 / 7.30 | 3.71 / 3.82 | 0 / 10 |
| 1.00 | 0.279-0.282 | 6.99 / 7.09 | 4.40 / 4.41 | 0 / 10 |
| burst (W03, all at t = 0) | 0.277 | 10.23 (model) | 4.19 | measured: 9.992x VALID, 10.097x INVALID |

Reading: with Poisson arrivals the model keeps every request under ~7.3x TTFT and ~4.4x TPOT at any rate, and the
saturated QPS is ~0.28; only an all-at-once burst of whole books reaches the 10x line, and there the measured
sibling stall (RCR-6, not in the model) decides VALID vs INVALID. The model does not include RCR-6 or the
load-dependent accuracy flip, so it bounds the scheduling risk only.

# C. Scheduling, admission and SLO control for long-context prefix-sharing workloads on one GPU

Deep dive round 3, track C (2026-12-08). Setting: one A100 40GB PCIe (24 GiB cap), Qwen3.5-9B hybrid, vLLM v0.34.0 +
HERMES plugin (S6 SLO controller, EDF admission, SRPT among running prefills, S3 prefix deferral, S5 ready
reservation, cache-aware admission), host KV tier, FP8 KV, K3 (pressure-triggered), SEG-FA2 + packing, LL-DCE.

**Evidence labels**
- **VERIFIED**: read in code (path:line given) or in the paper text.
- **UNVERIFIED**: not opened in a primary source.
- **[model]**: output of the project A100 cost model `benchmarks/sim/hard_sim.py`, extended by a scratch layer for
  this report. The scratch layer is not in the repo and lives at
  `/tmp/claude-1000/s/502871797925/scratchpad/csim/` (`csim.py`, `hol.py`, `noise.py`, `sprint.py`, `newscen.py`,
  `slope.py`). It adds four things:
  1. the vLLM head-of-line admission break;
  2. EASY backfilling;
  3. step-time noise and hiccups;
  4. a warm single-run reference.
  These are model numbers, not A100 measurements.
- **[A100]**: the only real A100 facts available, from the RunPod run in commit `a0c6928`. The production config
  starts with 21.2 GiB used and a **KV pool of 280K tokens**.

**Prior work this report extends rather than repeats.**
- `docs/research/sota_2025/A_slo_scheduling.md` (16 SLO works: SLOs-Serve, QoServe, SLOWeave, TaiChi, FlowPrefill,
  Bullet, Nexus, MuxWise, semi-PD, DuetServe, POD, Preble, ...).
- `docs/research/qps_deepdive/D_throughput_scheduling.md` (Sarathi/Medha, the vLLM and SGLang schedulers, LTR/SRPT,
  EDF analysis).
- `docs/design/hermes_v2_design.md`, `hermes_v3_design.md`, `hermes_v5_bubbles.md`.

Where a work was already covered there, this report gives only the new angle: the arrival-bound tail, per-request
ratio margin, the 280K pool, and the code path we would actually reuse.

---

## 0. Findings in one page

### F1. The official QPS is arrival-bound, and the arrival schedule is fixed and identical for every team (VERIFIED, `third_party/official_challenge/2627/client/bench.py`)

How the client builds and sends requests:
- Arrival offsets come from `random.Random(f"{seed}:sample:arrival").expovariate(RATE_RPS)` (`bench.py:35-41`), with
  `SEED = 20261201` and `RATE_RPS = 0.1` (`bench.py:19-21`). They do not depend on the server. Offsets accumulate:
  `t += ...` at line 39, and `offset: t` at line 41.
- The sender sleeps until `start + offset` and fires the request without waiting for earlier ones (`bench.py:83-85`).
  `start = perf_counter()` is taken before the first sleep (`bench.py:81`). The run is open-loop: a slow server does
  not delay later sends.

How the client scores the run:
- `duration = max(r["done"] for r in reqs) - start` (`bench.py:93`). This includes failed requests, because `done` is
  set in every case (`bench.py:69`).
- `req_throughput = round(len(ok) / duration, 4)` (`bench.py:99`).
- TTFT = `first_token - sent`. `sent` is set just before the POST (`bench.py:50`). `first_token` is the first SSE
  chunk with non-empty `text` (`bench.py:64-65, 113`).
- TPOT = `(done - first_token)/(output_tokens - 1)` (`bench.py:108-109`). `output_tokens` is re-tokenized by the
  client (`bench.py:168`).

What this means for the sample:
- The last of the 60 sends is at **553.976 s** (`results/workload_analysis/official_sample.json`; recomputed
  independently from the seed).
- Therefore **QPS = 60 / (553.976 s + tail)**, where tail = (last `done`) − (last send).
- The sensitivity is dQPS/d(tail) = −60/554² = **−0.0195 % of QPS per 0.1 s of tail**.
- The 4-decimal rounding at line 99 flips from 0.1082 to 0.1083 exactly when **tail ≤ 0.297 s**.

[model] With the A100 cost model, every valid policy scores 0.1082 and the tail is 0.57 s. The last request is the
blank question of book 147 (121K tokens). The model assumes 22 output tokens; with 4 output tokens it scores 0.1083.

**Consequence.** On this workload, and on any private workload whose arrivals are sparse enough, the ranking among
valid teams is decided only by:
1. validity: the worst per-request TTFT/TPOT ratio, zero errors, accuracy;
2. the tail: the end-to-end time of whatever arrives last, plus any work still queued at the last send.

Throughput levers (chunk size, κ, kernels) are worth **0** here unless they shorten the tail.

### F2. The tail depends on what arrives last

| scenario [model, pool 280K] | last arrival | tail | QPS | arrival bound |
|---|---|---|---|---|
| official sample (summary first in each book) | blank question | 0.57 s | 0.1082 | 0.1083 |
| `C-tail-summary-x1` (same arrivals, summary moved to the end of each book) | summary of book 147 | ~16 s | **0.1052 (−2.9 %)** | 0.1083 |

When a summary arrives last, the tail is its decode: about 900-1200 batch-1 steps of about 15-18 ms each, of which
4 ms is per-step overhead `t0` in the model. Scheduling cannot shorten the token count, but it controls:
- whether anything else is co-scheduled with those steps;
- whether the book prefix is still resident;
- how large `t0` is.

### F3. The A100 KV pool is 280K tokens, not the 453K assumed in every prior model run

[A100] Source: commit `a0c6928` (KV 280K tokens). [model] Same policy (v1.0.4 ≈ `v3-k3p` + `v4-lldce-pack` costs),
pool 453K → 280K:

| scenario | QPS 453K → 280K | worst TTFT ratio (cold) | violating requests |
|---|---|---|---|
| sample-x1 | 0.1082 → 0.1082 | 1.2 → 2.0 | 0 → 0 |
| sample-x3 | 0.2915 → 0.2552 (−12.4 %) | 2.6 → 5.4 | 0 → 0 |
| sample-burst | 0.2896 → 0.2539 (−12.3 %) | 7.8 → 8.8 | 0 → 0 |
| long10-burst | 0.1477 → 0.1224 (−17.1 %) | 9.2 → **11.2** | 0 → **12** |
| dist20-r0.5 | 0.2497 → 0.2198 (−12.0 %) | 8.0 → **11.8** | 0 → **16** |
| hard-dist40-r0.3 | 0.2418 → 0.2136 (−11.7 %) | 7.1 → **12.6** | 0 → **10** |
| hard-sumheavy-burst | 0.2142 → 0.1788 (−16.5 %) | 10.7 → 13.6 | 11 → 48 |

- `hermes_v5_bubbles.md` §4 concluded "memory is not the lever" (+2-5.5 % per +128K tokens at 453K). **That no longer
  holds at 280K.**
- [model] The slope around 280K is steep: 280K → 335K → 390K gives +5.3 %/+10.6 % (sample-x3), +6.6 %/+11.6 %
  (sample-burst) and +4.9 %/+10.1 % (dist20-r0.5); hard-dist40-r0.3 goes from 4 violations to 0.
- The A100 run used 21.2 GiB against the 23 GiB internal target. About 1.8 GiB, roughly 110K FP8 tokens, may be
  recoverable. **Cross-track flag for the memory track.**

### F4. The real vLLM admission loop is head-of-line blocking (VERIFIED)

What the code does:
- `vllm/v1/core/sched/scheduler.py:1497-1523` (v0.34.0): if `allocate_slots(..., full_sequence_must_fit=
  self.scheduler_reserve_full_isl)` returns `None` for a waiting request, the loop **breaks**.
  `scheduler_reserve_full_isl` defaults to True (`vllm/config/scheduler.py:202`, read at `scheduler.py:425`).
- HERMES EDF (`src/hermes/scheduler/slo_controller.py:239-268`) puts the earliest-deadline cold document at the head.
  When that document does not fit, nothing behind it is admitted, even if a shorter document would fit.

The project simulator models the opposite: its EDF branch admits every request that fits (aggressive backfill). So it
is optimistic about QPS and pessimistic about starving long documents. [model, 280K, one simulation run each]:

| scenario | HOL (real vLLM) | aggressive backfill (old sim) | **EASY backfill** |
|---|---|---|---|
| sample-x3 | 0.2414, 0 viol | 0.2552, 0 | **0.2559 (+6.0 % vs HOL), 0** |
| sample-burst | 0.2524, 0 | 0.2539, 0 | 0.2539 (+0.6 %), 0 |
| dist20-r0.5 | 0.2118, 0 | 0.2198, 16 viol | **0.2202 (+4.0 %), 0** |
| hard-dist40-r0.3 | 0.2060, 14 viol | 0.2136, 10 | **0.2138 (+3.8 %), 4** |
| hard-mixed-r0.5 | 0.1784, 89 viol | 0.1862, 35 | 0.1856 (+4.0 %), 37 |

EASY admits a later request only if it fits now and its predicted prefill is shorter than the head's predicted wait
for memory (§3, action A3).

### F5. What the "single run" reference is, if the organizers run it on stock vLLM (VERIFIED)

Stock vLLM v0.34 serves Qwen3.5 with prefix caching **on**:
- `ModelConfig.is_prefix_caching_supported` returns True for generative hybrid models (`vllm/config/model.py:2320-2322`).
- `MambaModelConfig` then sets `mamba_cache_mode="align"` (`vllm/model_executor/models/config.py:1092-1096`).
- The official example runs `vllm serve` with no scheduler flags (`docker/baseline_vllm/entrypoint.sh`). On an A100,
  `max_num_batched_tokens` therefore defaults to **2048** (`vllm/engine/arg_utils.py:3034-3039`, the "a100" branch).

If the single run sends the 60 requests one by one to **one** server:
- A follow-up question hits its book from the last GDN checkpoint. That is at most about 2048 + suffix tokens for the
  first follower, and about 544 + suffix for later ones.
- Its reference TTFT is ≈ 0.1-0.4 s, so the limit is ≈ 1-4 s.

[model] Under that "warm" reading:
- **10-14 of the 50 followers in the official sample are infeasible for every system.** They arrive while their own
  book is still being prefilled (book 5's first follower arrives 0.7 s after its summary). The worst ratio is 84-168x.
- The followers that arrive after their book's prefill (36-37) are feasible. v1.0.4 serves them at ≤ 1.7x of the
  warm reference in the model.
- The real risk for that feasible group is **waiting for in-flight steps**. With async scheduling up to 2 steps are
  in flight, each 1-1.5 s at deep context. A follower can therefore wait 2-3 s before its own step even starts. The
  model does not capture this, because it has no lookahead.

Action A2 bounds that wait; it costs nothing at arrival-bound load.

### F6. The TPOT margin on short answers is set by absolute stalls, not by κ [model]

Blank answers are about 4-6 tokens, so TPOT has 3-5 intervals:
- A single host-side stall of h seconds adds h/(n−1) to the client's TPOT.
- With 0.3 s stalls at 2 % of steps (the "harsh" model), the worst TPOT ratio reaches **7.0-7.9x for every κ**
  (κ = 3 / 4.5 / 6.5, and a 1.5x conformal margin).
- A "decode sprint" (κ = 1.5 for the first 8 tokens of requests with `max_tokens ≤ 128`) lowers it to **5.7-6.6x**
  (3 seeds, x1 and x3) at −1.4 % to +0.2 % QPS.

The stalls themselves (K3 release, host-tier stores, Python GC, CPU embedding gather, detokenizer) are the larger
lever. They need measurement on the A100.

---

## 1. How the metric couples to scheduling (exact, from `bench.py`)

**1. TTFT includes all queueing.**
- `sent` is stamped at the client's scheduled time (`bench.py:84` sleeps, then `send_request` stamps `sent` at line 50).
- With an open-loop schedule, queueing before admission counts in full.
- An empty-text first chunk does not stop the clock (`bench.py:64`). A server that emitted whitespace-free
  role/empty chunks gains nothing, and dummy text would be prohibited anyway.

**2. TPOT is a completion-time mean with an EOS step in the numerator.**
- `done` is stamped after the stream closes (`bench.py:69`), and `output_tokens` counts text tokens only.
- For n text tokens the numerator spans n engine steps (tokens 2..n plus the text-less EOS step), divided by n−1.
- S6 already models this exactly (`slo_controller.py:311-314`).
- The output length is unknown until EOS, so a schedule is safe only if **every prefix** of the token stream keeps
  `(t_k − t_1) ≤ τ_i·(k−1)`. That is S6's invariant (`slo_controller.py:16-21`).

**3. QPS** is `n_ok / (max done − start)`, rounded to 4 decimals (`bench.py:93, 99`).
- Errors stay in the denominator because `done` is always set, and they also void ranking eligibility.
- Every request contributes 1/60, whether it is a 1200-token summary or a 5-token answer. Only the last finisher
  matters for the denominator.

**4. Load regime test.** Let W(t) be the predicted outstanding GPU work: the prefill of waiting and running prompts
plus the remaining decode of the longest-output running request.
- While W(t) stays well below the typical inter-arrival gap (10 s mean here), the run is arrival-bound. Throughput
  levers then have no value, except at the last arrival.
- In that regime every second of slack should be spent on the validity margin.
- S6 already computes most of W(t) in its TTFT-pressure projection (`slo_controller.py:285-297`).

---

## 2. Works surveyed (19 entries)

**Applicability column**
- H = directly usable inside S6/vLLM on one GPU.
- M = one component usable.
- L = concepts only.
- X = not applicable or forbidden.

"Gain" is the expected effect on our two objectives, (a) worst per-request ratio margin and (b) QPS, for the official
workload and for saturated private loads. It is an [EST] unless marked [model].

| # | Work | Venue / year | Paper | Code (key path; V = verified) | Mechanism (1 line) | Applic. | Est. gain for us | Risk |
|---|---|---|---|---|---|---|---|---|
| 1 | Sarathi-Serve | OSDI'24 | arxiv.org/abs/2403.02310 | github.com/microsoft/sarathi-serve, `sarathi/core/scheduler/sarathi_scheduler.py::SarathiScheduler._schedule`, `_get_seq_next_num_prefill_tokens`, optional `_compute_chunk_size_schedule` (V) | fixed token budget per step; decodes first, then partial prefills, then new prefills; optional chunk schedule indexed by prefill progress | H (already in S6 as decode-first + allowance) | 0 new; its progress-indexed chunk schedule is subsumed by S6's quadratic allowance | — |
| 2 | Medha ("No Request Left Behind"; earlier name Mnemosyne UNVERIFIED) | arXiv 2409.17264 v5 | arxiv.org/abs/2409.17264 | no public code | per-step time budget from the TPOT SLO; largest chunk whose predicted batch time fits (binary search), so chunks shrink as KV grows; LARS = length-aware relative-slack ordering; KV-parallel across GPUs | H (budgeted chunk = S6); LARS ordering M | LARS as tie-break for cold docs: ≤ 1 % [EST]; KV-parallel: X | low |
| 3 | DistServe | OSDI'24 | arxiv.org/abs/2401.09670 | github.com/LLMServe/DistServe, `distserve/context_stage_scheduler.py`, `decoding_stage_scheduler.py` (V) | P and D on separate GPUs, placement search for goodput | L | 0 (needs 2 GPUs) | — |
| 4 | Splitwise | ISCA'24 | arXiv 2311.18677 (UNVERIFIED id) | sim only: github.com/Mutinifni/splitwise-sim `scheduler.py::KVScheduler` (V) | prompt and token machine pools + KV transfer | X | 0 | — |
| 5 | TetriInfer | arXiv 2401.11181 | arxiv.org/html/2401.11181 | no public code | fixed saturating prefill chunk, length-bucket predictor (OPT-125M), interference-aware decode placement | L | 0: max_tokens already gives the output class; a fixed chunk ignores context-dependent attention cost | — |
| 6 | semi-PD | arXiv 2504.19867 | arxiv.org/html/2504.19867v1 | github.com/infinigence/Semi-PD (SGLang fork): `srt/managers/semi_pd_*scheduler.py`, MPS SM % in `srt/entrypoints/engine.py`, CUDA-IPC KV in `semi-pd-ipc/ipc.cpp` (V; the SLO feedback controller is not in the public repo) | P and D processes under MPS share one KV pool; SM share moved toward the phase missing its SLO | L (MPS daemon + 2 processes under cap-drop ALL; MPS memory overhead under 24 GiB) | +? at saturation; 0 at x1 | high |
| 7 | DuetServe | ICML'26 (PMLR v306) | arxiv.org/abs/2511.04791 | no public code | roofline-predicted mixed step; switches to libsmctrl SM partitioning only when the TBT bound would break; k decode steps per prefill batch | M (the "partition only when predicted violation" rule) | spatial: [model, v3 design §4] +10-13 % optimistic, ~0 pessimistic | high (undocumented driver hooks) |
| 8 | Drift = MuxWise (PD multiplexing) | arXiv 2504.14489 (v1 "Drift", v3 "MuxWise") | arxiv.org/abs/2504.14489 | SGLang PoC PR #10692 (closed), fork ykcombat/sglang@slo_config: `srt/multiplex/multiplexing.py::SchedulerMultiplexMixin.event_loop_pdmux`, `adjust_stream_groups`; `pdmux_context.py::divide_sm` (V); removed from SGLang main (#43898) | CUDA green contexts split SMs in one process; layer-granular prefill slices (`split_forward_token_budget`); decode in CUDA graphs on its own SM share | M (layer-granular prefill = preemption granularity << chunk) | validity: follower TTFT wait bounded by a layer slice, not a 1-1.5 s chunk; QPS ±0 at x1 | high (green ctx on SM80 + vLLM graphs + GDN kernels) |
| 9 | LoongServe | SOSP'24 | arxiv.org/abs/2404.09526 | github.com/LoongServe/LoongServe: `router/manager.py::RouterManager._get_batch_prefill_migration_plan`, `longserve_c_scheduler/src/main.cpp::minimize_prefill_iteration_time` (V) | elastic sequence parallelism across instances; DP over a prefill cost with Σl and Σl² | L (only the quadratic prefill cost model, which S6 already has) | 0 | — |
| 10 | SLOWeave | arXiv 2609.07883 | arxiv.org/html/2609.07883v1 | no public code | per-decode deadline d_i = last token + D; chunk = largest c with profiled P99 T(n,c) + δ ≤ min d_i − now | H (P99 cost table = conformal margin) | with the mean-TPOT deadline: S6 already does this; the P99 table → action A1 | low |
| 11 | Beyond Greedy Chunking (SlidingChunker) | arXiv 2606.05933 | arxiv.org/abs/2606.05933 | no public code | two-iteration lookahead chunk selection | M | +0-1 % [EST]; S6 plans one step with in-flight accounting | low |
| 12 | NanoFlow | OSDI'25 | arxiv.org/abs/2408.12757 | github.com/efeslab/Nanoflow: `core/nanobatchSplit.py::split_nanobatch`, `core/executor.py::Executor.plan_layer_ordering` (V) | nano-batches overlap compute-, memory- and network-bound ops on one device (MILP-searched) | L (needs large compute-bound batches; our decode batch is 1-6) | 0 at x1; ≤ decode-only share at saturation | high |
| 13 | EcoServe | OSDI'26 (arXiv 2504.18154) | usenix.org/conference/osdi26/presentation/du | github.com/MLSysU/EcoServe (vLLM 0.7.3): `ecoserve/macro_instance.py::MacroInstance.schedule`, `_check_constraints` (V) | temporal disaggregation: an instance stays in a prefill burst while queued prefill time < every decode's banked slack `ttft + n_iter·TPOT − (now − arrival)` | H (banked-slack test = mean-TPOT credit, identical to S6) | confirms S6's invariant; a burst of the 5 followers of one book in one step: ≤ 1 % [EST]. **Do not copy `instance.py::_send_outputs`**: it holds streamed tokens, which is forbidden fake stream timing (compliance row 15) | low |
| 14 | SOLA | MLSys'25 | mlsys.org/virtual/2025/3231 | no public code | state-aware: p = max real-time TTFT or TPOT / SLO; optimise the worse metric with the other as a constraint; order prefills by predicted TTFT, decodes by predicted final TPOT; SLO = 10x/15x single-request latency | H (the closest problem statement to ours) | its "worse-metric-first" switch = A2's regime switch; validity margin +, QPS ±0 | low |
| 15 | Andes (QoE) | arXiv 2404.16283 | arxiv.org/abs/2404.16283 | no public code | token-level preemptive knapsack by QoE gain per KV; preempt only if net gain > preemption cost; client pacer | M (net-gain preemption test) | used in A5 (when to pause or swap a decoding summary); the pacer is X (client side) | med |
| 16 | Llumnix (single-instance parts) | OSDI'24 | usenix.org/conference/osdi24/presentation/sun-biao | github.com/AlibabaPAI/llumnix: `llumnix/load_computation.py::RemainingStepsLoad.compute_instance_load` (virtual usage = free blocks − head-of-queue demand), `global_scheduler/migration_policy.py::Defrag` (V) | virtual usage: queued demand and priority headroom count as load; migration defragments | M (head-of-queue demand as "virtual usage" → EASY reservation, A3) | part of A3 | low |
| 17 | QLM | SoCC'24 (UNVERIFIED) | arxiv.org/abs/2407.00047 | github.com/QLM-project/QLM: `qlm/scheduler/rwt_estimator.py::RWTEstimator.get_waiting_time`, `scheduler.py::Scheduler._reorder_edf` (V) | request groups in virtual queues; analytic waiting-time estimate; EDF/LP reorder when a violation is predicted | M (the RWT estimate = S6 TTFT projection) | 0 new | — |
| 18 | SLOs-Serve | arXiv 2504.08784 | arxiv.org/abs/2504.08784 | no public code | DP over deadline-sorted requests; reserve decode tokens per TPOT tier, fill prefill EDF; soft admission declines ~2 % | M (decode-reserve-then-prefill = S6); **admission decline = X** (errors) | 0 new | — |
| 19 | Aladdin | arXiv 2405.06856 | arxiv.org/abs/2405.06856 | no public code | linear prefill/decode latency models → TPOT-feasible batch and context cap; output length = historical mean | M (cost model only) | 0 new | — |
| 20 | BlitzScale | OSDI'25 | usenix.org/conference/osdi25/presentation/zhang-dingyan | — | live autoscaling, parameter multicast | X | 0 | — |
| 21 | Learning to Rank (Fu et al.) | NeurIPS'24 | arxiv.org/abs/2408.15792 | github.com/hao-ai-lab/vllm-ltr: `vllm/core/scheduler.py::_get_opt_ordered_requests` (rank + starvation promotion `starv<N>_period<M>`), `vllm/engine/aux_llm_engine.py::obtain_aux_scores` (OPT-125M) (V) | approximate SJF by a learned ranking; starvation promotion | M (the starvation-promotion pattern); **predictor model = X** (extra model; output class is known from max_tokens anyway) | 0: our classes are separable by max_tokens (1200 vs 128) | — |
| 22 | FastServe | arXiv 2305.05920 | arxiv.org/abs/2305.05920 | no public code | skip-join MLFQ: join the queue with quantum ≥ first-iteration (prefill) time; quanta double; promote after α of starvation; proactive KV swap | L (mean-latency policy; preempting a running decode costs TPOT credit) | 0 | — |
| 23 | VTC (Fairness in Serving LLMs) | OSDI'24 | (paper) | github.com/Ying1123/VTC-artifact: `slora/server/router/vtc_req_queue.py::VTCReqQueue.generate_new_batch`, counter lift at line 50 (V) | per-client virtual token counters; a new client's counter is lifted to the min of active counters | L | 0 | — |
| 24 | SGLang RadixAttention: LPM, DFS-weight, in-batch prefix dedup | NeurIPS'24 | arxiv.org/abs/2312.07104 | github.com/sgl-project/sglang `python/sglang/srt/managers/schedule_policy.py`: `_sort_by_longest_prefix` :871, `_sort_by_dfs_weight` :926, `_compute_prefix_matches` :645, FCFS fallback when waiting > `WAITING_QUEUE_PREFIX_MATCH_MAX`=128 (bounded-LPM window 64); in-batch dedup thresholds `IN_BATCH_PREFIX_CACHING_{CHECK,DEPRIORITIZE}_THRESHOLD`=32 (V) | longest cached prefix first; DFS order keeps subtrees together; only one of several uncached requests sharing a prefix runs, the others wait for it | H (LPM ≈ vLLM cache-aware admission, already on; in-batch dedup ≈ S3, already on) | 0 new; confirms S3/S5 | — |
| 25 | Preble | ICLR'25 | arxiv.org/abs/2407.00023 | github.com/WukLab/preble: `preble/global_scheduler_with_time.py::GlobalSchedulerWithTime.runtime_selector` :304 (E2), `get_eviction_prefill_cost`; local `python/sglang/srt/managers/router/model_rpc.py` fcfs-mpq :470-497 (10 hit-ratio priority groups, group g admits ≤ (g+1)·10) (V) | exploit (cached > missed) vs explore (min load + eviction cost + miss prefill); hit-ratio priority groups with bounded admission for anti-starvation | M (eviction-cost term M for host-tier and prefix retention; priority groups) | used in A4 (prefix retention) | low |
| 26 | KV-aware routing (Dynamo KV router; production-stack) | 2025 (systems) | — | github.com/ai-dynamo/dynamo `lib/router/scheduler/src/selector/reference.rs::worker_logit` :206-304; vllm-project/production-stack `src/vllm_router/routers/routing_logic.py::PrefixAwareRouter` :852, `KvawareRouter` :286 (V) | logit = prefill_scale·max(0, prefill_blocks − overlap credit) + decode cost + active cost | L (single GPU: only the cost function) | 0 | — |
| 27 | Hydragen; FlashInfer cascade; vLLM cascade | arXiv 2402.05099; FlashInfer | arxiv.org/abs/2402.05099 | flashinfer `flashinfer/cascade.py::MultiLevelCascadeAttentionWrapper` :226, `BatchDecodeWithSharedPrefixPagedKVCacheWrapper` :576 (V). **vLLM v0.34 removed cascade attention**: `vllm/engine/arg_utils.py:473-476` (flag "has no effect"), `vllm/v1/attention/backend.py:696` (`common_prefix_len` always 0) (V) | shared-prefix attention: prefix KV read once for all queries (matrix-matrix), LSE merge with suffixes | L for us: same-book questions rarely decode together (10 s gaps, 5-40 tokens); full-attention layers only | ≤ decode_kv share (1-13 % at saturation [model, v5 bubbles]) × overlap fraction → < 1 % | med (port to FlashInfer decode + graphs) |
| 28 | InferCept (min-waste preemption) | ICML'24 | arxiv.org/abs/2402.01869 | github.com/WukLab/InferCept: `vllm/core/scheduler_v2.py::discard_waste` :591, `_schedule_chunk_and_fill` :609; `PreemptionMode` SWAP/RECOMPUTE/PRESERVE (V) | waste = memory × time: discard = T_fwd(C_i)·(C_i + C_other)·M, preserve = T_int·C_i·M, swap = 2·T_swap(C_i)·C_batch·M; chunked, layer-pipelined swap | H (as the cost model for keep / offload / recompute of a book prefix between its questions) | A4/A5 | low |
| 29 | vLLM v0.34 preemption + admission | — | — | local `vllm/v1/core/sched/scheduler.py::_preempt_request` :1853-1897 (recompute only: frees blocks, `num_computed_tokens=0`, prepends to waiting); victim `running[-1]` (FCFS) or max (priority, arrival) :946-954; HOL break :1516-1523; `watermark` (`config/scheduler.py:208`, default 0) (V) | recompute-only preemption; whole-ISL admission; HOL break | H (we patch it) | A3 | — |
| 30 | CachedAttention / AttentionStore | ATC'24 | arxiv.org/abs/2403.19708 | no public code found (UNVERIFIED) | layer-wise host→GPU pre-loading overlapped with compute; **scheduler-aware** prefetch and eviction windows over the job queue | H (look-ahead eviction: protect prefixes of queued and soon-to-arrive questions) | A4 | low |
| 31 | LeanAttention / split-KV decode | MLSys'25 | arxiv.org/abs/2405.10480 | FlashInfer `flashinfer/decode.py::BatchDecodeWithPagedKVCacheWrapper` :1339 (`fixed_split_size`, `disable_split_kv`) (V); LeanAttention: no public code | stream-K / split-KV decode attention for batch 1 at long context | M (decode tail) | batch-1 decode is weight-bound (~12 ms of weights vs ~1.5 ms KV at 120K) → ≤ 0.5 ms/step → ≤ 0.5 s on a 1000-token tail | low |
| 32 | xInfer (finite-batch long tail) | arXiv 2612.05145 | arxiv.org/abs/2612.05145 | no public code | the tail of a finite batch: switch DP→TP when the batch shrinks into a memory-bound tail | L (one GPU) | insight only: score = n / last finish → start long-output requests early, never starve them near the end | — |
| 33 | Cascade (SLO-aware latency budget) | arXiv 2608.06557 | arxiv.org/abs/2608.06557 | no public code | per-request budget = SLO − predicted remaining service, with SLOs as multiples of a solo run (p90 TTFT ≤ 10x, TPOT ≤ 5x) | M (the problem statement matches ours) | priority formula UNVERIFIED | — |

Working counts:
- **33 entries; 26 distinct primary works**, excluding the vLLM-internal row 29 and grouped rows 3/4 and 26.
- **15 have public code whose scheduling path was opened**: Sarathi-Serve, DistServe, Splitwise-sim, semi-PD,
  MuxWise PoC, LoongServe, NanoFlow, EcoServe, Llumnix, QLM, vllm-ltr, VTC, SGLang, Preble, InferCept. Dynamo,
  production-stack and FlashInfer were opened as well.
- Not re-surveyed: Nexus, Bullet, POD-Attention, TaiChi, QoServe, FlowPrefill, HyGen, Strata (see
  `sota_2025/A_slo_scheduling.md`).

### 2.1 Notes per work, only where there is something new for us

**SOLA (row 14).**
- The only paper whose SLO is defined as we need it ("10x / 15x of single-request latency"). It applies that SLO as
  one global threshold per model, not per request.
- Its key move is to look at the **current worst ratio** and spend effort on whichever metric (TTFT or TPOT) is
  closer to violation.
- S6 does this one way only: TTFT pressure raises κ (`slo_controller.py:285-297`).
- The missing direction: when TTFT pressure is zero, which is true for most of an arrival-bound run, **lower** κ and
  cap the step. That is action A2.

**EcoServe (row 13).**
- Independent confirmation that mean-TPOT banked slack (`ttft + n·TPOT − elapsed`) is the right admission test.
- Its `_send_outputs` buffers stream output while in prefill mode. That would shift client-visible token times, so
  it is forbidden for us (compliance row 15) and must never be copied.

**Medha / SLOWeave (rows 2, 10).**
- Both size the chunk by binary search against a per-step budget, which is what S6's closed form already does.
- What we lack is SLOWeave's **profiled P99** cost table: S6 regresses the mean (`StepModel._refit`) and applies a
  fixed `SAFETY = 0.85` (`slo_controller.py:47`).
- A residual-quantile margin is cheap, because the residuals are already stored in `StepModel.err`
  (`slo_controller.py:82, 128`). That is part of action A1.

**MuxWise (row 8).**
- Layer-granular prefill bounds the preemption latency seen by an arriving follower to one layer slice (milliseconds)
  instead of one chunk (1-1.5 s at deep context with 7.6K chunks).
- On SM80 with vLLM graphs this is a large change. Its scheduling effect can be approximated cheaply with a step-time
  cap in latency mode (A2): a 0.4 s cap costs +2.5 % more steps [model] and no QPS at x1.

**SGLang in-batch prefix deduplication and Preble (rows 24-25).**
- These are the same idea as S3, which we have.
- Preble's eviction-cost term (prefill time of the evicted prefix × the probability it is reused) is what our host
  tier and GPU LRU lack. Today eviction is plain LRU (vLLM block pool, then OffloadingConnector).
- In this workload the questions of a book arrive within ~40-60 s after its summary. A book whose questions are
  still expected should not be evicted for a book whose questions are done. See A4.

**InferCept (row 28).** For the "keep vs offload vs recompute" decision of a book prefix (C ≈ 70-210K tokens) between
its questions (T_int ≈ 10 s):
- preserve costs T_int·C;
- swap costs 2·C·16 KiB/22 GB/s ≈ 0.15 s per 100K tokens, each way;
- recompute costs ≈ 13 s per 110K tokens.

So: never recompute; prefer swap when memory is needed; keep resident only while its questions are likely
(arrival-process prior: the 5 followers of a book come within the next ~5 inter-arrivals).

**vLLM v0.34 cascade attention removed (row 27).** Any shared-prefix decode batching would have to be written against
FlashInfer's `MultiLevelCascadeAttentionWrapper`. For our arrival pattern the overlap is too rare to pay for it
(< 1 % [EST]).

**xInfer / finite-trace tail (row 32).** No single-GPU paper addresses the tail of a finite open-loop trace.
For us the whole score at x1 is that tail (F1, F2).

---

## 3. Top 5 scheduling actions

Ranked by (a) effect on the validity margin, that is the worst per-request TTFT or TPOT ratio, then by (b) effect on
the official workload's QPS. Saturated private loads are given as the secondary QPS effect.

| rank | action | (a) validity margin | (b) official QPS | saturated QPS [model] | compliance | cost | risk |
|---|---|---|---|---|---|---|---|
| A1 | S6-R: stall-robust TPOT allowance (tiny-output sprint + stall reserve + residual-quantile margin) + stall audit | **largest**: worst TPOT 7.0-7.9x → 5.7-6.6x in the harsh-stall model; removes the only TPOT failure mode the model finds | 0 (±0.0001) | −1.4 % to +0.2 % | ALLOWED (scheduling only) | 1-1.5 d + A100 stall measurement | low |
| A2 | Latency mode: regime switch (arrival-bound ↔ backlogged) with step cap T_cap ≈ 0.4-0.5 s and κ_lo ≈ 3 for decodes; ready followers exempt | **large under the warm reading**: bounds in-flight wait for feasible followers (2-3 s → ≤ 1 s); TPOT margin +; neutral under the cold reading | 0 [model: 0.1082 in all variants] | 0 (switch inactive when backlogged) | ALLOWED | 0.5-1 d | low; pitfall below |
| A3 | EASY backfill admission (reservation for the EDF head, backfill only short-enough fitting requests) | medium: fewer TTFT violations at saturation (hard-dist40-r0.3 14 → 4; dist20-r0.5 stays 0 where aggressive backfill has 16) | 0 | **+3.6 to +6.0 % vs real HOL** | ALLOWED | 1 d | low-med (reservation bookkeeping) |
| A4 | Tail and prefix-retention policy: reuse-aware eviction (Preble/InferCept cost, CachedAttention look-ahead), solo follower steps, decode-only fast path for the last request, t0 reduction | small (avoids a reload or recompute spike on a late follower) | **+0.02 to +0.06 % per run** (tail 0.57 → ~0.25 s flips the displayed 0.1082 → 0.1083); summary-last traces: t0 4 → 1 ms ⇒ −2.7 s tail ⇒ +0.5 % | +1-3 % [EST] (fewer reloads under the 280K pool) | ALLOWED | 1-2 d | low |
| A5 | 280K-pool retune: K3 pressure trigger, InferCept-style pause / swap of decoding summaries, and (cross-track) reclaiming ~1.8 GiB → ~390K pool | medium at saturation (hard-dist40-r0.3: 4 → 0 violations with +110K pool) | 0 | **+8 to +12 % from +110K tokens** [model]; policy part +0-3 % | ALLOWED (K3 is ALLOWED*, accuracy-gated) | memory: memory-track; policy 1-2 d | medium |

### A1. S6-R: make the TPOT guard robust to stalls, not only to mean prediction error

**Why.** S6's invariant is exact only if every step lasts at most its predicted time × (1/SAFETY).
- Mean mispredictions are absorbed: the "noisy" model, σ = 0.15 lognormal plus 30 % attention underprediction, keeps
  the worst ratio at ≤ 4.3x.
- Rare host-side stalls are not absorbed, and they hit the shortest answers hardest (F6).

What the sample's TPOT limits look like:
- About 20 blank answers with 4-6 tokens, and next-sentence answers of 20-40 tokens (`ngram_acceptance_exp017.json`
  shows the lengths).
- For n = 5, the single-run TPOT ≈ 5 steps / 4 ≈ 19 ms, so the limit is ≈ 190 ms per interval and ≈ 0.75 s in total.
- A 0.5 s stall anywhere in those 5 steps, plus normal loaded steps, breaks it.

**What, in `src/hermes/scheduler/slo_controller.py`:**
1. **Sprint** for `max_tokens ≤ 128` (read `r.sampling_params.max_tokens`, a runtime signal):
   - For n ≤ `HERMES_SLO_SPRINT_N` (8), use `tau = KAPPA_SPRINT (1.5) × d_i` in the allowance loop
     (`slo_controller.py:302-317`).
   - Effect: a new question's first 8 tokens run in near-solo decode steps (8 × ~15 ms), which banks slack before any
     long chunk is scheduled next to it.
   - Cost: ≤ 8 small steps per question, ≈ 6 s of GPU time per official run.
2. **Stall reserve.** Subtract `H_RES` from every allowance before the `SAFETY` multiplication: `a_i = tau·max(n−1,1)
   − (t_start − f) − H_RES`.
   - `H_RES` is the running p99 of the positive residual (actual − predicted) of decode-only steps.
   - Those residuals are pure stalls, because the decode model is near-exact. They are already observed in
     `update_from_output` (`slo_controller.py:415-421`).
3. **Residual-quantile margin** (SLOWeave's P99 table, done online). Replace the constant `SAFETY` by
   `1/(1 + q95(rel_err))`, computed from `StepModel.err`, clamped to [0.6, 0.9].
4. **Stall audit (A100, before tuning).** Log every step with `actual > 1.5 × pred + 20 ms` together with the active
   host-side event (K3 release, OffloadingConnector store/flush, `gc`, CPU embedding gather, detokenizer backlog).
   Fix the sources: `gc.freeze()` after startup, move K3 release work off the critical path, batch host-tier stores.

**Expected effect.**
- [model, harsh stalls, 3 seeds] worst TPOT 7.0-7.9x → 5.7-6.6x with (1) alone. (2) adds the rest when stalls are
  periodic.
- At x1 and x3, QPS moves −1.4 % to +0.2 %.
- On the A100 the gain is whatever stall tail the audit finds. This is the only failure mode the model finds for a
  valid system at the official rate.

**Risk.** (2) can starve prefill if `H_RES` is large; cap it at 0.25 × the smallest allowance. Sprint and κ_lo must
not apply to requests with `max_tokens > 128` (summaries), or prefill would stall.

### A2. Latency mode: spend arrival-bound slack on the margin

**Why.** At the official rate the GPU is idle 45-60 % of the time [model], so larger steps buy nothing (F1). Two
effects make a smaller step cap useful:
- The TPOT margin grows.
- **Under the warm reading** (F5), a feasible follower's TTFT budget is ≈ 1-4 s. With async scheduling it can wait for
  up to two in-flight 7.6K-token chunks (1-1.5 s each at 100-200K context) before its own step.

A step cap bounds that wait to about 2 × T_cap. This hedges the one reference definition we cannot rule out (F5)
without touching throughput.

**What.** In `plan_step` (`slo_controller.py:271-347`):
1. Compute the backlog W = Σ predicted prefill of prefilling + waiting requests (the loop at :288-295 already does
   it), excluding work S3 is holding.
2. If W < `HERMES_SLO_LAT_BACKLOG_S` (≈ 15 s, about 1.5 mean inter-arrivals), set `allow = min(allow, T_cap)` with
   T_cap = 0.45 s. Use κ = κ_lo = 3.0 for decodes of requests past their sprint.
3. Otherwise run the current throughput mode, where κ rises toward `KAPPA_MAX` under TTFT pressure.
4. Hysteresis: enter latency mode at W < 15 s, leave at W > 25 s.

This is SOLA's metric switch (row 14) on top of S6, and a cheap stand-in for MuxWise's layer-granular preemption
(row 8).

**Pitfall found in the model.** κ_lo = 1.5 with a 0.25 s cap **starved feasible followers**: at the 453K pool the
worst feasible-follower TTFT went from 1.7x to 41x of the warm reference. The decode allowance left no room for the
follower's own prefill step.

The fix is already half in S6: the S5 reservation (`slo_controller.py:343-346`) must also apply when `p_allow`
falls below a ready follower's remainder.
- Rule: a ready follower (cached prefix, remainder ≤ `READY_MAX_TOKENS`) always gets one step of its own as soon as
  any decode allowance ≥ its predicted solo step.
- Never use κ_lo < 2.5.

**Expected effect [model, 280K].**
- x1: QPS 0.1082 unchanged; steps +2.5 %; worst cold TTFT 1.99 → 2.12-2.19; worst TPOT 2.53 → 2.33.
- The warm-reading benefit (in-flight wait) is not visible in the model, which has no 2-step lookahead. It needs the
  A100 trace: measure the follower TTFT distribution with and without the cap (scenario H1, §4).

### A3. EASY backfilling in admission (fixes F4)

**Why.** EDF puts the earliest-deadline cold document at the head, and vLLM breaks at the first request that does not
fit (`scheduler.py:1516-1523`).
- Under the 280K pool, that head is often a 180-210K book waiting for a decoding summary to finish.
- Everything behind it waits: a shorter book that fits, and also followers of a non-resident book.
- Aggressive backfill, as in the old simulator, starves the long head and breaks its TTFT (dist20-r0.5: 16 violations).

**What.** This is EASY backfilling from HPC batch scheduling, plus Llumnix's "virtual usage" (row 16). It goes in the
`schedule()` wrapper, after `edf_reorder` and before `orig_schedule` (`slo_controller.py:364-387`):
1. Head h = first plain waiting cold request (EDF order). If it fits now (free blocks ≥ its whole-ISL need, the same
   test vLLM applies), do nothing.
2. Otherwise compute its **reservation time** R = the predicted earliest time enough blocks free up. Walk the decoding
   requests by predicted remaining time `(max_tokens − n)·d_i`, an upper bound because the output length is unknown,
   until the cumulative blocks they release ≥ the deficit.
3. Move forward a later waiting request c only if:
   - it fits now, and
   - its predicted prefill (`StepModel.prefill_time`) is < R − now, and
   - its own decode KV plus output still leaves h's deficit coverable at R. Count only requests with
     `max_tokens ≤ 128` here; summaries hold memory for 60 s+.
4. Permute only slots of plain waiting requests, with the same mechanism as `edf_reorder`.

**Expected effect [model, 280K, vs the real HOL behaviour].**
- QPS: sample-x3 +6.0 %, dist20-r0.5 +4.0 %, hard-dist40-r0.3 +3.8 %, hard-mixed-r0.5 +4.0 %, sample-burst +0.6 %.
- Violations: hard-dist40-r0.3 14 → 4; dist20-r0.5 stays 0 where aggressive backfill had 16.
- Official x1: 0.

**Before implementing, measure.** Run a dev trace with `HERMES_SLO_TRACE=1` and a deliberately small pool to confirm
the HOL break bites with HERMES's reorder in place. The cache-aware reorder moves resident followers ahead, so only
cold documents block each other.

### A4. Tail and prefix retention

**(a) Reuse-aware eviction.** The GPU block pool and host tier are LRU today. Score each idle book prefix by the
expected reprefill or reload cost × the probability its questions are still coming:
- Preble's M term (row 25) and InferCept's waste formula (row 28).
- The probability comes from runtime signals only: number of requests of that prefix seen so far, and time since the
  last one. Not from the workload definition (compliance row 20).
- Evict the lowest score first. CachedAttention's look-ahead eviction window (row 30) protects prefixes of requests
  already queued.

Effect: a late follower never pays a host reload (≈ 0.15 s per 100K at 22 GB/s) or a recompute (≈ 13 s per 110K) in
the tail.

**(b) Solo first step for a ready follower** when no other request is close to a deadline (latency mode, A2): the
follower's suffix is not co-batched with a long chunk.

**(c) Token-exact junction** (`qps_deepdive2/H_prefill_compute_cuts.md` item 4). It removes ≈ 544 recomputed tokens,
≈ 50-70 ms at 120K context, from every follower's TTFT, including the last request's.

**(d) Decode t0.** Measure the CPU time of a decode-only step on the A100. In the model it is 4 ms of a 15-18 ms step.
Main suspects:
- `schedule()` + `plan_step` + `edf_reorder` walking the waiting queue every step;
- the CPU embedding gather + H2D;
- the detokenizer.

Cheap cuts: skip `edf_reorder` and `ready_remainders` when the waiting set is unchanged; cache `expected_hit`.

**Effect.**
- Official sample: tail 0.57 → ~0.25 s puts QPS on the 0.1083 side of the rounding (F1).
- When a summary is the last arrival (`C-tail-summary-x1`, −2.9 % vs the arrival bound), t0 4 → 1 ms saves about
  2.7 s, i.e. +0.5 %.

These are the only QPS levers that exist at the official rate. They are small, but cost nothing in validity.

### A5. Retune for the real 280K pool (policy part) + cross-track memory flag

- **Cross-track (memory).** [model] +55K / +110K tokens give +5-7 % / +10-12 % QPS at saturation, and make
  hard-dist40-r0.3 valid (4 → 0 violations). Reclaiming the ~1.8 GiB between 21.2 GiB used and the 23 GiB target
  (≈ 110K FP8 tokens) is worth more than any remaining scheduling change at saturation.
- **K3 trigger.** K3 fires when a waiting request does not fit (`docs/design/hermes_v3_design.md` §8.3). At 280K that
  is almost every time a second long book arrives while a summary decodes. Re-run the accuracy gates (EXP-029/030
  style) with the pool at 280K: K3 will now compress far more summaries than the 453K-based evidence assumed. This is
  a validity risk on the accuracy side.
- **Pause or swap a decoding summary (DSP, tried in v3 §7 at 453K: ±3 %).** Re-evaluate at 280K with Andes'
  net-gain test (row 15): pause only if (TTFT gain of the waiting document) > (TPOT credit spent), using the exact
  mean-TPOT slack rule of `docs/design/hermes_v3_design.md` §7 ("only the tokens already produced count").

---

## 4. Three harder evaluation scenarios for the A100

All three run through `scripts/run_bench.sh` (evaluator-like container). Two single-run references are needed for each:
- **cold**: each request alone on a fresh server;
- **warm**: stock `docker/baseline_vllm` with the requests sent sequentially to one server, using
  `benchmarks/official/single_run.py`.

Report the worst TTFT and TPOT ratio under **both** references, the tail (last done − last send), and QPS to 5
decimals.

**H1. "Warm-reference follower stress" (validity under the stricter reading; tests A2, A4b, A4c).**
- Official generator shape (10 books, 6 requests each, `max_tokens` 1200 / 128) at 0.15 req/s.
- Arrivals re-timed so that each book's followers arrive 1-5 s **after** its summary's prefill completes. On the
  A100, predict prefill completion from book length.
- At the same time the next book (≥ 180K tokens) is in cold prefill. Its summary is placed 2-3 s before the previous
  book's followers.

Pass criterion: every follower whose book prefix was complete at its arrival has TTFT ≤ 10x the warm reference, and
the worst TPOT is ≤ 5x. [model] v1.0.4 passes the feasible set at ≤ 1.7x without in-flight lookahead; the A100 trace
decides whether the 2-step in-flight wait breaks it.

**H2. "Pool-pressure pairs" (`C-pool-pairs`: 12 books ≥ 180K, requests of two books interleaved, Poisson 0.15 and
0.25 req/s, short answers of 6 tokens; tests A3, A5, the K3 trigger and HOL).**
- [model, 280K]: QPS 0.117-0.119 against an arrival bound of 0.172 / 0.287. This is fully throughput- and
  memory-bound.
- Worst cold TTFT is 9.1-9.6x at 0.25 req/s, one step from invalid.
- With a 453K pool the same policy scores 0.135-0.142, so this scenario isolates the 280K pool effect.
- Also run it with K3 forced off, to separate the accuracy cost of pressure-K3 from the scheduling effect.

**H3. "Tail-heavy finite trace with tiny answers and injected stalls" (tests A1, A4).**
- Official sample arrivals, but the summary is the **last** request of each book (`C-tail-summary`), so the trace ends
  with a 1200-token summary decode. Run at x1 and x2.
- Blank questions trimmed to formats that elicit 2-5-token answers. Use real held-out books; the format is a property
  of the generator, not of the private set.
- Run with HERMES's own host-side events active: host-tier stores, K3 release under a reduced pool, `gc` not frozen.

Pass criterion: worst TPOT ≤ 5x on n ≤ 6 answers, and tail ≤ (summary tokens × solo decode step) + 0.5 s.

[model, 280K]: QPS 0.1052 (x1) / 0.2047 (x2) against arrival bounds of 0.1083 / 0.2166; the tail is ~16 s.
[model, harsh stalls]: worst TPOT 7-8x without A1.

---

## 5. Could not verify

- The organizers' single-run procedure: cold per request, warm sequential, or measured on our own image. F5 shows
  that the warm-sequential reading on stock vLLM is feasible for about 37/50 followers and infeasible for the rest,
  for every system. Their aggregation (per request vs mean) is also unpublished. The organizer Q&A should be asked
  explicitly.
- Real A100 step-time residuals and host-side stall frequency (A1). Real async in-flight depth and follower TTFT
  (A2). Real decode `t0` (A4d). All [model] numbers here use the project cost constants, the 280K pool from
  `a0c6928`, and a scratch extension that is not in the repo.
- Whether the HOL break actually bites with HERMES's cache-aware reorder and S3 holds in place (A3); dev trace first.
- No public code: Medha, SLOWeave, Beyond-Greedy, TetriInfer, DuetServe, SOLA, Andes, SLOs-Serve, Aladdin, FastServe,
  CachedAttention, Cascade (2608.06557), xInfer. semi-PD's public repo lacks its SLO controller. Llumnix main lacks
  the paper's priority headroom.
- Venues taken from secondary sources: QLM (SoCC'24), Splitwise arXiv id, LoongServe hardware. The Hydragen and
  SGLang headline numbers were not re-checked.
- When vLLM removed cascade attention (local tree is a shallow clone; v0.11.0 still had it, FlashAttention backend
  only).

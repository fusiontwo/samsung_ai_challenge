# D. Throughput scheduling under saturation (one GPU, long prefix-sharing prompts, per-request 10x SLOs)

Cluster D of the QPS deep dive (2026-12-05). This covers 4 works at implementation level: Sarathi-Serve (+ Medha), the
SGLang scheduler, the vLLM v0.34 scheduler, and size-based ordering (LTR / SRPT / SPF with aging). It then gives
quantitative answers to questions (a) to (d) for the sample workload replayed as a burst and at 3-6x its rate.

**Evidence labels.**
- **VERIFIED**: read in code (path:line given) or in the paper text.
- **UNVERIFIED**: not read in a primary source.
- **[EST]**: my estimate, with its formula.
- **[model]**: output of a discrete-step simulator with the project's analytic A100 constants. This is not a
  measurement, and no A100 number exists.

All numbers labelled [model] come from `dsim.py`, a scratch extension of `benchmarks/sim/a100_sim.py` (same `Cost`
class and constants). It lives in `/tmp/claude-1000/s/294420420801/scratchpad/dsim/dsim.py`, which is not in the
repo. It adds four things to the project simulator:
1. Burst arrivals.
2. A KV pool of 474K FP8 tokens (the "2 documents + 262K context" budget).
3. vLLM align-mode chunk alignment to 1088-token blocks.
4. Document-ordering and admission policies.

Sources read:
- vLLM v0.34.0 installed source: `/tmp/.../scratchpad/src/vllm` (paths below are relative to that `vllm/` package).
- `microsoft/sarathi-serve` @ `bf7ddaf` (2026-11-17).
- `sgl-project/sglang` @ `1f4259aa` (2026-12-04).
- `hao-ai-lab/vllm-ltr` @ `13bbf6f` (2024-10-31).
- arXiv 2403.02310 (Sarathi-Serve), 2409.17264v5 (Medha), 2408.15792 (LTR).
- LMSYS SGLang v0.4 blog.
- The official client `third_party/official_challenge/2627/client/bench.py`.

---

## 0. Answers in one page

**Metric definitions (VERIFIED, `bench.py`):**
- TTFT is `first_token − sent`. `sent = perf_counter()` is taken just before the POST (line 50). `first_token` is the
  arrival of the first **non-empty text** chunk of the stream (lines 64-65).
- TPOT is `(done − first_token)/(output_tokens − 1)`, where `done` is taken after the stream closes (lines 69, 108-109).
- In a burst every request is "sent" at t≈0. Its TTFT is therefore its absolute completion-of-prefill time, which
  includes all queueing.

**(a) Document order in a burst [model].**
- Makespan barely depends on order (±2 %): total prefill work is fixed, and order only acts through KV packing and
  the decode tail.
- TTFT depends on order completely:

| order (burst, all 60 at t=0) | max TTFT / cold single-run TTFT | who is hurt |
|---|---|---|
| FCFS (sample order) | **22-23x** (invalid) | the shortest document (book 134, 71K tokens, cold single TTFT 7.4 s) is 9th in the order and gets its first token at ~163 s |
| LPT | **26-28x** (invalid) | short documents |
| **SPT = EDF** (deadline = arrival + 10x cold single) | **6.5-6.7x** (valid) | followers of mid-size book 147 (120K): TTFT ~100 s vs cold single ~15 s |

- With equal release times, EDF on these deadlines *is* SPT, and preemptive EDF minimises the maximum lateness
  (Jackson/Horn). No order can do better on the 10x bound.
- The bound becomes infeasible for any order at about **1.5x the sample's burst size** (90 requests: 9.5x; 120
  requests: 13.4x even under EDF).
- **Under the "warm" single-run reading (follower TTFT ≈ 0.1-0.3 s), every follower in a burst violates for every
  system.** Their documents need ≥7 s of prefill before any follower can start.
- **Important finding:** v1.0.2 as implemented admits cold documents in FCFS order. Section 3 explains why. In a
  burst it would hit the 22x row. The project simulator does not show this, because it admits all documents at once
  without a KV limit.

**(b) Co-scheduling chunks of different documents: no throughput gain.**
- Attention FLOPs per document are `Σ n·(s + n/2) = L²/2` regardless of how the chunks are interleaved. Linear FLOPs
  depend only on total tokens.
- The only real gain is GPU occupancy of the GDN state-recurrence kernel. Its grid is `(V/BV, N·H)`, i.e. 64-128 CTAs
  for one sequence on 108 SMs (VERIFIED, below). That is worth ≤1 % of makespan [EST].
- It costs memory: two partially resident documents. In the KV-limited model, two cold documents in flight lose 1-4 %
  against one [model].
- It also costs TTFT: processor sharing instead of SRPT.
- Keep **one cold document in partial prefill**. Fill only the leftover budget with tiny "ready" follower suffixes.

**(c) GPU idle per step from CPU scheduling at 8K chunks: ~0 with async scheduling (which is on), 0.7-2.5 % without
[EST].**
- An 8K step is ~1.2-1.8 s on the A100 model.
- CPU work per step [EST] ≈ 10-30 ms: `schedule()` + HERMES `plan_step` + `prepare_inputs` + eager kernel launches.
- vLLM v0.34 async scheduling keeps 2 batches in flight and schedules step N+1 while step N runs (VERIFIED). The
  model runner's step path avoids GPU→CPU syncs (VERIFIED).
- Per-step overhead matters at the **small, TPOT-constrained steps (60-150 ms)**, not at 8K. There, exposed
  overhead `t0` is what costs throughput (next point).

**(d) The SLO controller's −2 to −3.5 % QPS is almost entirely the simulator's `t0_prefill = 8 ms` per-step charge.
It is recoverable [model].**
- The controller runs ~2.5x more steps (1056 → 2400-2700 in the project simulator).
- Re-running the project's own simulator with exposed per-step overhead `t0`:

| t0 | ×4 HERMES vs stock | ×6 HERMES vs stock |
|---|---|---|
| 8 ms | −3.4 % | −2.6 % |
| 4 ms | −0.7 % | +0.3 % |
| 2 ms | **+1.7 %** | **+2.0 %** |

- So **~100 % of the loss is recoverable if exposed per-step overhead is ≤3-4 ms**, and it turns into a gain below
  that.
- Beyond that, the KV-limited model shows a bigger lever. Decode-only "memory stalls" take **15-17 % of the burst
  makespan**: summaries hold document KV while the next document cannot be admitted. Incremental admission with
  pause-not-preempt, with one cold document in flight, recovers +2.4 to +6.6 % QPS [model].

---

## 1. Workload facts and the model used for every [EST]

Cost model (project constants, `a100_sim.py:26-55`):
- Per prefill token at position p: linear `2·6.92e9/(0.7·312e12)` = 63.4 µs, plus attention `131072·p/(0.5·312e12)`
  = 0.84 ns·p (84 µs at 100K), plus GDN 10 µs.
- Per step: `t0` (8 ms if the step carries prefill, 4 ms if decode-only), a weight-read floor of 12.2 ms (binds below
  ~193 tokens per step), and decode KV reads of 1.26 ms per 100K context per decoding request.
- Batch-1 decode at 100K = 17.5 ms. So κ=4.5 gives τ = 79 ms per summary token.

Chunk efficiency vs the ideal per-token cost [model]:
- Rows are context positions. Each cell is step time / efficiency, with 2 decoders riding along.
- GEMM efficiency loss at small M and tile quantization are **not** modelled. Real small chunks are worse.

| ctx \ chunk | 256 | 512 | 1088 | 2048 | 7616 |
|---|---|---|---|---|---|
| 20K, t0=8 ms | 32 ms / 72 % | 55 / 84 % | 107 / 91 % | 195 / 95 % | 720 / 95 % |
| 100K, t0=8 ms | 51 / 79 % | 91 / 88 % | 183 / 94 % | 335 / 96 % | 1234 / 97 % |
| 100K, t0=2 ms | 45 / 89 % | 85 / 94 % | 177 / 97 % | 329 / 98 % | 1228 / 98 % |

Because attention is compute-bound per token at long context, **chunked prefill is nearly free at 100K+ if the fixed
per-step cost is small**. This is the opposite of Sarathi's short-prompt regime (§2).

Burst lower bound [model]:
- Prefill-only time with 7616-token chunks is 164.8 s (163.1 s at t0=0).
- The decode tail of the last summary is ~900 × 17.5 ms ≈ 15.7 s.
- Lower bound ≈ 180 s, i.e. **QPS ≈ 0.33**.

---

## 2. Sarathi-Serve (OSDI'24) and its 2025 follow-up Medha

**(1) Bibliography.**
- Agrawal et al., "Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve", OSDI 2024.
  arXiv 2403.02310 (HTML read). Code: github.com/microsoft/sarathi-serve @ `bf7ddaf` (read).
- Follow-up: Agrawal et al., "No Request Left Behind: Tackling Heterogeneity in Long-Context LLM Inference with Medha",
  arXiv 2409.17264 **v5, 26 Nov 2025** (HTML read). Built on Sarathi-Serve; the paper gives no public repo link.

**(2) Mechanism.**
- *Stall-free batching* (§4.2, Alg. 3, VERIFIED). Each iteration packs:
  1. all running decodes, then
  2. the continuing partial prefill chunks, then
  3. new prefills,
  all under a fixed token budget.
- Decodes never wait for a whole prefill. The budget is the largest batch size whose iteration time stays within the
  TBT SLO, found by one-time profiling (or the Vidur simulator) (§4.3, VERIFIED).
- *Chunk size vs throughput* (§5.4.1, Fig. 14, VERIFIED). On Yi-34B TP-2 A100:
  - chunk 512 costs "at most" ~25 % prefill overhead;
  - budget 2048 is "almost negligible".
  - The KV of earlier chunks is re-read once per later chunk (extra HBM reads, same compute), but prefill attention
    stays compute-bound even at small chunks.
- *Tile quantization* (§4.3, VERIFIED): "using chunk size of 257 can increase prefill time by 32 % compared to that
  with chunk size 256". Chunks should be tile multiples.
- *Medha (2025)*:
  - Adaptive chunking: start a prefill with large chunks and shrink them as attention grows. The chunk is found by
    binary search for the largest chunk whose predicted iteration time fits `t_target − t_decode`, with a Vidur
    runtime predictor (<5 % error).
  - LARS scheduler: relative slack `ρ_i = s_i / w_i_total` with `s_i = a_i + d_i − t − w_i(t)`. ρ is clamped to
    [0, 0.4]; a long prefill yields (1 − ρ) of the budget; at most one long prefill runs per batch.
  - Small-chunk cost at 1M context: 32-token chunks cost ~11 % vs 2048; "~40 tokens can saturate attention compute".
  - All of the above VERIFIED from v5 text.

**(3) Implementation (VERIFIED).**
- `sarathi/core/scheduler/sarathi_scheduler.py`:
  - `_schedule` (98-246):
    1. Phase 1 appends one decode token per running decode and counts it against the budget (126-160).
    2. Running prefills take `min(remaining, chunk_size − num_batched_tokens)` (165-187, via `_get_seq_next_num_prefill_tokens` 74-96).
    3. Waiting requests are admitted FCFS while the block manager can allocate their **whole** prompt (`can_allocate`, 196-235).
  - The optional `enable_dynamic_chunking_schedule` (54-69, 79-90) is a *static* staircase: linspace(high→low) chunk
    sizes by processed-prompt stage, rounded to 32. It is a position-dependent chunk, not SLO feedback.
- `sarathi/config/config.py:245-271`: `chunk_size` default 512; the budget equals the chunk size.
- The policy (`sarathi/core/policy.py:15`) is a priority sort, FCFS by default.
- No hybrid/SSM support, no prefix caching in the scheduler.

**(4) Fit for us.**
- It is a scheduler, so the hardware questions do not apply. It was evaluated on A100.
- vLLM v0.34 already implements stall-free batching: running decodes and partial prefills share
  `max_num_batched_tokens` (`v1/core/sched/scheduler.py:809-1020`).
- HERMES S6 is a Medha-style adaptive-chunk binary search with an online cost model. It is per-request mean-TPOT
  credit-based rather than per-token TBT.
- With hybrid GDN in align mode, chunk ends are floored to 1088-token blocks (`scheduler.py:563-679`, specifically
  634-636). So "tile multiple" interacts with "block multiple" (§6d).

**(5) Results and what they do not show.** Reported results (VERIFIED):
- Mistral-7B on 1×A100: 2.6x serving capacity vs vLLM.
- Yi-34B on 2×A100: up to 3.7x.
- Falcon-180B with PP: up to 5.6x.

What the papers do not show:
- Sarathi's datasets have median prompts of 1.7K/7K tokens. There are no 100K-200K prompts, no hybrid models, and no
  prefix sharing.
- Medha has no single-GPU results (16 A100 / up to 128 H100).

**(6) Accuracy.** Exact scheduling, so outputs are unchanged up to batch-composition numerics.

**(7) Compliance.** Allowed (chunked prefill and scheduling are explicitly allowed).

**(8) Effect on us [EST/model].**
- Sarathi's 25 % small-chunk overhead does **not** transfer to our regime. At 100K context attention is ~57 % of
  per-token cost, so a 512-token chunk is 88-94 % efficient (table §1) and the per-step fixed cost dominates the loss.
- The transferable pieces are:
  1. tile-aligned chunk sizes (§6d);
  2. Medha's "one long prefill per batch" (matches the (b) answer);
  3. LARS-style relative slack. This is equivalent to our EDF with `d = a + 10·S` (§5).

**(9) Integration cost.** Already integrated (S6). The remaining deltas are R2/R4 in §7.

---

## 3. vLLM v0.34 scheduler (the code we ship)

**(1) Bibliography.** vLLM v0.34.0 installed source, read at the paths below (relative to the `vllm/` package).

**(2) and (3) Mechanism and implementation (VERIFIED unless marked).**

*`Scheduler.schedule()` (`v1/core/sched/scheduler.py:716`).* There is no prefill/decode phase. Each request gets
`num_tokens_with_spec − num_computed_tokens` tokens up to the budget `max_num_scheduled_tokens` (735).
- **RUNNING loop** (809-1020):
  - Requests are taken in `self.running` order.
  - `long_prefill_token_threshold` caps a single prefill only if `num_eligible_reqs > 1` (770-785, 860-861).
  - Mamba alignment is applied (876-879, `_mamba_block_aligned_split` 563-679).
  - If `num_new_tokens == 0` the loop skips the request (907).
  - `allocate_slots` failure **preempts `self.running[-1]`** under FCFS (930-1000, 954).
- **WAITING loop** (1065-1540):
  - `_reorder_waiting_by_cached_prefix()` (1068, defined 2790-2828) sorts a window by `get_num_cached_tokens`.
    The order is deepest cached prefix first, ties by queue position.
  - Admission stops at the first request whose aligned chunk is 0: `if num_new_tokens == 0: break` (1400-1408).

*Align mode.* A non-final chunk end is floored to a multiple of `block_size` = 1088 (FP8) whenever
`aligned_end > start or block_size <= max_prefill_tokens` (634-636). A chunk starting mid-block stops at the next
boundary. Consequences:
1. With budget 8192 the real chunk is **7616** (7×1088). The trace `results/dev-rtx5080/exp008c-trace/seed22/server.log`
   shows `n_pf=7616` (VERIFIED, dev).
2. The leftover 576 tokens cannot admit another cold document (it aligns to 0, then the loop breaks at 1407). So
   **while one long prefill runs, no second cold document is admitted**. A new document is admitted only in the step
   where the running one's last chunk leaves ≥1088 tokens. Cold documents are therefore served **one at a time, in
   waiting-queue order**.
3. Cold documents all have 0 cached tokens: the shared 42-token system prefix is below one block. So
   `_reorder_waiting_by_cached_prefix` leaves them in FCFS order.
4. HERMES S6 sorts only `sched.running` prefills by remaining tokens (`src/hermes/scheduler/slo_controller.py:241`).
   It never reorders cold *waiting* documents; there is no EDF in `src/` (grep). The EDF sort exists only in the
   simulator (`benchmarks/sim/a100_sim.py:170`).
   - **Net: v1.0.2 orders documents FCFS in a burst.**
5. When the S6 allowance A is below 1088 at an aligned start, `max_prefill_tokens` (= the budget S6 sets) is
   < 1088, so the chunk is A. The next chunk starts mid-block and is clipped to 1088 − A. Chunks therefore alternate
   A, 1088 − A, averaging ~544 tokens per step for A in [544, 1088). For A in [1088, 2176) the chunk is always 1088.
   Unused allowance is banked as TPOT credit, so the loss is only extra steps (× t0) [EST]. The model says
   −0.5 to −0.8 % QPS from alignment [model].

*Async scheduling and the per-step overlap.*
- `async_scheduling` defaults to on when the executor supports it (`config/vllm.py:1610-1637`). The uniproc executor
  supports it (`v1/executor/uniproc_executor.py:157`). This gives `max_concurrent_batches = 2`
  (`config/vllm.py:560-566`).
- `EngineCore.step_with_batch_queue` (`v1/engine/core.py:758-875`):
  1. Schedule and launch step N+1 (non-blocking `execute_model`/`sample_tokens`).
  2. Only then block on step N's result and call `update_from_output`.
- `AsyncScheduler._update_after_schedule` (`v1/core/sched/async_scheduler.py:18-45`) adds output placeholders, so
  N+1 can be scheduled before N's tokens are known.
- The GPU model runner's step path (`v1/worker/gpu/model_runner.py`) has no `.item()`/`.tolist()`/`synchronize()`
  outside dummy runs and shutdown (1101, 2470).
- The GDN metadata builder precomputes chunk indices on CPU "to avoid GPU→CPU sync" (`v1/attention/backends/gdn_attn.py:309-311`).
- **Result:** the GPU idles between steps only if a step's CPU work exceeds the previous step's GPU time, or where
  kernel launches outrun short kernels.

*Where CPU cost arises per step (prefill-heavy, 60 requests).* All costs [EST]; mechanisms VERIFIED.

| component | code | cost driver | [EST] per step |
|---|---|---|---|
| cache-aware reorder | `scheduler.py:2790-2828` → `kv_cache_manager.py:255-275` → `coordinator.find_longest_cache_hit` | up to 64 waiting × (prompt/1088 ≈ 70-190 hash blocks) × 2 groups (attention, mamba) | 1-5 ms |
| HERMES `plan_step` | `slo_controller.py:235-311` | TTFT-pressure projection over prefilling + 64 waiting (closed-form `prefill_time` 99-105, plus `expected_hit` prefix probe) | 1-3 ms |
| `update_from_output` | `scheduler.py:2301` | per scheduled request | <1 ms |
| `prepare_inputs` + attention plan | `gpu/model_runner.py:1458`; FlashInfer plan; GDN metadata | 8K positions and slot mapping, block tables up to 190 blocks/request | 1-3 ms |
| eager kernel launches | piecewise CUDA graphs only up to `max_cudagraph_capture_size = min(2·max_num_seqs, 512)` = **128** with our `max_num_seqs=64` (`config/vllm.py:2398-2407`) | 32 layers × ~15-30 launches; GDN Triton kernels ~20-40 µs launch each; GDN core and attention are graph-splitting ops (`config/compilation.py:928-940`) | 3-20 ms (mostly overlapped with long GPU kernels) |

- At an 8K step (GPU 1.2-1.8 s), 10-30 ms of CPU is fully hidden with async scheduling, and 0.7-2.5 % exposed without
  it.
- At an S6-constrained step (GPU 60-150 ms) the same CPU work is still smaller than GPU time, so it is mostly hidden.
- The residual exposed part is **launch-bound GDN segments**. At ~500-token chunks, each of ~240 GDN kernels runs
  ~20 µs, comparable to its CPU launch time. Estimated exposure is 1-4 ms per small step [EST].
- That residual is the real meaning of `t0` in §0(d), and it is measurable on the dev box (§7, R2).

*Hybrid allocator.*
- Attention KV and GDN state share one page-unified pool. The block is 1088 tokens for FP8 (`docs/model_analysis.md:26`).
  `hash_block_size = gcd(prefix-cacheable group block sizes)` (`v1/core/kv_cache_utils.py:880-887`). The hash is
  sha256 (`config/cache.py:269`).
- Each *running* request also holds GDN state (~49 MiB ≈ 3.1K FP8 KV tokens). This is one more reason S3 (keep
  followers waiting) matters.

*What limits batching several documents' prefill in one step.* Only the first two are binding:
1. Alignment break (1407).
2. KV capacity: `allocate_slots` failure → preemption of `running[-1]` (954).
3. `long_prefill_token_threshold` (off by default).
4. `max_num_seqs`.

**(4) SM80, hybrid, prefix caching.** All of the above is the code path we already run (FP8 KV on FlashInfer, align
mode, chunked prefill).

**(5) and (6)** Not a paper, so no reported results and no accuracy claims. Exact scheduling.

**(7) Compliance.** Allowed.

**(8) Effect.** See §6 and §7.

**(9) Integration cost.** HERMES hooks `Scheduler.schedule` / `update_from_output` by monkeypatch
(`slo_controller.py:314-400`). All recommendations below fit that hook.

---

## 4. SGLang scheduler (current main @ 1f4259aa)

**(1) Bibliography.**
- github.com/sgl-project/sglang @ `1f4259aa51da` (2026-12-04): `python/sglang/srt/managers/{scheduler.py,
  schedule_policy.py, shortest_prefill_load.py, overlap_utils.py}`, `mem_cache/{unified_radix_cache.py,
  mamba_checkpoint_pool.py}`, `docs/cookbook/autoregressive/Qwen/Qwen3.5.mdx`.
- LMSYS blog "SGLang v0.4" (2024-12-04) for the overlap scheduler numbers.

**(2) and (3) Mechanism and implementation (VERIFIED).**

*Policies* (`schedule_policy.py:192-209`; flag `--schedule-policy`, `arg_groups/fields/schedule.py:108-125`, default
`fcfs`). Choices: `lpm`, `dfs-weight`, `hrrn`, `shortest-prefill-first`, `uniboost`, `fcfs`, `lof`, `random`,
`priority`, `routing-key`.
- **LPM** (`_sort_by_longest_prefix` 821-831) sorts by matched prefix length. It falls back to FCFS when the queue has
  more than `WAITING_QUEUE_PREFIX_MATCH_MAX = 128` requests (`_determine_active_policy` 547-557), unless the bounded
  window of 64 is active (185, 283-360).
- **In-batch prefix dedupe** (`_compute_prefix_matches` 595-646). Among waiting requests with ≤32 cached tokens
  (`IN_BATCH_PREFIX_CACHING_CHECK_THRESHOLD`, 122), a request whose first 32 tokens match an earlier waiting request
  is *temporarily deprioritized*. Only one member of a shared-prefix group runs, which is the same idea as our S3.
  - Caveat for us: the key is only the first 32 tokens. All our books share a 42-token system prefix, so at a cold
    start every other cold document is deprioritized behind the first. The effect is to serialize cold documents
    (harmless for SRPT).
- **Shortest-prefill-first** (SRPT on exactly known work):
  - work = `len(input) + len(output) − max(matched prefix, staged storage prefix)` (`_shortest_prefill_work` 676-681).
  - rank = `work − aging_factor · waited_prefill_tokens` (`_prefill_rank` 683-690). `--shortest-prefill-aging-factor`
    defaults to 0 (`schedule.py:126-129`).
  - `shortest_prefill_chunk_limit` (780-819) caps the *continuing* chunk so waiting requests that rank ahead fit in
    the same pass. This is the same as our S5 reservation.
  - Load scaling (`shortest_prefill_load.py`): `class_boundary = C·2^(−max(0, B − decay_start)/halving)`. Requests
    above the boundary go FCFS, so under backlog the order tends to FCFS.
- **HRRN** (840-874): ratio = waited_tokens / uncached.
- **UniBoost** (947-995): `Φ = arrival + ln(1 − e^(−γ·α·work))/γ`. The boost vanishes for long work, so long
  requests keep their FCFS place. γ-Ada adapts γ to the p99/p95 ratio (`uniboost_gamma_ada.py`). No paper is
  referenced in the code.

*Chunked prefill.*
- One `chunked_req` at a time (`scheduler.py:4622-4624`; `PrefillAdder.chunked_req_waits` "only one is tracked",
  `schedule_policy.py:1182-1184`).
- New requests fill the leftover budget (`PrefillAdder`, 1110ff).
- `--enable-mixed-chunk` mixes decodes into prefill batches (`scheduler.py:1551-1552`).
- The dynamic chunk sizer fits a quadratic latency model `f(l) = a·l² + b·l + c` and picks the chunk that hits a target
  latency. It is **enabled only for pipeline parallelism > 1** (`scheduler.py:1555-1573`,
  `scheduler_components/dynamic_chunk_sizer.py:38-125`).
- Mamba chunk-cut grid: `mamba_prefill_chunk_grid` (`schedule_policy.py:1051-1078`).

*Overlap ("zero-overhead") scheduler* (`event_loop_overlap`, `scheduler.py:2388-2448`):
1. Launch batch N+1 (`run_batch`).
2. Then process batch N's results (`pop_and_process`).
3. Cross-iteration values (next input tokens, seq lens) flow through `FutureMap` on GPU (`overlap_utils.py:313ff`).
4. After a prefill, `SGLANG_DISABLE_OVERLAP_AFTER_PREFILL` processes the result early "for its TTFT"
   (`should_process_last_batch_early`, 2456).

Blog: 1.1x throughput vs v0.3 and 1.3x vs other baselines (Llama-3.2-3B, hardware not stated). The Nsight profile shows
no GPU idle over 5 decode batches with the Triton backend. The blog does not quantify the hidden overhead.

*Hybrid GDN (Qwen3.5).*
- `--mamba-radix-cache-strategy no_buffer` is the default and **runs with no overlap scheduler**.
- `extra_buffer` enables overlap and branching-point caching. It needs `--page-size 64` (FLA chunk 64) and the FLA
  backend (NVIDIA only).
- Sources: `Qwen3.5.mdx:133-135`. State slots per running request: 5 for `extra_buffer`, 3 for `no_buffer`
  (`RadixArk/DaisyRose-27B.mdx:88-91`).
- Cached GDN states live in `MambaCheckpointPool` **int8-compressed** (`mamba_checkpoint_pool.py` header). That is a
  lossy state quantization, GRAY for us (it touches state, not weights or KV; it needs an accuracy check).
- `UnifiedRadixCache` (`unified_radix_cache.py:234ff`) manages FULL/MAMBA components with separate eviction.

**(4) Runs on SM80 / head_dim 256 / FP8 KV?**
- FLA Triton GDN kernels run on SM80 (UNVERIFIED for SGLang specifically). FlashInfer supports head_dim 256 prefill.
- `extra_buffer`'s 5 × ~49 MiB states per running request ≈ 245 MiB each. Under our 24 GiB cap that is expensive:
  10 running requests ≈ 2.4 GiB ≈ 150K FP8 KV tokens [EST].
- Whether SPF/UniBoost compose with the hybrid radix cache end to end: UNVERIFIED. Both only need
  `num_matched_prefix_tokens`.

**(5) Results.**
- Overlap: see above.
- SPF/HRRN/UniBoost: no published numbers found (code only).
- What is not shown: anything at 100K-200K prompts with 24 GiB.

**(6) Accuracy.** Exact, except the int8 cached-state option.

**(7) Compliance.** Allowed. The int8 GDN checkpoint store is GRAY; it would need its own accuracy evidence.

**(8) Effect on us.** As ideas they map onto HERMES:
- SPF + aging is our EDF admission (§5).
- `chunk_limit` is S5.
- In-batch dedupe is S3.
- Overlap is vLLM async scheduling.

Switching engines buys no throughput by itself [EST]. Under our memory cap the hybrid overlap scheduler costs state
memory.

**(9) Integration cost.** Porting the SPF+aging rank into our hook: ~0.5 day (part of R1). Switching to SGLang:
weeks; not recommended now.

---

## 5. Size-based ordering: LTR (NeurIPS'24) and SRPT/SPF with starvation control

**(1) Bibliography.**
- Fu et al., "Efficient LLM Scheduling by Learning to Rank", NeurIPS 2024. arXiv 2408.15792 (HTML read).
  Code: github.com/hao-ai-lab/vllm-ltr @ `13bbf6f` (read).
- The 2025-26 SRPT-with-known-size code read here is SGLang's `shortest-prefill-first` + aging and UniBoost (§4).
- Nexus (SPF) is summarised in `docs/research/sota_2025/A_slo_scheduling.md` and not repeated.

**(2) Mechanism.**
- LTR trains an OPT-125M-class predictor to *rank* requests by **output** length, then schedules
  shortest-predicted-first, preemptively, at each iteration.
- Starvation control: a request not scheduled for `StarvationThreshold` steps is promoted to top priority for
  `PriorityQuantum` steps, then demoted (Alg. 1).
- The paper explicitly does **not** schedule on prompt length. Appendix G: prefill is 5-8 % of generation time on its
  datasets. Adding profiled prefill time is left to future work (VERIFIED).
- For us the size that matters is the **remaining prefill** `prompt − cached prefix`. The scheduler knows it exactly
  (block hashes), so no learning is needed.

**(3) Implementation (VERIFIED).**
- `vllm/core/scheduler.py`: schedule-type string parsing of `starvN-periodM` (268-275).
- `_get_opt_ordered_requests` (967-993): sort waiting+running+swapped by `(pri, −score)`; promote `r.idle >= starv` to
  `pri=−1` with `runs=period`.
- Idle and run counters are updated after each step (1355-1365).
- An MLFQ baseline has a *time*-based variant (`mlfq_scheduler.py:395-420`, threshold 3 s, period 100 iterations).
- Units are **scheduling steps**, which is a poor proxy for our wall-clock 10x bound, because our steps range from
  17 ms to 1.8 s.

**(4) Fit.** Old vLLM v0.5 V0 architecture: not portable code, only the idea.

**(5) Results (VERIFIED).**
- 8×A100-40GB DGX; Llama-3-8B (1 GPU) and 70B (TP8); ShareGPT and LMSYS.
- Chatbot p90 latency 2.8x lower; synthetic data generation 6.5x higher throughput.
- Burst of 2K requests on Llama-3-8B: p90 1.60 → 0.67 s/token (ShareGPT), 4.86 → 0.52 (LMSYS).
- Starvation control cuts the mean max-waiting-time by up to 3.4x, at <10 % (and in all cases <30 %) latency overhead.
- Not shown: long prompts, prefix sharing, per-request SLO bounds.

**(6) Accuracy.** Exact.

**(7) Compliance.** Allowed. A learned predictor of *output* length would be an auxiliary model, but it is not a
draft or proxy of the LLM. Avoid it anyway (it is unneeded and GRAY-ish).

**(8) What matters for us: starvation control vs the 10x TTFT bound [EST].**
- The objective is "every request i finishes prefill by `d_i = a_i + 10·S_i`", where S_i is its single-run TTFT.
  **Preemptive EDF on d_i is the optimal feasibility policy** on one machine (Horn 1974: it minimises maximum
  lateness).
- With equal releases (a burst), d_i ∝ S_i, so EDF ≡ SPT.
- S_i is computable from the prompt length with the online step model (`slo_controller.py:99-105` already has a
  closed-form `prefill_time`).
- Use a safety target κ_T ≈ 6 instead of 10. HERMES already uses `TTFT_TARGET=6.0` for κ pressure.
- *Mapping SGLang's token aging onto the bound.* With rank = `W − α·waited_tokens`:
  - A request of uncached work W can be overtaken only until `α·waited ≥ W`. Its wait is therefore at most `W/α`
    processed tokens ≈ `(1/α)·S` (using prefill rate ≈ single-run rate for long documents).
  - TTFT ≤ 10·S therefore needs `1/α + 1 ≤ 10`, i.e. **α ≥ 0.11**. For a 6x target, α ≥ 0.2.
  - Because S includes quadratic attention, token-aging is conservative for long documents.
- *Who gets hurt by SRPT* without aging:
  - In a finite burst, nobody: the long documents' bounds are long too.
  - Under sustained arrivals of short documents above capacity, a 209K document can starve. EDF prevents this by
    construction.

**(9) Integration cost.** ~40-60 LOC in the HERMES schedule hook (R1). Reorder `sched.waiting` cold requests by
EDF before `orig_schedule`. vLLM's cached-prefix reorder keeps our order for ties (sort key `(-cached, position)`,
`scheduler.py:2817`), so cold documents (0 cached) stay in EDF order.

---

## 6. Quantitative answers to (a) to (d)

Setup [model]:
- Sample workload; 10 books × 6 requests; summary 900 output tokens and questions 22 (project defaults).
- A pessimistic variant uses summaries of 1200 tokens and a 1.5x FP8-attention penalty.
- KV pool 474K tokens. Host tier at 20 GB/s for revisits. TTFT ratio against the **cold** single run (project
  convention).
- S6 is modelled with κ = 4.5, safety 0.85 and the per-request mean-TPOT credit.

### (a) Order: burst and 3-6x rate

| scenario | policy | QPS | max TTFT/cold | max TPOT/single | valid (cold reading) |
|---|---|---|---|---|---|
| burst | stock v0.34 (FCFS documents) | 0.2701 | 23.3 | 61.5 | no |
| burst | S6 as implemented (FCFS documents) | 0.2688 | 22.0 | 4.5 | **no** |
| burst | S6 + EDF/SPT documents | 0.2641 | 6.7 | 4.2 | yes |
| burst | S6 + EDF + t0 2 ms | 0.2712 | 6.5 | 4.2 | yes |
| burst | S6 + EDF + t0 2 ms + pause-not-preempt (1 cold document) | **0.2801** | 6.4 | 4.2 | yes |
| ×3 | S6 as implemented | 0.2635 | 6.2 | 4.5 | yes |
| ×3 | S6 + EDF + t0 2 ms + pause (1 cold) | **0.2789** | 5.7 | ~4.3 | yes |
| ×6 | S6 as implemented | 0.2679 | **11.9** | 4.5 | **no** |
| ×6 | S6 + EDF/SPT | 0.2608 | 6.0 | 4.2 | yes |
| ×6 | S6 + EDF + t0 2 ms + pause (1 cold) | **0.2845** | 5.5 | ~4.4 | yes |
| burst, pessimistic | S6 + EDF | 0.2116 | 6.7 | 4.2 | yes |
| burst, pessimistic | S6 + EDF + t0 2 ms + pause (1 cold) | **0.2224** | 6.4 | ~4.2 | yes |

- Makespan across valid orders varies ≤2 %. LPT is up to 4 % worse in some cases because of KV packing.
- Every order loses ~15 s to the final summary's decode tail. That tail can only be shortened by the last summaries
  decoding together.
- **The private-load feasibility edge (burst size) is ~1.5x the sample under EDF [model]:** 90 requests reach 9.5x,
  120 requests 13.4x. Beyond that no order can be valid; only more throughput helps.
- *Note on the absolute level.* With the KV limit modelled, saturated QPS is 0.26-0.28. The project simulator gives
  0.29, because it has no memory constraint: unlimited-KV runs of `dsim` reproduce 0.30-0.31. The brief's "~0.29"
  is probably 5-10 % optimistic [model].

### (b) Co-scheduling documents [EST/model]
- FLOPs are invariant to interleaving (attention `Σ n(s + n/2) = L²/2` per document). With 7616-token chunks the
  partially filled step at each document's end is negligible.
- GDN `chunk_gated_delta_rule_fwd_h` launches `grid = (cdiv(V, BV), N·H)` (VERIFIED,
  `third_party/flash_linear_attention/ops/chunk_delta_h.py:320-321`). With BV ∈ {32, 64} (autotuned, 34-40), that is
  64-128 CTAs for a single sequence on 108 SMs. Each CTA loops sequentially over NT = chunk/64 sub-chunks (142).
  - A second sequence doubles the CTAs. If this kernel is ~⅓ of GDN time (UNVERIFIED) and gains ~1.5x, GDN (≈7 % of
    makespan) improves ~1 %.
- Memory [model]:
  - With incremental allocation, 2 cold documents in flight vs 1: −1 to −4 % QPS (×3: 0.2622 vs 0.2789; ×6:
    0.2739 vs 0.2845).
  - With full-ISL reservation it is ±1 %.
- **Recommendation:** one cold document in partial prefill. Fill leftover budget only with "ready" follower suffixes
  (S5) and decodes.

### (c) CPU-induced GPU idle at 8K chunks [EST]
- ≈0 % with async scheduling. ~0.7-2.5 % without it (10-30 ms CPU per 1.2-1.8 s step). Breakdown in §3.
- At S6's small steps (60-150 ms), exposed overhead of 1-4 ms per step (launch-bound GDN segments) costs 1-6 % of the
  constrained periods. This is the quantity (d) depends on.
- Not yet measured anywhere. It is measurable on the dev GPU: CPU-side costs carry over, but the GPU-side kernel
  durations differ.

### (d) Recovering the S6 throughput loss
- The project simulator's loss is `extra_steps × t0_prefill`:
  - 1056 → 2400-2700 steps;
  - ×4: −3.44 % at 8 ms, −0.71 % at 4 ms, **+1.67 %** at 2 ms, +3.56 % at 0;
  - ×6: −2.55 %, +0.26 %, **+1.98 %**, +3.69 %.
- S6 overtakes stock once t0 < ~4 ms, because short steps let summaries finish during prefill instead of in a tail.
- **Recoverable fraction ≈ 100 %**, conditional on the real exposed per-step overhead being ≤3-4 ms.
- Levers, in order of expected value:
  1. Verify async scheduling is on, and measure t0 (R2).
  2. CUDA graphs for small mixed steps: raise `max_cudagraph_capture_size` from the derived 128 to 512-1024, and
     quantize S6 chunk + decodes to the captured sizes. Attention and GDN core stay eager, because they are
     splitting ops.
  3. Tile-aware chunk sizes: M = chunk + decodes a multiple of 128 below 2048. Sarathi measured +32 % time at 257 vs
     256. At M≈450 an unaligned M wastes up to 12 % of the linear layers [EST].
  4. Block-aware allowance, avoiding the A / (1088 − A) alternation: +0.5-0.8 % [model].
  5. Pause-not-preempt incremental admission (R3): +2.4 to +6.6 % on top [model].
- Raising κ (4.5 → 6.5/8) gives ≤ +0.5 % in the KV-limited model and spends TPOT margin. Not worth it.

---

## 7. Top recommendations for HERMES v3 (ranked)

**R1. EDF (= SPT in bursts) admission of cold documents, with deadline `a + κ_T·S_cold`, κ_T = 6, plus preemptive
override for "ready" followers.**
- *What:* in the S6 schedule hook, stable-sort `sched.waiting` cold requests by `arrival + 6·prefill_time(0, prompt)`
  before calling vLLM's `schedule`. Optionally use SGLang-style aging with α = 0.2 as a fallback key.
- *Gain:*
  - **Validity:** burst max TTFT/cold drops from 22x to 6.5x; at ×6 from 11.9x to 6.0x.
  - **QPS:** −0 to −2.6 % vs the invalid FCFS ordering [model]. Since FCFS is invalid there, this is the price of being
    valid.
- *Compliance:* allowed (ordering only).
- *Risk:* low. One edge case: a just-admitted long document must not be preempted by EDF mid-prefill unless memory
  allows (keep one cold document in flight).
- *Cost:* 0.5-1 day.
- *Measure without A100:*
  1. Add burst mode (all offsets 0) and memory-limited admission to `benchmarks/sim/a100_sim.py`, porting `dsim`.
  2. On the dev GPU, run a 3-4-book burst with a short and a long book in reverse-length order. Check that the short
     book's TTFT ratio falls from ~N× to ~1-2×.

**R2. Measure and drive down exposed per-step overhead (t0) at small mixed steps.**
- *What:*
  1. Run nsys on the dev GPU over an S6-constrained phase (2 summaries decoding beside a long prefill, async on).
     Extract the GPU-idle gap per step and the CPU time of `schedule` / `plan_step` / `prepare_inputs`.
  2. If the gap is >3 ms: set `compilation_config.max_cudagraph_capture_size` to 512-1024 with 128-step capture
     sizes, and quantize S6's `p_allow + n_dec` to a captured size.
  3. Trim per-step CPU: cache `expected_hit` per request, and skip the cache-aware reorder when the waiting set is
     unchanged.
- *Gain:* 0 to +5.5 % QPS vs the current modelled HERMES; this is where the −2..−3.5 % goes (t0 8 → 2 ms) [model].
- *Compliance:* allowed.
- *Risk:* graph pool memory under the 24 GiB cap (check with the NVML sampler). Capture time.
- *Cost:* 1 day to measure, 1-2 days to act.
- *Measure:* the gap fraction from nsys on dev transfers as an upper bound. The CPU path is identical; A100 kernels
  are faster, so the A100 gap will be larger, not smaller. Plug the measured t0 into the simulator.

**R3. Incremental KV admission with pause-not-preempt and one cold document in flight.**
- *What:* when `allocate_slots` fails for a *prefill* chunk, skip that request this step instead of preempting
  `running[-1]` (`scheduler.py:930-1000`). Preempt (to the host tier) only if no running request can progress.
  Admit the next cold document as soon as its first block fits, not when its whole ISL fits.
- *Gain [model]:*
  - Burst +3.3 % (0.2712 → 0.2801); ×3 +2.4 %; ×6 +6.6 %; pessimistic burst +2.7 %.
  - Memory-stall time falls from ~34 s to ~10-15 s in a burst.
- *Compliance:* allowed.
- *Risk:* medium.
  - Deadlock (all running are paused prefills while decoders hold memory). Mitigate with the "no progress →
    preempt-to-host" fallback.
  - Interaction with S3 deferral and host-tier reload.
- *Cost:* 2-3 days, including tests.
- *Measure:* dev GPU with a deliberately small KV pool (`num_gpu_blocks_override`) to force the 2-documents-plus-1
  situation. Compare decode-only seconds and makespan; outputs must stay bit-identical.

**R4. Chunk shaping: tile- and block-aware S6 allowance.**
- *What:* round `p_allow + n_dec` down to a multiple of 128 when below 2048. When A ∈ [544, 1088) at an aligned
  start, choose two equal halves of 544 or bank the credit, rather than alternating A, 1088 − A.
- *Gain:* +0.5-1.5 % [EST/model].
- *Compliance:* allowed.
- *Risk:* low.
- *Cost:* 0.5 day.
- *Measure:* microbenchmark GEMM M ∈ {384, 400, 448, 512} on dev (relative tile effect), and compare step-count deltas
  in the simulator.

**Not recommended now:**
- Co-scheduling several cold documents per step (§6b).
- Higher κ.
- Switching to SGLang for its overlap scheduler. For hybrid GDN it requires `extra_buffer` (5 state slots per
  request) under our memory cap.
- LTR's learned output-length predictor.

**Cross-cluster flag (for cluster C):** in the KV-limited model the largest single saturation loss is not
scheduling. It is **summaries holding document KV while the next document cannot fit**: 15-17 % of burst makespan
(34-38 s of 222 s). Unlimited KV gives 0.30-0.31 QPS vs 0.26-0.28. Any KV capacity gain (activation workspace, host
offload of decoding summaries' older layers) converts almost 1:1 into QPS here [model].

---

## 8. Could not verify
- Real per-step CPU costs and exposed GPU gaps of vLLM v0.34 + HERMES on any GPU. All of (c) is [EST]; nsys is
  needed (R2).
- Whether the real KV pool is 474K FP8 tokens after workspace, CUDA graphs and GDN states. The simulator's memory
  conclusions scale with it.
- Whether vLLM would actually preempt the new prefill (`running[-1]`) or a decoding summary under HERMES's running
  reorder (decodes first, then prefills by remaining). This affects how bad stock memory stalls are; the simulator
  assumes no preemption thrash.
- The GDN h-recurrence kernel's share of GDN time on A100. The (b) GDN gain is a guess.
- SGLang: whether SPF/UniBoost and the `extra_buffer` overlap scheduler work end to end for Qwen3.5 on SM80 with FP8
  KV. There are no published numbers for SPF/HRRN/UniBoost and no paper for UniBoost.
- Medha code (no repo link in v5).
- Whether the organizers' single run is cold or warm. Under the warm reading, a burst is infeasible for every system.

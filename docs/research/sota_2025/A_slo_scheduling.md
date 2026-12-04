# A. SLO-aware scheduling of prefill and decode on a single GPU (2025+)

Survey date: 2026-12-04. Scope: chunk-size / token-budget control from TBT/TPOT SLOs, deadline/slack
schedulers, intra-GPU prefill-decode (P/D) interference (temporal and spatial), prefix/cache-aware
ordering, head-of-line (HOL) blocking, and delay hits on in-flight prefixes.

Verification legend
- **verified**: paper page (arXiv HTML/abs or publisher PDF) was opened and the fields below were read from it.
- **partially verified**: only the abstract page (or part of the paper) was opened; fields not seen are marked UNVERIFIED.
- Numbers are as reported by the authors, on their hardware. None were reproduced.
- "Code repo" is the URL printed in the paper/abs page. I did not open the repos themselves unless stated.

## 0. Why this topic matters for our setting (framing)

Our score metric is not a TBT/p99 metric. Client TPOT = (t_last − t_first)/(n_out − 1), a per-request
**mean**, and the limit is 10x the interference-free single-run value. That changes which papers are
applicable:

- Most papers (Niyama/QoServe, SLOs-Serve, SLOWeave, MuxWise, DuetServe, SLAI) enforce a **per-token**
  deadline (TBT). That is sufficient but far too conservative for us. A request that has produced k tokens
  only has to emit its next token before `t_first + L·k` (L = allowed mean TPOT). This is the exact
  worst-case condition: if the request stopped right after that token, its mean TPOT would be exactly L.
  The request therefore accumulates "credit" as it decodes, and the scheduler can spend that credit on
  large prefill chunks. TaiChi and semi-PD use mean TPOT, but they target multi-instance setups or
  p90 attainment.
- Validity is all-or-nothing (zero errors, every request within 10x). Admission rejection or relegation
  of requests (SLOs-Serve soft admission, Niyama eager relegation, vLLM `max_num_queued_tokens`)
  produces errors or tail violations, so we cannot use it. We can only reorder, defer and resize.
- Workload shape: a long-document prefill (70K–210K tokens) followed by ~5 short cached-prefix
  questions (128 tokens out). Two hazards dominate:
  1. **TPOT of short questions.** A question decoding while another document's prefill is being
     chunked can exceed 10x mean TPOT, because 128 tokens give little credit.
  2. **TTFT of short questions.** A question can sit behind another document's prefill (HOL), or
     recompute the same document while its summary request is still prefilling (delay hit).

What vLLM v0.34.0 already ships (from the local tree `/home/yereum/src-cache/vllm-v0.34.0`):

| Feature | Flag / location | Notes for us |
|---|---|---|
| Per-request prefill chunk cap | `long_prefill_token_threshold` (`vllm/config/scheduler.py:90`), applied at `vllm/v1/core/sched/scheduler.py:770-785, 860, 1382` | The cap is not applied when only one request is eligible. With `long_prefill_token_threshold_adaptive` (`config/scheduler.py:98`), the cap is floored at `max_num_batched_tokens / #requests`. |
| `max_num_partial_prefills`, `max_long_partial_prefills` | **Not present in v0.34** (grep over `vllm/` finds nothing). They were V0 engine flags. | Use `long_prefill_token_threshold` instead. |
| Prefill cadence (decode-only steps) | `prefill_schedule_interval` (`config/scheduler.py:215`), `scheduler.py:403-420, 796-805, 1701` | This is a static form of P/D temporal sharing: prefill runs only every N steps. It has a built-in escape (`prefill_capacity_bound`) so the queue cannot grow without bound. |
| Cache-aware admission | `cache_aware_admission_window`, `cache_aware_admission_threshold` (`config/scheduler.py:223-245`), `_reorder_waiting_by_cached_prefix` (`scheduler.py:2790`) | Within the first N waiting requests, it moves those with the deepest cached prefix first. Requires FCFS and prefix caching. It is active only above a KV-usage threshold (default 0.5; set 0.0 to always apply). |
| Priority scheduling | `policy="priority"` (`config/scheduler.py:171`), `PriorityRequestQueue` (`request_queue.py:131`), preemption of lowest-priority request (`scheduler.py:947-1010`) | Priority is supplied per request by the client. We cannot change the client, so the server would have to assign it itself (for example, in a custom `scheduler_cls`). |
| Full-ISL admission check | `scheduler_reserve_full_isl=True` (`config/scheduler.py:202`) | This prevents admitting a 200K prompt whose KV cannot fit (important within the 24 GiB budget). |
| KV watermark | `watermark` (`config/scheduler.py:208`) | Headroom against thrash or preemption. |
| TTFT QoS by rejection | `max_num_queued_tokens`, `max_num_queued_reqs` (`config/scheduler.py:104-150`) | **Do not use.** It returns HTTP 503, which counts as errors. |
| Decode admission cap | `max_num_active_seqs` (`config/scheduler.py:67`) | |
| Custom scheduler | `scheduler_cls` (`config/scheduler.py:189`) | Lets us subclass `Scheduler` without forking. |
| Mamba/GDN prefix caching | `mamba_cache_mode` ∈ {"none","align"} (`config/cache.py:176, 314`). Chunk ends are aligned to mamba blocks (`scheduler.py:~626-636`). | The GDN state is cached only at block-aligned chunk ends, so a partial hit on an in-flight prefix is possible only at those points. |
| Deadline / SLO-aware chunking, delay-hit deferral, SM partitioning | **None found.** A grep for deadline/slo/green-context/smctrl in `vllm/v1/core`, `vllm/v1/engine` and `vllm/config` finds only unrelated drain deadlines. | These would be new code. |

Code-reading observation (not yet measured; verify with a trace): in `schedule()`, the RUNNING loop
(`scheduler.py:811`) walks `self.running` in order and gives each request
`min(remaining, token_budget)`. A long partial prefill that sits earlier in `running` can therefore
take the whole budget, so decodes after it in the list and every WAITING request (the loop at ~1090
runs only while `token_budget > 0`) get nothing that step. `long_prefill_token_threshold` is the
existing guard against this.

---

## 1. Works surveyed (16 entries; 15 dated 2025 or later)

### 1.1 SLOs-Serve: Optimized Serving of Multi-SLO LLMs — **verified**
- Venue/date: arXiv:2504.08784 (v1, 5 Apr 2025). Venue: none listed (UNVERIFIED if published).
- URL: https://arxiv.org/abs/2504.08784 (HTML v1 read). Code: none listed.
- Problem: multi-stage, multi-SLO applications (summarization, coding, chat, tool calling, reasoning). A fixed chunk budget wastes capacity.
- Mechanism: a profiled roofline-style batch-time model (fit by regression; R² 0.82–0.93). The **tightest TPOT among running requests sets the batch interval**. Each batch's token budget is the largest that fits that interval. Decode tokens are assigned EDF and the remainder goes to prefill chunks. A dynamic program over requests ordered by prefill deadline (state: requests, memory, remaining prefill budget, number accepted) chooses which new requests to admit ("soft admission"). Declined requests go to a best-effort tier on a single GPU and are rerouted across replicas otherwise. Optional speculative decoding.
- Results: 4×A100-40GB (GCP a2-highgpu-4g) plus 8×H100 for scaling. OPT-7B/13B/30B, ToolLlama-7B, DeepSeek-R1-Distill-Qwen-1.5B. About 2.2x geometric-mean capacity over the best of vLLM/Sarathi and 2.4x over DistServe. Scheduler overhead is typically under 10 ms per call. Built on vLLM with Ray (~10K lines Python plus 1.5K C++).
- SLO type: per-token TPOT (every decode token; measured every 10 tokens with speculation). Not a mean.
- Fits our rules: partly. Budget-from-TPOT batching is fine. Soft-admission decline is not (it would turn into errors or long tails). Speculative decoding with a draft model is forbidden.
- SM80: yes (evaluated on A100-40GB).
- In vLLM v0.34: no (no SLO-derived budget). SGLang: no (UNVERIFIED).
- **Take for us:** derive `token_budget` per step from a step-time model and the tightest decode deadline, not from a fixed `max_num_batched_tokens`. Replace their per-token TPOT with our mean-TPOT credit deadline (Section 0).

### 1.2 Niyama → QoServe: Breaking the Silos of LLM Inference Serving — **verified**
- Venue/date: arXiv:2503.22562 (v1, 28 Mar 2025, titled "Niyama"). Published as **QoServe** at ASPLOS '26 (DOI 10.1145/3779212.3790206; confirmed from the camera-ready PDF on microsoft.com).
- URL: https://arxiv.org/abs/2503.22562 and https://www.microsoft.com/en-us/research/wp-content/uploads/2025/10/QoServe_CC_final_v2.pdf. Code: none found.
- Problem: interactive and batch tiers run in silos with different fixed chunk sizes, which wastes GPUs and handles overload badly.
- Mechanism (per iteration): (1) **dynamic chunking**: `min_decode_slack` = min over decode requests of (next-token deadline − now), with deadlines `D_n = arrival + TTFT + (n−1)·TBT`. A random-forest batch-latency predictor trained on Vidur profiles returns the largest prefill budget that fits the slack. Slack accumulated when decodes run faster than predicted is reused (bursts of larger chunks). (2) **Hybrid prioritization**: prefill priority = deadline + α·remaining work (EDF↔SRPF; α = 8 ms/token was best at fixed QPS, load-adaptive otherwise). (3) **Eager relegation** of requests that will miss their deadline. Decode-phase requests are never preempted.
- Results: A100-80GB. Llama3-8B (1 GPU), Qwen-7B (TP2), Llama3-70B. 23% fewer GPUs than siloed Sarathi (ASPLOS version; arXiv v1 said 32%). Up to 2.4x per-replica goodput vs Sarathi-FCFS. Ablation (arXiv v1): dynamic chunking ≈ +20% throughput, eager relegation ≈ +9%, hybrid priority ≈ +1.4% at optimal load. Built on Sarathi-Serve (vLLM fork).
- SLO type: per-token TBT (e.g., 50 ms) plus TTFT and TTLT.
- Fits our rules: dynamic chunking and hybrid priority, yes. Relegation, only as "defer", never drop.
- SM80: yes (A100).
- In vLLM v0.34: no. `long_prefill_token_threshold` is static; there is no slack-driven chunk.
- **Take for us:** the per-step rule `chunk = argmax c s.t. T̂(decodes, c) ≤ min slack` is ~50 lines once a step-time model exists. With mean-TPOT credit the slack is much larger than under TBT, so chunks can be bigger and prefill more efficient.

### 1.3 SLOWeave: Deadline-Aware Adaptive Prefill Chunking for Efficient LLM Serving — **verified**
- Venue/date: arXiv:2609.07883 (v1, 7 Sep 2026). Venue: none listed.
- URL: https://arxiv.org/abs/2609.07883 (HTML read). Code: none listed (the paper says artifacts "accompany" it; URL UNVERIFIED).
- Problem: a fixed chunk size trades launch overhead (small chunks) against latency spikes (large chunks).
- Mechanism (per step): each active decode gets next-token deadline `d_i = ℓ_i + D` (ℓ_i = time of its last token, D = TPOT target). Budget `B_t = max(0, min_i d_i − now)`. A **binary search** finds the largest chunk c ≤ min(C_max, remaining prompt) with `T(|A_t|, c) ≤ B_t`, using a monotone profiled cost table (GPU runtime) or analytic model (simulator). Oldest-first prefill, one prefill per iteration. Uses a large C_max when no decode is active. Optional safety margin and telemetry feedback.
- Results: simulator plus GPU runtime on 8×A100-80GB and 8×H100-80GB (8B on 1 GPU; 70B TP4/8). Under a 25 ms TPOT target, goodput is +39% (mixed) and +38% (long-context) over the best fixed chunk. At 10 ms the gains are 3.3x and 2.4x. GPU: A100/8B mixed 67.1 vs 52.7 req/s. Described as "vLLM-style"; vLLM version UNVERIFIED.
- SLO type: per-token deadline (goodput counts a request only if TTFT and within-request p99 TPOT are met).
- Fits our rules: yes.
- SM80: yes (A100 results).
- In vLLM v0.34: no.
- **Take for us:** the cleanest recipe for a per-step chunk controller (binary search on a monotone cost table). Swap `d_i = ℓ_i + D` for the credit deadline `d_i = t_first_i + L_i·k_i`.

### 1.4 SLAI — Optimal Scheduling Algorithms for LLM Inference: Theory and Practice — **partially verified**
- Venue/date: arXiv:2508.01002 (v1, 1 Aug 2025; v2, 1 Dec 2025). Venue: none listed.
- URL: https://arxiv.org/abs/2508.01002 (abstract only; the HTML returned 404). Code: none listed.
- Problem: throughput-optimal and SLO-aware scheduling of the two phases.
- Mechanism (from the abstract): the RAD scheduler (throughput-optimal: "optimal tiling" plus dynamic resource allocation). **SLAI prioritizes decodes nearing their TBT deadline** (delaying decodes that still have slack, which frees budget for prefill) and **reorders prefills by known prompt length** (shortest first) to cut TTFT. Per-step details UNVERIFIED.
- Results: Mistral-7B, NVIDIA RTX ADA 6000, ShareGPT4. Median TTFT −53% vs Sarathi-Serve and +26% max serving capacity, meeting tail TBT.
- SLO type: TBT (tail).
- Fits our rules: yes. SM80: algorithmic only, no hardware dependence (A100 not tested).
- In vLLM v0.34: no.
- **Take for us:** "decode only when the deadline is near" is the same idea as mean-TPOT credit. Shortest-uncached-prompt-first among waiting requests is the anti-HOL rule for cached questions vs new documents.

### 1.5 TaiChi — Prefill-Decode Aggregation or Disaggregation? Unifying Both for Goodput-Optimized LLM Serving — **verified**
- Venue/date: arXiv:2508.01989 (v1, 4 Aug 2025). Venue: none listed. Code: "plan to open-source"; no URL.
- URL: https://arxiv.org/abs/2508.01989 (HTML v1 read).
- Problem: under balanced TTFT/TPOT SLOs, aggregation violates TPOT and disaggregation violates TTFT.
- Mechanism: instances that differ only in chunk size (P-heavy: 1024; D-heavy: 128–512). **Latency shifting** moves resources from requests already meeting their SLO to at-risk ones. Flowing decode is checked every iteration: when a D-heavy instance hits an HBM watermark (95%), the longest-output decodes move to P-heavy, and a request whose TPOT nears its SLO (α = 0.96) moves back. Length-aware prefill routing chooses the instance with the fewest queued prefill tokens among those that fit TTFT.
- Results: 8×A100-80GB SXM. Qwen2.5-14B/32B. Goodput at 90% attainment is +9–47% vs aggregation and +29–77% vs disaggregation. **Summarization (ArXiv) gains are the largest (+20–47% vs aggregation).** Built on vLLM.
- SLO type: **mean TPOT per request** (the paper's definition), p90 attainment.
- Fits our rules: the concept yes, the architecture no (needs multiple instances and KV transfer; we have one GPU).
- SM80: yes (A100). In vLLM v0.34: no.
- **Take for us:** the one paper whose TPOT definition matches ours. Its lesson is that a request with TPOT slack can donate time. On a single GPU, "latency shifting" means switching between small-chunk (D-heavy) and large-chunk (P-heavy) steps based on per-request mean-TPOT headroom, which is what Idea 1 does.

### 1.6 FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity to Mitigate Head-of-Line Blocking — **verified**
- Venue/date: arXiv:2602.16603 (v1, 18 Feb 2026). Venue: not confirmed (an ACM template placeholder is present).
- URL: https://arxiv.org/abs/2602.16603 (HTML read). Code: none listed.
- Problem: HOL blocking of short or tight-TTFT requests behind long prefills. Small chunks fix it at a throughput cost.
- Mechanism: **cooperative preemption at operator boundaries** (qkv_proj, attn, o_proj, gate_up, down), so the preemption latency is at most one operator (< 4.5 ms observed). Scheduling runs only on arrival and completion events. **Slack-aware EDF:** priority = sgn(slack)/deadline, slack = arrival + TTFT_SLO − now − predicted TTFT (polynomial fit of prefill profiles). Batches compatible requests if the predicted latency fits. Each request runs in its own thread and CUDA stream.
- Results: 8×A800-80GB (motivation on A100-40GB). Llama3-8B, Qwen2.5-14B, Llama3-70B, Qwen3-30B-A3B. Up to 5.6x goodput vs SOTA. 1.5–2.3x tighter SLOs than chunk-2K. Built on vLLM 0.11.2.
- SLO type: TTFT mainly. TBT only in the colocation experiment.
- Fits our rules: yes in principle.
- SM80: yes (A800/A100 are SM80).
- In vLLM v0.34: no. It needs a per-request thread/stream executor and preemptible forward passes, which conflicts with CUDA graphs and GDN state handling. High cost.
- **Take for us:** do not port the operator preemption. Port the priority rule: when a cached question arrives, serve it before the next chunk of a long uncached prefill. With chunked prefill the "preemption point" is just the next step, at most one chunk's time.

### 1.7 Strata: Hierarchical Context Caching for Long Context LLM Serving — **verified**
- Venue/date: arXiv:2508.18572 (v1, 27 Aug 2025). Venue: none listed. Deployed in production per the authors.
- URL: https://arxiv.org/abs/2508.18572 (PDF text read). Code: none found in the PDF.
- Problem: long cached contexts make prefill PCIe-bound when the KV lives on the CPU. **Delay hits**: requests sharing a context that is still being computed or loaded recompute it, which async schedulers make worse.
- Mechanism: (1) transient radix-tree nodes marked **in-queue/in-flight**. A request matching more than 100 tokens on transient nodes is **deferred to the next round but placed at the front of the queue**, and runs right after the hit resolves. (2) Balanced batch formation: caps the ratio of load to compute per batch so CPU→GPU KV loads hide under compute. Same-context requests are batched together ("bundle hit"). (3) Fill I/O stall bubbles with compute. (4) GPU-assisted I/O with decoupled GPU/CPU KV layouts.
- Results: H200 (PCIe5) and GH200. LooGLE and other long-context sets. Up to 5x lower TTFT vs vLLM+LMCache and 3.75x vs TensorRT-LLM. Up to 3.2x throughput at equal TTFT vs SGLang-HiCache. **Delay-hit mitigation alone gives +42% peak throughput when same-context requests are adjacent** (and 0% when they are far apart). Built on SGLang v0.4.5.
- SLO type: TTFT and throughput (no TPOT SLO).
- Fits our rules: yes. Deferral is not a drop, and CPU KV offload with explicit copies is allowed.
- SM80: yes algorithmically. The GPU-assisted I/O kernels were tested on Hopper only (A100 UNVERIFIED).
- In vLLM v0.34: **no delay-hit handling.** A follower only hits blocks the leader has already computed (and, for GDN, only at block-aligned checkpoints), then recomputes the rest itself. SGLang: HiCache exists (Strata extends it).
- **Take for us:** our workload is the "adjacent same-context" case (6 requests per document arriving in sequence while a 70K–210K prefill takes many seconds), where they measured the largest gain. Defer followers until the leader's prefill passes them. This is ~50 LOC in the waiting loop.

### 1.8 Bullet: Boosting LLM Serving through Spatial-Temporal GPU Resource Sharing — **verified**
- Venue/date: arXiv:2504.19516 (v1 Apr 2025; v4, 26 Sep 2025, retitled). Venue: none listed.
- URL: https://arxiv.org/abs/2504.19516 (HTML v4 read). Code: https://github.com/zejia-lin/Bullet (printed in the paper; repo not opened).
- Problem: compute-bound prefill and memory-bound decode underuse the GPU under temporal-only sharing.
- Mechanism: **SM masking per CUDA stream (modified libsmctrl)** plus MPS. Prefill is launched layer-wise (a fixed number of layers per step); decode is a CUDA graph per step. An SM-scaling roofline model with a contention term (MAPE 5.3–10.5%) predicts latency. Per step (Algorithm 1), it compares p90 TTFT/TPOT vs SLO: shrink decode SMs if TPOT is fine, shrink prefill SMs if TPOT is violated. Reconfiguration costs 4.1 µs. Green contexts were rejected; MPS has >700 MB overhead.
- Results: A100-80GB, H100, H20. Llama-3.1-8B/70B, Qwen3-235B-A22B-FP8. 1.26x average throughput (up to 1.55x). **Single GPU: 1.09x average, up to 1.20x over SGLang-1024.** Mean TTFT 54.9x lower than SGLang-1024. Built on SGLang 0.4.6.
- SLO type: p90 TTFT/TPOT (TPOT mean per request); no TBT.
- Fits our rules: yes. SM80: **yes** (evaluated on A100; libsmctrl).
- In vLLM v0.34: no. In SGLang: not upstream (UNVERIFIED).
- **Take for us:** the single-GPU gain is modest (1.09x average) relative to the engineering. MPS memory overhead hurts under a 24 GiB cap. Treat it as a later-stage option.

### 1.9 Nexus: Proactive Intra-GPU Disaggregation of Prefill and Decode in LLM Serving — **verified**
- Venue/date: arXiv:2507.06608 (v1 Jul 2025, titled "Nexus: Taming Throughput-Latency Tradeoff..."; v5, 7 Aug 2025). Venue: none listed.
- URL: https://arxiv.org/abs/2507.06608 (HTML v5 read). Code: none in the text read (UNVERIFIED).
- Problem: reactive SM re-partitioning, and HOL blocking in prefill.
- Mechanism: **CUDA Green Contexts** (pre-instantiated partitions). A greedy SM-split search with an analytic cost model converges in 2–4 evaluations. It is prefill-prioritized while KV usage ≤ 70%, then decode-prioritized, with hysteresis. **Prefill order is Shortest-Prompt-First with aging** (score = remaining − γ·age, γ = 15); decode is FCFS. Prefill and decode run in separate streams and coroutines.
- Results: 2×L20-48GB. Qwen2.5-3B, Llama3.1-8B (single GPU), Qwen2.5-14B. Up to 2.2x throughput vs vLLM and 2x vs SGLang. Single GPU 1.5–1.8x vs vLLM on long-document workloads (LongDataCollections, arXiv). Ablation: **SPF alone cuts TTFT up to 90% vs FCFS**; dynamic SMs add 23% TTFT and 26% TBT. Built on vLLM v1 (0.8.1).
- SLO type: reports mean/p95 TBT and TTFT; no formal SLO.
- Fits our rules: yes. SM80: UNVERIFIED (L20 only; green-context support on A100 not confirmed by this paper).
- In vLLM v0.34: no.
- **Take for us:** the cheapest, largest win is the SPF-with-aging prefill order, not the SM split. It maps directly onto ordering short cached questions before long uncached documents.

### 1.10 MuxWise — Towards High-Goodput LLM Serving with Prefill-decode Multiplexing (v1 title "Optimizing SLO-oriented LLM Serving with PD-Multiplexing"; cited by others as "Drift", name UNVERIFIED) — **verified**
- Venue/date: arXiv:2504.14489 (Apr 2025; v3, 7 Feb 2026). **ASPLOS '26** (DOI 10.1145/3779212.3790236).
- URL: https://arxiv.org/abs/2504.14489 (HTML v3 read). Code: artifact `ykcombat/sglang` (branch `slo_config`) and Zenodo 18062118, per the paper. Upstream PoC: sgl-project/sglang PR #10692 per the LMSYS blog (28 Sep 2025, https://lmsys.org/blog/2025-09-28-pdmux). SGLang flags `--enable-pdmux` / `--pdmux-config-path` per a docs search snippet (docs page not opened: UNVERIFIED).
- Mechanism: **GreenContext SM partitions** sharing one KV pool. Prefill is launched layer-wise; decode is launched first with event polling ("bubble-less"). A solo-run latency predictor times a contention guard (worst-case slowdown). At every prefill-batch end and decode iteration, decode gets the **smallest SM share meeting its TBT SLO** and prefill gets the rest. #prefill layers = ⌈Td·N_layers / T_P⌉. Optional TTFT-safe preemption of prefill.
- Results: 8×A100-80GB (main), H100, H200. Llama-8B/70B, Qwen3-235B. Average 2.20x goodput (up to 3.06x) vs chunked-prefill, NanoFlow, LoongServe and SGLang-PD. GreenContext costs ~4 MB, +6.2% memory with CUDA graphs. Built on SGLang 0.4.10.post2, CUDA 12.8.
- SLO type: **p99 TBT** (they argue it is stricter than TPOT).
- Fits our rules: yes. SM80: **yes** (A100 is the main testbed; the paper claims GreenContext works since Pascal, which I did not check against NVIDIA docs). The LMSYS blog says CUDA ≥12.4 (≥12.6 for multiple green-context streams) and PyTorch 2.6 (newer versions have CUDA-graph issues).
- In vLLM v0.34: no. SGLang: yes (PoC/flag, see above).
- **Take for us:** the most mature spatial-sharing design on SM80. It needs layer-wise prefill launch, which is hard with vLLM's piecewise CUDA graphs and the GDN chunked kernels. Only worth it if the temporal controller (Idea 1) cannot hold TPOT at the required load.

### 1.11 semi-PD: Phase-Wise Disaggregated Computation and Unified Storage — **verified**
- Venue/date: arXiv:2504.19867 (v1, 28 Apr 2025). Venue: none listed. Code: not in the text read (UNVERIFIED).
- URL: https://arxiv.org/abs/2504.19867 (HTML v1 read).
- Mechanism: **MPS SM percentages (x, y)** for separate prefill and decode workers. A resident process holds the weights and KV and shares them via IPC. A unified paged KV allocator uses atomic block allocation. Every `window_size` iterations, an **SLO-aware feedback loop** fits TTFT ∝ 1/(x−λ)+b and TPOT = a/y+b from observed latencies and moves SMs toward the phase that is failing.
- Results: A100-80GB/40GB, H200, A800. Llama3 8B–405B, DeepSeek-V2-Lite/V3. 1.55–1.72x more requests within SLO (Llama). 1.27–2.58x lower average end-to-end latency (DeepSeek). Built on DistServe and SGLang (and Dynamo+vLLM for clusters).
- SLO type: **TTFT plus mean TPOT** (per-request average), p90/p99 attainment. SLOs set at 7.5x/10x single-request latency, which is very close to our rule.
- Fits our rules: yes. SM80: yes (A100). In vLLM v0.34: no.
- **Take for us:** its SLO definition (10x single-request latency, mean TPOT) mirrors our rule. The feedback-on-observed-latency controller is a good template for the knob in Idea 1 even without SM partitioning. MPS memory overhead is a concern under 24 GiB.

### 1.12 DuetServe: Harmonizing Prefill and Decode via Adaptive GPU Multiplexing — **verified**
- Venue/date: arXiv:2511.04791 (v1, 6 Nov 2025). Venue: none listed. Code: none listed.
- URL: https://arxiv.org/abs/2511.04791 (HTML read).
- Mechanism: aggregated chunked prefill by default. After each scheduling step, an attention-aware roofline model predicts the mixed-batch latency. **If it would exceed the TBT bound, switch to spatial sharing (libsmctrl, TPC granularity)** and search over SM splits and k look-ahead decode steps to maximize tokens/s subject to the decode TBT bound. Decode runs as a CUDA graph; scheduling overhead is under 1 ms.
- Results: 2×H100-80GB. Qwen3-8B/14B. Up to 1.3x throughput vs vLLM 0.10.1 / SGLang 0.5.0. Keeps TBT < 150 ms where vLLM exceeds 200 ms. Built from scratch (~3K LOC).
- SLO type: TBT bound.
- Fits our rules: yes. SM80: libsmctrl supports A100 (per Bullet), but DuetServe itself was not run on A100 (UNVERIFIED).
- **Take for us:** "temporal by default, spatial only when the predicted step would break the bound" is the right escalation order. The predictor-gated switch is the same hook Idea 1 needs.

### 1.13 POD-Attention: Unlocking Full Prefill-Decode Overlap for Faster LLM Inference — **verified**
- Venue/date: **ASPLOS '25** (Rotterdam, 30 Mar–3 Apr 2025; DOI 10.1145/3676641.3715996). arXiv:2410.18038 (v2).
- URL: https://arxiv.org/abs/2410.18038 (HTML v2 read). Code: https://github.com/microsoft/vattention/tree/main/pod_attn (per the paper; repo not opened).
- Mechanism: one fused attention kernel for hybrid (prefill+decode) batches. **SM-aware CTA scheduling** (a per-SM atomic ticket decides whether a CTA does prefill or decode) co-locates both on the same SM. Built on FlashAttention 2.6.1. Integrated with Sarathi-Serve.
- Results: A100-80GB only. Yi-6B, Llama-2-7B, Llama-3-8B (GQA). Attention up to 59% faster (mean 28%). End-to-end throughput up to 22% over Sarathi. Tail TBT −10–20%.
- SLO type: tail TBT/TTFT (no explicit SLO).
- Fits our rules: yes. SM80: **yes (A100 is the only tested arch; Hopper/FA3 is future work).** head_dim 256: **not mentioned (UNVERIFIED)**.
- In vLLM v0.34: no (vLLM uses separate prefill/decode attention paths, e.g., FlashAttention/FlashInfer).
- **Take for us:** it helps only the 8 full-attention layers of mixed batches. The 24 GDN layers dominate compute at long context, and head_dim 256 support is unknown. Low priority.

### 1.14 Preble: Efficient Distributed Prompt Scheduling for LLM Serving — **verified**
- Venue/date: **ICLR 2025** (proceedings page found via search; paper read on arXiv:2407.00023v2, 3 Oct 2024).
- URL: https://arxiv.org/abs/2407.00023. Code: https://github.com/WukLab/preble (per the paper).
- Mechanism: global E2 scheduler: **exploit** (route to the GPU holding the longest prefix) if missed < cached tokens, otherwise **explore** (lowest load + eviction + prefill cost). The per-GPU local scheduler sorts waiting requests into P priority groups by cached-token percentage and fills each batch proportionally from all groups (prefix reuse with fairness), plus chunked prefill for long non-shared prompts.
- Results: A6000×2/4 (Mistral-7B), 8×H100 (Llama-3-70B). Workloads include **LooGLE (long-document QA)**. 1.5–14.5x average and 2–10x p99 latency improvement vs SGLang.
- SLO type: average and p99 latency (no SLO).
- Fits our rules: yes (local policy only; we have one GPU). SM80: yes (no hardware dependence).
- In vLLM v0.34: the local part is approximated by `cache_aware_admission_window` (strict deepest-cached-first inside a window, not proportional groups). SGLang: `--schedule-policy lpm` (longest prefix match) is a known SGLang option (UNVERIFIED from source here).
- **Take for us:** turn on `cache_aware_admission_window` with threshold 0.0 so questions on the resident document go before a new document's summary prefill. Keep a fairness/aging term so new documents do not starve (their TTFT limit is 10x a long prefill, so it is loose).

### 1.15 HyGen: Efficient LLM Serving via Elastic Online-Offline Request Co-location — **verified** (venue partially)
- Venue/date: arXiv:2501.14808 (Jan 2025; v4, 30 Oct 2025). NeurIPS 2025 per neurips.cc poster listing found in search (page not opened: partially verified).
- URL: https://arxiv.org/abs/2501.14808 (HTML v4 read). Code: https://github.com/UIUC-MLSys/HyGen.
- Mechanism (per step): online requests are scheduled first. A **linear-regression batch-latency predictor** (MAPE 1.07–1.78%, ~18 µs/iteration) fills the remaining **latency budget** with offline decode and chunked-prefill tokens. An **SLO-aware profiler binary-searches the largest per-step latency budget that keeps online TTFT/TBT within SLO.** Offline requests are ordered by DFS over a prefix tree (prefix sharing, up to 4x offline throughput), with a fairness term.
- Results: 4×A100-40GB, A40, A5000. Llama2-7B, Qwen-14B, Yi-34B. Up to 3.87x overall throughput vs pure online. Built on vLLM plus Sarathi (~1.3K LOC).
- SLO type: mean and p99 TTFT/TBT.
- Fits our rules: yes. SM80: yes (A100-40GB, our exact GPU class).
- In vLLM v0.34: no.
- **Take for us:** (1) the step-time predictor can be a plain linear regression (features: #decode tokens, #prefill tokens, attention context), cheap and accurate. (2) "Binary-search the per-step latency budget offline so that SLO holds" is a no-model fallback: calibrate a static budget from a sweep.

### 1.16 Autellix: An Efficient Serving Engine for LLM Agents as General Programs — **partially verified**
- Venue/date: arXiv:2502.13965 (v1, 19 Feb 2025). Appears at NSDI '26 under the title "Agentix" per a usenix.org search result (not opened: UNVERIFIED).
- URL: https://arxiv.org/abs/2502.13965 (abstract only). Code: none listed.
- Mechanism (abstract): program-level scheduling. PLAS prioritizes calls by the cumulative service of their program; ATLAS uses the max over threads. Preemption plus a locality-aware load balancer. The motivation is HOL blocking at the request and program level.
- Results: 4–15x program throughput at equal latency vs vLLM (hardware UNVERIFIED).
- SLO type: end-to-end latency. Fits our rules: yes. SM80: n/a.
- **Take for us:** treat the document (6 requests sharing a prefix) as the "program". Unlike PLAS (least-attained-service favors new programs), we want the opposite for cache locality: finish the resident document's questions first. Only the framing transfers.

### Considered and not given a full entry
- **Apt-Serve** (arXiv:2504.07494, Apr 2025; DOI 10.1145/3725394 per the abs page; abstract verified). It uses a hybrid KV + "hidden-state" cache plus a greedy batch-composition scheduler, up to 8.8x effective throughput (13B–66B). Not a P/D-interference/SLO-chunking work, and the hidden cache does not apply to GDN recurrent layers, so it was dropped from the main list.
- **BlendServe** (arXiv:2411.16102, Nov 2024; ASPLOS '26 per the PDF reference line, UNVERIFIED). Offline batch inference with resource-aware prefix-tree ordering, +19–23% vs NanoFlow-DFS. Offline only and pre-2025 arXiv, so dropped.
- **LARS / adaptive chunking** (arXiv:2409.17264): 2024 arXiv ID, not opened, so dropped.
- Found by search, not opened (UNVERIFIED, listed only as leads): "Beyond Greedy Chunking: SLO-Aware Sliding-Window Scheduling" (arXiv:2606.05933), PolyServe (arXiv:2507.17769), AccelGen (arXiv:2503.13737), DynaServe (arXiv:2504.09285), RAPID-Serve (arXiv:2601.11822), "LLM Query Scheduling with Prefix Reuse and Latency Constraints" (arXiv:2502.04677).

---

## 2. Cross-cutting observations for our setting

1. **Mean TPOT turns per-token deadlines into credit.** For request i with k_i tokens emitted, the
   exact condition for the next token is `t_next ≤ t_first_i + L_i·k_i` (worst case: EOS right after it).
   The slack therefore grows by L_i each token. The summary request (up to 1200 tokens) builds a large
   credit. A 128-token question builds little, and its first few tokens are the most fragile.
   None of the TBT papers exploit this. TaiChi and semi-PD use mean TPOT but control it reactively (p90 feedback).
2. **Rough sizes (estimates, to be measured).** Full-attention KV is about 2·8 layers·4 heads·256·2 B ≈ 32 KB/token,
   so ≈ 6.9 GB for a 210K-token document. Under the 24 GiB cap with ~18 GB of BF16 weights, the
   GPU holds at most about one long document's KV unless weights or KV are offloaded. Consequences: prefix residency is
   precious (ordering matters), and duplicated prefill of a document is very expensive (delay hits).
3. **HOL is the main TTFT risk for questions.** If the interference-free baseline for a question is measured
   with its document already cached, its TTFT is short, and so is the 10x limit. A question queued behind
   another document's 70K–210K-token prefill (FCFS and a budget-hogging running prefill) will exceed it.
   The fix is ordering and budget reservation (SLAI, Nexus SPF, FlowPrefill S-EDF), not SM partitioning.
4. **Spatial sharing (Bullet, Nexus, MuxWise, semi-PD, DuetServe)** reports single-GPU gains of 1.09x (Bullet)
   to 1.5–1.9x (Nexus vs vLLM). All of them need multi-stream or layer-wise execution, which conflicts
   with vLLM's CUDA graphs and the GDN kernels in v0.34. Under the 24 GiB cap, MPS overhead (>700 MB per Bullet)
   matters. Green contexts are lighter (~4 MB per MuxWise). Treat this as a phase-2 option.
5. **No admission rejection.** QoServe relegation, SLOs-Serve soft admission and vLLM's `max_num_queued_*` all
   need rewriting as "defer, never drop".

---

## 3. Top 3 actionable ideas for our setting (ranked)

### #1 Mean-TPOT "credit" controller for prefill chunk size and decode-first ordering
(QoServe dynamic chunking + SLOWeave binary search + SLOs-Serve budget-from-deadline + HyGen linear predictor, with the per-token deadline replaced by our exact mean-TPOT deadline.)

- **What, per `schedule()` step:**
  1. For every running decode i, set `D_i = t_first_i + L_i·k_i`. Use L_i = s × (estimated single-run TPOT for that request class), with s ≈ 4–6 rather than 10 as a safety margin for client/stream jitter and baseline variance.
  2. Compute `B = min_i D_i − now − ε`.
  3. Schedule all decodes first (1 token each).
  4. Choose the prefill chunk c as the largest value with `T̂(n_dec, ctx_dec, c, ctx_prefill) ≤ B`. T̂ is a linear or lookup model profiled offline on our A100; it must include the context-dependent attention cost of the 8 full-attention layers and the GDN chunk cost. Find c by binary search, round down to the mamba block alignment, and cap at `max_num_batched_tokens`.
  5. If even the smallest chunk does not fit, run a decode-only step (reuse the existing `defer_prefills` path).
  6. Override (force a chunk) only when a prefill's own TTFT deadline (arrival + s × est. single-run TTFT) is at risk.
- **Expected effect:** it guarantees by construction that no request's mean TPOT exceeds L_i, the most fragile validity condition when questions decode alongside another document's prefill. Because the credit accumulates, chunks can be much larger than a fixed TBT-safe chunk (fewer, larger chunks give better prefill MFU on long contexts), which preserves or raises QPS at heavier private loads. QoServe ablation: dynamic chunking ≈ +20% throughput. SLOWeave: +38–39% goodput on mixed/long workloads vs the best fixed chunk (both under per-token deadlines; credit should give more headroom).
- **Cost in v0.34:** medium, ~200–300 LOC.
  - A subclass of `Scheduler` via `scheduler_cls`.
  - Record `t_first` and `k` per request in `update_from_output` (`scheduler.py:2301`).
  - Replace the static `token_budget`/`long_prefill_token_threshold` logic in `schedule()` (`scheduler.py:735, 770-785, 860, 1382`) with the computed c.
  - Iterate decodes before partial prefills in the RUNNING loop (`scheduler.py:811`).
  - Offline profiling script for T̂.
  - Risk: async scheduling (one step of look-ahead) means B must cover two steps.
- **Zero-code fallback for immediate safety:** set `prefill_schedule_interval=N` plus a moderate `max_num_batched_tokens` sized from a sweep (HyGen's offline budget search).

### #2 Anti-HOL ordering for short cached requests (shortest uncached work first, with aging, and budget reservation)
(SLAI prompt-length ordering, Nexus SPF with aging, FlowPrefill S-EDF, Preble cached-prefix priority, vLLM cache-aware admission.)

- **What:**
  - (a) **Config only:** `long_prefill_token_threshold` = `max_num_batched_tokens` − R, with R ≈ a few hundred to 1–2K tokens. A running long prefill then never consumes the whole step, and newly arrived questions (≈ suffix only after the prefix hit) plus all decodes always get budget. Also `cache_aware_admission_window` ≈ 16–32 with `cache_aware_admission_threshold=0.0`, so questions on the resident document are admitted before a new document's summary.
  - (b) **Small code change:** in the waiting loop, sort the admission window by *uncached* prompt tokens (`num_tokens − get_num_cached_tokens`), minus γ·age for anti-starvation (Nexus). Within a step, serve short cached requests before continuing a partial long prefill.
- **Expected effect:** question TTFT drops from "wait for the whole other document's prefill (many seconds)" to about one step. This removes the most likely TTFT 10x violations. Nexus reports SPF alone cuts TTFT up to 90% vs FCFS; SLAI reports median TTFT −53% and +26% capacity vs Sarathi. Throughput is neutral to positive: a document's prefix stays resident while its questions drain, which avoids evict-and-reprefill under the 24 GiB cap.
- **Cost:** (a) zero code, flags only. (b) ~30–60 LOC, either in `_reorder_waiting_by_cached_prefix` (`scheduler.py:2790`, currently "deepest cached first", which is close but not "least uncached work"), or as a second pass in the running loop. Keep age-bounded starvation so summaries (with loose TTFT limits) still progress.

### #3 Delay-hit deferral for requests whose prefix is still being prefilled
(Strata transient in-flight nodes, adapted to vLLM block hashes.)

- **What:** in the waiting loop (around the prefix-hit lookup at `scheduler.py:~1160-1250`), compare the request's `block_hashes` (`vllm/v1/request.py:238`) with those of RUNNING requests still in prefill (`num_computed_tokens < num_prompt_tokens`). If the matched-but-not-yet-computed span exceeds a threshold (Strata uses 100 tokens; for us ≥ 1 mamba block), skip the request this step with `skip_request` (it keeps its place at the head). It is admitted once the leader's prefill has passed, at which point it gets a full prefix hit including the GDN checkpoint at a block-aligned chunk end.
  - Pair this with leader chunk ends aligned to the mamba block, which is already enforced around `scheduler.py:626-636`.
  - Optionally pin the leader's prefix blocks so they are not evicted before followers run.
- **Expected effect:** in our workload, the next questions of a document often arrive while its summary prefill (70K–210K tokens) is still running. Without deferral, each follower that fits in the KV cache recomputes the uncomputed remainder of the document (seconds to tens of seconds of duplicate GPU time) and holds a duplicate KV copy, risking preemption under 24 GiB. Deferral removes that waste. Strata measured +42% peak throughput from delay-hit mitigation alone when same-context requests are adjacent, which is our case. Followers' TTFT also improves, because waiting for the leader costs less than recomputing. Main impact: QPS at heavy load.
- **Cost:** low, ~50–80 LOC in `schedule()`'s waiting loop plus a hash-to-in-flight-request index maintained on admit/finish. Edge cases: preempted leaders (release the followers) and `scheduler_reserve_full_isl` interplay (followers should reserve only the uncached suffix after the leader finishes).

**Deliberately not in the top 3:** intra-GPU SM partitioning (MuxWise, Bullet, Nexus, semi-PD, DuetServe) and POD-Attention. Both work on SM80, but the cost inside vLLM v0.34 is high (multi-stream or layer-wise execution vs CUDA graphs and GDN kernels; MPS memory under the 24 GiB cap). The reported single-GPU gains (1.09x average in Bullet; POD only accelerates attention in the 8 full-attention layers) are below what #1–#3 should buy. Revisit only if #1 shows TPOT cannot be held at the target load with temporal sharing alone.

# A. SLO-aware / deadline-aware scheduling for per-request TTFT and TPOT validity (update of 2026-12-10)

Survey date: 2026-12-10. Purpose: the v1.3.0 official failure (about 57% of the requests within the SLO under high
load; `docs/forensics/v130_official_failure/README.md`). Scope: mechanisms that keep EVERY request within a multiple of
its own single-run TTFT and TPOT under mixed long-prefill + decode load on ONE GPU, exact computation, causal policy,
no rejection.

Not repeated here (already in `sota_2025/A_slo_scheduling.md`, `qps_deepdive3/C_scheduling_slo.md`,
`qps_deepdive5/A_kv_prefix_slo.md`, `qps_deepdive/D_throughput_scheduling.md`): Sarathi-Serve, Medha, SLOs-Serve,
Niyama / QoServe, SLOWeave, Beyond Greedy Chunking, SLAI, TaiChi, FlowPrefill, Strata, Bullet, Nexus, MuxWise, semi-PD,
DuetServe, POD-Attention, Preble, HyGen, Autellix, Andes, QLM, SCORPIO, Cascade (2608.06557), VTC, Learning-to-Rank,
FastServe, Aladdin, EcoServe, SOLA, Llumnix, InferCept, BatchLLM, OrbitFlow, CacheOPT, Jaillet et al., Ao et al.

Verification legend
- **verified**: the paper page (arXiv HTML, publisher page or the PDF text) was opened today and the fields come from
  it. Pages were read through an automated page-to-text reader; formulas are transcribed from its output. Pages longer
  than 100K characters were read up to that point unless stated.
- **partially verified**: only the abstract / landing page was opened.
- Numbers are the authors' claims on their hardware. Nothing was reproduced.
- "Inference" marks my own reasoning; everything else in a mechanism description is the paper's statement.

Existence check of the families named in the request. Opened today: Tempo (now titled JITServe), AdaServe, TokenFlow,
PolyServe, Past-Future, Apt-Serve. Verified in the earlier local surveys and not re-opened today: Sarathi-Serve, Andes,
QLM, SLOs-Serve, SCORPIO, Niyama / QoServe, HyGen, VTC, Learning-to-Rank.

## 0. What is new for the decisions in front of us

1. **A mean-prediction budget is not a tail guarantee.** VelServe (Nov 2026) measures that schedulers which size the
   prefill work so that the predicted step "just fits" still run 1.4-4.0% of their iterations late (Medha: planned
   0.00%, measured 1.36-3.97%), and that a margin frozen from an offline measurement collapses under load (attainment
   66% -> 36% against 99% -> 96% with an online, tail-ranked margin; H100). Our controller reserves a fixed fraction
   (`SAFETY` 0.85) plus 3 ms (`MARGIN_S`) and drops stall samples from the fit (`slo_controller.py` lines 230-239,
   892). That is the frozen-margin design. Related to H5, H9, scenario C of the forensics record.
2. **Our TTFT projection is at solo speed.** `plan_step` (lines 802-817) projects queued prefill work with
   `model.prefill_time`, i.e. as if prefill ran alone. Kairos projects with the measured running-average prefill
   throughput; PolyServe and the OSDI'26 pipeline paper with the chunk size / throughput predicted next to the running
   decodes. In the staged v1.3.0 W03 burst prefill-carrying steps had 154 s of 239 s (64%), so the projection that
   drives kappa can be optimistic by up to 1.55x (inference from our own split; to be checked on the traces).
   Related to D2.
3. **Overload without rejection has two published answers**: (a) keep serving but move a request that can no longer
   meet its deadline behind the others (VelServe: Moore-Hodgson; Apt-Serve: demote, with a decay instead of zero;
   Kairos: negative slack sorts last); (b) switch the order of the urgent set from deadline-first to density-first
   (ProServe). None of them keeps ordering by a fixed deadline multiple once that multiple is infeasible, which is
   what our fixed EDF factor does (D2).
4. **Deadline definitions in the literature are cold and prompt-scaled, with an absolute floor.** VelServe:
   `max(1 s, 3 x t_solo(P))`, Fairway patience: `max(1 s, 3 x est(len))`, both on the FULL prompt even when a prefix is
   cached; PACE: TPOT target = 5x the single-request decode step; AdaServe: 1.2x baseline; semi-PD / Cascade (earlier
   surveys): 10x solo. No surveyed work defines a per-request TTFT limit relative to a warm (prefix-cached) single run,
   and the two that scale by prompt length add a floor because a multiple of a tiny baseline is not attainable. This
   is context for H6 / H10 and for the organizer questions; it is not evidence about the organizers' reference.
5. **Our allowance formula is re-derived independently three times** (Kairos Algorithm 3, AdaServe, PACE): no change
   needed there. The difference that matters is the anchor: FairBatching / PolyServe / ProServe / QoServe anchor token
   deadlines at `arrival + TTFT_SLO`, the official client at the actual first token, so an early first token earns no
   TPOT credit under our metric.

## 1. Works (34 new entries: 25 verified, 9 partially verified)

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + causal + single-GPU applicable? | What it would change in our scheduler |
|---|---|---|---|---|---|---|---|
| 1 | VelServe: Taming Decode Jitters with Tail-Calibrated Scheduling | arXiv 2611.18392, 13 Nov 2026 | https://arxiv.org/html/2611.18392 | verified (HTML, both halves) | Prefill budget per step `N* = max{N : t_hat(N) + Q <= S_D - delta}`; Q = online rank statistic of step-time residuals at a late-step probability eta derived from the SLO. Shortest-remaining-first prefill under a prompt-scaled TTFT deadline; a request that cannot make its deadline is moved behind the others, still served | Yes (vLLM 0.30 V1 plugin, ~1k lines, one H100) | Replace constant `SAFETY` / `MARGIN_S` by an additive, online, tail-ranked margin; add the infeasible-goes-last rule; size waiting requests by uncached work but keep the deadline on the full prompt (we do the former) |
| 2 | FairBatching: Fairness-Aware Batch Formation | arXiv 2510.14392, 16 Oct 2025 | https://arxiv.org/html/2510.14392v1 | verified | Time budget per batch from the slack of active requests on an "envelope" `arrival + TTFT_SLO + j x TPOT_SLO`; 3-phase packing: urgent decodes, prefill, non-urgent decodes; linear batch-time model `a + b x new_tokens + c x context`, continuously calibrated | Yes for the core (vLLM 0.10.1.1); the PAB variant rejects | Confirms the credit design. New: decodes with slack may be left out of a step (phase 3). Expected small for us (section 3, R7). Envelope anchor does not transfer to the official metric |
| 3 | Kairos: Taming Request Imbalance (SLO-aware scheduling for disaggregated inference) | arXiv 2605.02329 v3, 11 Aug 2026 | https://arxiv.org/html/2605.02329 | verified | Prefill: urgency `(SLO_TTFT - (t_finish_hat - t_arrive)) / SLO_TTFT`, divided by input length; finish time from a simulated clock with the measured running-average prefill throughput. Decode: slack `SLO_TPOT x (n+1) - elapsed - LUT`; rows are left out of a step while slack allows | Partly (built for P/D disaggregation, 8x H200) | Project TTFT with the measured effective prefill rate instead of the solo model (R2). Its decode slack equals our allowance |
| 4 | PACE: Pacing Branch Parallelism in LLM Serving (v1 title "Regulating Branch Parallelism", controller TAPER) | NeurIPS '26; arXiv 2605.06914 v2, 1 Nov 2026 | https://arxiv.org/html/2605.06914 ; https://arxiv.org/abs/2605.06914 | verified (first 100K chars) | Per-step admission of opportunistic work: admit while `T(S) <= T0 + rho x max(0, min_r slack_r - T0)`, rho = 0.8, T0 = step with one token per request; linear step predictor (1.8% MAPE) | Mechanism yes (branches are not our case); SGLang, decode instance, 8x A100-80GB | Evidence for the size of the reserve: attainment >= 99% up to rho 0.8, 94.7% at 0.9, 91.3% at 1.0. Our 0.85 sits between |
| 5 | ProServe: Unified Multi-Priority Request Scheduling | arXiv 2512.12928, 15 Dec 2025 | https://arxiv.org/html/2512.12928v1 | verified (first 100K chars) | Token-level deadline-aware gain; SlideBatching: requests with `remain < gamma x phi(load)` are "urgent" and sorted by gain density, the rest by remaining time (EDF); batch-time model with multiplicative online correction `beta <- theta x beta + (1 - theta) x mean(T_real / T_pred)` | Yes for the engine tier (xLLM, Ascend 910B) | Overload order: density-first inside the urgent set instead of EDF (R3). No dropping: late tokens earn no gain |
| 6 | JITServe: SLO-aware LLM Serving with Imprecise Request Information (v1 title "Tempo: Application-aware LLM Serving with Mixed SLO Requirements") | arXiv 2504.20068 v3, 22 Dec 2025 | https://arxiv.org/html/2504.20068v1 ; https://arxiv.org/abs/2504.20068 | verified (v1 HTML; title from the abs page) | Service gain with a degradation function `min(1, (SLO / metric)^alpha)`; Largest-Service-Density-First; quantile-regression-forest upper bound of the response length, refined while decoding; preempt only if gain > loss; ~10% slots reserved FCFS | Partly (vLLM, 4x A100-80GB). Lengths: our `max_tokens` already bounds them | Nothing directly. "Just enough bandwidth" = our pacing; the degradation function is a softer goal than our rule |
| 7 | TokenFlow: Responsive LLM Text Streaming under Request Burst | EuroSys '26; arXiv 2510.02758, 3 Oct 2025 | https://arxiv.org/html/2510.02758v1 | verified (first 100K chars) | Priority from each client's token buffer occupancy and reading rate; preempt buffer-rich requests; write-through KV to host so preemption is cheap; falls back to FCFS when the sum of rates exceeds capacity | No for the objective (needs a client consumption model; SGLang; RTX 4090 / A6000 / H200) | Nothing: the official metric has no buffer. The write-through idea belongs to the KV-tier track |
| 8 | Past-Future Scheduler for LLM Serving under SLA Guarantees | ASPLOS '25 (pp. 798-813); arXiv 2507.10150 | https://arxiv.org/html/2507.10150v1 ; https://api.crossref.org/works/10.1145%2F3676641.3716011 | verified | Admission by the predicted FUTURE peak memory of the running batch: remaining lengths sampled from the empirical distribution of recent outputs, conditional on tokens already produced; `M* = max_i [sum_{j<=i}(l_p + l_t) + (l_hat_i - l_t_i) x i]`; window 1,000 requests; 3-10% reserve | Yes (LightLLM, A100-80GB) | Predict WHEN a decoding request releases its KV (R6); our peak is prompt-dominated so the admission test itself changes little |
| 9 | PolyServe: Efficient Multi-SLO Serving at Scale | arXiv 2507.17769, 17 Jul 2025 | https://arxiv.org/html/2507.17769 | verified | Deadline SLO (token i due at `TTFT + i x TPOT`); wait-time-aware admission (time a newcomer waits for the running iteration is added); prefill admitted only if the predicted chunk size can be kept for the whole prefill; remaining prefill < 2x budget is finished in one iteration | Single-server parts yes; evaluation is a simulator with H200 profiles | Supports the step cap (D4): a newcomer waits one full step (two with our async launch) before anything else |
| 10 | AccelGen: Heterogeneous SLO-Guaranteed High-Throughput Serving | arXiv 2503.13737, 17 Mar 2025 | https://arxiv.org/html/2503.13737v1 | verified | Token budget `S_b = S_pf x SLO_min / T_pf` from the strictest iteration SLO; queue sorted by remaining time `SLO - waited - est. execution`; one long prompt at a time; batch chosen to fill compute and KV | Yes (8x A100-80GB, OPT / Llama) | Nothing new beyond the 12-04 survey (linear budget scaling is a special case of our model) |
| 11 | Ascendra: Dynamic Request Prioritization | arXiv 2504.20828 v2, 30 Apr 2025 | https://arxiv.org/html/2504.20828 | verified | Two instance pools; requests close to their TTFT limit are offloaded to a high-priority instance; regression prefill predictor (< 10% error after ~5 min of data) | No (needs >= 2 instances) | Nothing |
| 12 | AdaServe: Accelerating Multi-SLO Serving with SLO-Customized Speculative Decoding | EuroSys '26; arXiv 2501.12162 v2 | https://arxiv.org/html/2501.12162v2 ; https://www.pdl.cmu.edu/PDL-FTP/BigLearning/AdaServe_EuroSys_26_abs.shtml | verified (scheduling part) | Per-step token requirement `A(r) = (l_i + t_step) / TPOT_i - o_i` (mean TPOT from the first decoding step); requests with the largest requirement are served first | Scheduling formula yes; the system needs a draft model (forbidden) | Nothing: same invariant as ours, expressed in tokens |
| 13 | Apt-Serve (scheduling part; listed at abstract level on 12-04) | SIGMOD (PACMMOD), DOI 10.1145/3725394; arXiv 2504.07494 | https://arxiv.org/html/2504.07494 | verified (first 100K chars) | Value = pending time (since arrival or since the last token) minus a memory-cost term; greedy value-per-memory batch (2-approximation claimed); a request that already violated is demoted (value near zero, or x0.4 decay to limit starvation of ~10% of requests) | Scheduling yes; the hidden-state cache does not apply to GDN | Second source for "demote the doomed, do not drop" with a decay (R3) |
| 14 | Revisiting Pipeline Parallelism for LLM Serving (Hwang, Ahn) | OSDI '26, pp. 1803-1819 | https://www.usenix.org/conference/osdi26/presentation/hwang ; https://www.usenix.org/system/files/osdi26-hwang.pdf | verified (PDF text) | Predictive chunk size: latency model = offline linear part + online attention part `b0 x sum(L_past x L_pre) + b1 x sum(L_pre^2) + b2 x sum(L_dec)` updated by recursive least squares with forgetting; TPOT SLO gives the upper bound on the chunk, the prefill throughput needed for TTFT (arrival-matching rate + backlog / remaining budget) the lower bound; if no chunk satisfies both: overload, take the largest chunk within TPOT | Chunk rule yes; the system is 4x A100-40GB pipeline parallelism on SGLang | Add an arrival-rate term to the TTFT pressure (R5). Their overload choice (TPOT wins) is the opposite of our kappa escalation |
| 15 | Pascal: Phase-Aware Scheduling for Reasoning LLMs | arXiv 2602.11530, 12 Feb 2026 | https://arxiv.org/html/2602.11530v1 | verified (first 100K chars) | Reasoning phase in a high-priority queue, answering phase low; a token pacer releases buffered answer tokens at a steady rate | No: output pacing of produced tokens is stream shaping (forbidden for us); multi-instance simulator | Nothing |
| 16 | Beyond Prediction: Tail-Aware Scheduling for LLM Inference | ICML 2026; arXiv 2606.18431 | https://arxiv.org/html/2606.18431 | verified | Prediction-free priority `Phi = arrival - b_gamma(attained work)`, gamma estimated online from the P95 / P99 gap of recent latencies; preemption only at geometric work thresholds with hysteresis. Claim: SRPT with perfect length knowledge has poor P99 | Yes (8x A100-80GB and others) | Caution against pure shortest-first as the default order; bounded priority-revision points are a way to limit reordering churn |
| 17 | Fairway: Load-Aware KV Cache Reuse for Prefill Scheduling | arXiv 2611.02082, 1 Nov 2026 | https://arxiv.org/html/2611.02082 | verified | Score `h_r / c_r + wait_r / SLO_r` (h cached prefix, c uncached work, `SLO_r = max(1 s, 3 x est(len_r))`); a reuse-first lane and an arrival-order lane merged by work charges (w = 4), recomputed every step; bound: work placed ahead of the oldest request <= c_o / w plus one request | Yes (vLLM 0.16.0, one A6000, prefill only) | Explicit bound for "ready follow-ups first" against the oldest cold document (R8). Does not treat a prefix that is still in flight |
| 18 | LLM Query Scheduling with Prefix Reuse and Latency Constraints (k-LPM) | NeurIPS 2025; arXiv 2502.04677 v3, 1 Jan 2026 | https://arxiv.org/html/2502.04677v3 ; https://proceedings.neurips.cc/paper_files/paper/2025/hash/878bbdf6227315995c207561211ddb53-Abstract-Conference.html | verified | Deciding whether an order meets a TTFT bound with prefix reuse is NP-hard (3-PARTITION). k-LPM: serve the oldest query, then k-1 greedy longest-prefix picks. For (user)(doc) queries: max TTFT of k-LPM <= T + n(u/k + d - s/k), below LPM and FCFS w.h.p. | Yes (SGLang 0.4.1; 8x A100, Llama-3.1-8B, 8k prompts, 4 per prefix) | Supports book-major order with a periodic oldest-first pick. Model assumes only the last prompt is cached; no in-flight prefix |
| 19 | Locality-aware Fair Scheduling in LLM Serving (DLPM, D2LPM) | arXiv 2501.14312, 24 Jan 2025 | https://arxiv.org/html/2501.14312v1 | verified (first 100K chars) | Longest-prefix-match order restricted to clients with a positive deficit counter; refill by a quantum when all are non-positive; service gap between backlogged clients <= 2(U + Q) | Yes technically (SGLang; A100-80GB, A10G); needs client identities | Nothing (one client). The quantum is the same device as Fairway's work charge |
| 20 | AlignedServe: Prefix-aware Batching | arXiv 2605.23389, 22 May 2026 (DOI 10.1145/3802009 shown) | https://arxiv.org/abs/2605.23389 | partially verified (abstract) | Decode batches grouped by similar KV length: a long-context row slows the whole step; GPU prefetch of KV for another GPU | Grouping idea yes; system is multi-GPU | Same observation as our per-row context cost; see R7 |
| 21 | QUARTZ: Quantile-Aware Routing and Queueing for TTFT SLOs | Findings of ACL 2026, pp. 37886-37896 | https://aclanthology.org/2026.findings-acl.1888/ ; https://aclanthology.org/2026.findings-acl.1888.pdf | verified (PDF text) | Router predicts the alpha = 0.95 quantile of prefill time (tree model), not a point estimate; queue key `s_alpha + lambda x arrival + beta x fairness`; online residual calibration; falls back to FIFO when under-coverage exceeds delta = 0.05 | Predictor / watchdog yes; the system is a 4-GPU router (SGLang, 4x RTX 6000) | Coverage watchdog for our step model with a conservative fallback mode (part of R4) |
| 22 | GKE Inference Gateway: predicted-latency-based routing (llm-d) | Product documentation, Preview; no date on the page | https://docs.cloud.google.com/kubernetes-engine/docs/how-to/use-predicted-latency-based-routing | verified | XGBoost TTFT and TPOT models retrained continuously on completed requests; stratified bucketing over a sliding window so rare regimes are not forgotten; SLO headroom tiers; heuristic fallback during warm-up; sheddable requests get 429 | Predictor design only (multi-pod router) | Keep rare step shapes in the fit window (our window is the last 400 steps of any shape) |
| 23 | Revisiting Service Level Objectives and System Level Metrics in LLM Serving (v1: "Revisiting SLO and Goodput Metrics") | arXiv 2410.14257 v2, 29 Oct 2025 | https://arxiv.org/html/2410.14257v2 | verified | TTFT + TPOT constrains only the first and the last token (a mid-response stall is averaged out); TTFT + TBT is tightened by early tokens; holding tokens back improves tail TBT without helping the user; proposes "smooth goodput" (tokens minus a penalty on the maximum lag behind a reading-speed line) | Metric paper (one A100-SXM4-80GB, vLLM 0.6.3) | Confirms that the official metric rewards exactly the credit spending we do, and names output-delay tricks as gaming (we do not use them) |
| 24 | Benchmarking Terminology for LLM Serving | IETF Internet-Draft draft-gaikwad-llm-benchmarking-terminology-00, Jan 2026 (individual draft, no formal standing) | https://datatracker.ietf.org/doc/html/draft-gaikwad-llm-benchmarking-terminology-00 | verified (first 100K chars) | TPOT = (E2E - TTFT) / (output tokens - 1), undefined for one token; several tokens in one packet give near-zero gaps; prefix-cache population is a warm-up effect to exclude or report separately; goodput = throughput x attainment; >= 1,000 samples for a P99 | Reference only | Wording for the organizer questions on tiny answers (H10) and on the cold / warm reference (H6) |
| 25 | From Day 0 to Production SLAs: Serving GLM-5.2 on 24 B300 GPUs with vLLM | vLLM blog, 23 Jul 2026 | https://vllm.ai/blog/2026-07-23-glm-5.2-nvfp4-b300-pd | verified | A step whose rows are not uniform loses the full CUDA-graph path and falls back to piecewise / eager execution: mean TPOT ~40 ms -> ~22 ms after padding the odd row (PR #45237); a cold Triton JIT spike fixed by adding the kernel to warm-up (PR #47285) | Observation applies to any vLLM deployment; theirs is P/D-disaggregated | H9: list which of our step shapes leave the captured graph path; same class of problem as the open JIT item of the image audit |
| 26 | Throughput-Optimal Scheduling Algorithms for LLM Inference and AI Agents | arXiv 2504.07347 v3, 18 May 2026 | https://arxiv.org/abs/2504.07347 | partially verified (abstract) | Queueing model with batch time; work-conserving policies are throughput-optimal; Orca and Sarathi-Serve are, vanilla vLLM and FasterTransformer are "not maximally stable" | Theory | Banking (deliberate decode-only steps) is not work-conserving in prefill tokens; keep it justified by measured fixed cost only |
| 27 | Scheduling the Unschedulable: Taming Black-Box LLM Inference at Scale | arXiv 2604.06970, 8 Apr 2026 | https://arxiv.org/html/2604.06970v1 | verified | Client-side: deficit round robin across classes, score `w1 x wait / cost - w2 x size + w3 x urgency`, overload ladder defer -> reject long; symmetric predictor-noise sweep up to +-60% | No (client side, mock provider, uses rejection) | Nothing |
| 28 | SLICE: SLO-Driven Scheduling for LLM Inference on Edge Devices | arXiv 2510.18544 v3, 18 Nov 2025 | https://arxiv.org/abs/2510.18544 | partially verified (abstract) | Utility-maximising request selection plus dynamic control of token generation rates per SLO | Unknown (details not read) | - |
| 29 | HFX (HyperFlexis): Joint Design for Multi-SLO Serving and Fast Scaling | arXiv 2508.15919 v3, 23 Apr 2026 | https://arxiv.org/abs/2508.15919 | partially verified (abstract) | Scheduler estimates per-request budgets and prioritises so new and in-flight requests meet SLOs; fast weight transfer for scaling | Scheduler part possibly; details not read | - |
| 30 | SLO-Aware Scheduling for LLM Inferences (simulated annealing) | arXiv 2504.14966 v2, 12 Jun 2025 | https://arxiv.org/abs/2504.14966 | partially verified (abstract) | Simulated annealing over the priority sequence from SLO, input length and possible output length | Yes in principle | Nothing we would adopt (a search where our order has a closed form) |
| 31 | HALO: From Overloaded to Guaranteed (multi-SLO, LoRA, on-premise) | arXiv 2610.04956, 4 Oct 2026 | https://arxiv.org/abs/2610.04956 | partially verified (abstract) | SM partitioning for base / LoRA overlap; scheduler by request-level slack, idle budget used for traffic shaping | No (LoRA; SM partitioning) | - |
| 32 | ConfluxServe | arXiv 2610.37810, 27 Oct 2026 | https://arxiv.org/abs/2610.37810 | partially verified (abstract) | Different parallelism for prefill and decode operators inside one batch; cluster goodput under TTFT / TBT | No (multi-GPU parallelism) | - |
| 33 | LMETRIC: Simple is Better: Multiplication May Be All You Need for LLM Request Scheduling | OSDI '26; arXiv 2603.15202 v3 | https://arxiv.org/abs/2603.15202 | partially verified (abstract) | Router score = new prefill tokens x instance batch size | No (multi-instance routing) | - |
| 34 | Beyond Binary Priorities: Multi-Tier SLA Scheduling | arXiv 2608.16336, 17 Aug 2026 | https://arxiv.org/abs/2608.16336 | partially verified (abstract) | Llumnix priorities extended to N tiers, in the Vidur simulator | No (multi-instance, simulator) | - |

### 1.1 How these works define the SLO, attainment and long-prompt TTFT

| Work | TTFT limit | Decode limit | A request passes if | Capacity metric |
|---|---|---|---|---|
| VelServe | `max(1 s, 3 x t_solo(P))`, P = full prompt, idle engine; prompts up to 64k-120k tokens | each request's own P99 gap <= 150 ms (variants: worst gap, end-to-end) | both | highest rate with >= 90% attainment |
| Fairway | patience `max(1 s, 3 x est(len))` (scheduling parameter, full prompt) | - (one output token) | reports p50 / p99 / worst TTFT; "starving" = worst > 3x p99 | - |
| FairBatching | fixed TTFT SLO | maximum TPOT over the request's tokens against the envelope | both | RPS x fraction passing |
| PolyServe, ProServe | token i due at `TTFT + i x TPOT` from arrival | same line | all token deadlines (ProServe also reports a per-token gain ratio) | rate at ~90% attainment |
| Kairos, Ascendra, AdaServe | fixed (Kairos 4-8 s, Ascendra 1-3 s); AdaServe: none stated | MEAN gap per request (Kairos 15-50 ms, Ascendra 150 ms; AdaServe 1.2x baseline for one class) | both (AdaServe: TPOT only) | attainment at a rate |
| PACE | - | 50 ms = 5x the single-request decode step (Qwen3-32B) | deadline per token "derived from the SLO" (formula not in the text read) | goodput at >= 95-99% attainment |
| Past-Future | P99 TTFT < 10-15 s | P99 of the maximum gap (MTPOT) < 1.5-5 s | both | goodput |
| Apt-Serve | fixed (0.5-5 s) | per-request P99 gap | both | highest rate at 60-90% attainment |
| IETF draft | - | TPOT = (E2E - TTFT) / (n - 1), undefined for n = 1 | "all declared SLOs" | goodput = throughput x attainment |

Observation (mine): every attainment target above is 60-99%; none is all-or-nothing, and none takes a warm-cache
single run as the per-request baseline. The official rule is stricter on both counts than anything these schedulers
were designed for, which is why their margins (rho 0.8, alpha 0.99) are lower bounds for us, not targets.

## 2. The most applicable items in detail

### 2.1 VelServe (arXiv 2611.18392): tail-calibrated budget, prompt-scaled deadlines, infeasible requests last

Paper's mechanism.
- Cost model `t = a + c_p x p + c_d x b + g x sum(C_i x k_i) + eps` (p prefill tokens, b decodes, context term).
- Budget: `N* = max{N : t_hat(N) + Q <= S_D - delta}`; delta covers token delivery. The allowed share of late
  iterations is `eta = beta x (1 - alpha) x (k + 1) / o_bar` (beta 0.5, alpha 0.99, k = late gaps tolerated per request,
  o_bar = mean output length; with o_bar = 300, eta ~ 1.7e-5). Proposition 1: the expected fraction of requests that
  violate is then <= beta x (1 - alpha), by linearity of expectation and Markov, with no independence assumption
  between iterations.
- Online estimator, every 500 iterations: Huber regression of the model on the last 8k iterations, regularised towards
  the offline fit; residuals over the last 200k decode-carrying iterations; Q = the residual exceeded by a share
  `eta + f_min` of the window, where f_min is the share of stalls that would break the target even with the smallest
  budget (so stalls nothing can absorb do not inflate Q); a floor Q0 from an offline run until the window holds 3 / eta
  samples; the budget drops at once and rises only after two consecutive proposals above 1.05x; the reference load is
  the P90 decode count and P95 context, kept at the heaviest load seen; "TBT SLO infeasible" is flagged when the
  budget reaches its minimum.
- Order: after the decodes, chunks of the prompts with the least remaining work; a shorter arrival preempts at a chunk
  boundary; requests are sized by UNCACHED work (block-hash lookup) while the TTFT deadline stays on the full prompt.
  Proposition 2: with linear context-free cost, shortest-remaining-first minimises the sum of TTFTs. A request that
  could no longer meet its deadline on an idle engine is moved behind the others and still served (Moore-Hodgson).
  Stated bound: shorter work may use about `1 - 1/kappa` of the prefill capacity (two thirds at kappa = 3) before long
  prompts time out; promotion near expiry was tested and did not recover them.
- Numbers (one H100 NVL, vLLM 0.30.0, Qwen3-8B / DeepSeek-V2-Lite / DeepSeek-V4-Flash; "Mixed" workload: 75% prompts
  128-2k, 20% 8k-32k, 5% 64k-120k tokens, outputs 64-512): late iterations planned / measured: Niyama 1.71 / 2.15%,
  Medha 0.00 / 1.36% (Qwen3-8B), up to 3.97%; VelServe 0.00 / 0.00-0.02%. Q starts at 2.3 ms and rises to ~50 ms under
  load. Frozen offline margin 9.4 ms: attainment 66.4 / 47.6 / 35.6% at 0.6 / 1.0 / 1.4 req/s against 99.3 / 99.6 /
  96.4% online. Medha given VelServe's 48 ms margin: 100 / 92.2 / 59.2%. Goodput 2.4-2.9x the strongest baseline.
  Host stalls up to ~100 ms. Code: promised, no URL.

Mapping to our controller.
- Paper's claim: a margin must be an absolute, online tail statistic of the step residual; a mean fit and a frozen
  margin lose most of the attainment under load. Our reserve is `allow x 0.85 - 3 ms` (line 892), the fit trims
  stalls (> 2x the fit) and the residual deque (`StepModel.err`) is logged only.
- Inference: a multiplicative reserve is smallest exactly where it is needed. A request with 2-8 tokens has an
  allowance of tens of ms, so its reserve is a few ms; a summary with a banked second of allowance reserves 150 ms it
  does not need. An additive reserve Q (ms) from the residuals of mixed steps inverts that.
- Inference: for an all-or-nothing rule Proposition 1 has to be read with `beta x (1 - alpha)` close to 1 / (number of
  requests), i.e. eta of the order of 1 / (number of allowance-bound steps in a run; W03 has 4,996 steps). In
  practice that is the windowed maximum of the non-stall residuals, with f_min-type stalls handled by keeping the
  allowance of young requests unspent (decode-only steps for the first tokens).
- Their TTFT rule (deadline on the full prompt, size by uncached work, floor 1 s) is the cold-type reference of our
  R1 / R3; under it our follow-ups are trivially on time once their book is cached. Under a warm reference it does
  not help (the `prefix_in_flight` class stays unavoidable).
- `1 - 1/kappa`: with a 10x rule the same argument gives 90% (my arithmetic on their formula): shortest-first is safe
  for the long documents unless shorter work takes more than ~90% of the prefill capacity.

### 2.2 FairBatching (arXiv 2510.14392): time budget from slack, three-phase packing

Paper's mechanism (Algorithm 1). `token_ddl(i, j) = arrival_i + ttft_slo + tpot_slo x j`; `slack_i` = deadline of the
next token minus now; `init_time_budget = max(min_i slack_i, min_i tpot_slo_i)`; the step may cost
`init_time_budget - a` under the model `batch_time = a + b x total_new_tokens + c x total_context` (offline fit,
continuously calibrated; error ~+-1.3% against ~+-5.2% for a token-count budget). Packing: (1) decodes with
`slack < init_time_budget + min_tpot_slo`, (2) all prefill, chunked to the largest size that fits, (3) the remaining
decodes; each group by ascending slack. The paper's argument against TBT: producing tokens early makes later gaps
look worse ("non-monotonic"), so slack must be tracked against a fixed line. The core scheduler rejects nothing;
the PAB variant rejects at admission and counts rejections as violations. Numbers: P99 TTFT 4,585 -> 1,998 ms
(2.29x; Qwen3-14B on one H20-96GB, QwenTrace, 2.5 req/s); single-node peak goodput +20.0% over the best of
vLLM-vanilla / vLLM-Sarathi; LLaMA-3.1-8B on one A800-80GB. Built on vLLM 0.10.1.1; no code.

Mapping. Paper's claim: decodes accumulate slack while prefill misses TTFT, and a decode-first rule wastes it; that
is the premise of our allowance. Two differences. (a) Their line starts at `arrival + ttft_slo`, so unused TTFT
budget becomes decode slack; the official client starts the TPOT clock at the actual first token, so this credit
does not exist for us. (b) Phase 3 leaves slack-rich decode rows out of a prefill-carrying step. Inference: on our
model the saving is the row's context term (prior `c3` = 12.6 ms per Mtok of decode context, i.e. ~2.5 ms for a
200K-token row) against a 73.5 ms / Ktok prefill cost: ~34 prefill tokens per gated row per step. Small (R7).

### 2.3 Hwang and Ahn, OSDI '26: predictive chunk size with a TTFT-derived lower bound

Paper's mechanism (section 4.1.2, read from the PDF). Per-iteration latency `T_iter = T_offline + T_online`,
`T_offline = a0 x N_tokens + a1` (profiled for 128-2,048 tokens), `T_online = b0 x sum(L_past x L_pre) + b1 x
sum(L_pre^2) + b2 x sum(L_dec) + eps`; b0-b2 are updated every iteration from the previous iteration's measured
latency with recursive least squares and a forgetting factor (chosen over gradient steps because the features differ
by orders of magnitude). For each candidate chunk size the scheduler predicts latency and throughput; candidates
whose latency exceeds the TPOT SLO are discarded (upper bound); the lower bound is the smallest chunk whose predicted
prefill throughput reaches the required rate = arrival-matching throughput (request rate and token distribution over
a sliding window) + (prompt tokens of waiting requests past a freshness threshold) / (TTFT SLO - average waiting
time). The smallest feasible chunk is taken (their goal is fewer pipeline bubbles). If no candidate satisfies both,
"the system is considered overloaded" and the largest chunk within the TPOT SLO is used. Evaluation: Qwen2.5-32B / 14B
on 4x A100-40GB with pipeline parallelism, SGLang; TTFT 2,000 ms / TPOT 200 ms budgets.

Mapping. Paper's claim: a reactive (feedback) chunk rule lags and a predictive one needs the TTFT side expressed as a
required prefill THROUGHPUT that includes the arrival rate. Our pressure term looks only at the work already queued
(lines 804-817), so under sustained Poisson load kappa rises after the queue has formed. Inference: adding the
arrival-matching term is causal (past arrivals only) and makes the controller raise the prefill share one queueing
delay earlier (R5). Their choice in overload (TPOT is kept, TTFT is given up) is a policy choice, not a result; ours
spends TPOT margin up to a cap, which is the right direction for a rule that fails on either metric.

### 2.4 Kairos (arXiv 2605.02329): finish-time prediction with measured prefill throughput

Paper's mechanism. Prefill queue: `urgency = (SLO_TTFT - (t_finish_hat - t_arrive)) / SLO_TTFT`, divided by the input
length; `t_finish_hat` from a simulated FCFS clock over the queued requests, `d = remaining_prefill_tokens / mu_prefill`
with mu_prefill a running average of the prefill throughput actually achieved, recomputed every step so prefix hits
are reflected; requests with negative slack sort last (not dropped). Decode: `s_r = TPOT_SLO x (n_gen + 1) - (t_now -
t_first) - LUT[1, seq_len]` (Algorithm 3; the paper's Eq. 2 differs slightly, an inconsistency in the paper); rows
are added to the step in ascending sequence length while the LUT step time stays within the smallest slack and
throughput rises. LUT profiled offline (100 runs per entry), updated online with running means. Evaluation: 8x H200,
MiniMax-M2.5 (TP4 + TP4) and Qwen3-VL-8B (1 + 1 GPU), one production trace of 1,000 requests; DistServe baseline; up
to +23.9% TTFT, +27.1% TPOT, +33.8% joint attainment (the paper mixes relative and percentage-point gains). Single
author, preprint, no code.

Mapping. (a) Their decode slack is our `Delta_i` including the anchor at the first token and the mean-TPOT metric: an
independent derivation, nothing to change. (b) Their projection uses measured throughput (on a prefill-only
instance, so applying it to a co-located engine is my transfer); ours uses `model.prefill_time` at the full budget,
which ignores decode-only steps, allowance-limited chunks and KV waits.
Inference from our own numbers: in the staged v1.3.0 W03 burst prefill-carrying steps were 154 s of 239 s, so work
that spans the burst is projected up to 1.55x too early; `worst / TTFT_TARGET` then under-reads the pressure by the
same factor (R2). Not measured: needs the projection logged next to the realised TTFT.

### 2.5 PACE (NeurIPS '26, arXiv 2605.06914): how much of the slack may be spent

Paper's mechanism. Protected baseline `T0 = T(S0)` (every active request advances one token). Residual slack
`B_t = max(0, min_r (d_r(t) - t) - T0)`. A widened step S is admitted only if `T(S) <= T0 + rho x B_t`, rho = 0.8;
the plan is rebuilt from scratch every step; greedy by utility per added time. Linear step-latency predictor in the
number of sequences and aggregate context, 1.8% MAPE for batch 1-512, refit periodically. Misprediction: an
over-admitted step consumes slack, B_t shrinks at the next step, and the `1 - rho` reserve absorbs the error.
Ablations (Qwen3-32B, 8x A100-80GB, TP 8, SGLang decode instance, TPOT target 50 ms = 5x the single-request decode
step): no slack budget: 48% attainment; constant predictor: 96% attainment but 1.12x goodput instead of 1.77x ("the
predictor contributes throughput, not safety"); no per-step replanning: 82%; rho 0.8: >= 99%, 0.9: 94.7%, 1.0: 91.3%.
Code: github.com/Swapnil-Gandhi/PACE (link from the abs page; repository not opened).

Mapping. Same structure as our step: decodes are the protected baseline, prefill tokens are the opportunistic width.
Paper's claim: safety comes from the reserve and from replanning, throughput from the predictor. Inference: their
rho sweep is on a 99%-type target with per-token deadlines; for a 100% rule a reserve of 15% of the allowance (ours)
has no published support, and their form applies the fraction to the slack ABOVE the baseline step, ours to the whole
allowance (ours is the more conservative of the two for the same number, so the comparison is not one-to-one).

### 2.6 Overload without rejection: ProServe, Apt-Serve, VelServe

- ProServe (arXiv 2512.12928). Gain `f_TDG(r) = sum_i w_r(i) x 1[t_{r,i} < deadline_{r,i}]`, `deadline_{r,i} = TTFT_SLO
  + (i - 1) x TPOT_SLO`. SlideBatching: `t_budget = max(t_min, eta)`; a request is Urgent if `r.remain < gamma x phi(r,
  Q)`, with `phi` the queued execution time scaled by `t_budget / (t_budget - t_c)`; Urgent requests are sorted by
  density `w_r x (output_len + 1) / r.exec`, Normal ones by remaining time; the boundary moves with the queue load.
  Step model `T_p = a_p x l_q^2 + b_p x l_q x l_kv + c_p x l_q`, `T_d = a_d x l_kv + b_d`, corrected online by
  `beta <- theta x beta + (1 - theta) x mean(T_real / T_pred)` (MAPE ~4.5%). Nothing is dropped; the paper argues that
  discarding forfeits all future gain. Up to +35% gain and +52% attainment (xLLM engine, Ascend 910B NPUs, Qwen2-7B /
  Qwen3-32B).
- Apt-Serve (SIGMOD). A request that has already exceeded its SLO gets a near-zero value so it stops blocking the
  ones still within; zeroing starves ~10% of the requests, a decay factor (0.4 in their example) keeps the tail in
  check while still beating FCFS on attainment (A100-40GB, OPT-13B / 30B / 66B).
- VelServe: the infeasible request goes behind the others (section 2.1).

Mapping. Our order is EDF with a fixed factor (`edf_reorder`, lines 331-360; 10 in v1.3.0, 7 in the v1.3.1
candidate). Papers' claim: when not all deadlines can be met, deadline-first spreads the lateness, and the answer is
to protect the set that can still pass. Inference specific to our rule: lateness measured in seconds beyond a 7x
deadline hits short documents hardest in ratio terms (2 s late is +0.1x for a 20 s prefill and +2x for a 1 s one),
so an infeasible fixed factor is the worst case for max ratio. Two regimes follow: while a factor below the limit is
feasible, order by the smallest feasible one (R1); when none is, switch to protecting the largest set (R3). In our
workload one cold document carries about five follow-ups, so "density" must count the requests that depend on a
document, not the document alone.

### 2.7 Prefix-aware order: Fairway and k-LPM

- Fairway (arXiv 2611.02082). Score `s_r = h_r / c_r + wait_r / SLO_r`, `c_r = max(1, len_r - h_r)`, `SLO_r = max(1 s,
  3 x est(len_r))` on the full prompt ("becomes urgent after waiting about three times its own prefill time, and never
  sooner than one second"). Two orders over the same queue (score-descending and arrival) are merged by work charges:
  `A = w x c(Fast[1])`, `F = c(Fair[1])`; take Fast if `A <= F` and add `w x c_r`, else Fair and add `c_r`; w = 4, token
  budget 2,048 per step, charges restart every step. Lemma 1: the work placed ahead of the oldest request o is at
  most `c_o / w + c_{a_k} - c_{a_1}`. Results (vLLM 0.16.0, one A6000, Llama-3.1-8B, prefill only, prompts 0.3-16k,
  cache holds 1/4-1/3 of the reusable blocks): p99 TTFT up to 8.6x lower than LPM / k-LPM / RAGCache / PEEK / Preble;
  in spikes median 0.82 s against FCFS 5.1-5.9 s. Stated limits: requests above ~w x B uncached tokens are not bounded
  within a step; under persistent overload with little reuse the median is worse than LPM. Nothing on a prefix that
  another running request is still computing.
- k-LPM (NeurIPS 2025). Completion model `R(j_k) = max(R(j_{k-1}), t_{j_k}) + (1 + c_attn x |x|)(|x| - Overlap(x,
  x_prev))`; deciding feasibility of a TTFT bound is NP-hard. Algorithm: oldest query first, then k - 1 greedy
  highest-hit picks. For n (user)(doc) queries with user prefix u shared by k queries, unique part d, arrival spacing
  s: max TTFT of LPM >= T + (1 - eps) n (u/k + d), FCFS >= T + (1 - eps) n (u + d - s), k-LPM <= T + n (u/k + d - s/k).
  Experiments: SGLang 0.4.1, 8x A100, Llama-3.1-8B, 8k prompts, 4 per prefix; k = 2 best over a wide rate range (no
  percentage given). The model caches only the last prompt and is non-preemptive.

Mapping. Our structure is the paper's (user)(doc) tree with u = 70K-210K tokens, d = a few hundred, k ~ 6: u/k
dominates, so serving all siblings of the resident book before the next cold book is the right side of the bound,
and Fairway's lemma says the ready follow-ups may be served first as long as their total work stays under `c_o / w`
of the oldest cold document. With c_o = 70K-210K and w = 4 that is 17K-52K uncached tokens: about 60-170 follow-ups
of 300 tokens, or 4-13 at our 4,096-token `READY_MAX_TOKENS` limit. The bound therefore does not bind at the sample's
mix (inference). Neither paper covers waiting for an in-flight prefix: our sibling hold stays supported only by
Strata.

### 2.8 Predictor calibration as a monitored quantity: QUARTZ (and the GKE latency predictor)

Paper's mechanism (QUARTZ, PDF text). The router predicts the alpha-quantile (0.95) of the prefill time from
router-visible features with a small tree model trained offline; online it keeps the model fixed and applies a
bucketed residual correction (conformalised quantile regression is cited as the basis); routing score = expected
backlog + quantile prefill + a penalty; queue key `k = s_alpha + lambda x arrival` plus a fairness term; residuals
between realised and predicted quantiles are monitored and, when under-coverage exceeds delta = 0.05, traffic falls
back to FIFO with least-loaded routing. Numbers (4x RTX 6000, one SGLang worker per GPU, 7B / 14B / 32B): raw q0.95
coverage 0.887 -> 0.944 after calibration; mean signed residual under a low-reuse shift -287 ms -> -71 ms; replacing
the quantile by a point estimate "significantly hurts" the tail; removing calibration + fallback under a low-reuse
shift: SLO success 73.1% -> 65.7%. P99 TTFT on Mixed 4,547 -> 3,216 ms against FIFO least-loaded (14B). The GKE predicted-latency router
retrains XGBoost TTFT / TPOT models continuously and uses "stratified bucketing over a sliding window so that rare
traffic regimes are not forgotten"; it falls back to heuristics during warm-up.

Mapping. Paper's claim: underestimation is the harmful direction and has to be measured as coverage, with a fallback
when coverage is lost. We log the median absolute relative error only (`summary()`), which cannot show a one-sided
tail; the A100 40GB PCIe of the evaluator has never been measured (H5). Inference: the same watchdog on our step
model (share of mixed steps whose duration exceeded prediction + reserve over the last few hundred) gives a causal
signal for "this host is not the one the prior was fitted on" and a trigger for a conservative mode (R4). The GKE
note applies to our 400-step window: after a long decode-only stretch the window holds few mixed steps, exactly when
the next cold chunk must be predicted.

## 3. Ideas we have not implemented, ranked by expected effect on the worst TTFT / TPOT ratio under burst load

Checked against `src/hermes/scheduler/slo_controller.py` on `research/bubble-1210` (S7 options included). Thresholds
in the predictions are test criteria I propose, not results. In a capacity-bound burst no order can go below the
minimum feasible stretch; R1-R3 make the controller reach it, know it, and fail gracefully above it.

**R1. Minimum-feasible-stretch order with kappa equalisation** (inference; builds on FairBatching's prefill / decode
fairness, VelServe's prompt-scaled deadlines and Kairos' clock; classical max-stretch scheduling is the theory, see
section 4). For the known queue (running prefills + waiting window), bisect the smallest factor f* for which the
order by `arrival_i + f x ref_i` meets every deadline under an interference-aware clock (R2); order by the deadlines
at f* instead of a fixed 7 or 10; set kappa so that the TPOT multiple it implies equals f* (bounded by the cap),
iterating two or three times because a larger kappa raises the prefill rate and lowers f*. Addresses D1 / D2: both
ratios are driven to the same, smallest feasible value instead of TTFT riding the limit while TPOT has room (W03:
TTFT 8.3-9.7x, TPOT 5.25-6.0x) or the reverse.
- Prediction (simulator, then A100): on S02 (W03 burst), S03 at 0.2 / 0.4 req/s and S11, `max(worst TTFT ratio, worst
  TPOT ratio)` under R1 is <= that of every fixed arm (v1.3.0, v1.3.1, a1, a2, a3, k5, e8) on every workload and lower
  by >= 0.5x on at least one. Refuted if any fixed arm beats it by > 0.2x on any workload.
- Second prediction: at 0.1 req/s f* stays < 3 and the order equals FCFS in >= 90% of the reorders (a fixed factor of
  7-10 lets a short late arrival overtake an old long document there).

**R2. Interference-aware TTFT projection** (Kairos Algorithm 2, PolyServe section 4.7, Hwang and Ahn). Replace
`model.prefill_time` in the pressure projection by remaining tokens / effective prefill rate, where the rate is the
measured prefill tokens per wall second over a sliding window while decodes run (or the model's allowance-limited
rate), plus the KV wait of R6. Prerequisite of R1.
- Prediction (existing A100 traces, no GPU needed if the projection is recomputed offline from the step trace): for
  cold documents admitted while at least one decode runs in W03, realised TTFT / projected TTFT at admission is >= 1.3
  with the current projection and within 0.9-1.1 with the effective-rate projection. Refuted if the current
  projection is already within 1.1 (then D2 is not a projection problem).

**R3. Overload mode: protect the largest passable set, defer the rest** (VelServe Moore-Hodgson, ProServe density,
Apt-Serve demotion with decay). When f* exceeds the limit times the safety factor: walk the deadline order, and
whenever the clock passes a deadline move the document with the largest remaining work per dependent request
(document + its queued follow-ups) to the back; it is still served. Applied against the cold-type deadline only: the
reference is unknown, so a request is never declared doomed on the warm reading.
- Prediction (simulator, staggered arrivals at 1.3-2x the saturation rate, e.g. Poisson 0.33-0.5 req/s on the W03
  books, which saturate near 0.25 req/s on the 80GB pod): share of requests within 10x is >= 10 points higher than
  with EDF at the same kappa settings, and identical (+-1 request) on every workload where f* <= limit. Refuted if
  the gain is < 2 points on all overloaded traces.
- Caveat: with a strict all-or-nothing rule this changes the reported attainment (57% in the official mail), not
  validity. It costs nothing when the queue is feasible.

**R4. Additive tail-ranked reserve and a coverage watchdog** (VelServe Eq. 2 and Algorithm B.1, QUARTZ section 3.5,
PACE's reserve). Replace `allow x SAFETY - MARGIN_S` by `allow - Q`, Q = high rank of (measured - predicted) over the
last N mixed steps (stalls that no allowance could absorb counted but not allowed to inflate Q, floor from the prior
until the window fills, drop fast / rise slowly); keep a request's first tokens unspent when Q exceeds its allowance.
Watchdog: if the share of steps with measured > predicted + Q over the last 200 exceeds a threshold, halve the chunk
cap and log it (visible in `feature_check`-style output). Addresses H5, H9, scenario C, D4 (unknown host) and the
tiny-answer end of H7.
- Prediction (existing step traces first): among steps where the measured duration exceeded the unreserved allowance,
  >= 70% have an allowance below 100 ms (young or tiny requests) under the multiplicative reserve; with the additive
  reserve the count of such overruns falls by >= 5x at a prefill-token loss <= 3% on W03. Refuted if overruns are not
  concentrated at small allowances or the loss exceeds 5%.
- GPU prediction: on a host whose step time is 1.2x the prior (emulated by scaling the prior down), worst TPOT ratio
  of answers with <= 16 tokens stays <= kappa x REF_STEP_RATIO x 1.1 with R4 and exceeds it without.

**R5. Arrival-matching term in the TTFT pressure** (Hwang and Ahn). Required prefill rate = (uncached prompt tokens
arrived in the last W seconds) / W + backlog tokens / (remaining TTFT budget); escalate kappa when the rate the
current allowance yields is below it, before the projected ratio of the queued work reaches the target. Causal: past
arrivals only. No effect on a single burst at t = 0.
- Prediction (simulator, load step from 0.1 to 0.4 req/s): kappa reaches its escalated value >= one mean cold-prefill
  time earlier and the worst TTFT ratio in the 5 minutes after the step is lower by >= 0.5x at an unchanged kappa
  cap; at steady 0.1 req/s the term is inactive in >= 99% of the steps and worst TPOT is unchanged. Refuted if the
  TTFT ratio does not improve at any tested step.

**R6. Predict when decoding requests release KV** (Past-Future). Per `max_tokens` class keep the empirical
distribution of finished output lengths; a running request's remaining length is drawn from it conditional on the
tokens already produced; (remaining tokens) x (paced step time) gives the time its blocks return. Feed it into the
projection (R2) and into the existing `KAPPA_KV` decision, which today is a binary test on free blocks.
- Prediction (W03 traces: 501 decode-only steps of 4,996 were KV-blocked in v1.3.0): for cold documents that waited
  on blocks, projected start time is within +-20% of the realised one, against an error > 50% for the current
  projection (which has no KV term). Refuted if KV-blocked documents are already projected within 20%.

**R7. Leave slack-rich decode rows out of prefill-carrying steps** (FairBatching phase 3, Kairos decode packing,
AlignedServe's observation). Expected small: ~2.5 ms per 200K-context row per step from our prior coefficients.
- Prediction: prefill tokens per second in W03 rise by < 3% (1.75 decode rows per step on average); worth building
  only if the simulator shows >= 5% on S10 (high reuse, many concurrent rows). Refuted (as an idea) below that.

**R8. Work-charge bound for ready follow-ups against the oldest cold document** (Fairway Lemma 1; k-LPM's oldest-first
pick). Cap the uncached work of follow-ups served ahead of the oldest cold document at c_o / w (w = 4) per round.
- Prediction: the bound never binds on S01, S02 or S10 (16 follow-ups of a few hundred tokens are ~5K tokens against
  an allowance of 17K-52K), so the counter stays 0 and the rule is not worth building for the known mixes. Falsified
  if the counter is > 0 on any of them; it becomes relevant only for a hidden workload with long unique suffixes
  (>= 1K tokens) and more than ~15 follow-ups queued per cold document.

Not proposed: token pacers that hold produced tokens (Pascal, the "output delay trick" of row 23) are stream shaping;
rejection-based admission (FairBatching-PAB, QUARTZ admission, GKE 429) is an error under our rules; anything with a
draft model (AdaServe).

## 4. Looked for, not verified

- **Classical max-stretch scheduling** as the theory behind R1 (optimal offline max-stretch on one preemptive machine
  by a search over S with deadlines `r_j + S x p_j` and EDF; online lower bounds): Bender, Chakrabarti, Muthukrishnan,
  "Flow and stretch metrics for scheduling continuous job streams", SODA 1998: found only as a citation inside patent
  texts in search results, not opened. Legrand, Su, Vivien, "Minimizing the stretch when scheduling flows of divisible
  requests", J. Scheduling 11 (2008) 381-404: Crossref record opened (bibliographic data only, no abstract); the HAL
  and CORE copies refused automated access. R1 is therefore labelled as inference.
- **A decision rule for "wait for an in-flight prefix or recompute"** beyond Strata: none found. Fairway's text is
  silent on in-flight prefixes; k-LPM's model caches only the last prompt.
- **A native deadline / SLO scheduler in vLLM or SGLang (RFC, issue, release note after v0.34)**: two searches
  returned papers only. Not conclusive; the repositories were not searched directly.
- **OSDI '26 slides of row 14** (image-only PDF, no text layer); the paper itself was read.
- **Code**: VelServe (release promised, no URL), FairBatching, Fairway, Kairos, QUARTZ, ProServe (only the xLLM base
  engine is linked), JITServe, TokenFlow: none found on the pages read. PACE's repository URL is on its abs page; the
  repository was not opened.
- **Gaps inside verified papers**: VelServe's planner listing (Algorithm B.2), its minimum budget and the throughput
  cost of the margin were not in the text read; PACE's per-token deadline formula is not stated in the part read;
  JITServe does not state which quantile its length bound uses; Kairos' Eq. 2 and Algorithm 3 disagree; "Beyond
  Prediction" reports different ranges in the abstract, section 4 and Table 2; the GKE page has no date or version.
  JITServe / TokenFlow / ProServe / DLPM / Pascal / Apt-Serve / IETF draft pages were read up to 100K characters.
- **Seen in search results only, not opened** (leads): DynaServe (2504.09285), xLLM technical report (2510.14686),
  CascadeInfer (2512.19179), Arrow (2505.11916), SABER (2506.19677), a two-layer predictive framework (2509.23384),
  Equinox (2508.16646), resource-fair batched serving (2608.02244), fair sharing for agentic serving (2611.23558),
  ROSE (2605.06534), MFS (2603.17456), HeatCache (2609.12449), FluidPD (2610.06917), prefill deflection (2607.02043),
  KernelSight-LM (2606.28565), TaxBreak (2603.12465), ELIS (2505.09142), BrownoutServe (2507.17133; drops MoE experts,
  not exact), CacheRoute (2608.19677), CALVO (2603.21257), "Mind the Gap" pipeline bubbles (2611.36722).

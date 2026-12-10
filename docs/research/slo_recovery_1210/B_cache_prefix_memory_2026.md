# B. KV-cache memory, prefix reuse and state caching under a per-request SLO rule (2024-2026)

Survey date: 2026-12-10. Purpose: input for the SLO recovery after the v1.3.0 official failure. Scope: admission /
eviction / preemption under KV pressure, prefix-sharing order, in-flight prefixes, host-tier reload cost, recurrent
state checkpoints, shared-prefix kernels, allocation.

Read first, so that nothing below repeats them: `docs/research/sota_2025/C_kv_tiering_reuse.md`,
`sota_2025/B_hybrid_models.md`, `literature_matrix.md`, `docs/forensics/v130_official_failure/README.md`; also
checked by name against `sota_2025/A_slo_scheduling.md`, `qps_deepdive3/{A,B,C}*.md`, `qps_deepdive5/A_kv_prefix_slo.md`
and the sibling file of today, `slo_recovery_1210/A_slo_scheduling_2026.md` (called "file A" below; it already has
Fairway, k-LPM, DLPM and the scheduling side of TokenFlow, so those are cross-listed here and not counted as new).

Verification legend:
- **verified**: the full-text page (arXiv HTML, venue page, blog or forum thread) was opened in this session and the
  fields come from it.
- **partially verified**: only the abstract page was opened.
- Nothing is cited from memory. Works that were only seen in search results are in section 4.

Limits of the method (apply to every "verified" row):
- Pages were read through a fetch tool that returns an extraction of the page, not the raw text. Formulas and numbers
  below are as that extraction reported them. **Re-read the formula in the paper before coding it.**
- Pages longer than ~100K characters were read only up to that point: AsymCache, PEEK, HAServe, Continuum, DLPM,
  TokenFlow, PAT, Tessera, "When Fancy Eviction Fails", CachedAttention, and Stint (first 100K of 233K: its appendix
  with the measured transfer speeds was not read).
- All results are the authors' claims on their hardware. Our own arithmetic is marked **(estimate)**; our own reading
  of what a paper implies for us is marked **Inference**. Statements about our code are from reading
  `src/hermes/scheduler/{slo_controller,prefix_defer,ready_reserve}.py` and the vLLM v0.34.0 tree
  (`/home/yereum/src-cache/vllm-v0.34.0`): **source-read, not run**.

Constants used for the estimates (all from our own records):
- Prefill cost fit on the A100 (idea log, W03-FLOOR): 61 us per token + 0.59 s per 1e9 query-key pairs.
- int8 KV: 8 layers x (K+V) x 4 heads x 256 bytes = 16,384 bytes per token (about 1.6% more with the scales).
- Pinned host copy on the A100 80GB PCIe pod: H2D 15.4 GB/s, D2H 16.3 GB/s (`bubble_1210/README.md`, hardware ceilings).
- Warm single-run TTFT 0.33-1.05 s; a cold prefill takes 8-38 s (forensics section 2.1).
- Pool page = 1,088 tokens of the 8 attention layers; one GDN layer state fills one page (`idea_log.md`, GDN-PAGES);
  a full 24-layer state checkpoint is about 49 MiB (`C_kv_tiering_reuse.md`).

---

## 0. What is new for the decisions in front of us

1. **No published system makes a follower of an in-flight prefix faster than its leader.** The published handling is
   what S3 already does: PEEK puts such "siblings" behind the "pioneer", Tessera coalesces them onto one in-flight
   prefill, HAServe states that simultaneous consumers of a cold prefix each pay unless the backend shares the
   computation, Strata (already in our notes) defers them. Duplicate prefill is not proposed anywhere as the faster
   option on one engine. So `prefix_in_flight` violations under a warm reference stay unavoidable; the literature only
   offers levers for `prefix_queued` (which leader runs first) and for capacity stalls.
2. **The published protection signal is queue demand, not recency and not a fixed TTL.** PEEK scores a block by the
   pending requests below it; CachedAttention exempts everything inside a look-ahead window of the job queue; Fairway
   uses PEEK's demand-aware eviction for every method it compares. Our junction pin expires after 30 s and is capped
   at 15% of the pool; our sibling reserve has an 8 s TTL (source-read).
3. **Evicting from the head of a context is cheaper than from the tail** (Pensieve, Penelope, the partial-node rule of
   "When Fancy Eviction Fails"). **Inference:** in a hybrid model it is also the only partial eviction that needs no
   recurrent-state checkpoint, because recomputing `[0, s)` starts from the zero state, while recomputing a tail
   needs a state at the cut that retention interval 0 does not keep. Head 30% of a 150K document: 3.3 s; whole
   document: 15.8 s (estimate from our fit).
4. **Swap-based preemption with guards removes thrashing** (Stint: 1,376 swaps and 0 recomputations per run, at the
   price of more and shorter pauses). **Inference:** with the host tier already written per step, the cheap victim in
   our system is a *decoding* request whose prompt KV is complete in the host tier and whose TPOT allowance covers
   the pause; the expensive victim is a request in the middle of its prefill (what produced the 160K-365K recomputed
   tokens of v1.2.x).
5. **Reload is not what breaks the warm TTFT ratio.** A 150K-token document is 2.46 GB = 0.16 s at our measured
   15.4 GB/s (estimate), under 0.5x of the smallest warm single-run TTFT. Published host-to-GPU figures are in the same
   band (15 GB/s on H100 with vLLM + LMCache, about 26 GB/s in CachedAttention on A100 PCIe 4.0, 24.9 GB/s raw on an
   A100 PCIe 4.0 in an NVIDIA forum test). What does matter: H2D drops when D2H runs at the same time (A100 PCIe 4.0:
   24.9 to 15.9 GB/s in one forum test, about 25 to about 11 GB/s on an 8x A100-SXM4 box; Pensieve: 18-20% each way).
6. **Fine-grained cost-aware eviction makes holes.** Block-granular compute-aware eviction averaged 9.21 holes per
   request and gave 4.0x the TTFT of LRU on real vLLM; evicting contiguous chunks from the head fixed it. LRU is
   within 0.4 points of the best online policy at 1 TiB. Keep the GPU policy coarse; spend the effort on demand
   protection.
7. **Checkpoint placement has a closed form.** For overlap depths concentrated at one point (our document end) one
   checkpoint there is optimal; the uniform case costs N / (2(M+1)) tokens of expected replay with M checkpoints
   (Sparse Prefix Caching). The junction-only policy is confirmed; one cheap exception is in idea B6.
8. **Memory pressure collapses throughput in a way a concurrency cap repairs** (robot-fleet study: 2.4 to 0.6 req/s
   from 20 to 32 concurrent contexts, 2.24-2.25 req/s with a static cap; Concur: AIMD on the active window). We have
   KV-fit admission and pacing; an explicit cap on open documents is a fuse for the revisit orders we have not measured.

---

## 1. Works

32 new entries (19 verified, 13 partially verified), plus 6 cross-listed entries that add a detail to something we
already had. "Applicable" means: exact computation, causal policy, one GPU and one engine, no managed memory.

### 1.1 Prefix-aware order, in-flight prefixes, joint admission and retention

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + causal + single-GPU applicable? | What it would change in our cache / admission design |
|---|---|---|---|---|---|---|---|
| 1 | PEEK: Predictive Queue-Informed KV Cache Management | arXiv 2607.02525 v2, 12 Sep 2026; code github.com/xiexbing/peek | https://arxiv.org/html/2607.02525 | verified (first 100K chars) | Radix tree over the *waiting queue* with a `pending_count` per node. Order key (section Warm / Pioneer / Sibling, -hit, -score, -cluster size, arrival); eviction score = max over ancestors of `pending_count x depth`, lowest first; two lanes interleaved 0.7 / 0.3 so the oldest request advances every 4 cycles. | Yes. Policy only; evaluated on 1x H100 with SGLang 0.5.9 and vLLM 0.19.1. | Protection of junction / KV pages counted by queued demand instead of a TTL; depth-weighted pending demand as the tie-break between leaders (ideas B2, B3). Its "Sibling" section is our S3. |
| 2 | HAServe: Horizon-Aware Scheduling and Memory Co-Design | arXiv 2605.08581 v2, 13 Oct 2026 | https://arxiv.org/html/2605.08581v2 | verified (first 100K chars) | Chooses one (batching, retention) option per step from a small catalogue by predicted mean remaining TTFT over a horizon of *already arrived* requests; feasibility `K_fixed + K_keep + K_new + K_reserve <= K_pool`; falls back to FIFO / LRU unless the gain exceeds a threshold; age guard. | Partly. Its "allowed serializations" (prompt re-ordering) are forbidden for us; the option search over the unchanged prompt is fine. Objective is the mean, not the worst ratio. | Evaluate admission and retention as one decision with an explicit reserve term; its Obs. 3 is evidence against unbounded cache-hit-first. |
| 3 | RAGCache | arXiv 2404.12457 v2, 25 Apr 2024 | https://arxiv.org/html/2404.12457v2 | verified | PGDSF: priority = Clock + Frequency x Cost / Size, cost = profiled prefill time interpolated over (cached, uncached) lengths; leaf-first GPU eviction; **copy to host only on the first GPU eviction, later evictions free the blocks without a copy**; order by cached length / computed length with a starvation window of 32. | Yes (A10G 24 GiB, PCIe 4.0, vLLM 0.3.0). | "Swap out once": with the per-step host store, demoting a resident document is free; use it as the default eviction action (B1, B3). |
| 4 | Tessera: Demand-Driven KV Cache Management for RAG | arXiv 2609.32999, 26 Sep 2026 | https://arxiv.org/html/2609.32999 | verified (first 100K chars) | Request coalescing: concurrent misses on the same unit share one in-flight prefill; admission only after the second retrieval; routing by local blocks. Reuse itself is position-independent and approximate (keys stored before the rotary embedding and rotated to the new offset), so outputs change. | No (approximate reuse). Only the coalescing rule is exact, and it is our S3. | Nothing new; confirms that followers wait for the in-flight leader. No bound on the wait and no measured benefit are given. |
| 5 | Fairway (also file A #17) | arXiv 2611.02082, 1 Nov 2026 | https://arxiv.org/html/2611.02082 | verified | Cache side only: all compared schedulers run on PEEK's demand-aware eviction ("blocks no waiting request needs go first, in LRU order; among needed blocks, those whose loss forces the fewest recomputed tokens"); its bound assumes the KV pool can hold the earlier requests and the oldest request's first chunk without evicting cached prefixes. | Yes. | The victim order of B3. The work-charge bound is file A's R8. |
| 6 | k-LPM (also file A #18) | NeurIPS 2025 per the search listing (proceedings page not opened); arXiv 2502.04677 v3, 1 Jan 2026 | https://arxiv.org/html/2502.04677v3 | verified | Cache model of the theory: only the last processed prompt is cached, batch size one, decoding not modelled. | Yes. | None beyond file A section 2.7. Its model has no memory pool, so it says nothing about eviction. |
| 7 | DLPM / D2LPM (also file A #19) | arXiv 2501.14312, 24 Jan 2025 | https://arxiv.org/html/2501.14312v1 | verified (first 100K chars) | Per-client deficit counters; among clients with a positive counter, longest prefix match. Long-context QA is its stated worst case (Preble beats it at 8 GPUs because prefix recompute dominates). | Partly: fairness is per client and our requests carry no client identity. | None. Says nothing on in-flight prefixes; eviction only as asynchronous pruning of a global tree. |
| 8 | PAT: Accelerating LLM Decoding via Prefix-Aware Attention with Resource Efficient Multi-Tile Kernel | ASPLOS '26; arXiv 2511.22333 v3, 16 Mar 2026; code github.com/flashserve/PAT | https://arxiv.org/html/2511.22333v3 | verified (first 100K chars) | Packs decode queries that share a prefix into one CTA so the shared KV is loaded once: saves `(s-1) x l x d` KV loads for about `8 x s x d` bytes of intermediates, profitable for shared length >= 16; multi-tile kernel (11 configurations on A100), log-sum-exp merge; vLLM 0.9.0 backend. | Idea only: decode only, FP16, head_dim 128, prefixes of a few thousand tokens (contexts capped at 8K / 32K). | A query tile > 1 in our split-KV decode kernel when siblings decode together (B9). Small: the attention share of our decode step is about 1.5 ms per 150K-token row (estimate from our step fit). |
| 9 | CoDec: Prefix-Shared Decoding Kernel | arXiv 2505.17694 v2, 28 Mar 2026 | https://arxiv.org/abs/2505.17694 | partially verified | Shared-prefix decode kernel over a prefix tree with cost-based task division; 1.9x attention speed and 120.9x fewer memory accesses than FlashDecoding, 3.8x TPOT vs vLLM (abstract). | Idea only. | As #8. |
| 10 | FastTree | MLSys 2025; code github.com/PanZaifeng/FastTree-Artifact | https://mlsys.org/virtual/2025/3278 | partially verified | Context-query grouping kernels over the radix tree with a greedy tree partition and long-context splitting; up to 2.2x SGLang throughput (abstract). | Idea only. | As #8. PAT reports being 3.8-68.9% slower than FastTree on some prefix configurations and up to 3.2x faster on others. |

### 1.2 Eviction and retention

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + causal + single-GPU applicable? | What it would change in our cache / admission design |
|---|---|---|---|---|---|---|---|
| 11 | Penelope: Rethinking KV Cache Eviction for Agentic LLM Serving | arXiv 2611.00391, 30 Oct 2026 | https://arxiv.org/html/2611.00391 | verified | LRU picks the history, eviction releases 64-token blocks **from its earliest eligible position** and keeps the suffix; a "phantom" prefill-only request recomputes the missing head **in the same batch** as the real request (K/V are written before attention at each layer); one logical GPU + CPU cache with exclusive placement and a small swap buffer. | Yes. Bit-identical in the authors' test (8B, greedy). Hybrid models not evaluated. Evaluated on H100 and on A100-80GB with PCIe Gen4. | Head-first partial eviction wherever we discard (B4); the same-batch ordering trick for followers (B7). |
| 12 | Pensieve: Stateful LLM Serving (so far only named in `literature_matrix.md` as prior work of Strata) | EuroSys '25; arXiv 2312.05516 v3 | https://arxiv.org/html/2312.05516v3 | verified | Retention value `V = Cost(s, l) / T` (recompute cost of a chunk of size s at context l, over idle time T), chunks of 32 tokens, leading tokens first; dropped heads recomputed from text with a kernel over non-contiguous KV; swap-out ahead of time below 25% free slots, 10% of slots reserved; **GPU-to-CPU copies are delayed while a swap-in runs**. | Yes (A100-80GB). | Victim score for B4; transfer discipline for B5; the reserve as a precedent for a free-block watermark. |
| 13 | When Fancy Eviction Fails: Rethinking Cache Replacement for LLM Prefix Reuse | arXiv 2609.28870 v3, 7 Nov 2026; simulator github.com/cacheMon/PrefixSim | https://arxiv.org/html/2609.28870 | verified (first 100K chars) | 14 policies on > 20 B tokens of production traces at 24 / 48 / 96 GiB and 1 TiB. LRU is competitive; frequency policies collapse. Proposed: recency baseline + quick demotion of one-hit prompts + compute-aware score `ComputeIntensity / TimeSinceLastAccess` + **partial-node eviction of contiguous chunks from the beginning of a node**, chunk about the batching token budget. | Yes (policy; real-engine check on vLLM, one H200). | Do not build block-granular cost-aware eviction; evict per document, head first, in chunk-sized pieces; never whole sessions at a 24 GiB-class capacity. |
| 14 | AsymCache (Multi-Segment Attention) | arXiv 2606.02964, 1 Jun 2026 | https://arxiv.org/html/2606.02964 | verified (first 100K chars) | Evict `argmin f_B(t) x dT_B`: a two-piece exponential recency / frequency value times a position-aware recompute cost `dT_B = 2 k5 (position) + const`; a fused kernel attends over non-contiguous cached segments; chunk size shrinks when many decodes run. | Partly: the policy yes; the kernel is theirs (FP16, vLLM fork, 4x H20). No host tier. | The cost term confirms "later blocks are dearer"; O(log n) two-tree victim search if we ever score blocks. |
| 15 | Continuum: KV Cache Time-to-Live for agents | arXiv 2511.02230 v7, 8 Sep 2026 | https://arxiv.org/html/2511.02230v7 | verified (first 100K chars) | Pin a finished request's KV for `tau* = argmax_tau P(tau) x (T x eta + PrefillReload) - tau`, P = empirical CDF of observed return gaps, T = mean queueing delay, eta = memoryfulness; pins are released at expiry only if nothing of that program is queued; a blocked admission evicts pins, latest program first. | Yes (vLLM 0.10.2 + LMCache 0.3.7; A100, H100, B200). The CDF is an online aggregate, no per-question data. | Load-adaptive TTL for the junction pin and the sibling reserve instead of 30 s / 8 s (B3). |
| 16 | KVLearn: To Keep or Not to Keep | ACM SYSTOR 2026; arXiv 2610.28637, 10 Aug 2026; code github.com/FastLM/KVLearn | https://arxiv.org/abs/2610.28637 | partially verified | Learned reuse predictor + cost-aware retention score (recompute, transfer, storage) + adaptive admission threshold, for disaggregated serving. | No: a trained predictor and multi-node transfer. | None. |
| 17 | Randomization Boosts KV Caching, Learning Balances Query Load | ICLR 2026; arXiv 2601.18999, 26 Jan 2026; code github.com/fzwark/KVRouting | https://arxiv.org/abs/2601.18999 | partially verified | Randomized eviction with a competitiveness guarantee plus learned routing across several LLM workers. | Eviction part possibly; details not read. Routing: no. | None now. |
| 18 | WAKMan: Workload Aware KVCache Manager | arXiv 2610.36355, 26 Oct 2026 | https://arxiv.org/abs/2610.36355 | partially verified | Selects LRU or a frequency policy from live traffic; LRU gets 12% more hits than S3-FIFO on agent-heavy mixes and up to 22% fewer on others (abstract). | Yes, but hit rate is not our metric. | None. |
| 19 | Improving Hit Ratios in LLM Serving (WAQ-LRU) | arXiv 2609.02027 v2, 25 Nov 2026 | https://arxiv.org/abs/2609.02027 | partially verified | Mean-field limit of the LRU hit ratio for multi-turn workflows; per-class quotas beat plain LRU in the limit. | Theory; needs workflow classes. | None. |
| 20 | KVTether | arXiv 2609.39819, 30 Sep 2026 | https://arxiv.org/abs/2609.39819 | partially verified | The agent harness tells the cache which messages are dead, live-idle or active; dead KV is reclaimed first. | No: needs an application signal we do not get. | None. |

### 1.3 Preemption, admission, overcommit

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + causal + single-GPU applicable? | What it would change in our cache / admission design |
|---|---|---|---|---|---|---|---|
| 21 | Stint: Making Preemption Productive in Long-Output LLM Serving | arXiv 2611.20106, 15 Nov 2026 ("under review") | https://arxiv.org/html/2611.20106 | verified (first 100K of 233K chars) | "KV thrashing": 21-23% of requests stalled > 1 min under recompute, LMCache and HiCache. Fix: fixed-length KV snapshots in a pinned CPU pool (best-fit exact extents, at most 8 per snapshot), fused K/V gather + double buffering, readmission of the oldest stalled request after `T_age = 5 s`, **protection until 64 new tokens**, victim = longest predicted remaining output. | Partly. The victim predictor is a trained probe on hidden states: not usable. Snapshot, readmission and protection rules: yes. 8x H200, vLLM 0.9.2. | The guards of B1. Its fallback victim rule ("most GPU blocks released") and its cost: mean TTFT +14.81%, 72% of requests paused > 10 s. |
| 22 | TokenFlow, KV side (also file A #7) | EuroSys '26; arXiv 2510.02758 | https://arxiv.org/html/2510.02758 | verified (first 100K chars) | Write-through: new KV is synchronised to host memory in pieces sized to the predicted iteration time, so a preemption only frees blocks; context-switch cost `min(t_IO, t_recompute)` with `t_IO` = queueing + evict + load, measured at run time. | Partly: its priority uses client read rates, which we do not have. | The swap-or-recompute test of B1. vLLM v0.34's native connector already stores per scheduled step (source-read). |
| 23 | Concur: Agent-Level Admission Control | arXiv 2601.22705, 30 Jan 2026 | https://arxiv.org/html/2601.22705v1 | verified | "Middle-phase thrashing": KV usage 80-100% while the hit rate collapses, recomputation = 49.1% of latency. Window of active agents: `+2` if usage < 0.2, `x0.5` if usage > 0.5 and hit rate < 0.2. | Yes as a guard (agent = open document). H100, SGLang. Control interval and bounds not stated. | A fuse on the number of open documents for revisit / interleave orders (B8). |
| 24 | Serving Agentic Robot Fleets: KV-Cache Thrashing and Admission Control | arXiv 2611.01404, 1 Nov 2026 | https://arxiv.org/abs/2611.01404 | partially verified | Contexts up to 215K tokens on vLLM / H800: throughput falls from about 2.4 to 0.6 req/s when concurrency goes from 20 to 32; a static cap restores 2.24-2.25 req/s (abstract). | Evidence only. | Same as #23. |
| 25 | Robust KV Cache Management under Output Token Length Uncertainty | arXiv 2607.16892, 18 Jul 2026 | https://arxiv.org/html/2607.16892 | verified | Reservation per class: `r* = L_in + F^-1(c_p / (c_p + c_w))` (preemption cost over waste cost); Wasserstein-robust variant without a closed form. Simulation only (M/G/1, 2.5x service-time penalty for a preempted request). | Low: our outputs are at most 1,200 tokens against 70K-210K prompts, so output reservation is < 1% of a request. | None. Overcommit in our system is against prompt KV, which this model does not cover. |
| 26 | Rethinking Latency Denial-of-Service ("Fill and Squeeze") | NeurIPS 2026; arXiv 2602.07878 v2 | https://arxiv.org/abs/2602.07878 | partially verified | Fills the global KV cache to cause head-of-line blocking, then forces repeated preemption; 75-742x TTFT degradation on vLLM (abstract). | Evidence only. | Documents the two failure states of a full pool (blocked admission, preemption loop) as reachable by ordinary load. |
| 27 | TokenCake | EuroSys '27; arXiv 2510.18586 v5, 28 Sep 2026; code github.com/pkulemonade/TokenCake | https://arxiv.org/abs/2510.18586 | partially verified | Offloads idle KV during function calls and uploads it predictively; reserves GPU memory for agents on the critical path. | Partly (no tool calls in our workload). | None beyond B1 / B3. |
| 28 | Vesta | arXiv 2610.14686, 10 Oct 2026 | https://arxiv.org/abs/2610.14686 | partially verified | Stable cache "holder" per session, executor chosen per request by a queueing objective (backlog, reusable prefix, transfer cost). | No: multi-instance. | None. |

### 1.4 Host tier, reload cost, prefetch

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + causal + single-GPU applicable? | What it would change in our cache / admission design |
|---|---|---|---|---|---|---|---|
| 29 | Understanding Bottlenecks for Efficiently Serving LLM Inference with KV Offloading | arXiv 2601.19910, 16 Dec 2025 ("submitted to MLSys 2026") | https://arxiv.org/html/2601.19910 | verified | `kappa_crit = (F_pf / B_kv) x (BW / C_eff)`: above this ratio of cached to new tokens a request is transfer-bound. Measured 15 GB/s host to GPU (23% of the PCIe 5.0 peak) with vLLM 0.10.1 + LMCache 0.3.5 on H100; measured kappa_crit 2 and 1 against estimates of 14.3 and 7.8. | Yes (analysis). | A one-line test for "is this warm request reload-bound"; a warning that peak-bandwidth models are 4-7x optimistic. |
| 30 | CachedAttention (new details; in our notes as C_scheduling_slo #30) | arXiv 2403.19708 v3, 30 Jun 2024 | https://arxiv.org/html/2403.19708v3 | verified (first 100K chars) | Read-buffer size `S_buf = B (T_load L_hist - T_pref L_new)`; prefetch window over the job queue `L_pw = C_mem / S_kv`; eviction exempts every item with a job inside the window and scans from the window's tail. 5 GB of KV loaded in about 192 ms (about 26 GB/s) against 360 ms of prefill (LLaMA-65B, 4x A100, PCIe 4.0); scheduler-aware eviction 86% hit rate vs LRU 58%. | Tier and prefetch parts yes. Its KV truncation is not exact (not needed). | Queue-window protection (B3) and queue-entry prefetch (B5). |
| 31 | TripleKV: Predict, Prefetch, Protect | arXiv 2611.25112 v2, 21 Nov 2026 | https://arxiv.org/html/2611.25112v2 | verified | Prefetch issue time `t_issue = t_end + q - R - eps` (predicted return, current queueing delay, read time, margin). Prefetch goes SSD to DRAM only: prefetching into the GPU "competes with inference for scarce HBM". Read priority: critical-path misses, then prefetches, then stores; a queued prefetch is promoted when its request arrives. DRAM to GPU stays on the critical path, about 200 ms. | Partly (the tool-latency predictor is not ours). H100 NVL, vLLM 0.24. | Transfer priority order for B5; an argument against prefetching whole documents into the GPU pool. |
| 32 | NVIDIA developer forum: PCIe throughput on A100 | Forum threads, 31 Mar 2025 and 21 Nov 2025 | https://forums.developer.nvidia.com/t/question-about-pci-e-transfer-throughput/328759 ; https://forums.developer.nvidia.com/t/asymmetric-pcie-bandwidth-in-bidirectional-transfers-h2d-drops-56-while-d2h-maintains-performance/352186 | verified (individual users' measurements) | A100, PCIe 4.0, pinned: H2D 24.944 GB/s, D2H 24.171 GB/s, both at once 15.950 GB/s per direction. 8x A100-SXM4 (nvbandwidth 0.8): H2D about 25 to about 11 GB/s under bidirectional load, D2H about 24. Cause not identified. | Measurement. | Loads before stores (B5). Our 15.4 GB/s is 62% of the unidirectional figure. |
| 33 | TokenLake | arXiv 2508.17219, 24 Aug 2025 | https://arxiv.org/html/2508.17219v1 | verified | Segment-level prefix pool across instances; a query attends to each segment separately and merges outputs and normalisers; segments above about 568 tokens. Metric: P90 goodput with **SLO = 10x the batch-size-1 processing time**. | No (pooling across instances). | None. Its metric uses the same normalisation as our rule, with a 90% attainment target. |
| 34 | MemServe | arXiv 2406.17565 v3, 21 Dec 2024 | https://arxiv.org/html/2406.17565v3 | verified | MemPool API (alloc, index insert / match, swap_out / swap_in, transfer) over HBM and DRAM; global prompt trees for routing. No eviction policy and no transfer times are stated. | No (its content is the multi-instance part). | None. |
| 35 | FlatCake: A Flat KV Cache Storage Architecture | arXiv 2610.38355 v2, 18 Nov 2026 | https://arxiv.org/abs/2610.38355 | partially verified | DRAM and SSD as peer media; each block is placed once, session-contiguous and layer-major, never migrated; observation: staging buffers for in-flight prefixes contend under load and abort prefetches. | SSD not needed for us. | Layout note for the host buffer: contiguous per document. |
| 36 | Unified KV Pooling | arXiv 2606.14779, 10 Jun 2026 | https://arxiv.org/abs/2606.14779 | partially verified | Retrieval serialised through one host-memory module leaves the others idle; pool several modules and SSDs by bandwidth; 4.1x lower long-context TTFT (abstract). | Hardware-dependent. | Check the NUMA placement of the pinned buffer on the evaluation host class; nothing to build. |

### 1.5 Recurrent-state checkpoints

| # | Work | Venue / date | URL | Verification | Core mechanism (1-2 lines) | Exact + causal + single-GPU applicable? | What it would change in our cache / admission design |
|---|---|---|---|---|---|---|---|
| 37 | Sparse Prefix Caching for Hybrid and Recurrent LLM Serving | arXiv 2605.05219, 17 Apr 2026 | https://arxiv.org/html/2605.05219 | verified | Checkpoint positions chosen to minimise the expected replay `E[t - l(t; C)]` over the distribution of overlap depths; exact dynamic program in O(NM); for uniform depths the optimum is equal spacing, `E[r] = N / (2(M+1)) + O(1)`; histogram with exponential forgetting (0.99, refreshed every 10 requests). Qwen3.5-0.8B layer group on an RTX 2080 Super; results only in figures. | Yes (exact, causal). | Confirms junction-only; gives the rule for the one extra checkpoint of B6. |
| 38 | ReplaySSM (in our notes for speculation, `qps_deepdive2/I`) | NVIDIA blog, 12 Oct 2026 (paper arXiv 2610.13778 not opened) | https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/ | verified | Decode stores a state checkpoint plus a buffer of the last 16 inputs; the state is folded once per window. No speedup at batch 1; outputs match "up to floating-point differences". | Not exact to the bit; no gain at our 1-3 decode rows. | None for cache or admission. |

Named in the brief and already in our notes (not re-opened today): Hydragen and the FlashInfer cascade
(`qps_deepdive3/C_scheduling_slo.md` #27), ChunkAttention and RelayAttention (`qps_deepdive3/B_sm80_kernels.md`
sections 2.5-2.6), BatchLLM (`qps_deepdive5/A_kv_prefix_slo.md` #13), Preble (`sota_2025/A_slo_scheduling.md` 1.14),
InferCept (`C_scheduling_slo.md` #28), vAttention and Jenga (`qps_deepdive3/A_memory_kv_capacity.md` #3, #6), Marconi,
KVFlow, Mooncake, CacheGen (`sota_2025/C_kv_tiering_reuse.md`, `literature_matrix.md`).

---

## 2. The most applicable items in detail

### 2.1 PEEK: the waiting queue as the cache-management signal

Paper. A compressed trie over the waiting prompts carries `pending_count` per node. Each waiting request is put in
one of three sections: **Warm** (longest-prefix hit above a threshold), **Pioneer** (the first 32 tokens of its prefix
have not been claimed in this cycle) and **Sibling** (claimed already: moved to the tail). Sort key:
`(section, -hit, -score, -cluster size, arrival)` with `score(r) = sum over the path of pending_count(v) x |edge(v)|`.
Siblings are only ordered behind the pioneer within the cycle; the paper describes no gate that holds them until the
pioneer's prefix is cached. Eviction: `evict_score(b) = max over ancestors v of pending_count(v) x depth(v)`, lowest
first, so blocks no queued request needs go first and blocks under large pending clusters go last; on vLLM this is a
patch of `BlockPool.get_new_blocks` that scans the free queue (capped at 4N) for zero-demand victims. A fairness lane
ordered by arrival takes 30% of the admissions (oldest request advances every `ceil(1 / (1 - alpha)) = 4` cycles); a
controller raises that share to at most 60% from the fraction of singleton prompts and the age of the oldest one
(`min(1, wait / 2 s)`). Reported on 1x H100 (LooGLE with Qwen2.5-32B, SGLang, heavy load): cache hit +28 to +61
points, TTFT 3.7-7.9x lower; within +-2% on a trace without prefix structure.

Mapping (inference).
- *Sibling waiting vs duplicate prefill:* PEEK's pioneer / sibling split is S3 without the junction hint and without
  the hold. Nothing to take.
- *Leader order:* our EDF key is `arrival + EDF_FACTOR x predicted cold prefill` of the request itself
  (`edf_reorder`, source-read). A leader's key does not see that five requests depend on it. PEEK's depth-weighted
  pending demand is the published version of "the leader carries its family" (idea B2).
- *Eviction order:* our junction pin is taken when a held follower is released, lasts at most `PIN_MAX_S = 30 s` and
  covers at most 15% of the pool; the sibling reserve lasts 8 s per released sibling and at most 32 blocks. In the
  v1.2.2 trace siblings waited 32-90 s. A demand count has no expiry while the request is queued (idea B3).

### 2.2 Penelope (with Pensieve and the partial-node rule): evict the head, recompute it in the same batch

Paper (Penelope). Per-token recompute cost `c(i) ~ c_fixed + c_attn (i + 1)`; a missing segment of b tokens starting
at s costs `C(s, b) ~ b c_fixed + c_attn (b s + b (b + 1) / 2)`. For Qwen3-8B `c_fixed / c_attn = 23,552`; with about
30% of the cached tokens evicted and a 512-token extension on one H100 the measured gain of head-first over
tail-first is 1.14x at 8K and 2.93x at 128K context (model within 4%). Eviction frees only storage: the radix nodes
keep their tokens and are marked "no KV". When a request needs a history with a missing head, an internal
prefill-only **phantom request** for that segment runs in the same batch as the real request, which computes only
its new tokens; because K/V are written to the cache before attention at every layer, the real request's attention
already reads the phantom's K/V. Phantom tokens count toward the chunked-prefill budget. Tracing back from the LRU
leaf stops at a node with several children (a shared prefix), at a node referenced by a running request, or at an
existing gap. Bit-identical outputs in the authors' test (8B, greedy, deterministic mode, chunk sizes 8K / 4K / 2K).
On an A100-80GB (PCIe Gen4 x16) with Qwen3-8B and a Claude Code trace: TTFT 19.1 to 9.1 s at 4 sessions, 58.1 to
34.1 s at 8; share of requests that lose the whole history 27.9% to 2.2%. Gains shrink under FCFS (17-47%) and
vanish with a CPU tier four times the GPU cache.

Paper (Pensieve). Victim = lowest `V = Cost(s, l) / T`, where `Cost(l) = Cost_attention(l) + c` is profiled at
power-of-two context sizes; leading chunks go first for the same reason. Up to 14.6% fewer recomputed KV tokens than
LRU (OPT-13B).

Paper ("When Fancy Eviction Fails"). On a real vLLM with 48 GiB of cache, evicting contiguous chunks from the
beginning of a node with a compute-aware score cut the mean TTFT by 19.9% and the P99 from 26.0 to 16.8 s against
LRU (the median got worse, 112 to 171 ms); the block-granular version of the same score was 4.0x slower than LRU
because requests averaged 9.21 holes. Session-level eviction at 24 GiB costs LRU 10.5 points of hit ratio.

Mapping (inference; nothing here is measured on our model).
- Our constants give `c_fixed / c_attn = 61e-6 / 0.59e-9 = 103,000`, four times Qwen3-8B's, so position matters
  less: evicting 30% of a 150K document costs 3.3 s at the head and 6.1 s at the tail (1.8x); 2.1x at 210K
  (estimate).
- The hybrid-specific point is larger than that ratio. To recompute a *tail* `[s, N)` the GDN layers need the state
  at s. With retention interval 0 only the prompt-tail replay boundary and detected junctions are kept
  (`vllm/config/cache.py`, source-read), so a document that loses tail blocks loses its whole reuse: 15.8 s for 150K
  (estimate). To recompute a *head* `[0, s)` no checkpoint is needed, and the junction checkpoint and the suffix KV
  stay valid.
- Where it applies today: (1) the host tier when it overflows (32 GiB holds about 10-13 documents of 150K tokens at
  2.3-3.2 GiB each, estimate from `C_kv_tiering_reuse.md` section 3; W03 has 10 books, the hidden set is unknown);
  (2) the GPU pool only if attention could run over a partially resident prefix, which it cannot without the
  streamed-prefix path that is not built. So this is mainly a host-tier discard rule (idea B4).
- GDN checkpoint: the phantom request's own final state at s is discarded; nothing is stored.
- Exactness caveat: the recomputed head goes through other chunk boundaries than the original prefill. That is the
  same class of difference as any prefix-cache hit (our known tie question, EXP-062), not a new one.

### 2.3 Stint, TokenFlow, Pensieve: preemption that keeps the work

Paper (Stint). Long outputs hold KV for minutes; under pressure a request is evicted and rebuilt repeatedly with
little new output. On an olympiad-math replay (median output 17,089 tokens, Qwen3-32B, 8x H200) vLLM with
recomputation, LMCache and SGLang HiCache each leave 21-23% of the requests stalled for more than a minute, and a
single pause can take 72% of a request's lifetime. Stint: (1) a preempted request's KV becomes a fixed-length
snapshot in a pinned CPU pool (best-fit exact extents, at most eight extents per snapshot, no compaction; if the
allocation fails, recompute); (2) one fused gather / scatter kernel for K and V, DMA copies, two staging buffer pairs;
(3) the oldest stalled request is readmitted once its stall reaches `T_age = 5 s`; (4) after readmission it cannot be
preempted again until it has produced `Q = 64` new tokens; (5) the victim is the request with the longest predicted
remaining output (a trained predictor on hidden states; fallback: the request that releases the most GPU blocks).
The online swap-or-recompute rule is only "allocation succeeded or not". Results: no pause above 49.3 s, p99 TPOT
-50.69% and throughput +11.99% against recomputation in the same engine, 1,376 swaps and zero recomputations per run.
Costs stated by the authors: mean TTFT +14.81%, 72% of the requests have a pause above 10 s, host memory peak 1,357
against 328 GiB, lower throughput on short-output workloads (-19 to -21% on a summarisation cohort).

Paper (TokenFlow). New KV is written through to host memory in pieces sized to the predicted iteration time, so a
preemption only has to free blocks; the cost of a context switch is taken as `min(t_IO, t_recompute)`, with `t_IO` =
evict queueing + evict + load queueing + load, all measured at run time, and `t_recompute` from a sliding average
of the per-token prefill latency. Ablation on an RTX 4090: 66.00 s with everything, 82.76 s without write-through,
127.28 s without offload (the metric is not named in the text).

Paper (Pensieve). When generation runs out of GPU slots, requests are suspended, their KV goes to the CPU tier and
they return to the queue; the victim is chosen in descending arrival order; 10% of the slots stay reserved so that
this is rare.

Mapping (inference; source-read, not run).
- What we have: I-18 keeps a prefill from outrunning the free blocks, so v1.3.0 shows 0 preemption steps on the
  sample and on W03. The pool is still held by one or two long answers: in the staged v1.3.0 W03 run 57.9 s of
  decode-only steps had an admitted prefill waiting for blocks (`bubble_1210/README.md` section 7). vLLM's own
  preemption frees the blocks and resets the request to token 0.
- The asymmetry that the papers' victim rules do not have and ours must: a request **in prefill** has no retained
  state checkpoint behind it (retention 0), so preempting it restarts it (up to 25 s); a request **in decode** has its
  whole prompt KV and the prompt-tail state in the host tier, because the native connector builds store jobs for every
  scheduled request in every step and `offload_prompt_only` defaults to true (`offloading/scheduler.py::
  _build_store_jobs`, source-read). Preempting the decoding request therefore costs one reload (0.16 s for 150K
  tokens at 15.4 GB/s) plus re-prefilling at most one block and its generated tokens from the prompt-tail state
  (at most about 2,300 tokens, about 0.35 s) (estimate).
- The controller already has the currency to pay for it: a request's allowance `Delta_i` is the time one step may
  take without breaking its mean TPOT at any stopping point. A 1,200-token answer banks most of its allowance; a
  pause of P seconds is admissible when `Delta_i >= P`.
- So the published guards translate to: victim only among decoding requests with a complete host copy and
  `Delta_i` above swap-out + the service time of the admitted work + reload; never a request in prefill; no second
  preemption before 64 new tokens; readmit by age. This is idea B1. `C_scheduling_slo.md` action A5 named "pause /
  swap of decoding summaries" on 12-08 without these rules; it was not built.

### 2.4 Continuum: a TTL derived from reload cost and queueing delay

Paper. When a request finishes and the same program is expected back, its KV is pinned for
`tau* = argmax_tau P(tau, f) x Benefit - Cost`, which simplifies to `argmax_tau P(tau, f) x (T x eta +
PrefillReload(r)) - tau`. `P` is the empirical CDF of the recorded return gaps (per tool once more than 100 samples
exist, pooled before that, a fixed default before any), `T` the mean queueing delay of past requests, `eta` a
"memoryfulness" factor, `PrefillReload` the profiled time to rebuild the KV by prefill or by reload from the CPU
tier. At expiry a pin is released only if the program has nothing in the waiting queue; when a request cannot be
admitted, pins are evicted latest program first until it fits. Built on vLLM 0.10.2 with LMCache 0.3.7 on A100, H100
and B200; delay 1.12-3.66x lower, throughput 1.10-3.22x higher on SWE-Bench and BFCL traces. The page shows an
abstract claim of "over 8x" and a section result of "up to 2x" for one model without reconciling them.

Mapping (inference).
- With a lossless host tier `PrefillReload` is 0.07-0.22 s for 70K-210K tokens (estimate), so the benefit of holding
  GPU blocks is almost entirely the queueing term: what a returning sibling loses if its document has to wait for
  blocks. At low load (`T` near 0) the formula says do not pin beyond a fraction of a second; under saturation
  (`T` of tens of seconds) it says pin across most of the observed inter-sibling gap distribution.
- Our TTLs are constants (30 s pin, 8 s reserve). The formula turns them into one function of two quantities the
  controller already tracks or can track causally: the measured queueing delay and the empirical distribution of
  gaps between consecutive requests on the same prefix. No per-question data is stored.
- Its release rule (never while something of the program is queued) is PEEK's demand count again.

### 2.5 The reload cost model: kappa_crit, measured bandwidths, transfer discipline

Paper (arXiv 2601.19910). A request with K cached and T new tokens is transfer-bound when
`K / T > kappa_crit = (F_pf / B_kv) x (BW_PCIe / C_eff)`, with `F_pf` = FLOPs per prefill token (2N for N active
parameters), `B_kv` = KV bytes per token, `C_eff` = effective FLOP/s. Table values for an A100 on PCIe 4.0 range from
3.8 (Qwen3-30B-A3B) to 76.4 (Llama-3.1-405B). Measured on 8x H100 with PCIe 5.0, vLLM 0.10.1 and LMCache 0.3.5:
15 GB/s sustained host to GPU, 23% of the 64 GB/s peak; measured kappa_crit of 2 and 1 for the two tested models
against 14.3 and 7.8 from the peak bandwidth (3.3 and 1.8 when the measured bandwidth is used); GPUs at 28% of TDP
on average because they wait for transfers.

Other measurements opened today. CachedAttention: 5 GB of KV in about 192 ms, about 26 GB/s, on 4x A100 with PCIe
4.0 (against 360 ms of prefill for the same 2K tokens of LLaMA-65B). TripleKV: the DRAM-to-GPU demand load at
admission is about 200 ms and stays on the critical path (context size not stated). NVIDIA forum, A100 on PCIe 4.0
with pinned buffers: 24.9 GB/s H2D and 24.2 GB/s D2H alone, 15.9 GB/s each when both run; on an 8x A100-SXM4 box H2D
fell from about 25 to about 11 GB/s under bidirectional load while D2H stayed near 24 (cause not identified in the
thread). Pensieve: concurrent copies cost 18-20% in both directions, so it delays GPU-to-CPU copies while a swap-in
runs. Stint's motivating model (not its online rule) assumes the GPU does 12,500 FLOPs in the time the link moves
one byte.

Mapping (estimates from our constants).
- In time units: one cached token costs 16,384 B / 15.4 GB/s = 1.06 us to load; one new token costs 61 us plus
  0.59 us per 1,000 tokens of context to compute. `kappa_crit` is therefore about 57 for a short context and about
  141 at 150K. A warm follow-up has K / T of about 1,000 (150K cached, about 150 new): it is transfer-bound by a
  factor of 7-17, and its service time from the host tier is the reload: 0.07 s (70K), 0.16 s (150K), 0.22 s (210K).
- Against the smallest warm single-run TTFT (0.33 s) that is 0.2-0.7x. Even a reload at 11 GB/s (the duplex figure)
  stays under 1x. **Reload speed is not a lever for the worst warm ratio; waiting for blocks and for a step is.**
- Stint's rule of thumb gives 16,384 B x 12,500 = 0.2 GFLOP per token moved against 13.8 GFLOP (linear) to 33 GFLOP
  (at 150K context) to compute it: 67-165x, in line with the 70-300x of `C_kv_tiering_reuse.md` section 3.
- Streaming the prefix from host for every decode step of a non-resident document does not fit the TPOT rule: 2.46 GB
  per step needs 19.8 GB/s to stay inside 10 x 14 ms minus the step itself (27.7 GB/s for 210K), above our measured
  15.4 GB/s. A non-resident document can get its first token from a streamed pass, but its later tokens need
  resident blocks. This bounds what the open "out-of-core" idea can do for multi-token answers.
- Our 15.4 GB/s is 62% of the unidirectional A100 PCIe 4.0 figure; closing the gap would save at most 0.06-0.09 s
  per reload. Not a priority. Ordering loads before stores is free (idea B5).

### 2.6 Sparse Prefix Caching: where recurrent-state checkpoints should be

Paper. For a cached prefix of N tokens and a budget of M states, a hit at overlap depth t resumes from the deepest
checkpoint at or before t and replays `r = t - l(t; C)` tokens through the recurrent layers (attention layers load
their KV). Minimise `E[r] = sum_t p_t (t - l(t; C))`. Exact dynamic program:
`dp[m, j] = min over s of dp[m-1, s-1] + w(s, j)`, `w(s, j) = sum_{t=s..j} p_t (t - s)`, O(NM) with a convex-hull
trick. Uniform depths: equal spacing is optimal, `E[r*] = N / (2 (M + 1)) + O(1)`, worst case
`ceil((N + 1) / (M + 1)) - 1`. The depth distribution is an exponentially weighted histogram of observed overlaps
(0.99, refreshed every 10 requests); the excess cost of a plug-in schedule is bounded by `2N` times the L1 error of
the histogram. Prototype: one full-attention + three GatedDeltaNet layers of Qwen3.5-0.8B on an RTX 2080 Super,
QuALITY and system-prompt datasets, numbers only in figures; exact outputs verified by the authors; admission and
eviction are a fixed last-K policy. The text gives the block size as 128 in one place and 64 in another.

Mapping (inference).
- Our overlap depth is one point per document (the document end). The program then returns one checkpoint there:
  the junction policy of S3 and vLLM's shared-prefix boundary is the optimum, and dense or periodic checkpoints
  (49 MiB each, the size of 3,136 tokens of int8 KV) buy nothing.
- Uniform depths would be the model for tail eviction or for a preempted prefill: N = 150K gives 37.5K / 18.75K /
  9.4K tokens of expected replay for 1 / 3 / 7 checkpoints at 49 / 147 / 343 MiB (estimate). Head-first eviction
  (2.2) needs none of them.
- The one case the junction rule does not cover is causal: a **lone leader** (no sibling visible while it prefills)
  keeps only the prompt-tail replay boundary. If that block boundary falls inside its question, the state lies past
  the divergence point of every later sibling. With 1,088-token blocks and questions of about 150 tokens that would be
  about one lone leader in seven (estimate, uniform phase). Whether our build then recovers through another path is
  **not verified**; `prefix_defer.STATS["sched_hit_short"]` is the counter that shows it. The paper's rule for an
  uncertain depth is the fix: a second checkpoint one block earlier (idea B6).

### 2.7 HAServe and Concur: admission and retention as one decision, and a fuse

Paper (HAServe). The horizon contains only released (already arrived) requests: `H_t = min(|Q_t|, H_max,
max(H_min, ceil(lambda_t x T_look)))`. Each candidate action combines an order (FIFO or locality), a retention policy
and the set of prefixes to protect; it must satisfy `|K_fixed + K_keep| + K_new(batch) + K_reserve <= K_pool`; its
score is the estimated mean remaining TTFT (shared blocking before the first prefill wave + wave durations weighted
by the requests behind them + prefill-to-first-token time). The FIFO / LRU reference is kept unless the best action
beats it by a threshold. Observations on Qwen3-4B: with a shared prefix and heavy arrivals LPM lowers the mean TTFT
by about 20% and still raises the P99 by 49.3%; with 112 short and 16 long "hot" requests LPM more than doubles the
short requests' latency. 8x H100, SGLang 0.5.21; P99 TTFT 1.14-5.90x better than the strongest baseline per setting.

Paper (Concur). In batch agent workloads the cache sits at 80-100% usage for over 90% of the run while the hit rate
drops and stays low (it approaches 90% in the warm-up phase), and recomputation is 49.1% of the latency. Control
of the active window W: `W + 2` if usage < 0.2; `W x 0.5` if usage > 0.5 and hit rate < 0.2; else unchanged. Paused
agents keep their cache associations. 1.2-4.09x lower end-to-end latency than SGLang on H100; 1.5-2.9x better than
the best fixed cap (Qwen3-32B, batch 256). The control interval and the bounds on W are not stated.

Mapping (inference). HAServe is the general form of what our controller does piecewise (EDF, ready reserve, sibling
reserve, pin); the transferable part is the explicit `K_reserve` and scoring the *pair* (who is admitted, what is
kept). Concur's signal for us would be recomputed prompt tokens per minute or host-tier misses, not the hit rate; it
is a guard for the revisit and interleave orders (S10-S12) where we have no measurement, not a throughput idea.

### 2.8 How the surveyed systems keep the TTFT of cache-hit requests low

| System | What it does for a request whose prefix is cached | Bound it states |
|---|---|---|
| PEEK | "Warm" section sorted first; fairness lane interleaved | oldest request advances every 4 cycles |
| Fairway (file A) | score `h / c + wait / SLO`; merged with an arrival-ordered lane by work charges | work ahead of the oldest request <= `c_o / w` + one request, per step |
| RAGCache | order by cached length / computed length | every request served within a window of 32 |
| HAServe | locality action only if it beats FIFO by a threshold; age guard | none (mean objective) |
| CachedAttention | prefetch for jobs inside a look-ahead window; layer-wise load overlapped with compute | load hidden when `T_load L_hist <= T_pref L_new` |
| TripleKV | read priority: critical-path misses > prefetches > stores; free reserve of 256 blocks in DRAM | DRAM-to-GPU load (about 200 ms) remains on the critical path |
| Pensieve | 10% of GPU slots reserved; swap-out ahead of time below 25% free; D2H delayed during swap-in | none |
| Continuum | KV pinned for a TTL; pinned-and-returning requests ranked above unpinned ones | none; starvation not discussed |
| TokenLake | metric only | 90% of requests within 10x the batch-1 time |

None of them has a rule for the case that decides our warm ratio: a cached request that arrives during a long step,
or whose document's blocks are held by another running request. Their answers are a free reserve (Pensieve,
TripleKV), queue-window protection (CachedAttention, PEEK) and, for the second case, swap (Stint, Pensieve).

---

## 3. Ideas we have not implemented

Checked against the scheduler sources on `research/bubble-1210` and the four files named at the top. Thresholds in the
predictions are test criteria proposed here, not results. Everything is exact (lossless host copies, scheduling and
cache lifetime only), causal, single engine, explicit pinned copies. Class names (`prefix_queued`, `prefix_in_flight`)
are those of `benchmarks/analysis/slo_forensics.py`; workloads S01-S12 are those of the forensics record. The IDs
B1-B9 are the same in both lists; an idea is described once, in the list where it ranks higher.

### Ranked by expected effect on (a) the worst TTFT ratio of warm and in-flight-prefix requests

**B1. Residency swap of long-decode pool holders, paid from their TPOT allowance** (Stint guards, TokenFlow cost
test, Pensieve suspend; section 2.3).
- Today: a 1,200-token answer keeps its document resident for about 1,000 steps; when two of them hold the pool, an
  admitted prefill and every follower behind it wait (57.9 s of such steps in the staged v1.3.0 W03 run).
- Change: when a waiting request (a ready follower first, then the EDF head) cannot get blocks, pick a victim among
  decoding requests with (i) complete prompt KV in the host tier, (ii) `Delta_i` at least the predicted pause, (iii)
  at least 64 tokens produced since its last resume. Free its blocks (the host copy exists), admit the waiting work,
  readmit the victim by age. Never preempt a request in prefill. Swap only if `t_reload + t_replay < t_wait_saved`.
- Expected (model estimate): bounded above by the "out-of-core prefill" estimate of `bubble_1210` (makespan about
  240 to about 195 s on W03), because it converts the same blocked time; for followers of a non-resident book it
  replaces a wait of tens of seconds by one swap (about 0.2-0.6 s).
- Prediction: on S02 and S11, decode-only time with a blocked admitted request falls by >= 50%; recomputed prompt
  tokens stay 0; replayed tokens per swap <= 2,300; no swapped request exceeds the kappa bound on TPOT; worst
  cold-reference TTFT ratio on W03 falls by >= 10%. Refuted if the blocked time falls by < 20%, if any swapped
  request violates TPOT, or if a swap costs more than 0.6 s end to end.
- Risks: the replayed tokens go through the prefill path (float-level differences, the known tie-question class);
  a victim's answer could end during the pause (covered by `Delta_i`, which holds at every stopping point);
  `WAITING_FOR_REMOTE_KVS` handling of a resumed request has never been exercised by us.

**B2. A leader inherits the deadlines of its queued dependants** (PEEK's pending-demand score; refines R1 of file A).
- Today: `edf_reorder` keys each cold waiting request by its own arrival and its own predicted cold prefill. Under a
  warm-type reference the tight deadlines belong to the followers, which are held (S3) or queued behind the leader.
- Change: key of a family = `min over the leader and its queued dependants of (arrival_j + f x ref_j)`, computed for
  both reference readings (cold: predicted cold prefill of j; warm: predicted TTFT of j with the prefix cached), with
  f from file A's R1; requests already past their bound on a reading do not pull the key (otherwise one lost follower
  reorders the whole queue); ties by pending demand x shared depth. The same key orders running prefills, which are
  shortest-remaining-first today.
- Prediction: on S03 at 0.2 and 0.4 req/s and on S07, `prefix_queued` violations against R2 / R4 fall by >= 50% while
  `prefix_in_flight` changes by at most one request; the worst cold-reference TTFT ratio rises by < 0.5x on S02.
  Refuted if `prefix_queued` does not fall or the cold ratio rises more.
- Limit: in a burst where every family has followers at t = 0 the inherited keys are all equally tight and the order
  falls back to the tie-break; no gain expected on W03 itself.

**B3. Demand-counted protection instead of TTL pins; load-adaptive TTL only after the queue empties** (PEEK,
CachedAttention look-ahead, Continuum; sections 2.1, 2.4).
- Change: a page (junction state page first, then the KV pages of the hit) is protected while at least one queued or
  held request needs it, with no expiry; victim order = pages with zero queued demand in LRU order, then pages whose
  loss forces the fewest recomputed tokens; the cap stays as a fraction of the pool, but pages that are also in the
  host tier are released first (demotion is free, RAGCache). After the last queued dependant has been served, keep
  the document for `tau*` from the Continuum formula with the measured queueing delay and the observed inter-sibling
  gaps, instead of a constant.
- Prediction: `unpin_timeout` events with a dependant still queued = 0 and `sched_hit_short` = 0 on S10 and S11;
  pinned share stays under the cap; capacity-blocked time does not grow by more than 5% on S02. Refuted if hit
  collapses of queued followers still occur or the blocked time grows more.

**B5. Transfer discipline on the host tier** (Pensieve, TripleKV, forum measurements; section 2.5).
- Change: critical-path loads first, then prefetches, then stores; no D2H store job while an H2D load of a queued
  request is in flight; start the load of a ready follower when it enters the queue and blocks are free, not when its
  admission step comes up; a queued prefetch is promoted when its request reaches the head.
- Expected: at most 0.05-0.1 s per reload (15.4 to about 11 GB/s is the duplex penalty seen on A100 boxes) plus one
  step. Small against a 3.3 s limit, visible only for the smallest warm references.
- Prediction: with stores deferred, the measured H2D rate during W03 stays within 5% of the idle 15.4 GB/s; today it
  is lower in steps that also store. Refuted if the rate is already within 5% (then drop the idea).

**B7. Followers ride in the leader's junction-crossing step** (Penelope's same-batch ordering; inference).
- Change: schedule the released followers' suffix rows in the same forward pass as the leader's chunk that ends at
  the junction: attention rows read the K/V written earlier in the layer, GDN rows start from the junction state
  produced by the leader's rows of that layer (a second kernel call per GDN layer).
- Expected: saves one step (up to T_MAX) per in-flight follower; irrelevant against an 8-38 s wait under a warm
  reference, 0.1-0.5x of ratio under a cold one. High cost (kernel ordering inside the compiled graph). Low priority.

**B9. Shared-KV packing for siblings that decode together** (PAT, CoDec, FastTree).
- Expected: (s - 1) x about 1.5 ms per decode step for s siblings on a 150K-token document (estimate from our step
  fit: 10.1 ms per million context tokens), against a 16 ms step. Not a TTFT lever. Not worth building now.

Cross-reference: Fairway's work-charge bound for ready follow-ups is file A's R8 (predicted not to bind on our mixes).

### Ranked by expected effect on (b) avoidable recomputation

1. **B3** (above). The largest recorded source after I-18 was the evicted junction state page (hit drops to 0 while
   every KV page is still there); the pin with a 30 s limit covers it only while the wait is shorter than the limit.
2. **B1's victim rule as a structural guard**: a request in prefill is never a preemption victim, a decoding request
   with a host copy is. Prediction: on S10-S12 `preempt_forensics.py` shows 0 recomputed prompt tokens with it; without
   it any non-zero count on those orders is a reproduction of the v1.2.x class. Refuted if recomputation appears from
   a path that is not preemption.
3. **B4. Head-first discard with a same-batch phantom prefill** (Penelope, Pensieve, partial-node; section 2.2).
   Where the host tier must discard, release chunk-sized pieces from the head of the least recently used document and
   keep its tail, its junction checkpoint and the token ids; on return, an internal prefill-only request recomputes
   the head in the batch of the real request.
   - Prediction: on a run that forces host discards (S11 with more books than the tier holds, or `host_kv_gib`
     lowered), recomputed tokens per returning request equal the discarded head, and the returning leader's TTFT is
     >= 2x lower than with whole-document discard at a 30% discard (model: 3.3 against 15.8 s for 150K). Refuted if
     the rows computed after a phantom prefill are not bit-identical to an uninterrupted run of the same chunking, or
     the gain is < 1.5x.
   - Precondition: first measure whether host discards occur at all on S11 / S12 with 32 GiB. If not, do not build.
4. **B6. A second state checkpoint one block before the prompt tail for lone leaders** (Sparse Prefix Caching;
   Marconi's two states per sequence). Cost: one 49 MiB page per first-seen document until the first sibling hits.
   - Prediction: `sched_hit_short` for first followers of lone leaders goes to 0; today it should be non-zero in about
     q / 1,088 of such cases (about 14% for 150-token questions) **if** no other path covers it. If today's count is
     already 0, the idea is void.
5. **B8. AIMD fuse on open documents** (Concur, robot-fleet study). Halve the number of documents that may be open
   (admitted and not finished) when recomputed prompt tokens or host-tier misses appear in the last window, add one
   when the pool is under half used. Prediction: never triggers on S01 / S02 (0 recomputed tokens there); on S11 it
   keeps recomputed tokens under one document per minute. Refuted if it triggers on S01 / S02.

### Considered and not proposed

- Output-length reservation quantiles (#25): outputs are < 1% of a request's KV.
- Block-granular cost-aware GPU eviction (AsymCache-style scoring): holes (#13) and no kernel for them on our path.
- Prefetching whole documents into the GPU pool ahead of need (TripleKV argues against it for the same reason we
  would: it takes blocks from running work).
- Learned reuse or length predictors (KVLearn, Stint's probe): trained components.
- Position-independent or blended reuse (Tessera; CacheBlend-type blending): outputs change.

---

## 4. Looked for, not verified

- **A cost model for "wait for an in-flight prefix vs prefill it again".** Not found. Strata (in our notes), Tessera
  and PEEK all wait or reorder; none gives a bound on the wait or a condition under which duplicating wins. Searches
  for "delayed hits" in LLM prefix caching returned only Strata.
- **Stint's measured transfer speeds and swap times** (its appendix G.8): beyond the part of the page that was read.
  TokenFlow gives no transfer speeds. Continuum says it profiles CPU offload throughput and gives no value.
- **PAT / CoDec / FastTree with 2-8 queries on a 100K+ shared prefix:** not evaluated in PAT (largest prefixes a few
  thousand tokens); the other two were read at abstract level only.
- **AsymCache:** cost-model coefficients are not reported; the abstract (TTFT 1.90-2.03x) and the body (up to 1.86x)
  disagree; its "Max-score" baseline (Wang et al., 2025) was not identified.
- **PEEK:** first-version date (the search listing shows May 2026 against a 2607 identifier); the value of its warm
  threshold; whether the vLLM patch keeps LRU order among zero-demand blocks.
- **k-LPM venue:** NeurIPS 2025 appears in the search listing; the proceedings page was not opened. Its pseudo-code
  (oldest first, then k - 1 matches) and its introduction (k matches, then the oldest) differ.
- **HAServe:** numeric values of its horizon parameters and threshold are not given; an earlier title ("PRISM") shown
  by a third-party listing was not confirmed.
- **A successor to vAttention / Jenga for GPU-side KV allocation:** none found. Searches returned eLLM (in our notes),
  Tangram (lossy, not opened) and a survey (arXiv 2607.02574, not opened).
- **CUDA-graph memory and workspace reuse:** nothing new that could be verified (vendor guides, a forum thread, and
  "Elastic KV", which is in our notes).
- **Seen in search results only, not opened:** CacheBlend (approximate reuse, out of scope), ECHO (OSDI '26,
  sparse-attention models), KVDrive (abstract only: sparse fetch, lossy), KVCompass, "An Internet for the KV Cache",
  InferScale, SYMPHONY, MIRAGE, KunServe, NELSSA, Semantic Scheduling (arXiv 2506.12204), QUARTZ (in file A),
  NVIDIA Dynamo KVBM design pages (no host-tier latency figures in the snippets), the ReplaySSM paper itself.
- **"Is the GPU Half-Empty or Half-Full?"** (arXiv 2410.17840): abstract opened; it names no mechanism, so it is not
  in the table.
- **vLLM PR #10128** ("Prefix Cache Aware Scheduling [1/n]", merged 23 Nov 2024, opened today): counts cached tokens
  out of the step budget; it does not reorder the queue and is long since part of the engine we ship.
- **Self-check of this file:** after writing, the numbers of sections 1 and 2 were searched again in the page
  extractions saved in this session. Two statements that could not be found again were removed (a hit-rate pair in
  the Concur paragraph, a label on Tessera's reuse method). The check is by text search of the extractions, not a
  second reading of the papers.
- **Not verified about our own build** (needed before B1, B4, B6): that a preempted decoding request resumes from the
  host tier at the prompt-tail state without restarting at token 0; whether host discards occur on S11 / S12; whether
  `sched_hit_short` is non-zero for first followers of lone leaders.

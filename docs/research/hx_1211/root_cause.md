# Where the burst's 236 s go, and what can still be removed (2026-12-11)

Hardware of every A100 number: RunPod **A100 80GB PCIe** (secure cloud, pod o2swrwozdxq6jc, EPYC 7763), one run each unless
stated. This is not the evaluator's 40GB card (lower power limit and memory bandwidth by the data sheets; not measured).
Reference: uncapped BF16 server on the same pod, every request alone and cold. MODEL = computed, not measured.

## 1. Builds on the same 60-question burst

| Build | Raw QPS | Output tokens | QPS at the reference's 9,447 output tokens (MODEL) | Joint SLO | Worst TTFT | Worst TPOT |
|---|---:|---:|---:|---|---:|---:|
| v1.3.0 | 0.2404 | 10,610 | 0.251 | 60/60 | 8.71x | 5.75x |
| v1.3.2-rc11 | 0.2537 | 9,222 | 0.252 | 60/60 | 8.32x | 7.75x |
| rc11 + native MTP (k = 2, whole prompt) | 0.2577 (valid 0) | 9,511 | 0.258 | 57/60 | 8.45x | 386.9x |

**Correction.** rc11's +5.5% over v1.3.0 is not a speed-up: v1.3.0 wrote 15% longer summaries in its run (int8 KV changes the
text of long summaries from run to run), and 954 extra decode steps explain the whole difference. Normalisation: makespan
minus (output tokens - 9,447) x decode-only time per token of rc11 (81.6 s / 9,050 = 9.0 ms; MTP 7 ms). rc11's gain is in the
SLO margins under overload, not in throughput. From now on burst comparisons are reported with output tokens.

## 2. Makespan of rc11 (burst, 236.0 s)

GPU utilisation mean 98.8%; GPU idle with queued work 0.0 s; 0 preemptions; computed prompt tokens 1,238,318 of 1,238,341
needed. So Type A (idle) and Type B (repeated work) are both ~0 s. What is left is necessary work done below the hardware's
rate (Type C) and decode steps that read all weights for 1.76 tokens.

| Component | v1.3.0 | rc11 | Avoidable | Physical lower bound | Headroom |
|---|---|---|---|---|---|
| Prefill-carrying steps, total | 139.3 s in chunks >= 5K (logged) | 154.4 s (attributed) | see rows below | ~99 s + state updates | ~40 s, not reachable with known kernels |
| - dense GEMMs | NOT MEASURED | ~74 s (MODEL from microbenchmarks) | 0 tokens repeated | ~61 s at ~280 TFLOP/s (power-limited) | ~13 s |
| - attention (81.18 Gtok^2) | NOT MEASURED | 57-64 s (MODEL; 176 TFLOP/s measured in the kernel) | draft/last-layer rows only | ~38 s at ~280 TFLOP/s | 19-26 s |
| - linear attention, norms, launches | NOT MEASURED | 16-23 s (difference) | - | NOT MEASURED | NOT MEASURED |
| Decode-only steps | 6,094 steps, 105.4 s (logged) | 5,140 steps, 93.5 s logged / 81.6 s attributed | steps, through verified drafts | 1 weight read 10.5 ms per step | 35-45 s with 2.2 tokens per step |
| - of it KV reads | NOT MEASURED | ~17 s (MODEL) | - | bandwidth-bound | small |
| First-use kernel compiles / loads | NOT MEASURED | ~0.9 s once per server | all | 0 | 0.9 s |

The two columns use different bookkeeping where marked (logged: a step's line includes waiting for the previous one).

## 3. Levers, ranked

| Lever | Evidence | Effect on the burst | Decision |
|---|---|---|---|
| Native MTP without the whole-prompt draft pass (MTP-W) | A100: steps 5,140 -> 2,746, but +22 s prefill (draft layer over the prompt + last-layer shortcut off) | ~210 s, ~0.285 QPS (MODEL) | in development |
| Larger KV pool | simulator: +3% per +40K tokens | memory-bound at 24 GiB | only through freed memory |
| Faster prefill attention kernel | simulator: +20% kernel = +4% QPS | | open, hard |
| Attention segment size | **A100: 4K-32K segments 165-178 TFLOP/s, best is +1% over today's 16K** | < 0.5% | Reject |
| Multi-query decode kernel (with MTP only) | **A100: 3 tokens per row cost 1.06-1.11x of one; 4.3-5.5x faster than stock for 1-2 rows, 15.6x for 4 rows** | part of MTP | Adopt with MTP |
| Order of the books, chunk budgets, pacing constants | 12-10 order model <= 3% | | no further tuning |

Why MTP gained only 2-3%: `docs` of EXPERIMENTS, session 2. Each proposed token is verified by the full model, so the draft
layer does not need the whole book; MTP-W computes it for the end of the prompt only.

## 4. TPOT of 4-6 token answers (one clock for client and server)

`stream-cand` (rc11 + trace) and `stream-ref` (BF16 reference + trace), 24 requests each:

- Both servers generate at the same rate: 13.8-16.1 ms per token (rc11), 13.3-15.8 (reference); next to a running summary rc11 is
  **faster**: 16.0 vs 19.0 ms.
- vLLM's API process primes its detokenizer with the whole prompt when the first token arrives: 30-36 ms at 71K tokens, 84-99 ms at 208K.
  The first token reaches the client 32-102 ms late (one reference request: 131 ms), and by then most of the answer is ready.
- So the client's TPOT of such an answer is 0.22-0.36 ms (reference, 5-6 tokens, prompts >= 144K) although a token takes ~15 ms. The 10x limit is
  then 2-4 ms per token: **any** step that interrupts a 4-6 token answer for more than the priming time breaks the limit.
- This is stock vLLM behaviour on both sides; nothing in HERMES delays a chunk, and nothing will be changed to do so. The fair
  defence is to finish short answers without interruption, which rc11's whole-answer sprint does, and to have no compile
  stall while serving (the MTP run's two worst violations were one 0.95 s compile).

## 5. The official result (0.0383 QPS, ~57% within the SLO) against the internal ~0.25

**The cause is NOT DETERMINED**: the hidden workload and per-request logs are not available. What is measured for the same build
(v1.3.0) on one pod: 0.2404 on a burst with 6 questions per book, 0.0505 without any reuse (22 books, 22/22 within the SLO),
0.1082 on the public sample (bounded by its arrivals). The workload alone moves one build by 4.8x, so an internal burst QPS says
nothing about the official one.

| Factor | State |
|---|---|
| Share of reused prompt tokens | measured: 4.8x between 83% and 0% reuse |
| Arrival rate below capacity | measured: the sample caps at 0.108 for any build |
| Sustained load above capacity without reuse | MODEL: 63 / 90 / 93% within the SLO for v1.3.0 / rc11 / rc11+MTP at 0.07 req/s. **No build here reaches 100% then** |
| Reference on the evaluator's card | NOT MEASURED (no 40GB PCIe card) |
| Host CPU speed | MODEL: no violation for CPU times 0.25x-4x |
| Non-root start | measured: rc11 starts as uid 12345 (ready after 100 s) |

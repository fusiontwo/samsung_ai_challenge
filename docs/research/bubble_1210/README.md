# Bubble-driven optimization — 2026-12-10 (A100 80GB PCIe pod)

Method: workload characterization -> execution observation -> bubble classification -> root cause -> runtime
co-design -> implementation -> A100 measurement -> ablation. Every number below names its GPU. The pod of this night
is an **NVIDIA A100 80GB PCIe** (300 W, driver 595.112.07, PCIe gen4 x16, 252 vCPU EPYC 7763), not the evaluator's
A100 40GB PCIe and not the A100-SXM4-80GB pod of 12-08/09. Nothing here is a 40GB PCIe measurement.

Tools: `benchmarks/analysis/critical_path.py` (exclusive step classes), `preempt_forensics.py` (B11),
`bubble_report.py` (taxonomy table), step trace v2 (`HERMES_STEP_TRACE=2`: per engine step free blocks, held
requests, partial prefills, outstanding blocks, overcommit credit, head need / hit; per request first schedule,
first token, end, GPU / host prefix hit, preemptions).

## 1. Observations and root causes (W03 = burst of the 60 official requests, MEASURED, A100 80GB PCIe)

| run | config | QPS | verdict (SXM4 ref) | makespan s | prefill tokens done / needed | recomputed |
|---|---|---:|---|---:|---:|---:|
| w03-v122-l1 | v1.2.2 (production) | 0.2094 | INVALID (10 SLO, TTFT 18.65x) | 286.5 | 1,409,399 / 1,238,341 | 171,058 |
| w03-v122-next-1 | v1.2.2 + bundle (FE-TOK, EMB-SO [requested, NOT active: section 11.1], GDN-BV8) | 0.2531 | INVALID (4 SLO, TTFT 11.08x) | 236.3 | 1,240,581 / 1,238,341 | 2,240 |

Both gates use the SXM4 single-run references of 2026-12-08 (prefill chunk ~13% faster there), so the TTFT ratios
are pessimistic; the same-pod reference is being measured (block K-A) and both verdicts are kept.

### O2 — the 171K-token recomputation (B11) has two different causes

`preempt_forensics.py results/a100pod/20261210/w03-v122-l1`:

| event | t | victim | state before | freed | cause (code) |
|---|---:|---|---|---:|---|
| 1 | +110.76 s | two overcommitted prefills (prompts 120,648 and 117,536) holding 10 + 6 blocks after 91 s | free 3, 4 partial prefills, outstanding 193, credit -33, 3 decodes | 16 blocks = 17K tokens | a decode crossed a block boundary with the pool at 3 free blocks (`pace_prefill` keeps `OC_RESERVE x decodes`, sibling admissions used it); vLLM `schedule()` preempts `running[-1]` |
| 2 | +234.96 s | the only running request, a 208,473-token prefill with 147 blocks computed | free 3, outstanding 45, credit -47, the last decode had just finished | 147 blocks = 160K tokens | **pacing was skipped because no decode was running** (`if decodes and budget != len(decodes)`), the finished request's blocks come back one step late (vLLM defers the free while its last scheduled step is in flight), the prefill got a full 8192-token chunk, `allocate_slots` failed, vLLM preempted the prefill itself |

Event 2 is 94% of the recomputed tokens and is deterministic given the state (lone prefill + deferred free), not
bad luck. Cost in that run: 171,058 tokens x 0.143 ms/token (that run's prefill rate) = **24.5 s of the 286.5 s**.
Fix: I-18 (`HERMES_SLO_OC_PACE_IDLE`): pace by free blocks also without a decode; a prefill that cannot advance
waits at most 2 s (empty steps let the in-flight step finish), then stock vLLM resolves it (deadlock safety).

### O3 — why prefix siblings start 32-90 s late (B02 + TTFT tail)

Book 86 in w03-v122-next-1: leader (117,536 tokens) first token +119.7 s, two siblings admitted in the release
step, the other three start at +151.3 / +153.0 / +153.0 s (TTFT 11.08x). Step trace between +141.7 and +149.8 s:
**102 free blocks, no prefill running, 1-2 decodes, head of the queue needs 112 blocks with expected hit 0**.

1. Release step: the token budget of that step covers 2 of the 5 siblings.
2. Next steps: the next book's overcommitted prefill is a *running* request; vLLM serves running requests before
   waiting ones and the paced budget is exactly the prefill's chunk, so the 3 siblings get no tokens
   (2,123 `oc_paced` steps in that run).
3. The junction's GDN state checkpoint is an unreferenced cached page once the leader has passed it. The next
   prefill takes pages from the free queue and evicts it. The hybrid prefix hit needs the state page: the siblings'
   hit drops to 0 although the leader still holds every KV page of the book.
4. They now look like cold 117K-token requests (need 112 pages), cannot be admitted, and come back through the
   host tier only after the leader has finished and released the book (+151.3 s, `hit_host 117504`).

So the stall is not "missing blocks for the siblings": it is (2) token starvation followed by (3) eviction of one
state page. Fixes, all scheduling / cache-lifetime only (exact):
- I-17 sibling step: long running prefills sit out one step when ready siblings are waiting (vLLM's own
  `next_decode_eligible_step` gate), the step's budget is the siblings' remainders.
- I-17 bounded sibling reserve: pacing and overcommit credit leave the pages the waiting siblings need
  (TTL 8 s per released sibling, cap 32 pages, a leader is never charged for its own siblings).
- I-16 junction pin (existing, never measured on the A100): the waiting siblings hold a reference on their hit
  pages incl. the state page (TTL 30 s, at most 15% of the pool).

### O4 — what the "KV capacity wait" is (B03)

In w03-v122-next-1 the 37.1 s `kv-paced` time is **not idle GPU**: 1-3 summaries decode at 16-17 ms/step
(weight-read bound) while an admitted prefill waits for pages. A decoding summary pins its whole book (66-192
pages of 330). Number of decode steps >= summary tokens / n with n = concurrently decoding summaries <= (pool -
prefilling book) / book ~ 1.9. This is a capacity limit of exact compute, not a scheduling mistake: see section 3.

## 2. Bubble ranking (MEASURED, step classes are exclusive, one serial GPU engine => wall time = critical path)

See `bubbles_w03-v122-l1.md` and `bubbles_w03-v122-next-1.md` (generated by `bubble_report.py`).

| Bubble | v1.2.2 control (286.9 s) | bundle run (236.3 s) | root cause | removable |
|---|---:|---:|---|---|
| useful prefill (not a bubble) | 177.5 s | 157.6 s | 1.238M tokens at 6,977 / 7,870 tok/s | kernel efficiency only |
| B03 capacity (GPU busy, low batch) | 54.1 s | 37.1 s | a decoding summary pins its book | n up: K3 (not exact) |
| B11 redundant work | 24.5 s | 0.3 s | preemption (O2) | all: I-18 |
| B10 end-of-workload tail | 19.8 s | 16.2 s | last summary decodes alone | ~0 (inherent: tokens x step) |
| B02 scheduling (held / policy, decode-only) | 10.9 s | 25.3 s | S3 hold, evicted junction page (O3) | most: I-17 + pin |
| B04/B05/B12 inside decode-only steps (bound, overlaps rows above) | 19.2 s | 20.3 s | 4.1-4.8 ms/step above the weight-read floor | part (needs Nsight) |
| B01 arrival | 0 | 0 | burst | - |
| idle GPU with work queued | 0.1 s | 0.0 s | - | - |
| B07-B09 kernel-level | NOT MEASURED | NOT MEASURED | needs Nsight Compute on the pod | - |

The GPU is never idle in W03 (NVML util ~97%): every removable second is either redundant work, low-batch decode
or a scheduling decision. That is why kernel micro-tuning alone cannot move W03 much.

## 3. Feasibility of the 0.8 target (MODEL, from the measured rates above)

- W03 needs 1,238,341 prefill tokens. Measured useful prefill rate on this pod: 7,870 tok/s => **157.6 s of
  prefill alone** (SXM4 pod: ~137 s). Target makespans: 0.8 QPS = 75 s, 0.7 = 85.7 s, 0.5 = 120 s, 0.4 = 150 s.
- Prefill FLOPs (dense 17.21 PF + attention 9.95-11.37 PF + GDN 0.157 PF) at 100% of 312 TFLOPS: 87.6-92 s.
  Even a perfect kernel on this hardware misses 75 s with decode, tail and scheduling at zero cost.
- Decode side: ~9.3K summary tokens need >= 9.3K / n engine steps; a step costs >= 12.5 ms (weights are read once
  per step). n ~ 1.9 with exact KV (book pinned) => ~78 s of decode-only steps, minus what rides along prefill.
- Exact-compute expectation on this pod: ~157.6 (prefill) + ~16 (tail) + ~25-45 (capacity) = 200-220 s =>
  0.27-0.30 QPS. With K3 (n ~ 3.6-7): 176-190 s => 0.32-0.34 QPS. **0.8 is not reachable by removing bubbles**;
  it needs >= 2x less prefill work, i.e. a different (non-exact) prefill algorithm, which stays in the research
  track (compliance row 13b: rare catastrophic drift measured for SPA, EXP-047).

## 4. Hardware characterization (MEASURED on the pod, NVML only, no CUDA context: `hw_clock_power.csv`)

| item | A100 80GB PCIe (this pod) | note |
|---|---|---|
| power limit / default | 300 W / 300 W | SXM4 pod of 12-08/09: 400 W; evaluator A100 40GB PCIe: 250 W (datasheet, NOT MEASURED) |
| SM clock idle / under BF16 prefill | 1410 MHz / **1200-1215 MHz** | `clocks_throttle_reasons.active = 0x4` (software power cap) during prefill, power 270-310 W |
| memory clock | 1512 MHz | constant |
| temperature under load | 64 C GPU / 65 C memory | limits 85 / 95 C: no thermal throttle |
| ECC | enabled | |
| PCIe link | gen4 x16 | host KV tier restore, CPU embedding rows |
| CPU | 252 vCPU AMD EPYC 7763 (container sees all) | FE-TOK: tokenizer 324 -> 91 ms per 120K-token prompt |

**Observation 1 explained.** The PCIe card is power-capped: under tensor-core load the SM clock drops by 14-15%
(1410 -> ~1205 MHz) with reason "SW power cap". Prefill is compute-bound, so it slows by the same amount (measured:
dense -11.7..11.9%, attention -8.9%, full chunk 1.025 s vs 0.908 s on the 400 W SXM4 card). Decode is memory-bound
(weights read at ~92% of HBM bandwidth) and loses only ~4%. The step from -13% kernel speed to -24% QPS in the
control run is not hardware: it is the 171K-token recomputation (24.5 s) and a longer capacity stall, both
event-driven (section 1). The bundle run on the same pod shows the pure hardware effect: 236 s vs 216 s (-9%).

Consequence for the evaluator (A100 40GB PCIe, 250 W, 1,555 GB/s; **no measurement exists**): compute-bound
prefill is likely slower again (lower power cap), memory-bound decode slower by up to the bandwidth ratio (0.80).
Scale each regime separately, never the QPS as a whole; the single-run reference slows with the same factors, so
SLO ratios move much less than absolute times. Nothing in HERMES depends on clock or power settings.

## 5. Same-pod reference and the arms of block K (MEASURED, A100 80GB PCIe, 2026-12-10 00:35-01:45 KST)

Table: `benchmarks/analysis/waterfall.py results/a100pod/20261210` (both gate references, recomputed tokens); raw lines
in `results/a100pod/20261210/ledger.tsv`.

**Same-pod BF16 cold single-run reference** (`ref-single-cold`, 60 requests one at a time, empty prefix cache):
summaries' cold TTFT sums to 175.1 s (6,834 tok/s for the BF16 baseline engine), summary TPOT 13.3-16.0 ms
(13.3 ms at 71K context, 16.0 ms at 208K), short answers 0.4-14.3 ms (median 11.5 ms; a short answer's reference TPOT
is BELOW the decode step time because the first SSE chunk carries several tokens). Gates against this reference use the
tag `w03cold-pcie`; the SXM4 reference of 2026-12-08 (`w03cold`) is kept next to it for every run. Thresholds unchanged.

**Foreign memory blip (correction).** `official-next` was gated INVALID (memory, 24.191 GiB). The excess is a foreign
process on the host, not ours and not my analysis command: +0.414 GiB for ~1.5 s at 00:00:07, 00:45:06, 01:00:05,
01:15:05 KST (every 15 minutes, `gpu_mem.json: foreign_events`; our own peak 23.80-23.86 GiB, process sum 22.95 GiB).
The gate keeps the device number (INVALID stays in the ledger); the candidate rule (`scripts/runpod/lib_pick.py`)
treats a memory-only failure as valid only when the sampler attributes it to a foreign process, and prefers arms whose
own peak + 0.414 GiB stays under 24 GiB (X2 / X4: memory margin 1.1 GiB).

**Recomputation (B11) is gone with I-18, and overcommit OFF is not a fix.** `w03-next-nooc-1` (overcommit admission
off): 3 preemptions, 67,456 tokens recomputed: stock vLLM admits chunk by chunk and preempts `running[-1]` when a decode
crosses a block boundary with 0-3 free blocks. I-18 arms (prefill paced by the free blocks, also with no running
decode): 0 preemptions, 0-1,152 recomputed tokens in 4 of 4 runs.

**Prefix-family stall (O3) is gone with I-17 + I-16.** `w03-next-i18-sib-pin-1`: 0.2510 QPS, 0 SLO violations under
BOTH references (TTFT 9.83x SXM4 / 8.54x same-pod, TPOT 5.25x), min accuracy 0.9415, 50 junction pins, 0 recomputed.

**Short-answer TPOT (new finding).** `w03-next-i18-1`: en_sum_next/48/0 TPOT 128.9 ms vs limit 107 ms (12.05x). Its
reference answer has 13 tokens (TPOT 10.73 ms), ours 50 tokens; the sprint covered the first 32 tokens, banked
slack at kappa x (modelled step 13.9 ms) and the controller spent it on five ~1 s prefill steps: mean TPOT = kappa x the
step time = 12x the reference. Fix: sprint the whole short answer (`HERMES_SLO_SPRINT=128`, X1).

**Chunk cap 4096 is slower (Build 4, negative).** KV pool 350,232 -> 388,440 tokens (+10.9%) but 0.2385 vs 0.2510 QPS.
The same first book in prefill-only steps: a 3,264-token step costs ~20 ms more than its share of a 7,616-token step
at 60K context (16 ms at 26K, 26 ms at 98K). **A step that carries prefill tokens pays a fixed
~20 ms + ~0.25 ms per 1000 tokens of cached context** (eager forward of 32 layers + SEG-FA2 dequantizes the request's
whole int8 context in each of the 8 attention layers of every step); a decode-only step (CUDA graph) costs 14-18 ms.
Controller fit of the same quantity: `mix[0]` = 34-69 ms.

**Where the time goes (step classes, exclusive).**

| run | steps | decode-only steps | their time | mean decode batch | mixed steps | their time | prefill tok/s in mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| w03-v122-l1 | 5,612 | 4,721 | 84.8 s | 1.82 | 840 | 150.6 s | 6,939 |
| w03-v122-next-1 | 4,761 | 4,265 | 78.6 s | 1.99 | 467 | 128.5 s | 8,053 |
| w03-next-nooc-1 | 4,807 | 4,371 | 79.8 s | 2.06 | 385 | 112.1 s | 8,391 |
| w03-next-i18-1 | 4,834 | 4,030 | 72.0 s | 1.88 | 775 | 147.6 s | 7,026 |
| w03-next-i18-sib-1 | 4,635 | 3,857 | 70.0 s | 2.11 | 748 | 145.6 s | 7,104 |

Prefill kernel rates from the first book alone (prefill-only 7,616-token steps, position 23K -> 114K):
dt = 0.553 s + 4.99 us x start position, i.e. token-linear part 72.7 ms / 1000 tokens (13.8K tok/s, ~231 TFLOP/s =
74% of the nominal 312 TFLOP/s peak, ~87% of the power-capped clock's peak) and dense attention 0.655 s per Gtok^2
(~200 TFLOP/s = 64% / 75%). Over W03: linear 90 s + attention 53 s = 143 s of the 157.6 s of useful prefill; the
remaining ~15 s is per-step fixed cost.

Two consequences:
1. **The decode-only time (70-85 s) is bandwidth work, not idle GPU**: 3,900-4,700 steps x 16-18 ms, each reading the
   16.5 GiB of weights for ~2 tokens. It can only shrink with more summaries per step (KV capacity: the pool holds 2-3
   books) or with decode tokens riding on prefill steps. Riding is expensive on this path because of the fixed cost.
2. **Small mixed steps are the removable part.** The controller spent its TPOT allowance every step: 660 of 748 mixed
   steps of w03-next-i18-sib-1 carried < 2K tokens (mean 0.11-0.14 s, 4.9-7.7K tok/s). I-19 (full-chunk banking,
   `HERMES_SLO_BANK`): decode-only steps until the allowance covers the whole chunk, then one full step. Closed-loop
   model with the measured costs (tests/unit/test_slo_controller.py): makespan -10..-19%, mixed steps -88%, mean-TPOT
   bound kept (and tighter in the first uncalibrated steps). A100 arms X3 / X4: see section 6.

**K3 (first arm).** `w03-k3-next-i18-sib-1`: 0.2378 QPS, mean 1.0005 / min 0.9293, 6 requests compacted, 314 blocks
freed, 0 preemptions; KV-blocked decode-only time 40 -> 27 s but mixed time 146 -> 173 s: with more decodes next to the
prefill, more steps are TPOT-limited small chunks. K3 alone moves the bottleneck to the per-step fixed cost.

## 6. Kernel-level observation on the PCIe card (MEASURED microbenchmarks, A100 80GB PCIe, 2026-12-10 01:44-01:46 KST)

No server running; same tools as on the SXM4 pod of 12-08 (`benchmarks/kernels/bubble_bench.py`, `overlap_bench.py`,
`benchmarks/micro/hw_ceiling.py`); files `results/a100pod/20261210/{bubble_bench_pcie_c*.json,overlap_bench_pcie_b4.json,
hw_ceiling_pcie.json,hw_clock_power_kernel.csv}`. Microbenchmark numbers are per piece, not end-to-end gains.
The card is power-capped during these benches as well (active samples: SM clock 1,266 MHz mean / 1,035 min of 1,410,
277 W), so the reachable peak is ~280 TFLOP/s (312 x 1266/1410), not 312.

**Hardware ceilings**

| quantity | measured | note |
|---|---:|---|
| HBM read / copy bandwidth | 1,784 / 1,713 GB/s | 2 GiB tensors |
| decode GEMVs, all weights once (M=1 / M=4) | 10.54 / 10.10 ms for 15.86 GB = 1,504 / 1,570 GB/s | 84-88% of the read bandwidth: the weight-read floor of a decode step |
| engine decode-only step (controller fit, same pod) | 13.6 ms + 0.42 ms x rows + 10.1 ms x Mtok context | 3 ms above the GEMV floor (GDN decode, attention, norms, sampling) |
| BF16 GEMM at prefill shapes, M=7616 | 217-240 TFLOP/s | 70-77% of nominal, 77-86% of the capped clock's peak |
| BF16 GEMM, M=1088 | 139-211 TFLOP/s | small output dims (4096x4096) fall to 139 |
| all GEMMs of one forward, M=7616 | 457.7 ms = 60.1 ms / 1000 tokens | engine token-linear part: 72.7 ms / 1000 tokens (GEMM = 83% of it) |
| PCIe H2D / D2H pinned | 15.4 / 16.3 GB/s | host KV tier path |

**Per piece of a prefill step (one layer)**

| piece | chunk 7,616 | chunk 1,088 | chunk 544 |
|---|---|---|---|
| MLP GEMMs | 9.67 ms, 238 TFLOP/s, idle 1% | 1.60 ms, 205 TFLOP/s, idle 8% | 0.99 ms, 166 TFLOP/s, idle 15% |
| GDN (FLA chunk rule, production path) | 1.62 ms wall / 1.24 busy (idle 23%) | 1.09 ms wall / 0.21 busy (**idle 81%**) | 1.17 ms wall / 0.12 busy (**idle 89%**) |
| GDN (FlashInfer kernel, not in production) | 1.44 ms | 0.63 ms (0.44 ms at T=1024) | 0.60 ms |
| dense attention, context 65,536 | 46.7 ms, 185 TFLOP/s | 9.52 ms, 124 TFLOP/s | 5.27 ms, 111 TFLOP/s |
| dense attention, context 196,608 | 133.8 ms, 187 TFLOP/s | 27.5 ms, 128 TFLOP/s | 15.3 ms, 115 TFLOP/s |

Reading (the bench stores KV as FP8; production int8 per-token-head has the same structure):
- **B04 launch bubble in the GDN layers**: the FLA chunk path is 7 kernels of 18-30 us separated by Python; below
  ~2K tokens the layer costs ~1.0-1.2 ms whatever the chunk (80-89% idle GPU). 24 GDN layers => ~24-28 ms per step.
- **Context-linear fixed cost in the attention layers**: a 1,088-row chunk costs 9.52 ms where its share of the
  7,616-row call is 6.67 ms (65K context), 27.5 vs 19.1 ms at 196K: +2.9 ms and +8.4 ms per layer and step
  (dequantization of the whole cached context into the BF16 scratch, done once per step whatever the chunk). 8
  attention layers => ~23 ms per step at 65K, ~67 ms at 196K (packed q-tail path for <= 2048 rows: ~12 / ~30 ms).
- Sum: a small prefill-carrying step pays ~40 ms at 65K context and ~60-90 ms at 196K before any token-proportional
  work. This is the fixed cost seen in the scheduler trace (section 5) and the reason for I-19.
- **B09 (resource complementarity)**: prefill chunk and decode batch on two streams in one process: prefill slows
  1.315x, 22 decode steps fit, net time saved 8.5% (`overlap_bench` b4). No free lunch from co-execution on this card:
  the decode stream competes for the same bandwidth and SMs. Not pursued.
- GEMM is at the practical limit of cuBLAS on this card; attention reaches ~66% of the capped peak at full chunks
  (upper bound of a better attention kernel: ~15 s of the 53 s of W03 attention); decode steps are at 78% of the
  weight-read floor (upper bound: ~15 s of the 70-85 s).
- `bubble_bench --chunk 544` aborted in its SPA piece (CUDA illegal address, research-only kernel at a 64-row chunk);
  the production pieces above had completed. SPA is not part of any candidate.

## 7. Integrated exact arms, I-19 on the A100, and where the time is now (MEASURED, A100 80GB PCIe, 02:00-02:25 KST)

All runs: W03 burst (60 official requests at once), single run each unless a repeat is listed in section 8.
Verdicts are given against the SXM4 references of 12-08 and against the same-pod reference; nothing was re-thresholded.

| arm | config | QPS | verdict SXM4 ref / same-pod ref | SLO viol | worst TTFT x | worst TPOT x | mean / min acc | peak GiB (device / own) | recomputed tok |
|---|---|---:|---|---|---|---:|---|---|---:|
| X1 | exp_v130_exact (bundle + I-18 + I-17 + pin + whole-answer sprint) | 0.2315 | INVALID (slo) / VALID | 6 / 0 | 10.158 / 8.822 | 5.887 | 1.0012 / 0.9490 | 23.701 / 23.701 | 0 |
| X3 | X1 + I-19 banking | 0.2539 | INVALID / INVALID, memory only: foreign 0.414 GiB blip | 0 / 0 | 9.402 / 8.184 | 5.75 | 1.0028 / 0.9144 | 24.191 / 23.798 | 0 |
| **X5** | X3 + memory margin 1.7 GiB (= staged v1.3.0, `configs/candidates/release_v130.yaml`) | **0.2499** | **VALID / VALID** | 0 / 0 | 9.569 / 8.311 | 6.0 | 1.0012 / 0.8715 | 22.768 / 22.768 | 0 |
| K3-X3 (NOT exact) | exp_v131_k3_bank (K3 + bundle + I-18 + I-17 + sprint + I-19) | 0.2704 | INVALID / INVALID, memory only: foreign blip | 0 / 0 | 8.919 / 7.746 | 5.5 | 1.0027 / 0.9474 | 24.232 / 23.851 | 0 |
| K3 alone on v1.2.2 (NOT exact) | candidates/v124_k3 | 0.2449 | INVALID / INVALID (min accuracy 0.0909) | 7 / 0 | 10.137 / 8.813 | 8.667 | 0.9821 / 0.0909 | 23.744 | 0 |

Internal gates on W03 for X5 (`gates.py --internal`; W03 is a stress scenario, the release gate uses the official
sample): memory 22.768 <= 23.0 pass, mean / min accuracy pass, latency <= 8x **fails** (TTFT 8.31x same-pod reference,
9.57x SXM4 reference). A burst of 10 books puts the last book's first token behind nine other prefills by construction.

**I-19 confirmed on the A100** (`benchmarks/analysis/step_classes.py`): one flag between X1 and X3.

| run | mixed steps (of which < 2K prefill tokens) | mixed s | prefill tok/s in mixed steps | prefill-only s | decode-only steps | decode-only s | ms per decode-only step | rows per decode-only step |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| v1.2.2 (w03-v122-l1) | 840 (762) | 150.6 | 6,939 | 51.4 | 4,721 | 84.8 | 18.0 | 1.82 |
| bundle + I-18 + I-17 + pin | 574 (473) | 137.2 | 7,536 | 30.1 | 4,049 | 71.0 | 17.5 | 2.09 |
| X1 | 713 (619) | 149.3 | 6,925 | 30.2 | 4,309 | 79.2 | 18.4 | 1.91 |
| X3 (banking) | 152 (3) | 105.6 | 9,827 | 29.6 | 4,891 | 100.6 | 20.6 | 2.00 |
| X5 (banking, margin 1.7) | 145 (11) | 99.0 | 9,603 | 44.6 | 5,413 | 96.0 | 17.7 | 1.75 |

- Mixed steps fall 713 -> 152, the prefill rate inside them rises 6,925 -> 9,827 tok/s (+42%), makespan 259.2 -> 236.3 s
  (-8.8%; one run each, run-to-run spread of this workload on this pod is a few percent, see the repeats).
- Prefill-carrying time of X5 = 99.0 + 44.6 = 143.6 s, the measured full-chunk cost of the workload's prefill
  (section 5: 90 s token-linear + 53 s attention = 143 s). **The per-step fixed-cost bubble is gone**; X1 paid 179.5 s.
- The price: the decode tokens that rode on small mixed steps now need decode-only steps (+580 steps, +17-21 s).

**Kernel-level view of each step class** (`HERMES_STEP_PROF`, run `w03-x1-stepprof`, 35 profiled steps of a live W03
burst, not gated; `stepprof_x1.md`):

| step class | wall ms | GPU busy ms | idle % | kernels | what the busy time is |
|---|---:|---:|---:|---:|---|
| decode-only (2 rows) | 17.4 | 14.4 | 17 | 448 | GEMM/GEMV 10.6 ms (= the weight-read floor of section 6: 10.5 ms), decode attention 3.5 ms |
| mixed, ~1K prefill tokens | 131.2 | 118.4 | 9 | 1,096 | GEMM 64 ms, prefill attention 35 ms |
| mixed, >= 2K prefill tokens | 280.8 | 272.2 | 3 | 943 | GEMM + prefill attention |
| prefill-only, 7,616 tokens | 839.6 | 824.3 | 2 | 800 | GEMM ~46%, prefill attention ~45% |

- **Inside a step the GPU is busy 91-98% of the time.** Gaps: 3-9 ms per prefill-carrying step between the token D2H and
  the embedding H2D (CPU embedding gather, grows with the chunk: 8.5 ms at 7,616 tokens = 1.2% of the step, ~1.4 s
  per W03); a sibling step with 4 prefill requests is 47% idle (per-request Python between the GDN chunk kernel and the
  state scatter; 4-23 such steps per run).
- A decode-only step is **bandwidth-bound**: 10.6 of 14.4 busy ms stream all 15.86 GB of weights once for two rows.
  5,413 such steps = 57 s of weight streaming per W03 burst (B09: the step's compute capacity is unused).
- Idle in decode steps: 3.1 ms of 17.4 (448 short kernels; largest single gap 0.66 ms) = ~17 s per burst (B04).

**Where the 240.1 s of X5 go** (scheduler trace classes; KV occupancy from the same trace). *Correction, section 11.2: ~10.7 s of the decode-only rows below are the launch of the following prefill step and belong to "mixed" (154 s prefill-carrying, 85 s decode-only).*

| class | time s | steps | KV pool used (median) | bubble |
|---|---:|---:|---:|---|
| mixed (prefill + decode rows) | 99.0 | 145 | 84% | useful prefill at the full-chunk rate |
| prefill-only | 44.6 | 41 | 50% | useful prefill (burst start: arrival / tokenization limited, 6.5K tok/s) |
| decode-only, admitted prefill waits for KV blocks | 57.9 | 3,329 | **97.5%** | **B03 capacity**: the pool (290,799 tokens) holds 2.3 books of 124K |
| decode-only, nothing waiting | 16.1 | 989 | 72% | B10 end tail: the last summary alone (1,200 tokens x 16 ms) |
| decode-only, all waiting requests held (prefix family not ready) | 13.3 | 771 | 98% | B03 (the family's prefill cannot be admitted) |
| decode-only, policy (banking / sprint) | 7.0 | 246 | 64% | B02: I-19 waiting for a full chunk (the cost of banking) |
| decode-only, head prompt does not fit | 1.7 | 78 | 88% | B03 |

The pool is full during the KV-paced phases: this is capacity, not policy. With the KV pool at 97.5% the only work
the GPU can do is advance the 2 summaries that hold the pool, at one weight pass (10.6 ms) per 2 tokens.

**Remaining exact opportunities** (MODEL ESTIMATES from the measured rates above, NOT MEASURED end-to-end, not built):
1. *Out-of-core prefill* (prefill the next book into the host KV tier while two summaries hold the GPU pool; SEG-FA2
   already reads the cached context segment by segment; PCIe 15.4 GB/s pinned): converts up to the 58 + 13 s of
   capacity-blocked decode-only time into mixed steps. Upper bound ~240 -> ~195 s (0.31 QPS). Needs a KV block manager
   that can hold blocks off-device and a TPOT-safe policy for the short answers of a family whose KV is off-device.
2. *Fixed cost of a prefill-carrying step* (eager forward, ~900-1,100 kernel launches, GDN FLA chunk path 80-89% idle
   below 2K tokens, whole-context dequantization in each of 8 attention layers: ~40 ms at 65K context, 60-90 ms at
   196K). I-19 avoids paying it; removing it would let every decode step carry prefill and remove most decode-only
   steps: bound ~175-185 s (0.33 QPS).
3. Prefill kernels: GEMM is at 77-86% of the capped clock's peak (cuBLAS), dense attention at ~66%: <= ~15 s.
4. Not removable by software: the 300 W cap (SM clock 1,233-1,266 of 1,410 MHz, ~11% of all compute-bound time).
Even all of 1-3 together stay near 0.35-0.40 QPS on W03 with exact compute: 0.7 / 0.8 is not reachable (section 3).

## 8. Final bubble ranking (after the arms) and build waterfall (MEASURED on the A100 80GB PCIe pod unless marked)

**Bubble ranking of v1.2.2 on this card** (run `w03-v122-l1`, makespan 286.5 s, 0.2094 QPS, INVALID: 10 / 4 SLO
violations). Classes overlap where noted; "removable" = what the staged v1.3.0 (X5, three runs) removed.

| Bubble ID | Bubble type | Count | Total time | Critical-path cost | Root cause | Removable time |
|---|---|---:|---:|---:|---|---|
| B07 + B04 + B08 | Intra-kernel / launch / wave tail: fixed cost of prefill-carrying steps | 889 prefill-carrying steps, 762 of 840 mixed steps < 2K tokens | 202.0 s for 1,409,399 tokens; full-chunk cost of the same tokens 162.8 s | **39 s** | the controller spends the TPOT allowance every step; each small chunk pays ~20 ms + 0.25 ms per 1000 cached tokens (eager forward ~1,000 launches, GDN chunk path 80-89% idle below 2K tokens, whole-context dequantization in 8 attention layers, attention at 124 vs 185 TFLOP/s) | **~38 s removed** (I-19: X5 143.6 s for 1,238,341 tokens = full-chunk cost) |
| B11 | Redundant work (recomputation) | 171,058 tokens (160K from one self-preemption of the 208K prompt at +235 s) | 24.7 s at the run's prefill rate | **20-25 s** | overcommit admission lets a prefill outrun the free blocks; with no decode running stock vLLM preempts running[-1], the prefill itself | **all** (I-18: 0 preemption steps in every run with it; 0 recomputed tokens in 13 of 14 such runs, 1,152 tokens = one evicted junction page in the arm without I-16 / I-17) |
| B03 | Capacity | 3,445 decode-only steps with a blocked prefill | 63.6 s (KV-paced 53.4, family held 9.6, admission 0.6) | up to 63.6 s | KV pool of 350K tokens = 2.8 books; a summary holds its book for ~1,000 output tokens | **0** by exact scheduling (X5: 72.9 s with the 291K pool). K3 (not exact): -11 s. Out-of-core prefill: MODEL ESTIMATE up to -45 s, not built |
| B09 | Resource complementarity loss (inside view of the decode-only steps) | 4,721 decode-only steps, 1.82 rows per step | 84.8 s, of which ~50 s is one pass over 15.86 GB of weights per step | overlaps B03 / B10 | a decode step is bandwidth-bound (84-88% of HBM read bandwidth) and carries <= 2 rows because the pool holds <= 2-3 books | not removed (X5: 5,413 steps, 96 s) |
| B10 | End-of-workload tail | 1,209 steps | 19.8 s | 19.8 s | the last (largest) book's summary decodes alone | not removed (X5 16.1 s; floor ~ output tokens x 16 ms) |
| B02 | Scheduling: prefix-family stall | 2 families (books 32 and 48) | siblings wait 90.1 s and 37.9 s after their leader's first token | 0 s of makespan, **10 / 4 SLO violations** (TTFT 18.65x / 16.05x) | ready siblings queue behind an unrelated long prefill; the family's junction page can be evicted meanwhile | **all of the stall** (I-17 + I-16: family gaps <= 1.7 s in X5; 0 / 0 violations in X3 and in 3 of 3 X5 runs. Violations left in other arms, X1 6 / 0 and chunk cap 7 / 0, are late-book TTFT against the SXM4 reference, i.e. makespan) |
| B02 | Scheduling: policy waits | 67 steps | 1.3 s | 1.3 s | sprint | grows to 7.0 s (the cost of banking) |
| B01 | Arrival / front end | 60 prompts, 7.19M prompt tokens | HF tokenizer 324 ms per 120K-token prompt (microbench on this pod), ~19 s of serial CPU at the burst start | not separable in the run | one tokenizer call at a time in the API server | FE-TOK 91 ms per prompt + 4 renderer workers (bundle) |
| B06 | Transfer | every prefill-carrying step | 3-9 ms per step (8.5 ms at 7,616 tokens), ~1.5-4 s per burst | ~2 s | CPU embedding gather between the token D2H and the embedding H2D | partly (EMB-SO, fewer steps) |
| B05 | Synchronization | 0.67 host syncs per layer piece | < 0.1 s | ~0 | - | - |
| B12 | Serving | - | none found (SSE per step, zero errors) | 0 | - | - |
| hardware | 300 W power cap | whole run | SM clock 1,233-1,266 of 1,410 MHz | ~11% of the compute-bound time (~16 s) | PCIe card, throttle reason 0x4 in 93% of the active samples | not removable |

**Build waterfall** (W03 burst, same pod, same night; one run each except X5 = 3 runs and Build 9 = 2 runs; verdict = SXM4 ref / same-pod ref).
Runs differ by a few percent run to run (X5: 237.2-241.7 s), so single-run differences below ~4% are not resolved.

| Build | Optimization | Makespan s | Saved vs Build 0 s | Raw QPS | Valid QPS (same-pod ref; own memory) | Mean acc. | Worst acc. | SLO viol (SXM4 / same-pod) | Peak memory GiB (own) |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| 0 | v1.2.2 (submitted) | 286.5 | 0 | 0.2094 | INVALID | 1.0027 | 0.9409 | 10 / 4 | 23.764 |
| 1 | + bundle (FE-TOK, EMB-SO [requested, NOT active in this and every later build of the table: section 11.1], GDN-BV8, 4 renderer workers) | 237.1 | 49.5 | 0.2531 | 0.2531 | 1.0013 | 0.7890 | 4 / 0 | 23.859 |
| 2 | + I-18 (no self-preemption) | 249.1 | 37.5 | 0.2409 | INVALID (1 TPOT violation, 12x) | 0.9993 | 0.8815 | 8 / 1 | 23.808 |
| 3 | + I-17 (sibling reserve / step) | 246.2 | 40.3 | 0.2437 | 0.2437 | 0.9999 | 0.8590 | 7 / 0 | 23.799 |
| 4 | + I-16 (junction pin) | 239.0 | 47.5 | 0.2510 | 0.2510 | 1.0020 | 0.9415 | 0 / 0 | 23.799 |
| 5 | + whole-answer sprint (X1) | 259.2 | 27.4 | 0.2315 | 0.2315 | 1.0012 | 0.9490 | 6 / 0 | 23.701 |
| 6 | + I-19 full-chunk banking (X3) | 236.3 | 50.2 | 0.2539 | 0.2539 | 1.0028 | 0.9144 | 0 / 0 | 23.798 |
| **7** | **+ memory margin 1.7 GiB (X5 = staged v1.3.0), 3 runs** | **240.1 / 237.2 / 241.7** | **46.4 / 49.3 / 44.8** | **0.2499 / 0.2529 / 0.2482** | **0.2503 mean, VALID under both references in all 3** | 1.0012-1.0026 | 0.8715-0.9342 | 0 / 0 (x3) | 22.766-22.799 |
| 8 | Build 6 + K3 (NOT exact, research) | 221.9 | 64.6 | 0.2704 | 0.2704 | 1.0027 | 0.9474 | 0 / 0 | 23.851 |
| 9 | Build 7 + K3 (NOT exact, research), 2 runs | 225.3 / 222.0 | 61.2 / 64.6 | 0.2663 / 0.2703 | 0.2683 mean, VALID under both references in both | 1.0022 / 0.9991 | 0.9051 / 0.8643 | 0 / 0 (x2) | 22.846 / 22.789 |

Build 1 removed the recomputation of Build 0 by timing (2,240 tokens left), not by construction: with overcommit off
it came back (67,456 tokens); Build 2 removes it by construction and exposes the two hazards that Builds 3-5 fix.
Builds 2-5 trade throughput for validity; Build 6 buys the throughput back by removing the fixed-cost bubble.

## 9. Validation of the staged v1.3.0 (X5) and release status (MEASURED, A100 80GB PCIe, 02:30-03:22 KST)

| check | result |
|---|---|
| W03 burst, 3 runs | 0.2499 / 0.2529 / 0.2482 QPS (mean 0.2503, spread +-1%); VALID against the SXM4 and the same-pod reference in all 3; 0 SLO violations; 0 recomputed tokens; mean accuracy 1.0012-1.0026, min 0.8715-0.9342; own peak 22.766-22.799 GiB |
| W03 internal thresholds | memory, accuracy pass; latency <= 8x fails (TTFT 8.31-8.42x same-pod, 9.57-9.70x SXM4): the last books of a 10-book burst wait behind the others by construction |
| official sample, warm JIT cache (`official-exact`) | 0.1082 QPS (arrival-bound); cold gate VALID against both references (TTFT 3.876x / 3.335x, TPOT 9.778x / 4.571x); mean 1.0041, min 0.9537; device peak 23.160 (foreign blip), own 22.771 |
| official sample from an empty JIT cache, the release config file itself (`official-v130-cold`) | 0.1082 QPS; same-pod reference VALID (TTFT 3.732x, TPOT 4.429x); **SXM4 reference INVALID: one TPOT violation, 14.75x on the 5-token answer en_sum_blank/48/1**; mean 1.0027, min 0.9505; device peak 23.156, own 22.769 |
| internal thresholds on the official sample | same-pod reference: latency and accuracy pass, memory fails on the device number only (23.16 > 23.0 with the 0.414 GiB foreign blip; own 22.77); SXM4 reference: TPOT 9.78x / 14.75x > 8x |
| warm single-run reference (SXM4), for the record | INVALID, 13 and 14 violations (official-next, margin 0.8: 13). Siblings that arrive during their book's prefill cannot be within 10x of a prefix-cached single run; every build measured fails this reference |
| held-out burst (`h10-exact`, 54 requests) | 0 errors, mean 0.9804, **min 0.2** = en_sum_next/1/0 (A -> D), the known borderline question (4 of 4 held-out runs of v1.2.1 / v1.2.2 on 12-09; not in `h10-next` tonight) |
| fresh-container start | empty Triton / vLLM / inductor caches: ready after 297 s (prewarm pass + real start), 290,799-token pool (>= one 262,144-token request) |

**The tiny-answer TPOT ratio is measurement noise, shown with the references alone.** For the 20 official requests
with 2-7 output tokens the client's TPOT is (first visible text -> end of stream) / (tokens - 1): at most two decode
steps divided by 3-5. The gap first-text -> end, per run:

| run | median gap ms | gaps < 5 ms (of 20) | worst TPOT ratio vs SXM4-cold ref | vs same-pod cold ref |
|---|---:|---:|---:|---:|
| BF16 reference, SXM4 pod, cold single run | 4.3 | 11 | 1.00 | - |
| BF16 reference, SXM4 pod, warm single run | 2.2 | 17 | 1.62 | - |
| **BF16 reference, this PCIe pod, cold single run** | 13.5 | 5 | **14.31** | 1.00 |
| v1.2.2 official sample, SXM4 pod (12-09) | 2.3 | 14 | 3.74 | - |
| bundle official sample, this pod | 11.0 | 6 | 7.38 | 2.56 |
| v1.3.0 official sample, this pod (warm JIT) | 10.8 | 5 | 9.54 | 4.78 |
| v1.3.0 official sample, this pod (empty JIT cache) | 11.9 | 5 | 14.69 | 4.52 |

The BF16 reference server, one request at a time, measured against itself across the two pods is at 14.31x: on the
SXM4 host the first text chunk and the last one usually reach the client together (gap < 5 ms in 11-17 of 20), on this
host they arrive one or two decode steps apart for every server, the reference included. v1.3.0's gaps equal the
bundle's and the reference's on this pod. The SXM4-reference verdict of a PCIe-pod run on this metric is therefore not
a property of the build; both verdicts are kept as measured.

**Release status.** v1.3.0 was built and validated as a candidate, and **not pushed**: the release gate did not pass
cleanly under the pre-existing reference (official sample 1 of 2 runs INVALID on the tiny-answer TPOT; internal memory
gate fails on the device number with the foreign blip; held-out borderline flip as in v1.2.2). These are the same
classes of exceptions the user accepted explicitly for v1.2.2, so the decision is the user's again; v1.2.2 stays the
submitted version until then. What v1.3.0 changes for a PCIe evaluator: own memory 23.76 -> 22.77 GiB, no
recomputation, no prefix-family stall, W03 0.2094 INVALID -> 0.2503 VALID on the same card.

## 10. K3 at the release margin, cause of the borderline flips, end of the pod session (A100 80GB PCIe 03:22-03:56 KST; dev GPU where marked)

**K3 + banking at margin 1.7** (`exp_v131_k3_rc_bank.yaml`; K3 is NOT exact, compliance row 5a; research).

| run | QPS | verdict SXM4 / same-pod ref | mean / min acc | SLO viol | worst TTFT x | own peak GiB | mixed s | prefill-only s | decode-only s (rows / step) | K3 compaction |
|---|---:|---|---|---|---|---:|---:|---:|---|---|
| w03-x5-1 (exact, for comparison) | 0.2499 | VALID / VALID | 1.0012 / 0.8715 | 0 / 0 | 9.569 / 8.311 | 22.768 | 99.0 | 44.6 | 96.0 (1.75) | - |
| w03-k3-x5-1 | 0.2663 | VALID / VALID | 1.0022 / 0.9051 | 0 / 0 | 9.247 / 8.031 | 22.846 | 115.4 | 24.7 | 84.7 (2.13) | 6 requests, 4,787 rows, 314 blocks |
| w03-k3-x5-r2 | 0.2703 | VALID / VALID | 0.9991 / 0.8643 | 0 / 0 | 9.237 / 8.022 | 22.789 | 119.2 | 24.7 | 77.2 (2.20) | 6 requests, 4,782 rows, 314 blocks |
| h10-k3-x5 (held-out burst, 54 requests) | 0.1895 (exact: 0.1758) | INVALID (min accuracy; SLO vs the warm reference) | 0.9997 / **0.2** (en_sum_next/1/0, as the exact arm) | 45 | - | 22.768 | - | - | - | 8 requests, 6,211 rows, 533 blocks |

K3 mean 0.2683 = +7.2% over the exact arm at the same margin (0.2503): the released blocks let the next book's
prefill overlap the summaries (prefill-only time 44.6 -> 24.7 s, 2.13-2.20 rows per decode-only step). It stays a
research track. One of the 7 K3 W03 runs of the night (`w03-v124-k3-1`) answered the borderline question
en_sum_next/134/1 wrongly (ratio 0.09: the run is INVALID by the per-request rule); 0 of 22 exact int8 runs did. Two
W03 runs of the final K3 config cannot exclude a failure of that frequency (P(0 of 2 | 1/7) = 73%), and at 1 in 7 the
expected valid QPS (0.2683 x 6/7 = 0.230) is below the exact arm's 0.2503.

**Cause of the held-out flip (en_sum_next/1/0: A in the BF16 reference, D in most int8-KV bursts).** Book 1 of the
held-out set alone, staged v1.3.0 config, on the pod:

| run | how | en_sum_next/1/0 | the book's other 5 answers |
|---|---|---|---|
| h10b1-burst | the book's 6 requests in one burst, nothing else in flight (first tokens of the 5 siblings in one step, as in the full burst) | A (correct) | as the reference |
| h10b1-seq | the same requests one at a time | A (correct) | as the reference |
| h10b1-c4096 | the burst with a 4,096-token step budget (another prefill chunk grid) | A (correct) | as the reference |
| h10-exact, h10-k3-x5 | full held-out burst (9 books in flight) | D | as the reference |
| h10-next (bundle, margin 0.8) | full held-out burst | A (correct) | as the reference |
| history: 5 builds up to v1.2.0-cand-i14 (12-08) | full held-out burst | A | |
| history: v1.2.1, v1.2.2, v1.2.2oc x2 (12-09) | full held-out burst | D | |

The flip needs other books in flight: it is not the chunk grid of the book, not the batching of the siblings and not
the single-request numerics of the server. First-token logprobs of the same prompts, one request at a time
(**dev GPU RTX 5080, diagnostic only**, `results/dev-rtx5080/exp062-borderline-logprob-margin`,
`benchmarks/analysis/logprob_margin.py`, dev config with `max_logprobs 20`):

| request | answer | top-2 first-token logprobs | margin |
|---|---|---|---:|
| en_sum_next/1/0, first request (prefix computed) | A | A -0.7099, D -0.7099 | **0.000** |
| en_sum_next/1/0, same prompt again (prefix from the cache) | **D** | D -0.5903, A -0.8403 | 0.250 |
| en_sum_next/1/1, en_sum_next/1/2 (same book) | A, B (both requests) | | 3.25, 3.00 |
| en_sum_next/134/1 (official set; the question K3 flipped once) | D (correct) | D -0.6703, A -0.7953 | **0.125** |
| en_sum_next/134/0 (official set) | B | | 5.75 |

Every margin is a multiple of 0.125, the spacing of BF16 values in [16, 32). The two questions that flip are ties
within 0-2 BF16 steps of the final logit; the stable ones are 24-46 steps apart. One server gave both answers to one
prompt, depending only on whether the prefix came from the cache. So the flips are a property of prompt + model: any
change of floating-point summation order decides them (batch composition, cache hit or miss, KV quantization, K3),
and the BF16/BF16 baseline is exposed to the same tie under a different batching. No exact change can pin them. What
the record says for the official set's tie (en_sum_next/134/1): correct in 22 of 22 exact int8 runs on the A100 pods
(13 tonight, 9 on 12-08/09); wrong once in 7 K3 runs.

**End of the pod session.** The pod disappeared between 03:55:31 and 03:56:31 KST during the last queued diagnostic
(`h10-exact-r2`, a repeat of the held-out burst: INCOMPLETE, in the ledger). Not our watcher (no terminate call
before 04:05), not the deadman (05:54), not the pod's self-termination (~06:10): provider side; the account's pod list
was empty at 04:00 and the watcher's own termination call then confirmed 0 pods. Every result up to
`h10b1-c4096` had been pulled. Pod time 23:24:35 -> 03:56 KST = 4.52 h at 2.09 $/h = ~9.45 $ (+ ~0.45 $ for the
first, unreachable pod of the night). The cause is not verified (no balance query with this key); an on-demand pod
ending without a request is what an exhausted balance looks like.

**Functional stress of the candidate image (dev GPU, functional only; EXP-063..065).** `hermes:v1.3.0` with the dev
config under two arrival orders the pod did not cover: one burst in round-robin order over the 10 books, and Poisson
0.5 /s with every book revisited after the others. Both: 60 of 60 requests, 0 errors, accuracy ratio against the BF16
reference 1.001 mean / 0.85-0.87 min, no server traceback, prefix cache hit rate 82.8% (the scheduler regroups the
requests by book). The third pattern (held-out books, Poisson) is INCOMPLETE: the dev host ran out of memory and
restarted at 05:21 KST (dev-only cause, see EXPERIMENTS EXP-065); the session ended there.

## 11. Daytime 2026-12-10: two corrections of this record and what the corrected trace says (analysis of the night's traces + dev GPU; NO new A100 run)

Both items were found by re-reading the night's logs, not by a gate. Sections 1-10 keep their wording; the places they
change are marked inline.

### 11.1 EMB-SO was requested but NOT active in every A100 run of the night (measurement != submitted image)

- **What.** 28 of the 31 server runs in `results/a100pod/20261210/` requested `HERMES_EMB_SO=1` and logged
  `EMB-SO NOT active, synchronous gather kept (CalledProcessError: g++ ... hermes/csrc/emb_gather.cpp: No such file)`.
  The other 3 did not request it. No run of the night has the line `EMB-SO stream-ordered embedding gather active`.
- **Cause.** Pod runs are process-mode runs of a pip source install (`pod_up.sh`, `lib_campaign.sh`).
  `pyproject.toml` declared no package data, so `hermes/csrc/*.cpp` was not installed, and the pod has no prebuilt
  `/opt/hermes/lib/libembso.so` (the image has one). The plugin fell back to the synchronous gather, as designed
  (zero-error rule); nothing read the log line. The EMB-SO correctness tests on the pod (`test_bundle_sm80.txt`,
  29 passed) ran from the source checkout, where the file exists.
- **Consequence.** Every "bundle" / X1-X5 / staged-v1.3.0 number of sections 5-10 measures the config **without
  EMB-SO** (15 of its 16 requested features active: FE-TOK, GDN-BV8 and every scheduler feature were on). The
  submitted image `hermes:v1.3.0` (sha256:62987ac7...) runs **with** EMB-SO (active in `make validate-image` and in
  the dev stress EXP-063 / 064: 2 x 60 requests, 0 errors). EMB-SO end-to-end on an A100: **NOT MEASURED**.
- **What is known about the difference.** EMB-SO is exact by construction (byte copies of the same rows), allocates
  no GPU memory beyond the embedding output the synchronous path also allocates (its staging buffers are pinned host
  memory), and any runtime failure falls back to the synchronous gather for the rest of the process. So the memory
  and accuracy gates of section 9 carry over; the throughput and latency numbers are those of the fallback path.
  MODEL ESTIMATE of the difference from the step profile of section 7 (not measured): the gather gap is 8.5 ms per
  full chunk (163 chunks -> ~1.4 s) and the host sync before each decode-only step costs ~0.8 ms of GPU idle
  (~5,400 steps -> ~4 s), i.e. <= ~2% of the 240 s makespan, in favour of the image if EMB-SO works as on the dev GPU.
- **Other days.** 12-09: 16 of 16 runs ALL_ACTIVE. 12-08: 74 of 75; `v120-official` ran with `HERMES_PTH_SEG`
  DEGRADED (disabled after an AssertionError), already superseded.
- **Fix (tooling).** `pyproject.toml` ships `csrc/*.cpp`; `benchmarks/evaluation/feature_check.py` compares the
  launcher's `[hermes] features` line with the activation / failure lines of the server log (ACTIVE / INACTIVE /
  DEGRADED per flag, verdict ALL_ACTIVE / MISMATCH / UNKNOWN, `features_active.json` in the run dir). It runs at the
  end of `scripts/run_bench.sh` and `scripts/runpod/pod_bench.sh`; `lib_ledger.sh` files a mismatching run as
  MISMATCH instead of OK; `gates.py` reports `measures_its_config` (not part of the verdict: the run is a valid run of
  another build); `scripts/release_check.sh` FAILS when the candidate result does not measure its config.

- **The image's own path in CUDA-graph mode (dev GPU, EXP-068, FUNCTIONAL ONLY).** Until today no run anywhere had
  EMB-SO active together with CUDA-graph replay in serving (A100 runs: graphs, EMB-SO inactive; dev runs with the
  image: EMB-SO active, eager). `hermes:v1.3.0` as shipped (no source mount), production config with the dev
  overrides of `dev_prod_graph_hostkv4.yaml` (UVA weight offload, 32K context, host KV 4 GiB), smoke client 4
  documents x 20K tokens: graphs captured (7 piecewise + 5 full), **25 of 25 requests, 0 errors, repeated prompts
  identical, 16 of 16 requested features active, 0 tracebacks**, 1,390 engine steps, GPU peak 14.45 GiB of the
  15.4 GiB dev cap. This is a functional check of the code path, not an A100 measurement.

### 11.2 The "0.15 s decode-only step in front of every banked chunk" is the launch of the chunk, not idle GPU time

Observation (morning): in the three X5 runs 87-96 decode-only steps per run are logged at 0.06-0.6 s instead of the
15.6-15.8 ms median, 10.3-12.5 s per burst, always the step in front of a prefill-carrying step. Hypothesis:
`Scheduler.schedule()` of the chunk step is slow and the GPU idles (B02). **Refuted:**

1. *Engine loop* (vLLM v0.34.0 `EngineCore.step_with_batch_queue`, `UniProcExecutor.collective_rpc`): one thread runs
   `schedule(k+1) -> execute_model(k+1) -> sample_tokens(k+1) -> wait for step k -> update_from_output(k)`.
   `execute_model` is synchronous Python (input preparation, the eager launch of every kernel of the forward); only
   the kernels run behind. The step trace's `dt` of step k is the time between two `update_from_output` calls, so it
   contains the launch of step k+1.
2. *Regression on the night's traces* (A100 80GB PCIe; `w03-x5-1` and `w03-exact-r2`, 102 full-chunk steps each,
   context reconstructed per chunk): chunk step time = 0.588 s + 0.516 s per 100K tokens of context (residual sd
   36 ms / 50 ms); a (decode-only + chunk) pair costs **-7 +- 10 ms / +3 +- 14 ms** more than a chunk after a chunk at
   equal context. The long decode-only step is paid back exactly by a shorter chunk step.
3. *Dev GPU, EXP-066* (cProfile around every `schedule()`; 13 requests, 495 engine steps, banking active): 2 calls
   reach the 5 ms report threshold, the slowest is 7.0 ms with the profiler on.
4. *Step profile of section 7* (real steps, `w03-x1-stepprof`): full-chunk steps are 98% GPU-busy (704 of 718 ms,
   1,081 of 1,095 ms); the only gap above 1 ms is the synchronous embedding gather (8.2-8.6 ms per 7,616 tokens).

5. *Dev GPU, EXP-067* (the new main-thread timers, 498 steps): `dt - (sched + launch + wait)` = 0.4 ms p50 / 1.1 ms
   p95, so the three parts account for the whole step line. A decode-only step in front of a chunk: dt 0.394 s =
   launch of the chunk 0.392 s + wait 0.000 s; a decode-only step in front of a decode-only step: launch 13 ms + wait
   209 ms. (Dev magnitudes are not A100 magnitudes: eager mode and the prefetch weight offloader block the launch.)

So there is no 4-5% scheduling bubble here. The effect is an attribution error of the trace (and a delivery delay:
the token of step k reaches the client after the launch of step k+1, i.e. up to ~0.15 s later when a chunk follows;
mid-stream this does not change TPOT). `critical_path.py` now re-attributes it (`reattribute`: exact with the
main-thread timers below, else a decode-only step in front of a prefill step that is > 2x the decode-step model),
and reports both tables.

**Corrected time split of the staged v1.3.0** (same three runs as section 9; logged -> attributed seconds):

| class | w03-x5-1 (240.1 s) | w03-exact-r2 (237.2 s) | w03-exact-r3 (241.7 s) |
|---|---:|---:|---:|
| mixed (prefill + decode rows) | 99.0 -> 109.5 | 99.4 -> 109.5 | 97.5 -> 109.1 |
| prefill-only | 44.6 -> 44.8 | 43.8 -> 44.0 | 44.6 -> 44.8 |
| decode-only, admitted prefill waits for KV blocks | 57.9 -> 52.1 | 58.0 -> 52.8 | 57.0 -> 52.1 |
| decode-only, nothing waiting (end tail) | 16.1 -> 16.1 | 14.7 -> 14.7 | 18.2 -> 18.2 |
| decode-only, all waiting requests held | 13.3 -> 12.1 | 11.9 -> 10.6 | 12.0 -> 10.8 |
| decode-only, policy (banking / sprint) | 7.0 -> 3.8 | 7.1 -> 3.6 | 10.0 -> 4.7 |
| decode-only, head prompt does not fit | 1.7 -> 1.4 | 1.7 -> 1.4 | 1.7 -> 1.4 |
| **prefill-carrying / decode-only (attributed)** | **154.2 / 85.4** | **153.6 / 83.1** | **153.9 / 87.1** |
| steps re-attributed / seconds moved | 89 / 10.7 | 89 / 10.3 | 95 / 11.8 |

Read with the correction: the cost of banking (the "policy" class) is 3.6-4.7 s, not 7-10 s; prefill-carrying steps
are 64% of the burst; a decode-only step costs 15.6-15.7 ms with one row **and with two** (p50, 2,405 / 2,057 steps
in `w03-x5-1`): the second row is free, the step is one pass over the weights.

**Observation tool** (`src/hermes/engine/sched_prof.py`, flag `HERMES_SCHED_PROF`, diagnostic, never in a release
config; the launcher refuses mode 2 outside dev configs): mode 1 = timers on `schedule()`, `execute_model()` +
`sample_tokens()` and the wait for the step output; with `HERMES_STEP_TRACE=2` every step line gets three more fields
(`sched`, `launch`, `wait`; `wait` ~ 0 = the end of that step was not observed). Mode 2 adds cProfile of `schedule()`.

### 11.3 What the corrected picture says about the remaining exact headroom (MODEL from the measured rates; nothing new measured)

- Prefill-carrying steps (154 s) are GPU-bound: 98% busy, 0.588 s + 0.516 s per 100K context per 7,616-token chunk.
  What is left there is kernel efficiency (section 7: GEMM 77-86% of the capped clock's peak, attention ~66%).
- Decode-only steps (85 s, ~5,400 steps) are one weight pass each (10.6 of ~14.4 busy ms) whatever the number of
  rows, and carry 1.75 rows on average because the pool holds 2-3 books and a summary keeps its book resident for
  ~1,000 tokens. With exact KV the number of such steps is bounded below by the residency "area":
  sum over summaries of (output tokens x book tokens) / pool tokens = 3,558 steps against 5,413 measured
  (-29 s if the books could be packed perfectly). In the measured run 28 s of the decode-only time is single-row:
  the summaries of the two largest books (180K + 209K = 389K > 291K pool; 12 s at 180-203 s and the 16 s end tail).
  They come last because the TTFT limits order the burst by size (10x single-run: 70-77 s for the three 71-76K
  books, 264-333 s for the two largest; SXM4 reference).
- *Can another order of the books recover it?* `benchmarks/sim/order_model.py`: a fluid model on the measured costs,
  exhaustive over the 10! orders (`results/sim/order_model/w03_pool291k.json`; MODEL, ~6% optimistic in absolute
  terms: 226 s for the measured order against 237-242 s). Only 9,992 orders meet every TTFT limit. Best of them:
  **-6.8 s (-3.0%)**, with 2.4 s of TTFT slack left on the tightest request; with 15% of every limit kept as slack:
  **-4.3 s (-1.9%)**. Size-aware admission / reordering is therefore not worth building: the limits pin the order.
- So every exact lever left is a few percent: decode-step launch gaps (<= ~3%), EMB-SO (in the image, not measured on
  an A100, <= ~2%), attention kernel efficiency (<= ~4%), reordering (<= 2-3%, model above), out-of-core prefill
  (bounded by the same residency area, weeks of work).
  The lever with a different order of magnitude is rows per weight pass, i.e. resident books per GiB: only non-exact
  KV reduction (K3: measured +6-8%, accuracy-gated research track) or more memory changes that. 0.7 / 0.8 QPS on W03
  stays out of reach with exact compute (section 3).

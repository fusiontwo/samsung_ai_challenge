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
| w03-v122-next-1 | v1.2.2 + bundle (FE-TOK, EMB-SO, GDN-BV8) | 0.2531 | INVALID (4 SLO, TTFT 11.08x) | 236.3 | 1,240,581 / 1,238,341 | 2,240 |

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

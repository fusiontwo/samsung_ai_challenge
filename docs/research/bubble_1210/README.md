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

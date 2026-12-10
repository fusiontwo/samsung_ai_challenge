# HERMES-X: where the specification meets the system (2026-12-10 night)

The user sent the HERMES-X specification at ~22:45 KST on 2026-12-10 with "pod off, apply this first, then measure
again". This file is the map from its components, research list and bubble taxonomy to what the repository
contains, what was added that night, what was decided against and why. It is not a plan: every row is either code
that exists, a measurement with its label, or a decision with its reason.

Labels: MEASURED (A100 80GB PCIe RunPod pod unless another GPU is named; the evaluator's A100 40GB PCIe is not
rentable there), FUNCTIONAL (dev GPU RTX 5080 with weight offload: no latency / QPS / memory meaning for an A100),
MODEL (computed from measured rates), NOT MEASURED.

## 1. Components A-H and the code that implements them

| Component | Implementation | State |
|---|---|---|
| A. Request and deadline manager | `src/hermes/scheduler/slo_controller.py`: per-request TTFT deadline = 10 x the reference cold TTFT of the same prompt (own prefill model x `REF_PF_RATIO` 1.08), mean-TPOT invariant per request, slack, prefix family (sibling) state | in the candidate image |
| B. Hardware-calibrated cost model | online ridge model of the step time on the step's shape (decode rows, prefill tokens, context), reference TPOT line `0.01186 + 0.01986 x Mtok` s (S12, measured on the pod), own decode line, prefill line; restore cost: 20 GB/s measured, not yet a term of the model; speculation cost: not a term | in the candidate image; residual audit in section 5 |
| C. Deadline-constrained co-scheduler | S6-S12: time-budgeted prefill allowance per step (largest token count whose predicted time fits every running request's TPOT allowance), EDF, ready-first, step cap 1.0 s, sprint with guard, full-chunk banking, overload order (Moore-Hodgson), kappa 3.0-6.0 by margin parity | in the candidate image |
| D. Hybrid prefix manager | `src/hermes/scheduler/prefix_defer.py`: in-flight prefix deferral with a junction so the GDN state is cached where siblings need it (S3), junction pin (I-16), sibling reserve (I-17), overcommit admission without self-preemption (I-13 / I-18); vLLM's own hybrid KV + state checkpoints | in the candidate image |
| E. Cost-aware memory hierarchy | device pool (vLLM block manager) + host KV tier (vLLM native offload into a private pinned buffer, cgroup-sized, 32 GiB) + analytic 24 GiB plan (`server/launch.py`, `memory/budget.py`) | in the candidate image; retention policy = vLLM LRU + pin |
| F. Shape-adaptive execution | SEG-FA2 over int8 per-token-head KV for prefill rows, split-KV decode kernel for decode rows, LL-DCE, GDN-BV8, EMB-SO, FE-TOK; **new: multi-query split-KV decode kernel for speculative rows** (section 3) | new kernel behind a flag, dev verification in section 6 |
| G. Adaptive speculative decoder | engine speculators (native MTP head, prompt lookup) behind the launcher's compliance guard; controller budget per row = 1 + k; rows routed by shape | arms, not the candidate (section 3) |
| H. Online feedback | the controller's model is refit online from every step; kappa moves with the projected TTFT margin; `feature_check.py` turns an inactive requested feature into MISMATCH | in the candidate image |

## 2. Research-based techniques: status (specification section 126)

| Technique | Status | Target bottleneck | A100 gain | Remaining risk |
|---|---|---|---:|---|
| Time-budgeted scheduler (Sarathi-Serve-style stall-free chunks, deadline form) | INTEGRATED; A100 official sample 60 / 60 in release mode once (verdict PRELIMINARY: same-pod reference cut at 25 / 60) | TPOT of running answers while prefill work is admitted (forensics D1-D4) | sample: 0.1082 req/s arrival-bound, worst TTFT 3.90x / TPOT 2.39x against the other pod's cold reference | saturated burst, overload and returning books of this candidate: NOT MEASURED |
| Hybrid prefix manager (junction + pin + sibling reserve) | INTEGRATED, A100_PERFORMANCE_PASS for the v1.3.0 generation | duplicate prefill of a shared prefix (B12) | W03 burst 0.2094 INVALID (171K recomputed tokens) -> 0.2499 / 0.2529 / 0.2482, 0 recomputed tokens | none new |
| Cost-aware retention (Marconi-style) | FEASIBILITY_CHECKED, not built | eviction of a prefix that will be needed again | MODEL: order / retention changes are worth <= 3% on W03 (the TTFT limits pin the order) | unknown workloads with many returning books |
| Recompute-debt admission (overcommit without self-preemption) | INTEGRATED | preempted requests prefilling again (B12) | part of the row above | - |
| CPU hierarchical cache (host KV tier) | INTEGRATED; A100_FUNCTIONAL_PASS (two v1.2.2 runs restored 117K / 177K tokens at ~20 GB/s) | prefill again of a book that left the device pool | returning-books workload NOT MEASURED for any build | restore under the v1.3.2 controller: section 6 (dev), q29 block 4 (A100) |
| EMB-SO (stream-ordered embedding gather) | INTEGRATED, active in the image run on the A100 (33 / 33 features) | synchronous host gather in front of every step | end to end NOT MEASURED (MODEL <= ~2%) | falls back by itself on failure |
| Cascade attention (FlashInfer) | REJECTED for this deadline | shared-prefix KV read once for the rows of one book | - | decode attention is 3.8 of 14.4 busy ms of a decode-only step and 1.75 rows per step: bound ~10% of 85 s; the multi-query kernel takes the part that pays (rows of one request) |
| POD-style prefill / decode co-execution | REJECTED for this deadline | decode rows waiting behind prefill kernels inside a step | - | prefill-carrying steps are 98% GPU-busy already; what is left there is kernel efficiency (GEMM 77-86%, attention ~66% of the capped clock's peak) |
| GDN optimisation | GDN-BV8 INTEGRATED; engine's fused CUDA kernel serves speculative rows | GDN decode tile on SM80 | part of v1.3.0 | - |
| Native MTP | IMPLEMENTED, dev functional (2.24 tokens per target forward at k=2); **BLOCKED as a release by capacity** | decode-only time: one weight pass per token | NOT MEASURED | MODEL: ~203 blocks < the 253 one 262,144-token request needs; a context limit below the model's = HTTP 400 for a longer request |
| Prompt lookup | IMPLEMENTED (engine speculator + routing), dev results in section 6 | decode steps of answers that copy the prompt | NOT MEASURED | acceptance on summaries; 3 x k more GDN state blocks per running request |
| Adaptive speculation (depth by context) | NOT_STARTED | wasted verification when acceptance is low | - | the engine's speculators fill k slots on every row; an adaptive depth needs a scheduler-side switch per request. Not started before a fixed depth has an A100 number |
| Multi-query decode kernel (new, section 3) | IMPLEMENTED, GPU correctness test + dev runs in section 6 | KV traffic of verifying 1 + k tokens | NOT MEASURED | first A100 run is the arm itself |

## 3. What was built that night

**Speculative rows on the decode kernel.** A speculative step verifies 1 + k tokens per request. In
`hermes:v1.3.2-rc9` such rows take vLLM's unified kernel (the int8 decode path that costs 24-35 ms per step at
100K+ context on an A100 against 16 ms for the split-KV decode kernel). Two paths now exist behind
`HERMES_PTH_DEC_SPEC` (0 = rc9 behaviour, the default):

1. `=1`, pseudo-rows: token j of a row becomes a one-token row of the same request (same block table, visible
   length = the row's device-side length minus the tokens behind it). Works for any k; costs 1 + k KV scans.
2. `=2`, multi-query kernel (`_pth_decode_split_mq`): the single-token kernel multiplies a 16-row query block of
   which the GQA group uses 4. The same block carries 4 x (1 + k) rows for 1 + k <= 4, so **every KV tile is read
   once for all tokens of the row**: verifying 2-4 tokens costs the memory traffic of one decode row. Each token
   has its own causal limit (masked in the last tiles only); partials are filed per (row, token) so the merge
   kernel is unchanged; device-side lengths only, same launch shapes per batch size: CUDA-graph capturable.
   Why it matters: a decode-only step on the A100 is one pass over the weights (10.6 of 14.4 busy ms) plus the KV
   scan; the tokens per weight pass are the lever of a different order than the 2-7% items left in exact
   scheduling, and the KV scan is what would otherwise grow with k.

Both use device-side lengths (EXP-075: host-side lengths are upper bounds under speculation and are frozen into a
captured graph). LL-DCE now stays on under prompt lookup (it reads token ids, not hidden states; speculative rows
are decode-like rows and are never cut); under a hidden-state speculator (MTP) it disables itself as before.

**Measurement tooling.** The single-run reference client writes every finished request at once (session 1 lost a
reference at 25 / 60); `graph_smoke.py --official` (the official generator's own requests on shortened books, scored
with the official scorer) and `--sequential` (closed loop: forces returning documents); pod queues `q29`-`q32` with
budget marks by pod age, a fallback image and the release-deciding runs first.

## 4. Bubbles (taxonomy of specification section 13) on the last traced burst

Source: staged v1.3.0, W03 burst of 60 requests, 240.1 s (237-242 s over three runs), MEASURED 2026-12-10
(`docs/research/bubble_1210/README.md` sections 7, 8, 11). The v1.3.2 candidate's burst is NOT MEASURED (q29 block 3).

| ID | Bubble | Measured | What it means |
|---|---|---:|---|
| B01 | Arrival | 0 s in a burst; at the sample's 0.1 req/s the QPS is arrival-bound (60 / 554 s) | not a server inefficiency |
| B02 | Scheduling | 3.6-4.7 s | the price of full-chunk banking |
| B03 | Capacity | 52-58 s + 11-13 s + 1.4 s = **~66 s (27%)** | decode-only steps while admitted prefill waits for KV blocks: the pool holds 290,799 tokens = 2.3 average books; structural under 24 GiB with exact KV |
| B04 | Launch | 3.1 of 17.4 ms per decode step (~17 s) | 448 short kernels per step; graph replay already |
| B05 | Synchronisation | the "0.15 s step in front of every chunk" was a trace artefact (corrected 12-10) | none found |
| B06 | Transfer | 0 restores in this run; 20 GB/s when used | - |
| B07 | Intra-kernel | GEMM 77-86%, dense attention ~66% of the capped clock's peak | <= ~15 s if perfect |
| B08 | CTA tail | NOT MEASURED separately | - |
| B09 | Resource interference | 10.6 of 14.4 busy ms of a decode-only step stream the weights for 1.75 rows | the weight pass is paid per step, not per token: **speculation's target** |
| B10 | Request tail | 14.7-18.2 s | the last summary alone, 1,200 tokens x 16 ms |
| B11 | Serving | FE-TOK, 4 renderer workers; NOT MEASURED for the candidate image under load | - |
| B12 | Redundant work | 0 recomputed tokens (171K in v1.2.2) | closed by the prefix manager |

The three largest removable items after the scheduler work: B03 (needs out-of-core prefill or a larger pool: not
buildable by the deadline), B09 + B10 (decode-only time = 85 s: speculation), B07 (kernel efficiency, <= 15 s).

## 5. Conservative prediction (specification section 17)

The controller keeps a fraction (`SAFETY` 0.85) of every allowance and refits its step-time model online; it has no
term for the model's own under-prediction (a P95 of positive residuals). The audit (section 6, first row) found the
under-prediction real on full mixed chunks (P95 +39 ms, max +393 ms) and harmless for TPOT: the pacing target is
kappa <= 6 of a 10x limit and a chunk is at most one step of an answer of many. **No residual guard was built.**
What the audit did find is on the TTFT side (the overload order's hard boundary), which became S13.

## 6. Results of the night's dev-GPU and CPU work

Records: `experiments/EXPERIMENTS.md` EXP-076 to EXP-079 and "S13"; raw tables under `results/sim/ctrl_sim/`.
Everything here is dev GPU (RTX 5080, FUNCTIONAL ONLY), replay or MODEL. Nothing here is an A100 measurement.

| Question | Answer | Evidence |
|---|---|---|
| Does the TPOT pacing need a guard against the step model's under-prediction? | No. Decode-only steps: MAE 1.3 ms (replay of the 12-10 v1.3.0 steps through the real model); full mixed chunks: MAE 83.5 ms, P95 +39 ms, max +393 ms. In the closed-loop simulator with injected mis-prediction every answer keeps its TPOT in all 76 cells; all loss is TTFT. Per-step error of v1.3.2 itself on an A100: NOT MEASURED (session 2's `--trace` runs carry the scheduler trace, not `HERMES_SLO_TRACE`). Their outcome: worst TPOT of answers above 6 tokens 2.87x (returning books) and 3.22x (burst) of the reference, far below the 6.0x design bound. Guard not built. | `results/sim/ctrl_sim/resid_probe.txt`, `benchmarks/analysis/step_model_error.py` |
| Does the overload order (S11) lose requests it should keep? | Yes, at the boundary: with zero slack one document (6 requests) of the burst is moved back and ends at 15-16x TTFT in 2 of 10 seeds (588 / 600). Slack 0.02 or more: 600 / 600. The slack costs requests when the reference is faster than assumed (no reuse at 0.07 req/s, reference x0.9: 546 / 535 / 534 / 520 of 600 for slack 0 / 0.02 / 0.03 / 0.05). Candidate: 0.03. MODEL. | `s13_slack_stepcap.txt`, `s13_slack_fine.txt` |
| Does the 1.0 s step cap cost anything? | In the model, yes on returning books: 598 / 600 and 597 / 600 with 18 / 27 preemptions against 600 / 600 with 1.5 s. Mechanism not understood (idle waits of the overcommit admission while the cap binds). Candidate: 1.5 s. MODEL; the A100 run `ilv-cand` decides. | `s13_slack_stepcap.txt` |
| Does a request whose document left the device pool get its prefix from the host tier? | Yes on the dev GPU, in the candidate image: 7 / 7 follow-ups, 274,176 tokens from the host tier, 0 recomputed (EXP-078). Same answer as a device-served prefix: EXP-079. | EXP-078, EXP-079 |
| What does speculation cost and give with the HERMES kernels? | Native MTP k=2: 2.28-2.31 tokens per verification step, acceptance 64-66%, summaries differ from the non-speculative text (accuracy-gated, not exact), pool 183 -> 113-117 blocks on the dev GPU. Prompt lookup k=4: 1.36-1.38 tokens per step (acceptance 9-10%), pool 183 -> 153-159. A speculator costs 3 x k state blocks per running request plus its own memory, not a fraction of the pool. On the A100 plan (274 blocks, 247 per 262,144-token request): MTP cannot start at the model's context length; prompt lookup is marginal. Not in the release; arms + capacity probes in session 2. | EXP-077 |

## 7. Decisions against building, with the reason (stop-loss)

- **Full JIT prewarm in the candidate: no.** Three kernels are still compiled or loaded on first use while serving
  (A100, every start, also in the release-mode run of 12-10: `_merge_kernel`, `kernel_unified_attention`,
  `_fused_gdn_gated_rms_norm_kernel`). Measured cost in a cold container: the first long chunk 1.90 s instead of
  0.56 s (inside a TTFT whose allowance is 10 x ~20 s) and one mixed step 0.34 s instead of 0.015 s. The full prewarm
  removes them for one more engine start (+121-125 s on the dev host). The start-up path of the candidate is the
  one that started on the official evaluator; a third engine start inside the 15-minute readiness window is a larger
  risk than a 0.33 s stall in one request. It stays an arm (`exp_v132_fullwarm`).
- **Host tier larger than 32 GiB: no change.** The sample run stored 21.2 GB (19.7 GiB) in the host tier (MEASURED, `img-official-1`); the evaluator has
  512 GiB, but a larger pinned buffer changes the start-up of the measured artifact for a workload nobody has seen.
- **Out-of-core prefill, cascade attention, POD-style co-execution, KIVI-style 2/4-bit KV, CPU attention:** section 2
  and 4 give the bound of each; none fits the remaining time with an A100 validation of the result.
- **Activation INT8, sparse prefill attention, token / KV eviction, lossless weight compression:** not explicitly
  allowed; never in an official candidate (compliance rows 13b, 23).

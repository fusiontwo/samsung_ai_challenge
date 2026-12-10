# Forensics: official evaluation failure of v1.3.0 (2026-12-10)

Labels used below: **FACT** (stated by the organizers or measured by us), **ROOT CAUSE CONFIRMED** (shown in source and
data), **HYPOTHESIS** (not verified), **NOT MEASURED**, **ELIMINATED**. Nothing in this document is an official
statement about the evaluator: its scenario, its single-run reference and its pass rule are not published.
Companion: `build0_image_audit.md` (what the pushed image actually runs).

## 1. The official result (primary evidence, FACT)

Organizer e-mail, 2026-12-10 12:27 KST, submission `ghcr.io/fusiontwo/fusiontwo1ssai:v1.3.0` (pushed 11:24 KST):

| item | value |
|---|---|
| status | evaluation FAILED, score not recorded |
| score of this run | **0.0383 req/s** |
| failure message | TTFT or TPOT did not meet the SLO |
| errors | none: every request was processed |
| accuracy | per-request and mean both PASS |
| SLO attainment | **about 57%** of the requests met the SLO |
| organizer's summary | response speed under high load did not meet the criterion |

What follows from it without interpretation:

1. The failure is a latency failure only. Numerics, memory cap, start-up, API compatibility and error handling of the
   image passed on the evaluator. The numerics of v1.3.0 are therefore kept unchanged in the recovery line.
2. The evaluator's run is not the public sample at its public rate as we ran it: there any server that keeps up
   scores 60 / 554.0 s = 0.1083 req/s (ours: 0.1082). 0.0383 req/s means another scenario, another rate, or a server
   that did not keep up on the evaluator's host. Which one is not known.
3. 0.0383 req/s must not be compared with the W03 numbers (0.25 QPS): different workload, different arrival process.
4. v1.3.0 was never measured on an A100 in the form the image runs (EMB-SO was inactive in all pod runs of 12-10;
   no run on the evaluator's A100 40GB PCIe at all), and it was validated against one guess of the reference only
   (BF16 cold single run, public sample requests).

## 2. Existing A100 runs of the v1.3.0 source re-evaluated against several references

Tool: `benchmarks/evaluation/slo_eval.py` (official client definitions: TTFT = first non-empty text chunk, TPOT =
(end - first text) / (output tokens - 1), undefined for <= 1 token; limit 10x the reference of the same request).
Hardware of the candidate runs: RunPod **A100 80GB PCIe** (source install, EMB-SO fallback path). R1 = BF16 cold single
run (prefix cache off), R2 = BF16 warm (sequential run with the prefix cache). "SXM4" references are from another GPU
(12-08) and are shown because no warm reference exists on the PCIe pod; mixing hardware is a limitation of this table.

| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | worst TTFT | worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.0 (image) | evaluator (not disclosed) | official hidden | official | 0.0383 | 0 (not recorded) | n/a | n/a | ~57% | n/a | n/a | PASS | n/a |
| v1.3.0 (source) | A100 80GB PCIe | S01 official sample 0.1 rps, run 1 | R1 cold, same pod | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 3.73x | 4.43x | mean 1.003, min 0.951 | 22.77 GiB |
| | | | R1 cold, SXM4 | 0.1082 | 0 | 60/60 | 59/60 | 98% | 4.34x | 14.75x | | |
| | | | **R2 warm, SXM4** | 0.1082 | 0 | 49/60 | 57/60 | **77%** | 38.93x | 20.67x | | |
| v1.3.0 (source) | A100 80GB PCIe | S01 official sample 0.1 rps, run 2 | R1 cold, same pod | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 3.33x | 4.57x | mean 1.004, min 0.954 | 22.77 GiB |
| | | | R1 cold, SXM4 | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 3.88x | 9.78x | | |
| | | | **R2 warm, SXM4** | 0.1082 | 0 | 50/60 | 57/60 | **78%** | 30.61x | 19.75x | | |
| v1.3.0 (source) | A100 80GB PCIe | S02 W03 burst, runs 1-3 | R1 cold, same pod | 0.2499 / 0.2529 / 0.2482 | = raw | 60/60 | 60/60 | 100% | 8.31-8.42x | 5.25-6.00x | mean 1.001-1.003, min 0.872-0.934 | 22.77-22.80 GiB |
| | | | R1 cold, SXM4 | same | = raw | 60/60 | 60/60 | 100% | 9.57-9.70x | 5.25-6.00x | | |
| | | | **R2 warm, SXM4** | same | 0 | 10/60 | 60/60 | **17%** | 279-283x | 4.0-5.0x | | |

Against the internal target of this recovery (worst ratio <= 7x, both metrics, every reference): W03 fails under every
reference (worst TTFT 8.3-9.7x); the sample passes only under the same-pod cold reference.

Limitation: W03 uses its own follow-up questions; its latency references here are the official-sample single runs of
the same books (same prefixes, different questions), its accuracy reference is `20261208/w03-ref`. The new queue
measures all four references on exactly the requests of each workload.

### 2.1 Which requests fail under the warm reference (`benchmarks/analysis/slo_forensics.py`)

| run | violations | prefix_in_flight | prefix_queued | tiny_answer | other |
|---|---:|---:|---:|---:|---:|
| S01 sample, run 1 vs R2 | 14 | 9 | 2 | 3 | 0 |
| S01 sample, run 2 vs R2 | 13 | 9 | 1 | 3 | 0 |
| W03 burst vs R2 | 50 | 5 | 45 | 0 | 0 |
| S01 sample, run 1 vs R1 SXM4 | 1 | 0 | 0 | 1 | 0 |

- **prefix_in_flight**: a follow-up question arrived while the first request of its book was still in prefill and
  waited no longer than that book's own cold prefill. The warm reference of such a request is 0.33-1.05 s (limit
  3.3-10.5 s); the prefill it has to wait for takes 8-38 s. No scheduler can pass these under a per-request warm
  reference: the reference server itself would fail them at the same arrival times.
- **prefix_queued**: as above, but the book's prefill itself waited behind other work (load).
- **tiny_answer**: answers of 4-6 tokens. TPOT = one or two engine steps divided by 3-5: ours 4.7-7.5 ms; the
  reference 0.3-1.7 ms in the warm run and 0.4-8.6 ms in the cold runs, depending on how many tokens left in one SSE
  chunk (for the same request the three BF16 reference runs differ by a factor of 5.8 in the median, up to 27.7).
  A 10x limit of 3-4 ms is below one decode step (13-16 ms) / (n - 1).

### 2.2 How close to the limit the measured runs are (cold references; limit scaled as if the reference were faster)

| run / reference | measured | ref 10% faster | 20% | 30% | 35% | 40% | 50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| S01 sample / R1 same pod | 60/60 | 60 | 60 | 60 | 60 | 60 | 60 |
| S01 sample / R1 SXM4 | 59/60 | 59 | 59 | 58 | 58 | 57 | 57 |
| W03 burst / R1 same pod | 60/60 | 60 | 54 | 42 | 36 | 35 | 12 |
| W03 burst / R1 SXM4 | 60/60 | 54 | 42 | 36 | 12 | 12 | 12 |

At the sample's rate the cold-reference margin is large. In the saturated burst 48 of 60 requests sit above 5x and
the pass count collapses as soon as the reference is 20-40% faster than the one we validated against: v1.3.0 was
tuned to ride the limit (section 4).

## 3. What could produce "57% at 0.0383 req/s" (HYPOTHESIS, none verified)

No (run, reference) pair we have reproduces 57%. The candidates, with what each predicts:

| # | scenario on the evaluator | reference type | what we would see | consistent with our data? |
|---|---|---|---|---|
| A | light load (arrival-bound near 0.04 req/s), requests like the sample | warm-type (prefix cached) | follow-ups that arrive during their book's prefill fail + tiny answers; 77-78% at 0.1 rps on the sample | partly: needs more in-flight follow-ups than the sample has |
| B | saturated (heavier requests or little prefix reuse, ~26 s per request) | cold-type | everything rides at 8-10x of our own estimate; a reference 35-40% faster than assumed gives 58-60% | yes (W03 row of 2.2) |
| C | any | any | the image is slower on the evaluator's host than the source build on our pod (never measured: EMB-SO, A100 40GB, host CPU / RAM / cgroup) | cannot be excluded: NOT MEASURED |
| D | score includes something we do not model (several stages, a single-run phase, goodput instead of throughput) | any | 0.0383 is not a plain 60-request throughput | cannot be excluded |

One observation that constrains A: the public leaderboard has a ranked team, so the rule can be passed. Under a strict
per-request warm reference with sample-like arrivals nobody passes (the in-flight follow-ups). So either the
reference is not per-request warm, or the hidden arrivals rarely put follow-ups inside their book's prefill, or the
rule tolerates some violations. This is an inference, not a fact.

The organizers' sentence "under high load" favours B or C over A, but it may be a template sentence.

Added 2026-12-10 evening (HYPOTHESIS, arithmetic only; nothing here is measured):

- 60 / 0.0383 = 1,566 s. Two readings fit that number equally: 60 sample-sized requests arriving at ~0.04 req/s
  (arrival-bound: 60 / 0.04 = 1,500 s plus the last service), or 60 requests of ~26 s each served one after another
  (a ~125K-token cold prefill at the 8.6K tokens/s of the W03 runs is 14-15 s, plus a 1,200-token answer). The second
  reading is what the sample's books cost when NO request finds its prefix on the GPU.
- The official client is built for several stages (`tasks.json` and the summary hold a `stages` list; the sample's
  generator seed is `<seed>:<stage>:en_sum`, i.e. one task family of several). The hidden evaluation may therefore
  contain task families, request orders and prefix-reuse patterns that the sample does not show.
- **Validation gap (FACT):** every A100 run so far used a book-major order (the six requests of a book back to
  back). No A100 run has used `--order interleave` / `revisit` or a no-reuse set, so the host KV tier under a
  returning-book order (restores seen only twice, in v1.2.2 W03 runs after a preemption: 73K-117K tokens restored,
  scheduling to first token 0.4-1.4 s) and the KV-capacity queue of concurrent summaries are NOT MEASURED on an A100.
  These orders are in the measurement plan of the next pod session, for the v1.3.0 image as well (a result near
  "0.04 req/s, ~57%" there would identify the scenario class; no result is predicted here).
- Throughput arithmetic of a no-reuse, long-answer regime (MODEL, from the step costs measured on 2026-12-10):
  distinct ~150K-token documents, each with a 1,200-token answer. GPU time per request = prefill ~17 s + 1,200 decode
  steps of ~16 ms shared by B concurrent answers = 17 + 19.2 / B s: 36 s (0.028 req/s) at B = 1, 26.6 s
  (0.0376 req/s) at B = 2. So the official 0.0383 req/s is also what such a regime yields when saturated. It does NOT
  by itself give the TPOT violations of D1: the KV pool (290K tokens) holds about two such documents, so the next
  prefill is runnable only for part of an answer (MODEL: ~20 s of ~37 s; then the pool is full, steps are decode-only
  and unpaced) and the mean TPOT stays near 2-3x, as measured in W03 (3.3x). D1 binds for a whole answer only when
  prefill work stays runnable for its whole length: documents small against the pool (several resident) with
  arrivals that keep coming, or pool space freed continuously by short requests. Which of these the evaluator ran is
  NOT DETERMINED. The next pod session measures the regime directly (summaries only, `--kinds en_sum`, Poisson near
  0.05 req/s and as a burst; then a higher rate over shorter documents), v1.3.0 image and candidate.

**H13 (added 2026-12-10 21:20 KST; HYPOTHESIS, MODEL only): the official run was capacity-bound on documents that
are not reused, and the queue order did the rest.** The closed-loop simulator (real controller code, section 6.2)
with every request on a different book of the sample's size distribution, v1.3.0 policy:

| Poisson arrivals (MODEL, 5 seeds x 60 requests) | QPS, costs as calibrated (A100 80GB PCIe, 12-10) | within SLO | QPS, GPU 15% slower | within SLO |
|---|---:|---:|---:|---:|
| 0.04 req/s | 0.0401 | 93% | 0.0358 | 87% |
| 0.05 req/s | 0.0462 | 88% | 0.0370 | 68% |
| 0.055 req/s | not run | not run | 0.0370 | 58% |
| 0.06 req/s | 0.0482 | 78% | 0.0370 | 49% |
| 0.07 req/s | 0.0483 | 59% | 0.0372 | 40% |
| 0.10 req/s | 0.0487 | 37% | 0.0373 | 32% |

The official pair (0.0383 req/s, about 57%) lies on these curves: the QPS is the prefill capacity (it does not move
with the arrival rate once the rate exceeds it) and the attainment falls with the overload. It is the first
simulated scenario that gives both numbers at once. What it rests on, and why it is not a determination: one free
parameter (the arrival rate, or equivalently how much longer the hidden documents are), an assumed speed of the
evaluator's card relative to the 80GB PCIe pod, the assumption of no prefix reuse, and a simulator whose calibration
was checked on W03 and the public sample only. It also does not say whether such a run can pass at all: if the
rule needs every request within the SLO, no order passes an overload and only prefill capacity counts; if it needs
a share of them, the order matters most (same sweep with the candidate: 85% at 0.055 req/s on the slower GPU, 55%
without S11). What it changes in the plan: the deadline order is treated as a release-relevant mechanism (S11), the
pod queue measures a no-reuse overload on the image (`t8-overload`), and question 3 of the inquiry (section 9: must
every request be within the SLO, or is there a minimum share) is the one whose answer says whether the order can
decide such a run. The inquiry does not ask for the arrival rate or the documents (hidden scenario content).

## 4. Defects confirmed in v1.3.0 itself (independent of which scenario was run)

**D1. TPOT pacing is relative to our own decode step, not to the reference's (ROOT CAUSE CONFIRMED for the latent
exposure; whether it caused the official failure is a HYPOTHESIS).**
`src/hermes/scheduler/slo_controller.py`: tau_i = kappa x `model.predict_decode(1, context)`; production kappa 9.0,
kappa_max 9.5. Measured on the A100 80GB PCIe: our decode step for a summary token is 15.8-16.4 ms, the BF16
reference's client TPOT is 13.3-14.2 ms (ratio 0.81-0.90). A request that is paced for its whole answer therefore
ends at 9.0-9.5 x (1.11-1.23) = **10.0-11.7x the reference TPOT: a violation by construction.** It did not show in
W03 (summaries 2.6-3.9x) only because the KV pool blocks prefill there for long stretches (501 decode-only steps of
4,996), which is specific to ten 70-210K books in a 291K-token pool. A workload with sustained prefill pressure and
no KV blocking (shorter documents, more concurrency) would violate TPOT on every long answer.

**D2. TTFT order rides the limit (ROOT CAUSE CONFIRMED as a design choice).** EDF deadline = arrival + 10 x our own
cold-prefill prediction and the pressure target is 6x: under saturation the controller equalises TTFT ratios near
8-10x of our own model (measured 8.3-9.7x). Any reference faster than our model by 20-40% fails 10-40% of the burst
(table 2.2).

**D3. Ready follow-ups wait behind banked chunks (CONFIRMED in source, effect NOT MEASURED).** While a decode banks
allowance for a full 7,616-token chunk (447 banking steps in W03), a follow-up whose prefix is already cached is not
given a step; with a warm reference (limit 3.3-10.5 s) every second counts.

**D4. Step length unbounded when no decode runs (CONFIRMED in source).** `plan_step` returned the stock full chunk:
up to ~1.6 s per step at 200K context, during which neither a new follow-up nor a first decode step is served.

**D5. The validation protocol had one reference (process defect, CONFIRMED).** v1.3.0's gates were the BF16 cold
single run only, on another A100 model, on the public sample and one burst. The 12-09 finding "INVALID against the
warm reference" was reported as a risk and not turned into a gate.

**D6. A short-answer sprint pauses every other decode without looking at its allowance (CONFIRMED in source; found
by the image audit R3, verified here).** The sprint branch of `plan_step` returned before the allowance loop, and
v1.3.0 widened the sprint from 32 tokens / 1.0 s to 128 tokens / 2.5 s per short answer. The pause is repaid by later
decode-only steps, so long answers keep their mean TPOT; an answer that ends soon after a sprint has no time to
recover. Size in the measured runs: 865 sprint steps (~12.6 s) on the sample, 462 (~6.7 s) in W03. Effect on
attainment NOT MEASURED.

**D7. Non-root uid (CONFIRMED on the shipped image, CPU only; role in the official run unlikely).** With
`--user 12345:12345` Docker sets `HOME=/`; the entrypoint's `${HOME:-/tmp}` default does not apply and
`import flashinfer` / `import vllm.models.qwen3_5.nvidia.model` raise `PermissionError: '/.cache'`. Whether the
server then fails to start or serves on another path is NOT TESTED (needs a GPU). The official example image has the
same property and the official run served every request, so a non-root evaluator is unlikely. Fixed anyway
(section 6).

**D8. The shipped combination had never been executed (process defect, CONFIRMED by the audit).** Image + its
production config + an A100 + EMB-SO active + CUDA graphs + 262K context ran nowhere before the push: image runs used
dev configs on the 16 GB card, A100 runs a source install without EMB-SO and with tracing on.

Open, not changed: three kernels are JIT-compiled on first use after every fresh start (audit R4: first chunks
0.72-1.90 s against 0.51-0.69 s steady, one mixed step 0.12-0.34 s against ~0.015 s). `jit_prewarm_mode: full` would
remove it at the price of a longer start-up; to be decided with the start time measured on the pod.

Not defects of v1.3.0 according to the data we have: preemption / recomputation (0 preemption steps, 0 recomputed
tokens in all five v1.3.0 runs; v1.2.2 on the same pod, run `w03-v122-l1`: 2 steps, 365K tokens), cost-model accuracy on the PCIe pod
(median absolute relative error 0.4-0.9%).

## 5. Hypotheses H1-H12 of the recovery directive

Evidence is from the A100 80GB PCIe runs of the v1.3.0 source (12-10) unless marked. "Before" numbers exist; every
"after" is **NOT MEASURED** until the queue of section 8 has run.

| H | statement | existing evidence | trace / experiment that decides it | expected if true | refuted if | source | fix candidate | status |
|---|---|---|---|---|---|---|---|---|
| H1 | long prefill blocks running decodes | worst TPOT 4.4-6.0x (cold refs), summaries 2.6-3.9x in W03; by construction 10.0-11.7x when pacing binds for a whole answer (D1) | Poisson 0.2 / 0.4 and revisit order: TPOT ratio of 1,200-token answers vs R1-R4; `paced_long` class | TPOT ratios near kappa x 1.1-1.2 on long answers under sustained prefill | long answers stay < 7x at every load | `plan_step`: tau = kappa x own step | REF_STEP_RATIO 0.85 + kappa 3.5 / 6.5 (S7) | latent defect CONFIRMED; official role HYPOTHESIS |
| H2 | same-prefix siblings wait too long (cache / admission) | vs R2: 9 unavoidable + 1-2 queued of 60 on the sample; 45 queued in W03; `sib_steps` 1-4 per run | `slo_forensics` classes per load; S07 (bursts of 6 = one book's questions at once) | `prefix_queued` / `warm_delayed` grow with load | only `prefix_in_flight` remains | `sibling_step` not taken during banking (D3); EDF across books | READY_FIRST (S7), EDF factor 7 | unavoidable part CONFIRMED; rest NOT MEASURED |
| H3 | KV shortage -> preemption + recomputation | 0 preemption steps, 0 recomputed tokens in 5 of 5 v1.3.0 runs (I-18); v1.2.2: 365K tokens | `preempt_forensics.py` on revisit / interleave / held-out orders | recomputed tokens > 0, TTFT spikes on returning books | 0 recomputed tokens on S10-S12 as well | I-18 pacing by free blocks | none needed if refuted | ELIMINATED for S01 / S02; NOT MEASURED for other orders |
| H4 | overcommit amplifies cache pressure | an earlier arm without overcommit (before I-18, not a clean ablation): 3 preemption steps, 200K recomputed tokens; v1.3.0 with overcommit + I-18: 0 | same as H3 with `HERMES_SLO_OVERCOMMIT=0` arm | more preemption with overcommit at high rate | fewer or equal (as in W03) | `oc_admits` path | keep | not supported by W03; other loads NOT MEASURED |
| H5 | cost model underestimates A100 PCIe cost | model error median 0.4-0.9% on the 80GB PCIe pod (online fit); A100 40GB: no run | `slo: kappa ... model=` lines + step trace on the next pod | plan vs actual step time diverges, TPOT above kappa | error stays < 2% | `_Model.observe` | online fit already | not supported on 80GB PCIe; 40GB NOT MEASURED |
| H6 | warm / partial-hit TTFT reference stricter than assumed | **77-78% (sample) and 17% (W03) under R2** vs 98-100% under R1 | R1-R4 on the same pod and the same requests; organizer answer | official attainment tracks our R2 / R4 numbers | organizer says cold, or R2 results differ from the official pattern | validation protocol (D5) | all four references are gates; READY_FIRST; step cap | leading HYPOTHESIS, not verified |
| H7 | long / short output interference | 3 tiny-answer TPOT violations vs R2, 1 vs R1 SXM4; whole-answer sprint is on (865 sprint steps on the sample) | per-kind ratio tables; sprint off arm | short answers' TPOT ratio rises with the number of running summaries | short answers at single-run speed at every load | `sprint` path | keep sprint; step cap | tiny-answer effect CONFIRMED as measurement-driven; rest NOT MEASURED |
| H8 | chunk size / token budget not adapted | fixed 7,616-token chunk; step up to ~1.6 s at 200K context when nothing decodes (D4) | step trace: step duration histogram by context; arms a3 (T_MAX 1.0 s) | long steps coincide with warm follow-up TTFT violations | no violation within one step length of a long step | `plan_step` returns `(None, 0)` | T_MAX_S step cap with a 1,024-token floor (S7) | defect CONFIRMED in source; effect NOT MEASURED |
| H9 | CUDA-graph fallback / CPU dispatch overhead | 420-476 kernels per graph replay, 1.5-2.7 ms idle of 15.7 ms; the image's graph mode + EMB-SO on an A100: no run | `HERMES_SCHED_PROF=1` timers, fidelity probe of the image build | decode step of the image slower than the source build | same step time | graph capture sizes | q23 / q24 fidelity probe first | NOT MEASURED |
| H10 | CPU / SSE path worsens short-answer TPOT | tiny answers: ours 4.7-7.5 ms vs reference 0.3-8.6 ms, set by whether the last tokens share an SSE chunk | `stream_probe.py` on the blank questions, both servers | ratio varies run to run on both servers | stable ratio < 10x | API server output path (stock) | none legitimate (no token delay); ask the organizers | CONFIRMED as measurement noise of the metric |
| H11 | K3 / eviction cost breaks predictions | K3 (KVC) is off in the v1.3.0 config and image | image audit | - | - | - | - | ELIMINATED (subject to the audit) |
| H12 | hidden workload differs from W03 / the sample | **0.0383 req/s is not the public sample at 0.1 rps** (FACT); `tasks.json` has a `stages` list | S01-S12 suite at several rates | - | - | - | broaden validation (section 7) | CONFIRMED that the conditions differ; how is unknown |

## 6. What was changed (S7 margin keeping; exact, scheduling only, compliance row 12a)

All options default to the v1.3.0 behaviour; `configs/production/submission.yaml` is unchanged (still v1.3.0).

| option | effect | addresses |
|---|---|---|
| `HERMES_SLO_REF_STEP_RATIO` (0.85) | tau = kappa x ratio x own step: kappa becomes a multiple of the reference TPOT (0.94-1.05x per unit) | D1 |
| `HERMES_SLO_KAPPA` 3.5 / `KAPPA_MAX` 6.5 (was 9.0 / 9.5) | worst TPOT by construction 6.1-6.8x the reference (was 10.0-11.7x) | D1, H1 |
| `HERMES_SLO_EDF_FACTOR` 7, `HERMES_SLO_TTFT_TARGET` 4.0 | deadlines and pressure at 7x / 4x instead of 10x / 6x | D2 |
| `HERMES_SLO_READY_FIRST` 1 | a cached-prefix follow-up gets its step before a banked chunk when the allowance covers it | D3, H2 |
| `HERMES_SLO_TMAX_S` 1.0 (+ floor 1,024 tokens) | no step longer than ~1 s, also when nothing decodes; the banking target shrinks with it | D4, H8 |
| `HERMES_SLO_SPRINT_GUARD` 1 | a sprint step is exclusive only while every other decode's allowance covers it; otherwise every decode gets its token (no prefill) | D6, H7 |
| `HERMES_SLO_KAPPA_EMERG` (arm e8: 8.0; candidate: off) | overload stage: above a projected TTFT ratio of 6.5, kappa follows it up to 8.0 | trade-off of D1 vs D2 in a saturated burst |
| `docker/hermes/entrypoint.sh` | a HOME that is not a writable directory is replaced by `/tmp` | D7 |
| `scripts/validate_image.sh` check `nonroot_imports` | FAIL on `hermes:v1.3.0`, PASS with the new entrypoint (CPU only) | D7, D8 |

Candidate `configs/candidates/release_v131.yaml`; arms `configs/experiments/a100/exp_v131_{a1,a2,a3,k5,e8}.yaml`.
MODEL estimate of the cost: W03 throughput about -4% (prefill duty cycle while a decode runs 89% -> 82%), which also
raises the burst's worst TTFT; that is why arm e8 exists. **Everything in this section is NOT MEASURED on a GPU**
(unit tests only: `tests/unit/test_slo_controller.py`). The dev GPU was held by another project during this work
(8-14 GiB of 16), so not even the functional smoke has run.

Update 2026-12-10 15:56 KST (EXP-069, dev GPU RTX 5080, FUNCTIONAL ONLY): the candidate image `hermes:v1.3.1-rc2` ran
the smoke in CUDA-graph mode with all S7 options on: 25 / 25 requests, 0 errors, repeats identical, 24 / 24 requested
features active. No latency, QPS or memory conclusion follows from it (UVA offload, 32K context); S7 on an A100
remains NOT MEASURED.

### 6.1 S8 / S9 (2026-12-10 evening; exact, scheduling only; candidate `configs/candidates/release_v132.yaml`)

| option | effect | addresses |
|---|---|---|
| `HERMES_SLO_KAPPA_PARITY` 1 with `KAPPA` 3.0 / `KAPPA_MAX` 6.0 (S8) | kappa = clamp(projected worst TTFT ratio, 3.0, 6.0): the TPOT margin spent equals the TTFT margin it protects; worst TPOT by construction 6.0 x 0.85 = 5.1x our own step = 5.7-6.3x the BF16 reference measured on 2026-12-10 | D1, D2 |
| `HERMES_SLO_DEFER_S` 0.1 (S9, arm `exp_v132_defer`) | vLLM plans step k+1 at the start of step k, so an arrival during k waits for k and k+1 (two chunks). While a step with more than 0.1 s left is in flight no step is planned (empty step, vLLM's own paused path); the next one is planned when it ends: at most one long step of waiting, and the plan sees every token of k | D3, D5 |
| `HERMES_SLO_TMAX_S` 0.75 / 0.5 (arms `t075`, `t050`) | shorter longest step; A100 2026-12-10 (pre-banking build, one run each): 4,096- instead of 7,616-token chunks cost 5% of the W03 throughput (0.2385 vs 0.2510) | D3 |
| `jit_prewarm_mode: full` (arm `exp_v132_fullwarm`; NOT in the candidate) | compiles the long-prefill / mixed-step kernels on a private loopback server before the port opens. Dev GPU: start 292 s instead of 167-171 s. The stall it removes is one-off and small (A100 cold starts: first long chunks 0.72-1.90 s instead of 0.51-0.69 s, one mixed step 0.34 s; warm starts still show 0.1-0.4 s for the same first uses), so the candidate keeps the start-up path that started on the official evaluator | start-up risk vs first-request stall |

The ceiling of the parity law is an open choice (arms `exp_v132_k55` / `k70` / `k80`; candidate 6.0). A reference
faster than the one we assume scales the TTFT and the TPOT ratio of a run together, so what a run tolerates is
10 / max(worst TTFT ratio, worst TPOT ratio); parity keeps the two equal up to the ceiling. Above it prefill keeps
the share 1 - 1 / (kappa x 0.85) and only TTFT grows. In the saturated burst of section 2.2 TTFT is the binding
ratio (8.4-9.7x) while the long-answer TPOT of v1.3.0 was 3.3x: there a ceiling of 6.0 gives prefill a share of
0.80 instead of v1.3.0's 0.89, i.e. about 10% more TTFT (MODEL: 9.2-10.7x), in exchange for a TPOT bound that the
burst does not need; a ceiling of 8.0 keeps the share at 0.85 and bounds TPOT at 6.8x our own step. Where nothing is
saturated the ceiling is never reached and the choice does not matter. Which one the release gets is decided by the
burst measured with both (queue `q26_slo_s8.sh`, block 5) and by `benchmarks/sim/ctrl_sim.py`; NOT MEASURED.

Why a step cap matters beyond the sample: a request whose own time to first token is r (0.35-0.7 s for a cached
follow-up, 0.03-0.1 s for a short cold prompt) may wait at most (10 - 1) x r behind steps in flight under ANY
reference that measures it alone. With the stock pipeline that is two steps: T_MAX 1.0 s -> up to 2.0 s (5.7x the
warm reference of the fastest follow-up; a 0.06 s prompt would be at 35x). S9 halves it without shrinking chunks.

EXP-070 (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 19:13-19:30 KST): `hermes:v1.3.2-rc1` with S8 and the full
prewarm: 25 / 25 requests, 0 errors, repeats identical; the serve prewarm was INCOMPLETE (its 40,000-word prompt got
HTTP 400 at the dev config's 32K context: fixed in a3bca88) and the feature check flagged it. vLLM's
"JIT compilation during inference" warning turned out to fire on first use in the process, also on a disk-cache
load; `feature_check.py` now judges by the growth of the on-disk cache (`jit_cache.json`).

Tooling added: `slo_eval.py` (attainment against R1-R4, official accuracy rule), `slo_forensics.py` (violation
classes), `feature_check.py` checks the S7 parameters the controller echoes (a v1.3.1 config on a build without S7 is
a MISMATCH), internal gate thresholds 7x / 23.5 GiB.

### 6.2 S10 / S11 and the closed-loop simulator (2026-12-10 20:30-21:10 KST; exact, scheduling only; compliance row 12d)

`benchmarks/sim/ctrl_sim.py` runs the REAL controller code (`slo_controller`, `prefix_defer`) in a closed loop
against simulated A100 step costs (calibration against the 12-10 A100 runs: W03 QPS -1.3%, worst TTFT +1.6%, TPOT
+5-7%). Everything below is MODEL; files in `results/sim/ctrl_sim/` (`s10_s11_matrix*`, `decision_matrix`,
`ceiling_matrix*`).

What the simulator showed about the candidate as it stood (S7 + S8, image rc4):

- **The decode fit of the step model is a mean.** A decode-only step is booked together with the launch of the next
  prefill chunk (0.1-0.15 s on the engine thread, section 11.2 of the bubble record); where prefill is sustained
  under a long answer such steps are frequent enough to pass the 2x trim, and the fit rises to 1.4-1.9x the true
  step (4.6x with a GPU slower than the prior). The TPOT target tau = kappa x 0.85 x fit rises with it; the only
  guard was the 0.04 s cap. The 12-10 A100 runs had healthy fits (dec0 0.0118-0.0145), so this is not a cause of
  the official failure; it is a way the S8 bound could have been missed in the regime it was built for.
  **S10:** tau uses `StepModel.decode_ref` = min(fit, lower quartile of observed / prior shape)
  (`HERMES_SLO_DEC_REF_Q=0.25`). With a GPU 15% slower than the prior and a parity ceiling of 8.0 the worst
  stop-anywhere TPOT is 7.7x instead of 10.3x; at the candidate's ceiling 6.0 it is 5.9x in every scenario.
- **The sprint guard compared the paused decode's allowance with the sprint step only**; its next token comes from
  the step after it (1.08-1.36x the bound at token 2). **S10:** `HERMES_SLO_SPRINT_GUARD_NEXT=1` counts both; the
  running-mean TPOT is within the bound at every token in the simulator (test `test_v132_bound_is_strict_with_the_sprint`).
- **Deadline factor 7 (S7 A4) loses requests where cold documents queue** (interleave 0.1 req/s: 297 vs 299 of 300;
  no reuse 0.05 req/s: 258 vs 265): it moves the order towards first-come-first-served. The candidate goes back to
  10 (v1.3.0's order, the bound itself).
- **Parity ceiling 5.5-9.0, S9 late binding, step cap 0.75 / 0.5 s: no resolvable gain** (ceiling: 1-3.5% of
  tolerance; S9: 591 vs 596 of 600 on the interleave; 0.5 s loses). They stay arms; they are no longer in the pod queue.
- **Under overload EDF is the wrong order.** With arrivals above the prefill capacity (no reuse: capacity is about
  0.046-0.048 req/s for the sample's book sizes) EDF serves the documents that have already lost their bound first
  and the ones behind them lose theirs too. **S11** (`HERMES_SLO_EDF_SHED=1`): Moore-Hodgson over the waiting cold
  documents (a document and the waiting requests that share its prefix are one job; when a bound cannot be met, the
  job that costs the most GPU time per request among those whose removal restores it goes behind the others); with
  every bound reachable the order is exactly EDF, and a document that has waited 900 s is never moved back (client
  timeout 3,600 s). No request is dropped or answered differently.

| scenario (MODEL, 5 seeds x 60 requests, joint pass against the simulated cold reference) | v1.3.0 | rc4 (S7 + S8, factor 7) | candidate without S11 | candidate |
|---|---:|---:|---:|---:|
| no reuse, Poisson 0.03 req/s (below capacity) | 300 | 296 | 300 | 300 |
| no reuse, Poisson 0.04 req/s | 280 | 281 | 283 | 298 |
| no reuse, Poisson 0.05 req/s | 264 | 258 | 265 | 291 |
| no reuse, Poisson 0.07 req/s | 177 | 159 | 172 | 265 |
| no reuse, Poisson 0.10 req/s | 112 | 94 | 112 | 231 |
| T8 preset | 294 | 282 | 291 | 296 |
| interleave 0.1 req/s | 300 | 297 | 299 | 299 |
| public sample; sustained 0.2 / 0.3 req/s in the sample's order; T3; T4; T5 | 300 | 300 | 300 | 300 |
| burst of the 60 sample requests (T2) | 270, QPS 0.2336 | 270, QPS 0.2328 | 270, QPS 0.2322 | 270, QPS 0.2266 |
| worst TPOT if a stream stopped at any token (all scenarios) | 11-28x | 6.0-13.2x | 5.9-6.0x | 5.9-6.0x |

(`results/sim/ctrl_sim/s10_s11_matrix.txt`, `overload_sweep.txt`; `*_gpu_15pct_slower_than_prior.txt` for the same with
a GPU slower than the controller's prior.) Two things in it were not expected: **rc4 was WORSE than v1.3.0 wherever
cold documents queue** (the deadline factor 7 of S7), and the stop-anywhere TPOT of rc4 reached 13x on the
interleave at 0.2 req/s (the sprint guard). Both are gone in the candidate.
The burst row is the cost of S11: one book misses its bound either way (the sum of the prefills exceeds 10x that
book's own prefill); S11 moves a mid-sized book behind the two longest, so the same number passes, the late book is
later (17x instead of 10.7x) and the makespan is 0.5-2.4% longer.

What this does NOT establish: that the official run was an overload (section 3, H13: the simulator reproduces the
pair "0.037 req/s, 58%" for v1.3.0 with one free parameter and an assumed GPU speed; that is a hypothesis), and how
the real engine behaves under S11 (queue API, block hashes, projection error). The A100 measurement is block 4 of `q26_slo_s8.sh` (`t8-overload`: 22
cold requests, one per book, Poisson 0.1 req/s; candidate against the `noshed` arm and the v1.3.0 image).

## 7. References and workload suite

References, always measured on the same GPU as the candidate and on the same requests: **R1** BF16 cold (prefix cache
off, or derived from the sequential run: follow-up TTFT := its book's first-request TTFT), **R2** BF16 warm
(sequential run), **R3 / R4** the candidate's own cold / warm single run. None of them is declared official; a
candidate is reported against all four and a failure under R2 / R4 is never dropped.

| id | workload | how (`benchmarks/stress/loadgen.py` unless noted) |
|---|---|---|
| S01 | official sample | official client, unmodified |
| S02 | W03 burst | `--books official --arrival burst --burst 60` |
| S03 | sustained Poisson | `--arrival poisson --rate R`, R in 0.025 ... 1.0 |
| S04 | bursty | `--arrival burst --burst K --rate R` (compound-Poisson bursts: not implemented) |
| S05 | long cold contexts | `--books ids:<largest>` / `--kinds en_sum` |
| S06 | warm prefix | `--arrival closed --concurrency 1` (the sequential reference runs) |
| S07 | in-flight siblings | `--arrival burst --burst 6` in book-major order (one book's six questions at once) |
| S08 | short / long mix | default mix (1 x 1,200-token summary, 3 next-sentence, 2 fill-in-the-blank per book) |
| S09 | no prefix reuse | `--kinds en_sum --books heldout:N` |
| S10 | high reuse | `--next-per-book 8 --blank-per-book 8`, `--order interleave` |
| S11 | cache thrashing | `--order revisit` with more books than the KV pool holds |
| S12 | independent hold-out | `--books heldout:10 --seed 303` |

## 8. Measurement plan (needs a pod; the 13:40 KST attempt was refused with 402 "balance too low")

Since the evening of 2026-12-10 every release-deciding pod run is a run of the IMAGE (defect D8):
`scripts/release/image_manifest.py` writes the image's own layers as a bundle, `scripts/runpod/image_overlay_apply.sh`
lays them over the pod's base filesystem and verifies every file, `scripts/runpod/pod_image_bench.sh` starts the
server from `env -i` with the image ENV / ENTRYPOINT / baked-in config (`docs/status/release_artifact_validation.md`;
local proof: 0 mismatching files against the real image; the pod side has not run on a pod yet).

- `scripts/runpod/q26_slo_s8.sh` (session 1; ESTIMATE ~80 min for the deciding blocks, up to ~120 min, + ~25 min
  setup): candidate image from a cold start with the official client -> BF16 reference on the pod (R2 warm, R1 cold
  derived) -> returning books (round-robin order, never measured on an A100 for any build) -> no reuse above
  capacity (`t8-overload`): its own sequential BF16 reference, the candidate, the arm without S11 -> burst of the 60
  sample requests -> own single run (R4 / R3) and every run against all four references -> as time allows: the
  v1.3.0 image on the overload workload, Poisson 0.2 req/s (candidate, v1.3.0 image).
- `scripts/runpod/q27_final_image.sh` (session 2; ~50-60 min + setup): the final image in release mode only (no
  tracing, no config override): cold-start official sample, references, non-root start, returning books, own single
  run, repeat. Its result directories are what `scripts/release_check.sh` takes.
- `q24_slo_recovery.sh` / `q25_slo_arms.sh` (afternoon; source-install mode) are superseded by these two.

Every run is evaluated by `lib_slo.sh` against all references with the sensitivity multipliers x1.0 ... x0.5,
classified (`slo_forensics.py`), and judged for backlog (`sustain.py`). A100 40GB PCIe (the evaluator's card per the
rules) has first priority if the provider has one; the request files on this host are for A100 80GB PCIe / SXM4.

## 9. Inquiry to the organizers (final text, ready to send; NOT SENT: needs the user's approval)

**Update 2026-12-10 21:30 KST:** the official Q&A (relayed by the user, `docs/competition_rules.md`) answers
questions 1 and 2 below (reference = the organizers' uncapped Baseline, every request alone and cold) and states that
the SLO is judged per request. Still open, and not answered by anything we hold: question 3 (is one request over the
limit a failure, or is there a minimum attainment), 4 (what the 57% counts), 5 (TPOT of answers of 2-6 tokens),
6 (how many runs define a reference value). The text below is kept as it was written; if it is sent, questions 1-2
should be dropped. Sending it remains the user's decision.

Channel: reply to the organizers' result e-mail of 2026-12-10 12:27 KST (the /qna/ page of the official site also names a
contact address; check it there before use). No hidden data, scenario content or answers are requested. Revised
2026-12-10 evening to the six questions of the user's directive.

> 제목: [AI System Challenge 26/27] 스키타러가요 팀 - v1.3.0 SLO 미충족 결과 관련 판정 기준 문의
>
> 안녕하세요, 스키타러가요 팀입니다.
> 12월 10일 제출한 v1.3.0 (ghcr.io/fusiontwo/fusiontwo1ssai:v1.3.0) 이 "TTFT 또는 TPOT SLO 미충족 (충족률 약 57%)"
> 으로 평가 실패 처리되었습니다. 다음 제출에서 규정을 정확히 지키기 위해 SLO 판정 기준의 정의를 확인하고자
> 합니다. 비공개 평가 데이터, 시나리오 내용, 정답은 요청하지 않습니다.
>
> 1. Single Run 기준값의 cache 조건: 각 요청의 TTFT/TPOT 기준값은 prefix cache 가 비어 있는 상태(요청마다 cold)에서
>    측정됩니까, 아니면 같은 문서의 앞선 요청으로 cache 가 채워진 순차 실행 상태에서 측정됩니까?
> 2. Single Run 의 서버와 설정: 기준 서버는 BF16 baseline (공식 vLLM 예제 구성) 입니까, 제출 서버 자신입니까?
>    평가와 동일한 A100 40GB 에서 측정됩니까? 공개 가능한 범위에서 serving 설정을 알려주실 수 있습니까?
> 3. SLO 통과 기준: 모든 요청이 TTFT 와 TPOT 각각 자기 기준값의 10배 이내여야 통과입니까, 아니면 허용되는 최소
>    충족률이 있습니까?
> 4. 결과 통지의 "충족률 약 57%" 는 TTFT 와 TPOT 를 모두 만족한 요청의 비율입니까? TTFT 와 TPOT 각각의 충족률을
>    알려주실 수 있습니까?
> 5. 출력 토큰이 매우 적은 요청(2~6 토큰)의 TPOT 판정: 공개 client 의 TPOT = (종료 - 첫 텍스트) / (출력 토큰 - 1)
>    은 SSE chunk 가 묶이는 방식에 따라, 같은 서버와 같은 요청에서도 저희 측정으로 0.3~8 ms 범위로 달라집니다.
>    이런 요청의 TPOT 기준값과 판정은 어떻게 처리됩니까?
> 6. Single Run 기준값은 몇 회 측정하여 정합니까? 측정 오차(jitter)는 어떻게 처리됩니까?
>
> 답변 주시는 정의에 맞추어 내부 검증 기준을 즉시 수정하겠습니다. 감사합니다.
> 스키타러가요 팀 드림

## 10. Gate for the next tag

No tag is pushed unless all of this holds for THE IMAGE THAT IS PUSHED (not a rebuild of it):
- `benchmarks/evaluation/artifact_check.py`: the A100 result is a release-mode run of that image id (image-overlay
  or docker; no source install, no config override, no tracing), started from empty JIT caches within 900 s;
  `feature_check.py` says ALL_ACTIVE;
- the official sample passes 100% against **R1 = the uncapped BF16 Baseline, every request alone and cold, measured
  on the same pod** (the official definition since the Q&A of 2026-12-10 21:30 KST, section 11; the earlier wording
  "R1-R4" is replaced: a warm or an own single run is diagnostic, reported, never a gate), with the tiny-answer TPOT
  question stated; worst ratios <= 7x on the sample and on the release-class scenarios that were run (returning
  books at the sample's rate); the sensitivity table (reference x 0.9 ... 0.5) is reported next to it;
- accuracy mean >= 0.98 / min >= 0.80; own peak <= 23.5 GiB; 0 errors;
- >= 3 runs of the deciding workload (official sample, release mode) of that image. `q27_final_image.sh` gives two
  (cold and warm start); if the final image is the image `q26_slo_s8.sh` measured, its cold-start run is the third.
  Fewer than three is an OPEN gate: stated in the approval question, never counted as passed;
- `make validate-image` and `make release-check` (which now includes the artifact check);
- the user's explicit approval of that tag wherever a gate above is open.
If the organizers answer the questions of section 9, their definition replaces ours (done for the reference
definition on 2026-12-10 21:30 KST: section 11).

## 11. Re-analysis under the official reference definition (Q&A relayed 2026-12-10 21:30 KST)

**Definition (FACT, official Q&A):** the SLO reference of a request is the organizers' Baseline running that request
alone and cold; the Baseline has no 24 GiB cap; warm cache is not an SLO condition; the judgement is per request.

**Which of our references is that one.** `configs/baseline/ref_bf16_uncapped_cold.yaml`: stock vLLM v0.34.0, BF16
weights, BF16 KV (`kv_cache_dtype auto`), `--disable-prefix-caching`, one request at a time, memory budget 39 GiB.
Two runs exist and both are this definition (verified in their `provenance.json` / `server.log` / `gpu_mem.json`:
config `ref-bf16-uncapped-cold`, peak 38.7-39.2 GiB): `results/a100pod/20261210/ref-single-cold` (A100 80GB PCIe,
the pod of every v1.3.0 run) and `results/a100pod/20261208/ref-single-cold` (A100-SXM4-80GB). Difference to the
official example entrypoint (`third_party/.../submissions/team_vllm/entrypoint.sh`): ours adds
`--language-model-only`, `--max-num-seqs 8`, `--generation-config vllm`, and takes 39 GiB instead of min(0.90,
free - 1 GiB); none of them changes a single request's prefill or decode kernels (NOT MEASURED against the literal
entrypoint). The evaluator's GPU is an A100 40GB: neither pod is that card. No reference in this repo was ever
measured under the 24 GiB cap, so nothing has to be discarded; what is discarded is the ROLE of R2-R4 (BF16 warm, own
cold, own warm) as gates.

**What the reference looks like (MEASURED, 60 requests of the public sample, per-request cold):**

| | A100 80GB PCIe 2026-12-10 | A100-SXM4 2026-12-08 |
|---|---|---|
| reference TPOT, answers >= 300 tokens | 11.86 ms + 19.86 ms per Mtok of context (13.3 ms at 71K, 16.0 ms at 208K; residual <= 0.5%) | 11.48 ms + 18.42 ms per Mtok (residual <= 0.3%) |
| our own decode alone / reference TPOT (least-loaded long answer of each burst run) | 1.02-1.07 | 0.88-1.03 (older builds) |
| our first cold TTFT of a burst / reference cold TTFT of that request | 0.89-0.93 (v1.3.0 builds): the reference is 1.08-1.12x slower | 0.88-0.97 (v1.0.6-v1.2.2): 1.03-1.14x |

**The v1.3.0 runs under this definition (same-pod R1; these rows already were in section 2):** official sample
60 / 60 in both runs (worst TTFT 3.33-3.73x, worst TPOT 4.43-4.57x), W03 burst 60 / 60 in all three runs (worst TTFT
8.31-8.42x, worst TPOT 5.25-6.00x). **So the public sample and the saturated burst of the sample do NOT reproduce the
official 57%**, and every explanation that needs a warm reference (the 77-78% / 17% rows of section 2, sections 2.1,
D2 as far as it concerns cache-hit follow-ups) is excluded as the official cause: against a cold reference a
cache-hit follow-up has a TTFT allowance of 10 x a full cold prefill (hundreds of seconds).

**What can still fail a request under this definition (and only this):**
1. TTFT of a request that must prefill a document while other documents are queued before it: more than 10 x
   (reference cold TTFT) of waiting + own prefill. Needs offered prefill work above capacity for a sustained time.
2. TPOT of a long answer that is paced for most of its length: v1.3.0 holds kappa 9.0-9.5 x its OWN batch-1 step,
   which is 1.02-1.08x the reference's TPOT (table above) = **9.2-10.3x the reference** (D1; the earlier figure
   10.0-11.7x used steps with 1-2 rows). Needs prefill work queued for the whole answer: the same condition as 1.
3. TPOT of an answer of 2-6 tokens (chunking artefact, section 3; the reference's own value varies 0.3-8 ms).
The official QPS (0.0383 req/s against 0.108 req/s on the sample) says the hidden run was far slower per request
than the sample, which is what condition 1 / 2 looks like. H13 (section 3: no prefix reuse, Poisson 0.055 req/s,
GPU 15% slower than the prior: 0.0370 req/s and 58% in the simulator) remains the only modelled scenario that matches
both numbers. **Cause: still NOT DETERMINED** (scenario, hardware ratio and pass rule unpublished); what changed is
that the candidate explanations are now confined to sustained load above capacity.

**What was changed because of it (2026-12-10 21:30-22:30 KST):**
- S12 (`HERMES_SLO_REF_DEC0 / REF_DEC_CTX / OWN_CAL0 / OWN_CAL_CTX / REF_PF_RATIO`, compliance row 12e): the TPOT
  target is kappa x the measured reference TPOT of the request's context (carried to the running GPU by our own
  measured step) and every TTFT deadline is a multiple of 1.08 x our own cold prefill. Worst TPOT by construction 6.0x
  the reference at every context. ctrl_sim (MODEL, reference 1.10x our prefill, measured TPOT line, 3 seeds): burst
  180 / 180 (belief 1.0: 162 / 180, because S11 moved a book back that would have made it), t8-overload 179 / 180,
  no-reuse 0.05 / 0.07 req/s 172 / 157 of 180 (S7 reference: 171 / 155); worst TPOT at any stop 5.94-6.00x.
  `results/sim/ctrl_sim/s12_reference_anchor.txt`.
- Queues and gates: `q26_slo_s8.sh` block 2 and `q27_final_image.sh` step 2 measure the uncapped per-request cold
  reference on the pod (no derivation from a warm run); `release_check.sh` takes that run as the SLO reference;
  `benchmarks/analysis/ref_line.py` prints the pod's reference TPOT line next to the configured one (also from the
  held-out task set).
- Native MTP and prompt lookup are allowed (Q&A item 4): launcher guard `check_speculative`, dev experiments EXP-075.

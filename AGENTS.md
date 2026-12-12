# AGENTS.md — working agreement for agents on HERMES

## Goal
Highest **valid** QPS in the Samsung AI System Challenge 26/27: serve Qwen3.5-9B (BF16 weights) on one A100 40GB
with ≤24GiB GPU memory, zero errors, accuracy ≥95% of the BF16/BF16 baseline on average and ≥60% per request,
TTFT and TPOT ≤10× single-run values (reference = the organizers' uncapped Baseline, each request alone and cold;
official Q&A 2026-12-10). Full rules: `docs/competition_rules.md`; allowed/forbidden: `docs/compliance_matrix.md`.

## Hard prohibitions (never, in any config that can be released)
- Weight quantization/pruning, a different model, training/distillation, any separate draft model. (The model's own
  MTP head and prompt lookup are ALLOWED since the official Q&A of 2026-12-10, compliance rows 4 / 4b; they go into
  a release only after an A100 measurement of the image that carries them.)
- Sparse / approximate attention, activation INT8, DFloat11-style weight compression: no explicit permission, never in
  an official candidate (compliance row 23).
- Changing/ignoring prompt, max_tokens, temperature; re-applying the chat template (prompts arrive templated).
- Dummy tokens or fake stream timing; retries/dummy answers that hide failures.
- UVM/managed memory, hiding GPU memory in other processes, UVA zero-copy weight access (dev-only, see matrix row 9).
- Model weights, datasets, gold answers, tokens or credentials inside the image or git.
- **Pushing a new tag to `ghcr.io/fusiontwo/fusiontwo1ssai`** = an official submission (1/day, KST midnight reset,
  failures count). Only after `make release-check` passes **and the user explicitly approves that tag**.
  The user logs in to GHCR themselves (classic PAT, write:packages) in their own terminal.
- Modifying the official client (`third_party/official_challenge/2627`, verified by `2627.SHA256SUMS`).

## Layout
| Path | What |
|---|---|
| `src/hermes/server/launch.py` | config → `vllm serve` argv, compliance guard, 24GiB memory plan |
| `src/hermes/engine/vllm_plugin.py` | vLLM general plugin (entry point `hermes`): feature-flagged patches |
| `src/hermes/memory/budget.py` | analytic memory model (validated against safetensors headers) |
| `configs/{baseline,experiments,candidates,production}` | YAML configs; `production/submission.yaml` is what the image runs |
| `docker/{baseline_vllm,baseline_sglang,hermes}` | images: B0 official example, SGLang baseline, our submission |
| `benchmarks/official/single_run.py` | official requests one at a time (SLO + accuracy reference) |
| `benchmarks/stress/loadgen.py` | extended workloads (held-out books, rates, bursts, closed loop) |
| `benchmarks/evaluation/{gates,nvml_sampler,wait_ready}.py` | validity gates, GPU memory peak, readiness probe |
| `scripts/run_bench.sh` | run an image like the evaluator (ro /model, cap-drop ALL) + client + sampler |
| `third_party/official_challenge/2627` | official repo @ ef2c45b, unmodified |
| `results/` | run outputs (raw prompt/gold/output files are git-ignored) |
| `docs/` | rules, compliance, model analysis, research, design, troubleshooting |

## Commands
`make setup | doctor | test | build | validate-image | baseline-vllm | baseline-sglang | bench-official |
bench-single | bench-stress | profile | compare | release-check` — see `Makefile` header for variables.

## Shared A100 operating rule

The lab shares a scarce A100. Keep it OFF while planning, writing code, building artifacts locally, or analyzing
results. Prepare the queue, inputs, and a termination deadline before requesting a Pod. Turn the A100 ON only for
an approved measurement, compilation, profiling, or validation window. Copy the evidence, release the allocation
immediately, and verify that the Pod has stopped through the authenticated API. Apply this rule to every account.

## Validity criteria for any reported number
- Label the GPU. Numbers from the dev box (RTX 5080 16GB, needs CPU offload) are **functional only**, never A100 claims.
- A result is VALID only if `benchmarks/evaluation/gates.py` says so against a BF16/BF16 reference of the same workload.
  Internal safety targets: peak ≤23GiB, mean ratio ≥0.98, min ratio ≥0.80, latency ≤80% of the proxy SLO.
- Failed requests stay in denominators. Every result dir carries `provenance.json` (commit, image digest, config).

## Decisions so far (append, don't rewrite)
- 2026-12-04: base = `vllm/vllm-openai:v0.34.0@sha256:20fdb089…` (official recommendation); SGLang = second baseline.
- 2026-12-04: work on branch `dev/hermes`; root `Dockerfile` stays the v1.0.0 placeholder until a release is approved.
- 2026-12-04: dev host wired NIC is throttled; `scripts/dev/netproxy.py wlp9s0` + `HTTPS_PROXY` for downloads,
  `scripts/dev/fetch_image_oci.py` for images. Dev-only, never in images.
- 2026-12-04 11:40 KST: user approved submitting v1.0.1 (`configs/production/submission.yaml`, image id
  sha256:75e15090…, commit 109fba2) **without A100 gates** (no A100 access; release-check otherwise PASS). Push scheduled for
  2026-12-05 00:00:30 KST over the wired link (~2.5 h at 1.2 MB/s); log `artifacts/submissions/v1.0.1/push.log`.
- 2026-12-04 evening: user asked for a ground-up redesign for tomorrow's slot. HERMES v2 = S6 metric-exact SLO controller
  + S3 + cache-aware admission + host KV tier (private pinned buffer, cgroup-sized, 32 GiB). Rationale: at the sample
  rate QPS is arrival-bound, so validity (per-request TPOT/TTFT) decides; stock vLLM's worst TPOT is 27–72× single run
  in the A100 model. v1.0.1 push unchanged. v1.0.2 needs explicit user approval before any push (2026-12-06 slot).
- 2026-12-04 21:25 KST: user chose to put **v1.0.2** in the 2026-12-05 slot instead of v1.0.1 (v1.0.1 runner stopped,
  nothing pushed). v1.0.2 is approved without A100 gates (same exception as v1.0.1). Push 2026-12-05 00:00:30 KST,
  release-checked image id only; log `artifacts/submissions/v1.0.2/push.log`. 12-06 slot: free, needs a new approval.
- 2026-12-06 22:44 KST: user asked to submit "the best performing so far, before midnight". **v1.0.3** pushed
  22:59:50 KST (commit 70e3428, image/digest sha256:0d4ca5c4…, submission workflow success): v1.0.2 + SEG-FA2 + EDF +
  K3 (pressure trigger) + LL-DCE. release-check as for v1.0.2: tests, git, image, validate-image PASS (DEV_CONFIG),
  A100 gates BLOCKED (no A100; same exception), API tests 5/5 in CUDA-graph mode. KVX built but OFF (model: net negative).

- 2026-12-08 10:30 KST: user directive: target the GRAY zone (sparse prefill attention) and the saturated regime, make
  the scenarios much harder, implement properly, commit + git push by ~22:00 KST. -> HERMES v5 = SPA (flag `spa`,
  compliance row 13b, dev/candidate configs only; launcher guard + test keep it out of production) + hard-scenario
  suite (`benchmarks/sim/hard_sim.py` hard-*, `results/sim/hard_v5/`). "Push" here = git push of `dev/hermes`; no GHCR
  tag without a separate explicit approval. Dev runs now use max_model_len 224000 (desktop holds ~0.7 GiB of the card).
- 2026-12-08 evening: SEG-FA2 KV packing (`HERMES_SEG_FA2_PACK_ROWS`, default 2048) is ON by default in the SEG-FA2
  kernel: exact (LSE merge), bit identity kept for LL-DCE rows, EXP-052/053 clean; [model] +2-11% saturated. SPA stays
  dev/candidate only: rare catastrophic summary drift at r20 (EXP-047, ratio 0.26). Still no GHCR tag without approval.
- 2026-12-08 20:30 KST: user approved submitting **v1.0.4** = v1.0.3 + SEG-FA2 KV packing (exact). Pushed 20:39:45 KST
  (commit a44f75e, image/digest sha256:4c56c721…, submission workflow success, release v1.0.4). release-check: tests,
  git, image, hygiene PASS; GPU startup check FAILED only by OOM because another project's process held 12.5 GB of the
  dev GPU; user chose to submit without it. A100 gates BLOCKED (no A100; same exception as before).
- 2026-12-08 21:35 KST: user standing directive: iterate (A100 results -> troubleshoot -> study >= 40 SOTA papers/code ->
  implement -> A100 pod test -> repeat) and **submit officially every day at ~23:00 KST** (GHCR new tag = the day's
  best release-checked build; this is the user's standing approval for one tag per day). 12-08's slot was used by
  v1.0.4 (20:39), so the first slot under this rule is 2026-12-09 ~23:00. RunPod A100 pod: ON only for measurement,
  terminated right after (budget). First A100 finding: SM80 Triton has no e4m3 -> SEG-FA2 off -> v1.0.3/v1.0.4 fail to
  start under the cap (fixed in a0c6928); v1.0.2 starts.
- 2026-12-09 07:15 KST: production config promoted to **v1.2.1** (I-14: int8_per_token_head KV + pth_seg + aligned split-KV
  decode + JIT prewarm; v1.0.5 archived in configs/archive). A100 pod: official sample cold-gate VALID (0.1082 qps, min 0.925,
  0 viol, 23.797 GiB), W03 0.2473 qps (min 0.916). Cold-start finding: every image so far fails to start from an empty
  Triton cache at 262K (fixed by jit_prewarm). release-check NOT PASSED (validate-image: dev GPU held by another project;
  internal gates: peak 23.797 > 23.0, TPOT 9.25x > 8x); no GHCR push without the user's explicit approval.
- 2026-12-09 07:25 KST: dev GPU freed -> `make validate-image` (DEV_CONFIG dev_submission) of hermes:v1.2.1 (sha256:a1f703c4…)
  all PASS incl. offline/cap-drop startup with the JIT prewarm running inside the container (first attempt: prewarm OOM
  while another process briefly held the dev GPU; the real start still came up). Remaining release-check failure: internal
  gates only (peak 23.797 > 23.0 GiB, TPOT 9.25x > 8x; official thresholds VALID). Push still needs explicit user approval.
- 2026-12-09 12:45 KST: production config promoted to **v1.2.2** (= v1.2.1 + LL-DCE on the I-14 path + overcommit admission).
  A100: W03 0.2768 VALID (0 viol, min 0.841, 23.76 GiB; v1.2.1 0.2473 INVALID), official cold-gate VALID 0.1082 (0 viol,
  min 0.876, 23.70 GiB). Uniform kappa 6/4 and the KV-pressure kappa idea: worse (discarded). Held-out h10: one borderline
  MC answer flips (ratio 0.2) in v1.2.1 and v1.2.2 alike; bisection shows load-dependent numerics, not a code path. The
  official sample is arrival-bound (60 / 554.0 s = 0.1083 max). No GHCR push without the user's explicit approval.
- 2026-12-09 ~13:00 KST: user approved submitting **v1.2.2** (hermes:v1.2.2 = sha256:1fd1ed17…, commit 7665adf) at ~23:00
  KST, with the internal memory gate (23.70 > 23.0 GiB; official 24 passes) and the held-out borderline flip accepted.
  Condition: validate-image (DEV_CONFIG) PASS, or not run only because another project holds the dev GPU; a real
  validation failure means no push. Log `artifacts/submissions/v1.2.2/push.log`.
- 2026-12-09 22:55 KST: **v1.2.2** pushed as GHCR tag v1.2.2 under the ~13:00 approval (hermes:v1.2.2 =
  sha256:1fd1ed17…, built from 7665adf; GHCR index digest = sha256:1fd1ed17…, linux/amd64 manifest sha256:65c93cf1…; submission workflow success (run 48317762976, release v1.2.2 22:55:46 KST)). Approval condition met:
  `make validate-image` from the build commit, 18:00-18:04 KST, all 8 checks PASS (artifacts/validate/
  hermes_v1.2.2-20261209-180052-src7665adf, f143243). Known and reported risks: W03 repeat INVALID (0.2742, TTFT
  10.097x, reported 15:35 KST; run 1 VALID 9.992x), internal memory gate (23.76 > 23.0 GiB; official 24 passes),
  held-out borderline MC flip (ratio 0.2), and (found 22:30, reported 22:35 KST) the official sample
  is INVALID against the WARM single-run reference (7 TTFT violations, worst 22.6x; every build measured fails it; which
  reference the evaluator uses is not published; cold reference VALID 1.43x). Not in this tag: FE-TOK / EMB-SO / GDN-BV8 (exact, A100 NOT MEASURED;
  candidate hermes:v1.2.3-rc2 sha256:12a57f17…, commit 8440adb, local only). A100 unavailable since 17:02
  (RunPod 400 no stock / 402 balance below the rent minimum, still 402 at 22:01).
- 2026-12-10 11:30 KST: night of the bubble-driven plan, on branch `research/bubble-1210` (`dev/hermes` untouched). Production
  config on this branch = **v1.3.0** = v1.2.2 + bundle (FE-TOK, EMB-SO, GDN-BV8, 4 renderer workers) + I-18 (no
  self-preemption) + I-17 (sibling reserve) + I-16 (junction pin) + whole-answer sprint + I-19 (full-chunk banking) +
  memory margin 1.7 GiB; all exact, compliance row 12a. MEASURED on a RunPod **A100 80GB PCIe** pod (not the 40GB
  evaluator card): W03 0.2499 / 0.2529 / 0.2482 VALID under the SXM4 and the same-pod reference (0 SLO violations,
  0 recomputed tokens, own peak 22.77-22.80 GiB); v1.2.2 on the same pod 0.2094 INVALID (10 / 4 violations, 171K
  recomputed tokens). Official sample 0.1082 (arrival-bound): same-pod reference VALID twice; SXM4 reference 1 of 2
  INVALID (one TPOT ratio 14.75x on a 5-token answer; the BF16 reference of that pod is at 14.31x on the metric).
  Held-out: min ratio 0.2 on en_sum_next/1/0 = a tie of the model (first-token logits of A and D equal, EXP-062), as
  v1.2.x. hermes:v1.3.0 = sha256:62987ac7…, built from cb7169f; dev-host release check: tests, git, label,
  validate-image (8/8) PASS, gates BLOCKED (DEV_CONFIG) -> NOT PASSED; A100 gates in
  `artifacts/release_check/20261210-041915/a100_gates.md`. Dev functional stress (round-robin burst, revisit order):
  60/60, 0 errors. **Not pushed to GHCR: the release gate is not cleanly passed, so the tag needs the user's explicit
  approval** (12-10 slot free). Research only: K3 + banking 0.2663 / 0.2703 VALID (1 of 7 K3 runs of the night flipped a
  tie question, so not a candidate). 0.7 / 0.8 not reached: prefill of the 1.24M unique tokens alone is 143.6 s.
  Pod: 4.52 h at 2.09 $/h (~9.45 $) + ~0.45 $; it disappeared provider-side at 03:56 KST (cause not verified, no balance
  query with the key); 0 pods confirmed 04:00, 04:05 and 11:18. The dev host ran out of RAM during my third chained dev
  stress run and restarted at 05:21 KST; the session ended there and the 10:00 report was late.
- 2026-12-10 11:24 KST: **v1.3.0** pushed as GHCR tag v1.3.0 after the user's explicit approval at 11:23 KST ("push now",
  with the exceptions listed in the entry above stated in the question). hermes:v1.3.0 = sha256:62987ac7…, built from
  cb7169f (branch `research/bubble-1210`); GHCR index digest sha256:62987ac7…, linux/amd64 manifest sha256:34518046…;
  submission workflow success (run 48456246884), release v1.3.0 published 11:24:56 KST. Log
  `artifacts/submissions/v1.3.0/push.log`. The 12-10 slot is used. Accepted and reported risks: official sample
  INVALID in 1 of 2 runs against the 12-08 SXM4 reference (one tiny-answer TPOT ratio; VALID twice against the same-pod
  reference), internal gates (device memory 23.16 > 23.0 with the pod's foreign blip, latency 8x), no A100 40GB PCIe
  measurement, held-out tie question (ratio 0.2, as v1.2.x). User also chose: no pod for now (dev GPU and analysis only).
  Public leaderboard (opened 10:00 KST) at 11:20 KST: one row, rank 1 "커널깎는핫산"; no QPS column.
- 2026-12-10 12:30 KST: daytime after the v1.3.0 push (dev GPU + analysis only; no pod, no GHCR push; production config
  and image unchanged). **Two corrections of the night's record** (`docs/research/bubble_1210/README.md` section 11):
  (1) EMB-SO was requested but NOT active in all 28 A100 runs of 12-10 that asked for it: the pod's pip install shipped
  no `csrc/`, so the plugin fell back to the synchronous gather. Every A100 number of v1.3.0 (W03 0.2499 / 0.2529 /
  0.2482 VALID, official sample, held-out) is the fallback path; the pushed image runs WITH EMB-SO. EMB-SO end-to-end
  on an A100: NOT MEASURED (exact, no GPU memory beyond the same output tensor, falls back on failure; MODEL: <= ~2%
  faster). (2) The "0.15 s decode-only step in front of every banked chunk" (10-12 s per burst) is NOT a bubble: the
  engine thread launches step k+1 before it waits for step k, so the trace books the launch of the chunk on the
  previous step (pair cost -7 +- 10 ms / +3 +- 14 ms vs a chunk after a chunk; dev EXP-066 / 067). Corrected split of
  the staged v1.3.0 W03 burst: 154 s prefill-carrying (98% GPU-busy), 85 s decode-only (one weight pass per step,
  1.75 rows). **New gates / tools:** `pyproject` ships `csrc/*.cpp`; `benchmarks/evaluation/feature_check.py` (a run
  with an inactive requested feature = MISMATCH: not a measurement of its config) in `run_bench.sh`, `pod_bench.sh`,
  the pod ledger, `lib_pick.py`, `gates.py` (`measures_its_config`) and `release_check.sh` (FAIL); `HERMES_SCHED_PROF`
  main-thread timers (diagnostic, compliance row 21); `critical_path.py` attribution. **EXP-068:** the shipped
  `hermes:v1.3.0` in CUDA-graph mode on the dev GPU (first run anywhere of EMB-SO + graph replay in serving; UVA
  offload, 32K context, functional only): 25 / 25 requests, 0 errors, repeats identical, 16 / 16 features active.
  **Order model** (`benchmarks/sim/order_model.py`, MODEL): another order of the books gains <= 3% (2% with TTFT
  slack): not built. Exact headroom left on W03: several items of 2-4% each; the next A100 session starts with
  `scripts/runpod/q23_image_truth.sh` (fidelity probe, then the image's real build; ESTIMATE ~1.7 h, ~3.6 $). No pod
  is created and no tag is pushed without the user's explicit word (12-10 slot used; 12-11 slot free).
- 2026-12-10 13:20 KST: **v1.3.0 FAILED the official evaluation** (organizer e-mail 12:27 KST: TTFT or TPOT over the
  SLO; 0 errors; per-request and mean accuracy PASS; about 57% of the requests within the SLO; 0.0383 req/s, not
  recorded). User directives: troubleshoot first, report the cause, **the next submission must succeed**; then the
  "Official Evaluation Failure Recovery & SLO-Constrained Performance Optimization" document as the top-priority
  instruction (SLO-constrained maximum throughput; internal targets 100% attainment, worst TTFT / TPOT ratio <= 5-7x,
  mean accuracy >= 0.98, min >= 0.80, peak <= 23.5 GiB, 0 errors; references R1 BF16 cold, R2 BF16 warm, R3 / R4 own
  cold / warm, same GPU, none declared official; no guess reported as the cause; organizer inquiry and all GPU spend
  only with the user's approval; no unverified candidate submitted). **Cause of the official 57%: NOT DETERMINED**
  (scenario, reference and pass rule unpublished; no run of ours reproduces it). Confirmed independently of the hidden
  scenario (`docs/forensics/v130_official_failure/README.md`, image audit `build0_image_audit.md`): (D1) kappa
  9.0-9.5 is relative to our own decode step = 10.0-11.7x the BF16 reference TPOT when pacing binds; (D2) TTFT order
  rides 10x of our own model (burst 8.3-9.7x; a cold reference 30-40% faster leaves 35-42 of 60); (D3-D4) ready
  follow-ups wait behind banked chunks, steps unbounded without decodes; (D5, D8) one reference only, and the shipped
  combination (image + production config + A100 + EMB-SO) had never been executed; (D6) the sprint pauses other
  decodes without consulting their allowance; (D7) a non-root uid breaks the imports of the shipped image
  (reproduced CPU-only; unlikely on the evaluator, fixed in the entrypoint). Against a WARM reference (SXM4, other
  GPU) the v1.3.0 source runs are at 77-78% on the public sample and 17% on W03. **Changed, all defaults = v1.3.0
  behaviour, production config and pushed image unchanged:** S7 options in the SLO controller (`REF_STEP_RATIO`,
  `READY_FIRST`, `TMAX_S` for every step, `SPRINT_GUARD`, `KAPPA_EMERG`), candidate
  `configs/candidates/release_v131.yaml` (compliance row 12b; **NOT MEASURED on any GPU**: the dev GPU was held by
  another project), arms `exp_v131_{a1,a2,a3,k5,e8}`, `benchmarks/evaluation/slo_eval.py`,
  `benchmarks/analysis/slo_forensics.py`, feature check of the S7 parameters, validate-image check `nonroot_imports`,
  internal gate thresholds 7x / 23.5 GiB, pod queues `q24_slo_recovery.sh` (ESTIMATE ~3.2 h, ~6.7 $) and
  `q25_slo_arms.sh` (~2.7 h, ~5.6 $). No pod created, nothing sent to the organizers, no GHCR push: each needs the
  user's explicit word (12-11 slot free; gate for the next tag in section 10 of the forensics record).
- 2026-12-10 13:40 KST: user approved **tier 1 of the SLO recovery measurement** on a RunPod A100 (q24_slo_recovery.sh,
  ~3.2 h, ~6.7 $; tier 2 to be asked again after the results). **No pod could be created:** A100 80GB PCIe community =
  400 (no stock), A100 80GB PCIe secure = **402 "account balance is too low to rent a pod"** (13:40:55 KST). The retry
  loop was stopped after the first 402 (a cheaper pod on a nearly empty balance would die mid-queue, as the pod of
  03:56 KST probably did); 0 pods on the account, spend 0 $. The approval stands for the same scope once the user
  has topped up; nothing else changed. v1.3.1 remains NOT MEASURED; no GHCR push.
- 2026-12-10 18:45 KST: user asked for a git commit + push to GitHub only (**no official submission**) and a full status
  report. Committed and pushed on `research/bubble-1210`: EXP-069 (dev GPU RTX 5080, FUNCTIONAL ONLY, 15:43-15:56 KST:
  `hermes:v1.3.1-rc2` sha256:91a9efa1…, CUDA-graph mode, S7 options on, 25 / 25 requests, 0 errors, repeats identical,
  24 / 24 features active; no latency / QPS / memory meaning), `configs/experiments/dev/dev_v131_graph.yaml`, the
  literature surveys `docs/research/slo_recovery_1210/{A,B,C}_*.md`, the pod session log of 13:40 (no pod created).
  State unchanged: production config and pushed image = v1.3.0 (FAILED officially on SLO, not recorded); v1.3.1 on an
  A100 NOT MEASURED; no pod, no GHCR push, nothing sent to the organizers. 12-10 slot used (v1.3.0); 12-11 slot free
  and needs an explicit approval plus the gate of section 10 of the forensics record.
- 2026-12-10 22:30 KST: **official Q&A applied (user message ~21:30 KST) + speculative decoding examined; candidate image
  `hermes:v1.3.2-rc8`; pod session 1 started.** (1) Reference: the organizers' uncapped Baseline, every request alone
  and COLD (`configs/baseline/ref_bf16_uncapped_cold.yaml`); warm is diagnostic only; nothing capped was ever used as a
  reference; queues, release check, gates wording, rules and compliance (rows 3, 4, 4b, 8, 12e, 22-24) follow it.
  Re-analysis under that reference (`docs/forensics/v130_official_failure/README.md` section 11): v1.3.0 source runs are
  60 / 60 on the sample and on W03 against the same-pod cold reference, so the official 57% is still **NOT DETERMINED**
  (H13, sustained load above capacity without reuse, stays the only modelled match). (2) **S12 reference anchor** in the
  SLO controller: TPOT target = kappa x the measured reference line (0.01186 + 0.01986 x Mtok s, A100 80GB PCIe,
  12-10), TTFT deadlines x 1.08; kappa 3.0-6.0 => worst TPOT 6.0x the reference by construction (MODEL, ctrl_sim:
  burst 180 / 180 at 0.2343). (3) **Native MTP** (allowed by the Q&A; compliance row 4), dev GPU RTX 5080, FUNCTIONAL
  ONLY, EXP-075: stock engine k=2 = 2.24 tokens per target forward (-55% forwards; short answers identical, 400-token
  summaries differ: accuracy-gated, not exact). With the HERMES kernels: host-table embeddings for the draft model
  (fixed), the controller's one-token-per-row budget cut the second draft token (fixed, `dec_budget`), and with the full
  budget **every answer was wrong** (ended after 2-29 tokens: rows of 1 + k query tokens went through the split
  attention path with capture-time / upper-bound lengths; fixed in 9a9bcde by routing them to the stock kernel, dev
  retest pending; **rc8 does not contain that fix**, so MTP runs are off in q26). The smoke gate did not see it ("0
  errors, repeat identical"): the client now reports finish reasons and early endings. **Capacity is the price of
  MTP:** dev pool 168 -> 97 blocks; MODEL for the A100 under the 24 GiB plan ~203 blocks < one 262,144-token request
  (253), and vLLM refuses to start then: MTP under the cap needs a context limit below the model's (longer request =
  HTTP 400) or ~0.85 GiB elsewhere. MTP is therefore an **arm** (`exp_v132_mtp2`, context 212,992: a measurement, not
  a release configuration), not the candidate. (4) `feature_check.py`: LL-DCE that disabled itself = MISMATCH.
  (5) `hermes:v1.3.2-rc8` = sha256:261a738a..., built from 552e1bd (S12 + spec plumbing; production config unchanged
  since; `make validate-image` 9 / 9 PASS, DEV_CONFIG dev_submission_hostkv4, 22:09 KST). (6) **Pod:** the 22:19 KST
  creation attempt succeeded (no 402 any more: the user has topped up): A100 80GB PCIe, secure cloud, id
  ok3bf7vtynyjk2, ON 22:19:22 KST. My launcher call named the queue script without its path: the chain ran nothing and
  printed "done" after 20 s; restarted by hand with the right path at 22:22:56 before the watcher's next check (cost
  ~35 s; `pod_chain.sh` now resolves a bare name). Session 1 = `q26_slo_s8.sh` on the rc8 image (cold start + official
  sample, same-pod cold reference, artifact check, non-root start, returning books, overload, burst, MTP capacity
  probe; hard cap 108 min of queue). Approved pod time 192 min for both sessions. (7) At the user's request (22:19 KST)
  a question was posted on the organizers' Q&A board (discussion comment 20290764, account fusiontwo): can the
  leaderboard show the achieved QPS next to the team name. No GHCR push; the 12-11 slot is free and needs the gate +
  the user's approval.
- 2026-12-11 04:02 KST: **pod session 2 done, pod OFF** (o2swrwozdxq6jc, A100 80GB PCIe, 01:09:57-03:46 KST, ~157 min; 0 pods by the API; the
  approved 192 min are used up). `hermes:v1.3.2-rc11` (sha256:724b3ee4..., 70aff86) itself: 7 runs on 5 workloads, joint SLO 100% in each
  against the same-pod cold uncapped reference, 0 errors, peak <= 22.86 GiB; internal 7x gate open (worst TTFT 8.32x, worst TPOT 7.75x).
  Non-root start works. **rc11 is not faster than v1.3.0** at equal output length (an earlier +5.5% in the chat was the answer length);
  burst comparisons name the output tokens from now on. Burst makespan: no GPU idle time, no repeated prompt work; what is left is
  prefill FLOPs and one weight read per decode step. Native MTP measured: 57/60, +2-3%, because the draft layer ran over the whole prompt
  and LL-DCE was off, plus a kernel compile while serving. Research branch `research/hx-mtpw-1211`: MTP-W (draft head on the end of the
  prompt, own KV ring, LL-DCE on, kernels compiled at start); RULE_UNCERTAIN (compliance row 4c), launcher guard keeps it out of releases.
  Short-answer TPOT: vLLM's detokenizer priming, the same on the reference; the stream path stays untouched. Nothing pushed to GHCR.
- 2026-12-11 05:15 KST: **rc11 release check + MTP-W image, no pod, no GHCR push.** `scripts/release_check.sh` from a clean checkout of
  70aff86 (DEV_CONFIG dev_submission_hostkv4): tests, git, label, validate-image 9/9 PASS, gates BLOCKED by design; A100 gates with the
  same commit's tools on session 2 (img-official-1, fin-official-2/3 against ref-cold): official VALID 3/3, internal VALID 1/3 (one
  TPOT ratio of a <= 8-token answer > 7x), artifact check OK 3/3 -> NOT cleanly passed (`artifacts/release_check/20261211-044601-rc11/`,
  14 questions `docs/research/hx_1211/presubmission_rc11.md`). MTP-W: kernel warm-up covers the draft ring and both block-table classes
  (GPU test: nothing compiles after it), the draft layer runs only on the last 2,176 prompt tokens; `hermes:v1.3.4-mtpw2`
  (sha256:9fbe7e57..., 44c30e3) on the dev GPU 0 compiles while serving, 18/19 answers equal to full MTP, the other a three-way model
  tie within one BF16 logit step (EXP-087); validate-image 9/9; pod bundle named in `artifacts/image_overlay/MTPW`. A100 NOT MEASURED,
  RULE_UNCERTAIN (row 4c). GitHub: `research/hx-mtpw-1211`, `research/bubble-1210`, `stable/v1.3.2-rc11` pushed (no image tag).
- 2026-12-11 14:58 KST: rc5 (`8f2e6e4`, image `sha256:94fe9a2bba0c331e404cbb88776110361ac892e4864bdc1c3f1a1ab4d648cb36`)
  completed clean runs on an A100 80GB PCIe with the same Pod's uncapped BF16/BF16 sequential cold reference.
  T2: 0.2478 QPS VALID at the competition thresholds, 242.17 s, 9,638 generated tokens, 60/60 joint SLO,
  worst TTFT 8.419x and TPOT 3.127x, accuracy mean/min 1.0031/0.9567, physical peak 22.701 GiB.
  At 0.8x reference T2 is 54/60. Public sample: 0.1082 raw QPS, 59/60, one four-token TPOT violation
  (3.5 ms/token vs 0.3 ms/token in the reference), physical peak 23.115 GiB, cold startup 202 s. Both runs
  had zero errors and zero runtime Triton cache growth. Release suite FAIL, no GHCR tag. The matched
  rc11/MTP-W T2 comparison saved 29.27 s, but its legacy reference had a 39 GiB budget and MTP-W remains
  RULE_UNCERTAIN. Checkpoint matrix headers independently confirm the 82.08 s conditional dense BF16
  prefill floor for conventional GEMM and QK/PV on one A100. Records: `docs/research/hx_1211/break_local_optimum.md`
  and `results/a100pod/20261211-rc5-final/`. The only Pod used for this validation was on for 42m24s and
  terminated at 14:58:23 KST. The authenticated API returned zero Pods under every connected credential.
- 2026-12-11 16:00 KST: the separately approved 40-minute short-TPOT diagnosis used 33m03s on one A100 80GB PCIe
  (~$1.15). Pod `u91oez39dxdrnv` was terminated at 16:00:43 KST. All three connected credential entries returned zero
  Pods after termination. Original rc5's hidden stop-token forward was reproduced on the same public 4-token request:
  7.09–8.06 ms of the existing CUDA copy-event wait occurred after first client text. CUDA events measured that
  forward at 12.78–12.84 ms plus ~1.16 ms sampling. rc11 reproduced the same pattern, and five repeated uncapped
  same-pod reference measurements were 3.76–4.32 ms/token. The historical 0.3 ms/token remains in the comparison.
  The one-token same-request n-gram arm removed one target forward before stop, reduced first text to completion to
  1.90–2.15 ms in four cases (worst 2.39x the historical reference), preserved all ten short outputs, peak 22.637 GiB,
  Triton cache 269→269. Its long summary changed length. The separate rc6 image `sha256:28aca4bc…` (e953ca2 on
  `research/hx-slo-candidate-1211`) retains rc5 startup warm-up; full release, accuracy and T2 gates are pending.
  The diagnostic budget was separate from the remaining 67m36s of final validation. QPS-only GEMM screening is on
  `research/hx-prefill-kernels-1211`. Evidence: `docs/research/hx_1211/short_response_forensics.md` and
  `results/a100pod/20261211-tpot-clock/request_tpot_breakdown.csv`.
- 2026-12-11 16:58 KST: rc6's immutable image completed public sample and T2 on one A100 80GB PCIe Pod against its
  uncapped BF16/BF16 cold reference. Public sample 60/60 at 10x, 7x and reference 0.8x, 0.1082 VALID QPS,
  worst TTFT 3.126x / TPOT 5.571x, accuracy 1.0028/0.9236, peak 23.117 GiB; the original failure was 0.7 ms/token
  on the 4-token output. T2 60/60 at official thresholds, 0.2676 VALID QPS, 224.22 s, 9,086 tokens, peak 22.766
  GiB, worst TTFT 8.266x / TPOT 3.857x, accuracy 1.0010/0.9316. T2 failed internal 7x (42/60) and 0.8x (54/60)
  on TTFT. No repeated T2, mixed, low-reuse or holdout runs after the gate stopped. GHCR untouched. Logged zero
  errors and zero runtime Triton cache growth on both. The final campaign's three Pods used 54m19s in total, with
  the first two incurring 7m19s during provider boot failure. The working Pod `fo2zctiuqatc1t` terminated 16:58:14 KST;
  the API returned zero Pods on every connected credential. Remaining approved final validation 13m17s. Evidence:
  `results/a100pod/20261211-rc6-final/release_gate.json`.

- 2026-12-11 17:40 KST — rc6 `sha256:28aca4bc…` remains the measured fallback. A100 80GB PCIe clean public sample
  passed 60/60 at normal, 0.8x and 0.7x uncapped cold references. T2 measured 0.2676 Valid QPS under competition
  thresholds, 60/60, peak 22.766 GiB, worst TTFT 8.266x. Internal T2 fails at 0.8x (54/60, all six failures from book
  147) and 0.7x (42/60). The separately approved 15-minute diagnostic spent ~14m26s on two allocations, with zero
  active Pods confirmed for all three credentials after 17:35:40. The bounded trace captured 3,244 scheduler decisions
  and all six engine lifecycles for book 147. Producer first schedule was at 120.955s, usable shared prefix around
  142.31s, all consumers scheduled at 142.914s. The producer's first allocation succeeded. Earlier prefills had
  29.186s of observed KV-paced decode before that decision. Release events returned 99 pages for book 114 and 104
  pages for book 48. The next 6.288s of planned prefill was for already-running book 86. The five-policy replay
  produced no safe replacement. Research commits are isolated in `research/hx-admission-1211` and
  `research/hx-prefill-kernels-1211`. Full release checks and independent holdout are incomplete, no GHCR submission,
  13m17s final validation allocation untouched. Records are in `docs/research/hx_1211/profiling_continuation.md`
  and `results/a100pod/20261211-rc6-ttft-diagnostic/`.

- 2026-12-11 18:16 KST: user directive "HERMES-X FINAL SLO RECOVERY AND RELEASE VALIDATION" (pass first, throughput
  second; submission deadline 23:00 KST). User approved (~18:15, AskUserQuestion) ONE A100 session, hard cap 135 min,
  for validating the immutable rc6 image (sha256:28aca4bc…) on its untested workloads, and chose "ask me first" for
  the GHCR push even if every official-threshold run passes while T2 0.8x still fails. Pod `o15jjft26ocqeb`
  (A100 80GB PCIe secure, $2.09/h; 40GB PCIe and 80GB community: HTTP 400 no stock) created 18:16:25 KST, deadline
  20:31:23 KST; queue `scripts/runpod/q57_hx_rc6_validate.sh` on branch `val/rc6-1211` (3d5ea93, worktree
  /tmp/hermes-rc6-val, launched from that clean tree, not from the dirty main tree). An orphaned dev-GPU validate
  container of the previous session (hermes:v1.3.6-workspace, driver gone) was stopped at 18:08.
- 2026-12-11 18:40 KST: T2 root cause found in the rc6 trace (results/a100pod/20261211-rc6-final/release-burst): the
  first visible request of the burst (book 5, 144.7K tokens, reference 21.5 s) started on the IDLE engine before the
  rest was tokenized; EDF never reorders a started prefill, so nearer bounds waited ~20 s (book 147 8.27x). Fix S14
  burst settle (`HERMES_SLO_SETTLE_*`, scheduling only, default off; idle engine + long cold head only, quiet 0.3 s,
  max 2.5 s, one log line per hold episode) on branch `cand/hx-settle-1211` (be54299); candidate image
  `hermes:v1.3.5-rc7-settle` sha256:65e5d412... (bundle artifacts/image_overlay/v1.3.5-rc7). ctrl_sim MODEL only.
  User approved (~18:45, AskUserQuestion) a SECOND parallel A100 session for rc7, hard cap 125 min: pod
  `wg86tosqg4r3zb` (A100 80GB PCIe secure, $2.09/h; 40GB and 80GB community: HTTP 400) created 18:39:13 KST, deadman
  20:44 KST, queue `scripts/runpod/q58_hx_rc7_validate.sh` on `val/rc7-1211` (6b0eb6e, worktree /tmp/hermes-rc7-val).
  User directive (~18:50): simulation PASS is never reported as A100 PASS; rc7 is adopted only if every required gate
  passes on the A100 without new failures elsewhere; rc6 stays the fallback; submit by 23:00 under the approval rule.
- 2026-12-11 20:20 KST: rc6 T2 shuffled (pod `o15jjft26ocqeb`) was official INVALID: 58/60, TPOT 51.0x / 43.67x on the 4- and
  5-token answers of book 147 (`results/a100pod/20261211-rc6-val/release-burst-shuffled`). Cause (client timestamps + vLLM
  source; the run had no step trace): the API process, not the GPU. vLLM 0.34 builds the detokenizer with the prompt ids, so
  a request's FIRST detokenizer step is O(prompt) on the event loop (dev CPU 19.4 ms at 120K tokens, GIL held), and the
  output handler does not yield while its queue is non-empty; two follow-ups' first steps (~52 ms each on the pod) ran
  before the already generated tails were written. rc7 (S14 settle, sha256:65e5d412..., be54299): 7 of 7 A100 runs VALID at
  10x (public, T2 x3, T5, T8, holdout); internal fails T2 repeat 0.8x 59/60, T8 0.8x 21/22, T5 7x. Pods: q57 122 min, q58
  92.7 min, q59 (holdout, `hasw5f58svww53`) 45.4 min; all terminated, API-verified.
- 2026-12-11 23:17 KST: **v1.3.5 = rc9 pushed as GHCR tag v1.3.5** after the user's explicit approval (~23:09 KST,
  AskUserQuestion "Push rc9", and "rc9를 최종 제출 후보로 확정한다"). `hermes:v1.3.5-rc9-flush` = sha256:31a9730e..., label
  35de7ca (`cand/hx-flush-1211`) = rc7 + API-FLUSH (`HERMES_API_FLUSH=1`: `AsyncMPClient.get_output_async` yields before a
  batch that carries a request's first token when earlier outputs may be undelivered; no timer, no token change). Push end
  23:16:23 KST; index digest sha256:31a9730e..., linux/amd64 manifest sha256:0dffac50...; `verify_pushed_identity.sh`
  23/23 PASS; submission workflow run 48800568159 success; release v1.3.5 published 23:16:36 KST; log
  `artifacts/submissions/v1.3.5/push.log`. The 12-11 slot is used. A100 80GB PCIe, same-pod cold uncapped reference
  (`results/a100pod/20261211-{rc9-core,rc9-holdout,short-ab}`): public cold start 60/60 (0.8x 60/60, TTFT 3.50x, TPOT
  7.00x, 0.1082), mixed 60/60 (0.1991), T2 shuffled 60/60 (6.69x, 0.2497), T2 60/60 but 0.8x 54/60 (8.29x, 0.2519), T2
  repeat 60/60 (6.81x, 0.2454), holdout 54/54 (0.0883), T8 22/22 (0.8x 22/22, 7.81x, 0.0499); 0 errors, 0 runtime
  compiles, own peak <= 22.764 GiB, validate-image 9/9. **Accepted and reported risks:** API-FLUSH never fired on the
  A100 (0 flushes in 7 runs; the fix is proven only in the CPU harness with the image's vLLM classes); S14 hold released
  after 0.445 s with 4 of 60 requests visible in T2 (quiet rule 0.3 s), so burst TTFT stays 6.6-8.3x; short-answer TPOT is
  a coalescing lottery (official TPOT = (done - first text) / (n - 1), 0.1 ms resolution): same-pod worst 7.0x, against
  the fastest reference ever observed 11-20x on 1-2 of 60 (both rc7 and rc9); T5 NOT MEASURED on rc9; no A100 40GB run;
  the release suite is not cleanly passed (internal 7x / 0.8x). My errors: the rc7 arm of the mixed A/B was cut by my
  client bound (it counted the server start; only the first 4 books were re-run, 24/24), and my stall-signature script
  is invalid for official-client runs (no send timestamps). Pods: A `3669zbm3mzloha` 45.8 min, B `ek0ng98grbwssz` 59.3
  min, C `8hht48ukdxb2gi` 68.5 min, ~6.05 $ of the approved 7.8 $; 0 pods by the API at 23:17:04. The "FINAL RELEASE
  HARDENING" directive (~23:12 KST) arrived 28 min before the deadline: no new change could be built, A100-validated and
  pushed in time, so nothing was changed after validation; its open items carry over to 12-12.
- 2026-12-12 00:20 KST: **v1.3.5 passed the official evaluation** (organizer e-mail pasted by the user ~00:15 KST): status
  "평가 완료", score **0.045 req/s**, recorded as the team's best (v1.3.0 had failed on SLO at 0.0383 req/s, not recorded).
  The team directly above is at 0.0459 req/s; public leaderboard rank 10 (no QPS column). The official scenario is still
  unpublished: 0.045 req/s is 42% of the public sample's arrival bound (0.1083) and close to our T8 (no reuse, above
  capacity: 0.0499-0.052), so the official workload is NOT the public sample's rate/reuse mix. User directive: commit and
  push the submitted state, then go for rank 1: find every bubble and remove it. GPU spend and every GHCR tag still need
  the user's explicit approval.
- 2026-12-12 19:55 KST: **rc10 A100 validation done (q79, pod `i6bdhfg0n3qp5d`, A100 80GB PCIe, 18:36:45-19:52:57, terminated,
  API 404).** `hermes:v1.3.6-rc10-chunk` (sha256:e3542003..., 4b9f511, `cand/hx-top8b-1212`) against same-pod cold uncapped
  references: T8 22/22, 0.0518, official VALID, internal 7x FAIL on 6 TTFTs 7.11-7.62x (golden v1.3.5 on the same pod:
  0.0511, the same 6 requests at 7.27-7.78x); public 60/60 0.1082 all gates PASS (TTFT 3.26x, TPOT 1.17x); T2 shuffled
  60/60 0.2641 all gates PASS (6.63x / 3.40x); raw peaks 22.705-22.783 GiB; 0 errors, 0 runtime compiles. Same-pod A/B:
  makespan -5.9 s (-1.4%), decode forwards -5.4%. Proposer-ranking replay (`lookup_oracle.py`): best k=1 ranker -2.5% of
  summary forwards (~1.9 s), below the 5 s bar: not built. User at ~19:57: no GHCR push now, ask again at 22:30; commit and
  push the rc10 work (done: `cand/hx-top8b-1212`, `val/rc10-1212`, `research/hx-final-1211`, branches only).
- 2026-12-12 20:08 KST: user directive "BREAK THE MEMORY WALL: WORKSPACE RECLAMATION" -> candidate **rc11-workspace** =
  rc10 + SEG-TRANSIENT (`HERMES_SEG_TRANSIENT`, compliance row 13i): the SEG-FA2 prefill scratch (~0.29 GiB resident in
  rc10: fp32 accumulator, segment output, K/V staging, packing copies) is taken per attention call so vLLM's post-warm-up
  sizing can give it to the KV pool (expandable segments on). GPU bit-identity test 7/7. `hermes:v1.3.6-rc11-ws` =
  sha256:9f0cc307..., 3a93fb8 (`cand/hx-rc11ws-1212`); queue q80 (val/rc10-1212 285bce3). User approved +$3.5 (today's total
  $17.2) for one q80 pod, hard cap 95 min, on condition that the dev comparison shows more KV blocks and equal outputs.
  Online LSE merge and a shared scratch were already in rc10 (directive items B / A: nothing to do). GHCR: ask first.
- 2026-12-12 22:35 KST: **rc11 / rc12 A100 validation done; GHCR decision deferred by the user to 23:20 KST.**
  - **q80** (pod `oo1c84udhwm05h`, A100 80GB PCIe, 20:21:23–21:33:05, about 71.7 min; API 404 afterwards): `hermes:v1.3.6-rc11-ws` (sha256:9f0cc307…, 3a93fb8).
    - T8 22/22 0.0507, official VALID, internal 7x FAIL (worst TTFT 7.62x).
    - public 60/60 0.1082, all gates PASS.
    - T2 shuffled 60/60 0.2595, all gates PASS.
    - KV 290 blocks vs rc10 273; transient 1.1 GiB.
    - Same-pod rc10 arm: 0.0499, so rc11 is +1.6%. But rc11 wrote 11% fewer output tokens, so the pair is confounded.
  - **q81** (pod `5m3kblw5crw7p1`, 21:06:58–22:23:12, about 76 min; API 404, 0 hermes pods): `hermes:v1.3.7-rc12-gl` (sha256:978e5e69…, 496f586) = rc11 + GDN-LIFETIME package A (compliance row 13j, exact).
    - T8 22/22 0.0516 (internal 7x FAIL as before).
    - public 0.1082, all gates PASS.
    - T2 shuffled 0.2641, all gates PASS.
    - KV 306 blocks; transient 0.83 GiB (reserve growth binds).
    - Same-pod rc11 arm: 0.0516, i.e. **0.0% difference**.
  - Peaks: own peak ≤ 22.80 GiB on all runs; 0 errors and 0 runtime compiles everywhere.
  - Conclusion: 273 → 306 blocks bought no T8 QPS.
  - Spend: blocked attempt 0.07 $ + q80 ~2.50 $ + q81 ~2.65 $. The day's total is ~18.5 $ of the approved 20.4 $.
  - **Tooling fix after the q80 block:**
    - `rest_attach.py` takes bundles from the campaign manifest and fails hard on a missing one.
    - The launcher lives in the repo.
    - `scripts/runpod/host/preflight.py` runs before every allocation (val/rc10-1212 75d6123, e23ed54).
  - At 22:24 the user was asked rc10 / rc11 / rc12 / no push. My rule picked rc11. The user answered: "develop more, talk again at 23:20". No push yet.
  - Research: from 21:40 KST the eight HERMES-X next-generation tracks A–H run in `hx-wt/ng-*` (branches `research/ng-*-1212`; rules in `hx-wt/NG_RULES.md`; contracts and ledger in `hx-wt/ng-integ/docs/research/ng_1213/`).
    - Track D: the engine stays vLLM/HERMES, because "the expected gain of a switch is unclear and the cost is large, at this time". D now ports SGLang structures.
    - Disk audit: `docs/research/hx_1212/disk_audit_1212.md`.
- 2026-12-12 22:40 KST: **v1.3.6 = rc10 pushed as GHCR tag v1.3.6** after the user's explicit approval (~22:38 KST, AskUserQuestion "Push rc10 as v1.3.6").
  - **Identity.** `hermes:v1.3.6-rc10-chunk` = sha256:e35420036d05… (label 4b9f511, `cand/hx-top8b-1212`), the image of every q79 A100 run. Push 22:39:33–22:39:41 KST. GHCR index digest = image id; linux/amd64 manifest sha256:a1491c8b869c…
  - **Checks.** `verify_pushed_identity.sh` 23/23 PASS. Submission workflow run 48980924807 success; release v1.3.6 published 22:39:52 KST. Log: `artifacts/submissions/v1.3.6/push.log`. The 12-12 slot is used.
  - **Why rc10.** I recommended rc10 over rc11/rc12 (that changes my earlier pre-run rule, which picked rc11):
    - All three builds are within run-to-run noise.
    - rc11's +1.6% over rc10 is confounded by 11% fewer output tokens.
    - The KV gain of rc11/rc12 bought no same-pod QPS.
    - rc10 has the fewest changes and the only validate-image at the standard 262K config.
  - **Exception approved by the user for this submission only.** T8 internal 7x gate FAIL: 6 requests at 7.11–7.62x; golden v1.3.5 fails the same requests at 7.27–7.78x; official 10x PASS. No A100 40GB run (80GB PCIe proxy only). All other release conditions are kept.
  - **Evidence vs v1.3.5.** Same-pod T8 makespan -1.4%, decode forwards -5.4%, accuracy equal. This is within noise, NOT a confirmed official gain.
  - **Next.** From now on the work goes to the A+B+C integrated prototype and track G prefill acceleration, aiming at a double-digit QPS gain.

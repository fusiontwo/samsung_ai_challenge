# Failure registry: every recorded failure and the test that keeps it from coming back

Golden = release v1.3.5 (git 35de7ca), the first build that passed the official evaluation (0.045 req/s, 2026-12-12).
Each failure has one CPU-only module in `tests/regression/` (`make test-regression`; part of `make test`). The tests use
synthetic inputs (seeded lengths, counts, orders; no document, book or question of the records) and drive the real
controller (`benchmarks/sim/ctrl_sim.py`, MODEL), an asyncio model of vLLM 0.34's API output path
(`tests/regression/api_harness.py`), or the real detectors (`feature_check`, `final_run_gate`) on synthetic run
directories (`tests/regression/detector_lib.py`). Nothing here runs a GPU or vLLM.

`xfail(strict)` = golden does NOT protect against the pattern; the test turns red the day a build does, and then the
marker goes. "Teeth" = the protection was removed in the worktree, the test went red, the protection was restored
(never committed).

Evidence paths are in the main checkout (`results/` is not in git for raw files). "MODEL" = simulator result, never an
A100 claim.

## Status on golden

| # | Failure | Status |
|---|---|---|
| 1 | Short-output stop-token forward | covered on CPU (config, launcher, controller budget) + **xfail: coalescing lottery** |
| 2 | API detokenizer head-of-line blocking | covered on CPU (API model + sim) + **xfail: new stream inside the tail**; A100 firing of API-FLUSH unproven |
| 3 | Burst first-request capture | covered on CPU (MODEL) |
| 4 | S14 early quiet release | **xfail = unprotected**; only the SETTLE_MAX_S bound is covered |
| 5 | Prefix producer delay | covered on CPU (MODEL) |
| 6 | KV overcommit preemption | covered on CPU for bursts / no reuse + **xfail: returning documents** |
| 7 | Sustained no-reuse overload | covered on CPU (MODEL) |
| 8 | Prefill-decode interference | covered on CPU (MODEL) |
| 9 | Runtime JIT | detector only (GPU part not run) |
| 10 | Speculative rejection | covered on CPU (row arithmetic) + detector; GPU kernels / state rollback not run |
| 11 | CPU/GPU synchronisation | detector / configuration only |
| 12 | Image / config mismatch | covered on CPU (detectors, entrypoint, pod chain) |

`scripts/release_check.sh` runs `tests/unit tests/compliance` only; `tests/regression` runs in `make test` and
`make test-regression`, not in the release check (not changed here).

## Registry

| # | Failure (date) | Evidence | Root cause (one sentence) | Protection on golden (file:function, config) | Regression test | NOT covered |
|---|---|---|---|---|---|---|
| 1 | Short-output stop-token forward (2026-12-11) | `docs/research/hx_1211/short_response_forensics.md`, `results/a100pod/20261211-tpot-clock/` (rc5 public, 4-token answer 3.5 vs 0.3 ms/token) | The forward that samples the stop token runs after the first text, so a 2-8-token answer's (done - first)/(n-1) carries a whole target forward. | `configs/production/submission.yaml` `speculative_config {ngram, num_speculative_tokens: 1}` via `launch.build_argv`; `slo_controller.dec_budget` / `_DEC_TOK` set in the `install()` schedule wrapper | `test_short_output_eos.py` | **xfail(strict): the coalescing lottery** - an uncoalesced tiny answer cannot meet 10x a 0.3 ms/token reference. Draft acceptance on real text (GPU). |
| 2 | API detokenizer head-of-line blocking (2026-12-11, rc6 T2 shuffled, 43.67x / 51.0x) | `results/a100pod/20261211-rc6-val/release-burst-shuffled`, `final_validation_1211.md` s6 | A request's first detokenizer step is O(prompt) on the API event loop and the output handler does not yield on a non-empty queue, so queued tails wait behind new streams' first steps. | `src/hermes/engine/api_flush.py:install/needs_flush` (`HERMES_API_FLUSH=1`); engine side `slo_controller.plan_step` sprint (`HERMES_SLO_SPRINT=128`, `_SPRINT_T=2.5`) | `test_api_detok_hol.py` | **xfail(strict): a new stream inside the tail** (API-FLUSH does not help; golden relies on the sprint, MODEL only). **API-FLUSH fired 0 times in 7 rc9 A100 runs**: its A100 effect is unproven; not testable on CPU. Plugin wiring (`vllm_plugin.register`) needs torch: covered only by the feature_check "api_flush NOT installed" test. |
| 3 | Burst first-request capture (2026-12-11, rc6 T2, 8.27x) | `results/a100pod/20261211-rc6-final/release-burst`, `final_validation_1211.md` s2.1 | The first visible long request starts on the idle engine before the burst is visible, and EDF never reorders a started prefill. | `slo_controller.settle_note/settle_hold/settle_episode` (S14, `HERMES_SLO_SETTLE_QUIET_S=0.3`, `_MAX_S=2.5`, `_MIN_TOKENS=32768`) | `test_burst_first_capture.py` | Visibility gaps above the quiet window (row 4). |
| 4 | S14 early quiet release (2026-12-11, rc9 T2: held 0.445 s, 4 of 60 visible, 8.29x; rc7 repeat 8.004x) | `results/a100pod/20261211-rc9-core/release-burst`, `results/a100pod/20261211-rc7-val`, `final_validation_1211.md` s4, s7.4 | The engine cannot see requests still being tokenized in the API process, so a visibility gap longer than the quiet window ends the hold early. | Only the bound: `slo_controller.settle_hold` releases at `SETTLE_MAX_S` | `test_settle_early_release.py` | **xfail(strict): unprotected on golden** (gaps 0.35-0.55 s, and 4-worker waves of 160-205K documents). |
| 5 | Prefix producer delay (2026-12-11, T2 book 147, all six 0.8x failures) | `results/a100pod/20261211-profile-audit/prefix-family-147/`, `profiling_continuation.md` | Under a cold per-request reference followers are bounded by their own cold prefill, so a family passes or fails with its producer. | `hermes.scheduler.prefix_defer` (S3, `HERMES_PREFIX_DEFER=1`), junction pin (`HERMES_PREFIX_PIN=1`), `slo_controller.sibling_reserve/sibling_step` (`HERMES_SLO_SIB_RESERVE=1`), ready-first (`HERMES_SLO_READY_FIRST=1`) | `test_prefix_producer_delay.py` | The producer's own lateness (rows 3, 4, 6, 7). |
| 6 | KV overcommit -> preemption -> recomputation (2026-12-10, v1.2.2 W03: 171K recomputed tokens, 160K from one self-preemption) | `docs/research/bubble_1210/README.md` (B11), `bubbles_w03-v122-l1.md` | Overcommit admission lets a prefill outrun the free blocks; with no decode running stock vLLM preempts running[-1], the prefill itself. | `slo_controller.oc_must_pace/pace_prefill` (I-18 `HERMES_SLO_OC_PACE_IDLE=1`, I-13 `HERMES_SLO_OVERCOMMIT=1`) | `test_kv_overcommit_preemption.py` | **xfail(strict): returning documents** - a request restored from the host tier holds pages, the OC_IDLE_WAIT_S fallback hands the step to stock vLLM and the prefill is preempted (MODEL: 8 of 20 seed x rate cases, 127-450K tokens; A100 NOT MEASURED, forensics H3). |
| 7 | Sustained no-reuse overload (2026-12-10, v1.3.0 official FAIL: ~57%, 0.0383 req/s; cause NOT DETERMINED, H13 modelled) | organizer e-mail (AGENTS.md 2026-12-10 13:20), `docs/forensics/v130_official_failure/README.md` s3 H13, s6.2 | With arrivals above the prefill capacity, EDF serves documents that already lost their bound and the ones behind them lose theirs too. | `slo_controller.shed_order` via `edf_reorder` (S11 `HERMES_SLO_EDF_SHED=1`, S13 `HERMES_SLO_SHED_SLACK=0.03`, `SHED_MAX_WAIT_S` 900); S8/S12 kappa | `test_no_reuse_overload.py` | Whether the official run was this regime (hypothesis); the evaluator's GPU speed (tested at 1.0x and 1.15x slower only). |
| 8 | Prefill-decode interference (2026-12-10: D1 10.0-11.7x by construction, D4 unbounded steps, D6 sprint without allowance) | forensics README D1, D4, D6, s6.2 table | Decode pacing relative to our own step, uncapped prefill-only steps, and an unguarded sprint spend a decode's TPOT allowance. | `slo_controller.plan_step` (S8 `HERMES_SLO_KAPPA_PARITY=1`, `_KAPPA_MAX=6.0`; S12 `_REF_DEC0/_REF_DEC_CTX`; S7 `_TMAX_S=1.5`, `_SPRINT_GUARD=1`; S10 `_SPRINT_GUARD_NEXT=1`) | `test_prefill_decode_interference.py` | S12 anchor not separable in the model (own step ~= reference line); covered by `tests/unit/test_slo_controller.py`. |
| 9 | Kernel compiled while serving (2026-12-09 cold start at 262K; audit R4 first-use compiles; 12-11 MTP 0.95 s compile stall) | AGENTS.md 2026-12-09 07:15 / 2026-12-11 04:02, forensics README "Open, not changed", `docs/research/hx_1211/root_cause.md` | A Triton kernel specialization first used after readiness compiles on the serving path. | Prevention: `jit_prewarm: true` (mode profile), `src/hermes/engine/kernel_warm.py:run` (`HERMES_KERNEL_WARM=1`). Detection: `benchmarks/evaluation/final_run_gate.py:evaluate` check `runtime_triton_jit` (jit_cache.json); feature_check (kernel_warm FAILED/NOT done) | `test_runtime_jit.py` (detector only) | GPU: `tests/correctness/test_kernel_warm.py` exists, NOT RUN here. feature_check does not judge cache growth for prewarm mode "profile" (production): `final_run_gate` is the only automatic line, and `scripts/release_check.sh` runs it only when a final suite dir is given. |
| 10 | Speculative rows with wrong lengths (2026-12-10 EXP-075 run 4: every answer ended after 2-29 tokens) | AGENTS.md 2026-12-10 22:30, commit 9a9bcde | Rows of 1 + k query tokens went through the split attention path with capture-time / optimistic (all-drafts-accepted) lengths. | `src/hermes/engine/pth_seg_patch.py:spec_pseudo_rows/ragged_rows` with device lengths (`HERMES_PTH_DEC_SPEC=2`, `HERMES_PTH_DEC_RAGGED=1`); stock-kernel routing in `install()`'s forward; feature_check DEGRADED on self-disable | `test_spec_rejection.py` | Routing condition is inline in the forward (no CPU seam). GDN / conv state rollback: `tests/correctness/test_gdn_mtp_rollback.py` exists, NOT RUN here. |
| 11 | CPU/GPU synchronisation on the token path (2026-12-11 copy-event wait 7.09-8.06 ms after first text; 2026-12-10 EMB-SO inactive in 28 A100 runs) | `short_response_forensics.md`, `results/a100pod/20261211-tpot-clock/request_tpot_breakdown.csv`, `docs/research/bubble_1210/README.md` s11 | The stop-token forward and its copy-event wait sit after the first text; the embedding gather fell back to a synchronous host path. | n-gram k=1 (row 1); `vllm_plugin` EMB-SO (`HERMES_EMB_SO=1`, `embed_on_cpu: copy`, launcher guard `check_compliance`); `final_run_gate` `features` | `test_cpu_gpu_sync.py` (detector / config only) | The copy-event wait itself and EMB-SO stream ordering: GPU only (`tests/correctness/test_emb_so.py` exists, NOT RUN here). |
| 12 | Image / config mismatch (2026-12-10: EMB-SO inactive on the pod, LL-DCE self-disable, D7 non-root HOME, queue script without its path; D8 shipped combination never run) | `docs/research/bubble_1210/README.md` s11, forensics README D7 / D8, AGENTS.md 2026-12-10 22:30 (6) | A run was filed under a config whose features did not all run, or the image / chain did not start what was asked. | `benchmarks/evaluation/feature_check.py:check/verdict`; `docker/hermes/entrypoint.sh` (HOME not a writable directory -> /tmp); `scripts/runpod/pod_chain.sh` (bare name -> scripts/runpod/, missing -> exit 3); `artifact_check.check` | `test_image_config_mismatch.py`; D8 by `tests/unit/test_artifact_check.py` | Docker-level non-root start (`make validate-image` check `nonroot_imports`, needs docker + GPU). |

## Teeth (protection removed in the worktree, tests red, protection restored; never committed)

Run 2026-12-12 on the dev host CPU (`git status` of src/ configs/ benchmarks/ scripts/ docker/ empty after each restore).

| # | Protection removed | Red (tests of that module) |
|---|---|---|
| 1 | `_DEC_TOK[0] = 1 + num_spec_tokens` in the schedule wrapper | 4: `test_sprint_steps_budget_every_draft_token[*]` |
| 1 | `speculative_config` deleted from the production config | 2: launcher test, `test_speculation_shortens_the_tail_of_a_tiny_answer` |
| 2 | `api_flush.needs_flush` never flushes | 6: every `test_a_queued_tail_is_written_before_new_streams_take_the_loop` case |
| 2 | sprint branch of `plan_step` disabled | 3: `test_no_prefill_and_no_other_first_token_inside_a_tiny_answers_tail[*]` |
| 3 | `settle_hold` never holds | 8 of 8 |
| 4 | `settle_hold` without the SETTLE_MAX_S release | 2: `test_hold_is_bounded_by_settle_max_while_requests_keep_coming[*]` |
| 5 | `prefix_defer.install` no-op | 4 of 4 scenario tests |
| 6 | `oc_must_pace` without I-18 (`OC_PACE_IDLE`) | 4 of 4 scenario tests |
| 7 | S11 shedding in `edf_reorder` disabled | 7: all six overload seeds + the v1.3.0 comparison |
| 8 | sprint guard disabled | 6 (5 stop-anywhere TPOT cases + one step-cap case) |
| 8 | S7 step cap disabled | 2: `test_no_step_is_longer_than_the_cap_also_without_decodes[*]` |
| 9 | `final_run_gate` `runtime_triton_jit` always PASS | 6: cache growth x4, unrecorded state x2 |
| 10 | `spec_pseudo_rows` without the per-token offset | 5 of 5 uniform cases |
| 10 | `ragged_rows` without the per-token offset | 4 of 4 ragged cases |
| 11 | feature_check without the EMB-SO entry | 6 (release gate x2, mismatch x3, clean start) |
| 11 | launcher copy-mode guard disabled | 2 of 2 |
| 12 | entrypoint HOME replacement deleted | 3 (root dir, missing, read-only) |
| 12 | pod_chain bare-name resolution deleted | 2 of 2 |
| 12 | EMB-SO failure regex emptied | 1 (evidence must be the failure line) |
| 12 | SLO numeric echo comparison disabled | 2 (REF_DEC0, SETTLE_QUIET_S) |
| 12 | SLO boolean echo comparison disabled | 3 (EDF_SHED, OC_PACE_IDLE, SPRINT_GUARD) |

Not proven by removal: the strict-xfail tests (they document missing protection) and `test_a_lone_request_never_flushes`.

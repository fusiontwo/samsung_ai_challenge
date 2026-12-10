# NEXT_ACTIONS (ordered) — 2026-12-10 afternoon (after the official SLO failure of v1.3.0)

## Needs the user

1. **A100 pod session for the SLO recovery (budget).** Nothing of the v1.3.1 candidate is measured. Tier 1
   `scripts/runpod/q24_slo_recovery.sh`: fidelity probe (stops unless every requested feature incl. the S7
   parameters is active) -> references R2 / R4 / R1 on the pod -> official sample x2 (v1.3.1) + x1 (v1.3.0) ->
   references for the load generator's requests -> Poisson 0.2 / 0.4 -> W03 (v1.3.1 x2, v1.3.0, arm e8).
   ESTIMATE ~2.9 h queue + ~0.3 h setup = ~3.2 h, ~6.7 $ at 2.09 $/h (A100 80GB PCIe; an A100 40GB PCIe is preferred
   if the provider has one). Tier 2 `q25_slo_arms.sh` (0.04 req/s, arms a1 / a2 / a3 / k5, bursts of 6, revisit /
   interleave, held-out): ~2.7 h, ~5.6 $. The pod is created only on request.
2. **Questions to the organizers** (draft in `docs/forensics/v130_official_failure/README.md` section 9: which
   single-run reference, per-request or aggregate rule, tolerated share, TPOT of few-token answers, scenario
   structure). Sent only with the user's approval; no hidden data is requested.
3. **The next submission tag** (12-11 slot free). Gate: section 10 of the forensics record + `make release-check` +
   explicit approval of that tag. An unmeasured candidate is not submitted.

## Agent work, next (SLO-constrained cycle)

1. With a pod: q24 -> choose between v1.3.1 / arm e8 / arm k5 from the attainment matrices (R1-R4, 7x internal
   target) -> >= 3 repeats of the deciding workloads -> promote the production config, build, validate-image,
   release-check. Start-up time of `jit_prewarm_mode: full` measured in the same session (audit R4).
2. Without a pod: dev-GPU functional smoke of `configs/experiments/dev/dev_v131.yaml` when the dev GPU is free
   (0 errors, repeats identical, feature check ALL_ACTIVE incl. S7, counters `ready_first_steps`,
   `tmax_capped_steps`, `sprint_shared_steps`), then a local rc image + `make validate-image` with
   `DEV_CONFIG=experiments/dev/dev_submission_hostkv4.yaml` (incl. the new `nonroot_imports` check).
3. Offered-load curve (0.025 ... 1.0 req/s) and the S01-S12 suite beyond q24 / q25; lifecycle trace per violating
   request (`slo_forensics.py` + `critical_path.py`); figures from the measured data (after reading the figure rules).
4. Compound-Poisson bursts in `loadgen.py` (S04 is deterministic bursts today).

## Earlier agent work list (throughput line; resumes only after a tag has passed the official evaluation)

1. **Measure the image's build** (item 1 above) before any new optimization is ranked: every A100 number of v1.3.0
   is the EMB-SO-fallback path.
2. **Capacity-blocked decode-only time (66 s of 240 s, the largest remaining class).** The step is one weight pass
   whatever the rows; rows are limited by resident books. Exact options, MODEL estimates only:
   - size-aware admission / another order of the books: **evaluated, not worth building.** 28 s of the decode-only
     time is single-row (the summaries of the two largest books, 180K + 209K > 291K pool: 12 s at 180-203 s and the
     16 s end tail), but the TTFT limits order the burst by size (70-77 s for the three 71-76K books). Fluid model
     on the measured costs, exhaustive over the 10! orders (`benchmarks/sim/order_model.py`): best feasible order
     -6.8 s (-3.0%) with 2.4 s of TTFT slack; -4.3 s (-1.9%) with 15% slack. MODEL.
   - out-of-core prefill into the host KV tier: same bound, weeks of work.
3. **Decode-step launch gaps** (<= ~3%): 420-476 kernels per graph replay, ~1.5-2.7 ms idle of 15.7 ms; needs the
   timers of `HERMES_SCHED_PROF=1` on the A100 to split CPU launch from GPU time first.
4. **Attention kernel efficiency in prefill** (<= ~4%): SEG-FA2 at ~66% of the dense-GEMM rate.
5. Research track only (not exact, accuracy-gated, never mixed into the exact line): K3 KV compaction (+6-8% measured,
   1 of 7 runs flipped the tie question), decode-phase KV at lower precision (not built).

## Standing rules (see AGENTS.md)

- No GHCR tag without `make release-check` and the user's approval of that tag; the user logs in to GHCR.
- A run whose `feature_check.py` verdict is MISMATCH is not a measurement of its config.
- Pod off unless measuring; release-deciding runs first; dev GPU runs short, one at a time, with the RAM watchdog.

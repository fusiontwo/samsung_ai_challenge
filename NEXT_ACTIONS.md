# NEXT_ACTIONS (ordered) — 2026-12-10 evening (candidate v1.3.2 ready for its first A100 session)

## Needs the user

1. **RunPod balance / pod time.** The 13:40 KST creation attempt was refused with 402 ("balance too low"). Approved
   scope: ~3.2 h (~6.7 $). Need: session 1 `q26_slo_s8.sh` (~64-112 min + ~25 min setup) and session 2
   `q27_final_image.sh` on the final image (~50-60 min + setup): about 205 min if both run in full, i.e. ~13 min
   (~0.5 $) over the approved 192 min. Without more approval, session 1 is cut by its time marks so that the
   minimal final validation (cold-start official sample + reference + non-root start, ~52 min with setup) fits.
2. **Questions to the organizers** (final Korean text: `docs/forensics/v130_official_failure/README.md` section 9;
   reply to their result e-mail of 12-10 12:27 KST). Sent only with the user's approval; no hidden data requested.
3. **The 12-11 tag.** Gate: forensics section 10 on the image that is pushed + `make release-check` + the user's
   approval wherever a gate is open. An unmeasured candidate is not submitted.

## Agent work, next

1. **Session 1 on a pod** (`SYNC_DIRS=artifacts/image_overlay scripts/runpod/pod_retry_multi.sh "<requests>"
   "<deadline>" q26_slo_s8.sh <session> <out> <cap>`): one creation attempt per request file; a 402 stops it.
   Decisions it feeds: does the image start cold and pass the sample against R1 / R2 of the pod; does the
   returning-books order hold (host KV tier); does D1 bind for v1.3.0 and not for the candidate (summaries alone);
   parity ceiling 6.0 vs 8.0 (burst); S9 late binding and step cap (Poisson 0.2).
2. **Pick the final config** from session 1 + `benchmarks/sim/ctrl_sim.py` (MODEL, real controller in the loop),
   promote it in `configs/production/submission.yaml`, build the final image, `make validate-image`
   (`DEV_CONFIG=experiments/dev/dev_submission_hostkv4.yaml`), bundle it (`scripts/release/image_manifest.py`,
   `artifacts/image_overlay/CANDIDATE`).
3. **Session 2** (`q27_final_image.sh`) on that image, then `scripts/release_check.sh` with its result directories,
   the 14 pre-submission questions with evidence, the approval question if a gate is open, push around 23:00 KST
   on 12-11, `scripts/release/verify_pushed_identity.sh` after the push.
4. Without a pod: ctrl_sim screening of ceiling / step cap / late binding over T1-T9; dev-GPU functional runs stay
   short and one at a time (RAM watchdog).
5. No high-risk change after 20:00 KST on 12-11.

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

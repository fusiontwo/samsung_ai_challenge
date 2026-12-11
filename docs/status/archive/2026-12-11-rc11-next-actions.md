# NEXT_ACTIONS (ordered) — 2026-12-11 05:15 KST

## Needs the user

1. **The 12-11 tag (rc11).** Everything measured passes the official limits; the internal 7x gate is open (2026-12-11-rc11-status.md), so
   `release_check.sh` will not pass cleanly. The image is pushed as it is, never rebuilt.
2. **More A100 time for MTP-W.** The approved 192 min are used up. Research answer only: ~40 min (~1.4 $: reference 21, burst of
   MTP-W and of rc11, set-up). With release-deciding runs: ~85 min (~3 $).
3. **May a restricted draft head be submitted?** Native MTP is allowed; a window on it is not addressed. Either ask on the Q&A board
   (posted only at the user's request) or keep it out of releases.
4. Questions to the organizers about the v1.3.0 result (forensics section 9): not sent.

## Agent work

1. Done 05:15: MTP-W on the dev GPU (EXP-085..087), image `hermes:v1.3.4-mtpw2` validated, bundle `artifacts/image_overlay/v1.3.4-mtpw2`
   named in `MTPW`: `q40_mtpw.sh` can start as soon as pod time is approved.
2. Done 04:55: `release_check.sh` for rc11 from 70aff86 + A100 gates; 14 questions in `docs/research/hx_1211/presubmission_rc11.md`.
3. After an approval: push ~22-23 KST, then `scripts/release/verify_pushed_identity.sh`.
4. Without the pod: work that removes computation (prefill attention kernel, decode weight reads) on the dev GPU, MODEL first.

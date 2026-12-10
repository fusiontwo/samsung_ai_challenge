# NEXT_ACTIONS (ordered) — 2026-12-11 04:02 KST

## Needs the user

1. **The 12-11 tag (rc11).** Everything measured passes the official limits; the internal 7x gate is open (STATUS.md), so
   `release_check.sh` will not pass cleanly. The image is pushed as it is, never rebuilt.
2. **More A100 time for MTP-W.** The approved 192 min are used up. Research answer only: ~40 min (~1.4 $: reference 21, burst of
   MTP-W and of rc11, set-up). With release-deciding runs: ~85 min (~3 $).
3. **May a restricted draft head be submitted?** Native MTP is allowed; a window on it is not addressed. Either ask on the Q&A board
   (posted only at the user's request) or keep it out of releases.
4. Questions to the organizers about the v1.3.0 result (forensics section 9): not sent.

## Agent work

1. MTP-W on the dev GPU: correctness, acceptance, no compile while serving; then image, `make validate-image`, pod queue.
2. `release_check.sh` for rc11 from a checkout of 70aff86 with CAND_RESULT = `img-official-1`, REF_RESULT = SINGLE_RESULT = `ref-cold`
   (session 2); the 14 pre-submission questions with evidence.
3. After an approval: push ~22-23 KST, then `scripts/release/verify_pushed_identity.sh`.

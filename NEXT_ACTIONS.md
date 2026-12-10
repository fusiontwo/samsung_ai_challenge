# NEXT_ACTIONS (ordered) — 2026-12-10 midday

## Needs the user

1. **A100 pod session (budget).** The pushed image has never been measured with its full feature set on an A100
   (EMB-SO was inactive in every pod run of 12-10). `scripts/runpod/q23_image_truth.sh` is the first queue of the next
   session: fidelity probe (stops if a requested feature is inactive) -> W03 x2 -> same-pod reference -> official
   sample cold -> W03 with the main-thread timers -> held-out burst. ESTIMATE from the 12-10 run times: ~1.4 h for
   the queue + ~0.3 h model download and setup = ~1.7 h at 2.09 $/h (A100 80GB PCIe) = ~3.6 $. The pod is created
   only on request (standing rule: off unless measuring).
2. **Each submission tag** (1 per KST day). The 12-10 slot is used (v1.3.0). A 12-11 tag only makes sense if a build
   that differs from v1.3.0 has been measured; the release gate cannot pass without A100 gates, so it needs an
   explicit approval.
3. Open questions for the organizers (Q&A page empty so far): which single-run reference the evaluator uses (cold or
   warm) for the 10x TTFT / TPOT limits; how the 24 GiB cap is measured; built-in MTP (stays off until answered).

## Agent work, next (bubble cycle: observe -> classify -> root cause -> co-design -> implement -> A100 -> ablate)

1. **Measure the image's build** (item 1 above) before any new optimization is ranked: every A100 number of v1.3.0
   is the EMB-SO-fallback path.
2. **Capacity-blocked decode-only time (66 s of 240 s, the largest remaining class).** The step is one weight pass
   whatever the rows; rows are limited by resident books. Exact options, MODEL estimates only:
   - size-aware admission (admit the waiting family that fits next to the resident summaries instead of letting the
     head family stall at a partial prefill; deadlines from the TTFT limit, no book identity, no future knowledge).
     What the trace of `w03-x5-1` says: 28 s of the decode-only time is single-row, the summaries of the two largest
     books (180K + 209K = 389K > 291K pool: 12 s "held" at 180-203 s, 16 s end tail). They are last because the
     TTFT limits order the burst by size (10x single-run: 70-77 s for the three 71-76K books, 264-333 s for the two
     largest; SXM4 reference). A large book can only pair with a <= 82K book, and those have the tightest limits.
     Residency-area bound -29 s, reachable <= ~16 s (MODEL ESTIMATE), at the price of TTFT slack on the small books.
     Evaluate first in a trace-driven model calibrated with the measured step costs (chunk 0.588 s + 0.516 s per
     100K context, decode step 15.7 ms); do not build blind.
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

# STATUS — 2026-12-10 afternoon (v1.3.0 FAILED the official evaluation on SLO)

The decision log is `AGENTS.md` ("Decisions so far"); this file is the short current picture. Every number names its
GPU. **No measurement exists on the evaluator's card (A100 40GB).**

## Official result of v1.3.0 (organizer e-mail 12:27 KST) and what is known about the cause

| | |
|---|---|
| result | evaluation FAILED (TTFT or TPOT over the SLO); score 0.0383 req/s, not recorded |
| passed | 0 errors, per-request and mean accuracy, start-up, memory cap |
| SLO attainment | about 57% of the requests |

- **Cause of the 57%: not determined.** The evaluator's scenario, single-run reference and pass rule are not
  published; no run we have reproduces 57%. Record: `docs/forensics/v130_official_failure/README.md` (+ image audit
  `build0_image_audit.md`).
- Confirmed in our own data and source (independent of the hidden scenario): v1.3.0 rides the limit by design
  (kappa 9.0-9.5 x our own decode step = 10.0-11.7x the BF16 reference TPOT when pacing binds; TTFT order at 10x of
  our own model, measured 8.3-9.7x in the burst); against a WARM reference the public sample is at 77-78% and the
  burst at 17%; the shipped combination (image + production config + A100 + EMB-SO) had never been executed; the
  validation had one reference only.
- Recovery line: SLO-constrained (internal targets: 100% attainment against R1-R4 of the same pod, worst ratios
  <= 7x, mean accuracy >= 0.98, min >= 0.80, own peak <= 23.5 GiB, 0 errors). Candidate
  `configs/candidates/release_v131.yaml` (S7 margin keeping, exact, scheduling only): **NOT MEASURED** (unit tests
  only; the dev GPU was held by another project). Production config and pushed image unchanged.
- Needs the user: an A100 pod session (`scripts/runpod/q24_slo_recovery.sh`, ESTIMATE ~3.2 h, ~6.7 $; tier 2
  `q25_slo_arms.sh` ~2.7 h, ~5.6 $) and whether the questions of the forensics record (section 9) go to the organizers.

## Submitted

| tag | when (KST) | what | image |
|---|---|---|---|
| **v1.3.0** (current; official evaluation FAILED on SLO) | 2026-12-10 11:24 | v1.2.2 + FE-TOK, EMB-SO, GDN-BV8, 4 renderer workers + I-16/17/18/19 + whole-answer sprint + memory margin 1.7 GiB; all exact (compliance rows 12a, 13f-h) | `hermes:v1.3.0` = sha256:62987ac7..., built from cb7169f, branch `research/bubble-1210` |
| v1.2.2 | 2026-12-09 22:55 | I-14 int8 per-token-head KV path + LL-DCE + overcommit admission | sha256:1fd1ed17... |
| v1.0.2 - v1.0.4 | 12-05 / 12-06 / 12-08 | see `AGENTS.md` | |

One tag per day (KST); the 12-10 slot is used. The next tag must pass the gate of the forensics record (section 10).

## What is measured (RunPod **A100 80GB PCIe**, 300 W cap, process mode, 24 GiB cap by the memory plan)

| workload | staged v1.3.0 config | note |
|---|---|---|
| W03 (burst of the 60 official requests) | 0.2499 / 0.2529 / 0.2482 QPS, VALID in 3 of 3 (0 SLO violations under both references, own peak 22.77-22.80 GiB) | v1.2.2 on the same pod: 0.2094, INVALID |
| official sample (official pacing) | 0.1082 QPS = arrival-bound (60 requests / 554 s) | VALID twice against the same-pod reference; 1 of 2 INVALID against the 12-08 SXM4 reference (one TPOT ratio on a 5-token answer) |
| held-out burst | mean 0.98, min 0.2 on one question that is a tie of the model (EXP-062) | same question as v1.2.x |

**Caveat found 2026-12-10 daytime:** in all of these runs EMB-SO was requested but NOT active (the pod's source
install had no `csrc/`; fallback to the synchronous gather). The image runs with EMB-SO. The numbers above are those
of the fallback path; EMB-SO end-to-end on an A100 is NOT MEASURED (exact, no GPU memory change, falls back on
failure; expected <= ~2% faster). `docs/research/bubble_1210/README.md` section 11.

## Where the time goes (staged v1.3.0, W03, 240 s; attribution-corrected, section 11.2)

- 154 s (64%) prefill-carrying steps: GPU 98% busy, 0.588 s + 0.516 s per 100K context per 7,616-token chunk.
- 85 s (36%) decode-only steps: one pass over the weights per step whatever the rows (15.7 ms with 1 or 2 rows),
  1.75 rows per step because the KV pool (291K tokens) holds 2-3 books and a summary keeps its book resident.
  66 s of it is capacity-blocked, 16 s is the end tail, 4 s the cost of banking.
- The "0.15 s scheduling bubble in front of banked chunks" of the morning is refuted (launch of the next step on the
  engine thread, an attribution error of the trace).
- Exact headroom left: several items of 2-7% each (section 11.3). 0.7 / 0.8 QPS on W03 is not reachable with exact
  compute (section 3 of the same record).

## Release state

- `configs/production/submission.yaml` = the v1.3.0 config. The working tree adds the S7 scheduler options (all
  default to the v1.3.0 behaviour), the entrypoint fix for a non-writable HOME, and tooling (`slo_eval.py`,
  `slo_forensics.py`, feature check of the S7 parameters, `nonroot_imports` in validate-image, internal gates 7x /
  23.5 GiB).
- `make release-check` cannot pass on this host (A100 gates BLOCKED). A new tag needs the gate of the forensics
  record (section 10) and the user's explicit approval.
- Tests: `pytest tests/unit tests/compliance` green (count in the last commit message).

## Known risks of the submitted image (reported)

1. No A100 40GB measurement; 80GB PCIe has more memory bandwidth (decode steps are bandwidth-bound).
2. EMB-SO active in the image, never measured on an A100 (above).
3. Which single-run reference the evaluator uses is not published: against a WARM reference the official sample is
   INVALID for every build measured so far (12-09 finding); against cold references VALID.
4. Internal gates not met (latency 8x, device memory with the pod's foreign blip); official thresholds met.
5. One held-out question is a model tie (ratio 0.2 when it flips); the official set's tie was correct in 22 of 22
   exact runs.

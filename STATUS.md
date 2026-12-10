# STATUS — 2026-12-10 evening (SLO recovery: candidate v1.3.2 built, NOT MEASURED on an A100)

The decision log is `AGENTS.md` ("Decisions so far"); this file is the short current picture. Every number names its
GPU. **No measurement exists on the evaluator's card (A100 40GB).**

## Where we are (20:20 KST)

| | |
|---|---|
| official result of v1.3.0 (12:27 KST) | FAILED on SLO: ~57% of the requests within the TTFT / TPOT limits, 0.0383 req/s (not recorded); 0 errors, accuracy PASS |
| cause of the 57% | **NOT DETERMINED** (scenario, reference and pass rule unpublished; no run of ours reproduces it). Design defects D1-D8 confirmed independently: `docs/forensics/v130_official_failure/README.md` |
| candidate | **v1.3.2** = v1.3.0 + scheduling policy only (S7 margin keeping + S8 margin parity: worst TPOT by construction 5.1x our own step = 5.7-6.3x the BF16 reference; v1.3.0: 10.0-11.7x). Same model, weights, KV format, kernels, numerics, start-up path. `configs/production/submission.yaml` on this branch (= `configs/candidates/release_v132.yaml`) |
| candidate image | `hermes:v1.3.2-rc4` = sha256:0d2fcb8b..., built from 5fd1ff7, local only; bakes the candidate config |
| measured on an A100 | **nothing of v1.3.1 / v1.3.2** (no pod since 03:56 KST; the 13:40 attempt got 402 "balance too low") |
| functional evidence (dev GPU RTX 5080, CUDA-graph mode, image without a source mount; no latency meaning) | EXP-070 (S8), EXP-071 (S9 late binding), EXP-072 (round-robin order): each 25 / 25 requests, 0 errors, repeats identical, all requested features active. EXP-073 (returning documents, host KV tier restore): see `experiments/EXPERIMENTS.md` |
| submitted today | v1.3.0 (11:24 KST): the 12-10 slot is used. Nothing else pushed, nothing sent to the organizers |

## What changed since the afternoon (all on `research/bubble-1210`)

- **Controller:** S8 margin parity (`HERMES_SLO_KAPPA_PARITY`), S9 late binding (`HERMES_SLO_DEFER_S`: the next step is
  planned when the step in flight is nearly done, so a new arrival waits for one step instead of two; default off,
  arm only). Compliance row 12c (scheduling only).
- **The release artifact is what gets measured (defect D8):** `scripts/release/image_manifest.py` +
  `scripts/runpod/image_overlay_apply.sh` + `pod_image_bench.sh` run the image's own layers, ENV, ENTRYPOINT and
  baked-in config on a pod (local equivalence proof: 0 mismatching files against the real image for v1.3.2 and
  v1.3.0; pod side not yet executed on a pod). `benchmarks/evaluation/artifact_check.py` in `release_check.sh`:
  a source-install run, an arm, a traced run or another image id FAILS the gate.
- **Validation suite:** `loadgen.py --tasks official-sample` (the 60 official requests under other orders and
  arrival processes, so the single-run references match by id), presets T1-T10 (`--list-scenarios`), `slo_eval.py`
  with reference sensitivity (x1.0 ... x0.5, joint and separate), `sustain.py`, `slo_matrix.py`,
  `docs/evaluation_protocol.md`.
- **Pod queues, dry-run in a sandbox with stubbed runs:** `q26_slo_s8.sh` (candidate image cold start + official
  sample, same-pod BF16 reference, returning books, no-reuse summaries, Poisson 0.2, v1.3.0 image as the control,
  arms S9 / step cap 0.5 s, own single run, burst; ESTIMATE ~100 min + ~25 min setup) and `q27_final_image.sh`
  (release-mode validation of the final image; ~50-60 min + setup).
- **Organizer inquiry:** complete text in the forensics record, section 9. NOT SENT (needs the user's approval).

## Open, needs the user

1. **RunPod balance.** The last creation attempt (13:40 KST) was refused with 402. A pod session is the only way to
   measure the candidate; the approved scope is ~3.2 h (~6.7 $). `q26` + `q27` need about 125 + 80 min including
   setup: about 13 min more than approved if both run in full.
2. **Organizer e-mail** (forensics section 9): send or not.
3. **12-11 tag:** only after the gate of forensics section 10 on the final image, `make release-check`, and the
   user's approval where a gate is open.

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

- `configs/production/submission.yaml` on this branch = the v1.3.2 candidate (promoted 2026-12-10 evening so that the
  image bakes it; v1.3.0: `configs/archive/v1.3.0_submission.yaml`). **The pushed image is still v1.3.0.**
- `hermes:v1.3.2-rc4` (sha256:0d2fcb8b..., 5fd1ff7) is the image the pod session validates. A later change of the
  config or the code means a new image and a new validation (`q27_final_image.sh`).
- `make release-check` cannot pass on this host (A100 gates BLOCKED). With a pod result it now also requires the
  result to be a release-mode run of the image itself (`artifact_check.py`). A new tag needs the gate of the
  forensics record (section 10) and the user's explicit approval where a gate is open.
- Tests: `pytest tests/unit tests/compliance` green (258 at f0a70f7).

## Known risks of the submitted image (reported)

1. No A100 40GB measurement; 80GB PCIe has more memory bandwidth (decode steps are bandwidth-bound).
2. EMB-SO active in the image, never measured on an A100 (above).
3. Which single-run reference the evaluator uses is not published: against a WARM reference the official sample is
   INVALID for every build measured so far (12-09 finding); against cold references VALID.
4. Internal gates not met (latency 8x, device memory with the pod's foreign blip); official thresholds met.
5. One held-out question is a model tie (ratio 0.2 when it flips); the official set's tie was correct in 22 of 22
   exact runs.

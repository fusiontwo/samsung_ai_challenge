# STATUS — 2026-12-10 23:00 KST (candidate image on an A100: first run 60 / 60; pod OFF; HERMES-X specification being applied)

The decision log is `AGENTS.md` ("Decisions so far"); this file is the short current picture. Every number names its
GPU. **No measurement exists on the evaluator's card (A100 40GB).**

## Where we are (23:00 KST)

| | |
|---|---|
| official result of v1.3.0 (12:27 KST) | FAILED on SLO: ~57% of the requests within the TTFT / TPOT limits, 0.0383 req/s (not recorded); 0 errors, accuracy PASS |
| cause of the 57% | **NOT DETERMINED.** Under the official reference definition (uncapped Baseline, every request alone and cold) the v1.3.0 source runs are 60 / 60 on the sample and on the burst. Open reading under test tonight: books that come back after other books (run `ilv-cand`, control `ilv-v130`) and load above capacity without reuse (`nr-cand`) |
| SLO reference | the organizers' Baseline, NO 24 GiB cap, every request alone and COLD (official Q&A, 2026-12-10). Warm = diagnostic only. `configs/baseline/ref_bf16_uncapped_cold.yaml`, measured on the same pod in every session |
| candidate | **v1.3.2** = v1.3.0 kernels and numerics + scheduling only: S7 / S8 margin parity, S10 robust decode reference, S11 overload order, **S12 reference anchor** (TPOT target = kappa x the measured reference line, kappa 3-6 => worst TPOT 6.0x the reference by construction; TTFT deadlines x 1.08) |
| candidate image | `hermes:v1.3.2-rc8` = sha256:261a738a..., built from 552e1bd, local only; `make validate-image` 9 / 9 PASS (dev GPU, DEV_CONFIG) |
| **first A100 run of the image itself** (RunPod A100 80GB PCIe, release mode, cold start, official client, 22:23-22:37 KST) | 60 / 60 requests, 0 errors, 0.1082 req/s (arrival-bound), start-up 232 s, 33 / 33 requested features active (EMB-SO and S12 included), own peak 22.77 GiB (23.16 with the pod's 0.41 GiB foreign blip). **PRELIMINARY** against the cold reference of another pod of the same SKU (12-10 early): TTFT 60 / 60, worst 3.90x; TPOT 60 / 60, worst 2.39x (v1.3.0: 4.4-4.6x); accuracy mean 1.003, min 0.941. The same-pod reference is being measured: that is the verdict |
| pod | **OFF.** ok3bf7vtynyjk2 (A100 80GB PCIe, secure cloud) ON 22:19:22 - terminated 22:47:41 KST at the user's request ("pod off, apply the HERMES-X specification first, then run again"); 0 pods verified. 28.3 min used of the approved 192 min (163.7 min left); hourly price not returned by the API (NOT MEASURED; ~1.0 $ at the 2.09 $/h of the earlier 80GB pod = ESTIMATE). Lost with it: the same-pod cold reference stopped at 25 of 60 requests (INCOMPLETE; TTFT only: image run 25 / 25 within 10x, worst 3.84x, all <= 5x; this pod's reference TTFT = 1.002-1.018x the other pod's) and every later block (returning books, overload, burst, MTP probe: NOT MEASURED) |
| speculative decoding (allowed by the Q&A) | **native MTP: an arm, not the candidate.** Dev GPU (functional only, EXP-075): 2.24-2.27 tokens per target forward, short answers unchanged, summaries differ (accuracy-gated). Costs: KV pool -36% on the dev GPU; MODEL for the A100: less than one 262,144-token request fits under the 24 GiB plan, so MTP needs a context limit below the model's (a longer request = HTTP 400) or ~0.85 GiB elsewhere. A wrong-token bug with 1 + k query rows was found and fixed (9a9bcde; **not in rc8**). A100: capacity probe in q26, arm runs with `hermes:v1.3.2-rc9` (2531145) in q28 if the pool allows |
| submitted today | v1.3.0 (11:24 KST): the 12-10 slot is used. Nothing else pushed. One question posted on the organizers' Q&A board at the user's request (leaderboard QPS) |

## What changed since the afternoon (all on `research/bubble-1210`, pushed to the git remote at 22:27 KST)

- **Reference definition applied everywhere** (queues, release check, gates wording, rules, compliance rows 3, 4,
  4b, 8, 12e, 22-24; forensics section 11). `benchmarks/analysis/ref_line.py` fits the reference TPOT line.
- **Controller:** S8 margin parity, S9 late binding (arm only), S10 robust decode reference + sprint guard, S11
  overload order (Moore-Hodgson), S12 reference anchor, `REF_ABS`, 1 + k budget tokens per decode row under
  speculation. Closed-loop simulator `benchmarks/sim/ctrl_sim.py` (MODEL) with the real controller in the loop.
- **The release artifact is what gets measured (defect D8):** image-overlay runs of the image's own layers, ENV,
  ENTRYPOINT and baked config on the pod; `artifact_check.py` in `release_check.sh`.
- **Feature check:** S7-S12 parameters must be echoed by the controller; LL-DCE that disabled itself = MISMATCH.
- **Pod queues:** `q26_slo_s8.sh` (session 1: release-deciding runs first, then returning books, overload, burst,
  MTP capacity probe), `q28_same_session.sh` (same session: release-mode repeats, v1.3.0 control on returning books,
  MTP arm), `q27_final_image.sh` (a later final image, if the candidate changes).
- **Organizer inquiry about the failure** (forensics section 9): questions 1-2 are answered by the Q&A; 3-6 open.
  NOT SENT (needs the user's approval).

## Open, needs the user

1. **The 12-11 tag.** Gate: forensics section 10 on the image that is pushed + `make release-check` + the user's
   approval wherever a gate is open. The evidence of this pod session decides whether rc8 goes out unchanged.
2. **MTP as a release** would mean a context limit below 262,144 tokens under the 24 GiB cap (212,992 in the arm):
   a longer request would be an HTTP 400. Not chosen without the user's decision; data from the arm first.
3. **Organizer e-mail** (forensics section 9): send or not.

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
- `hermes:v1.3.2-rc8` (sha256:261a738a..., 552e1bd) is the image the pod session validates. Later commits change no
  code path of a server without a speculator and not the production config (`git diff 552e1bd -- src configs/production`:
  only `pth_seg_patch.py`, speculative rows). The image that is pushed is the image that was measured: rc8 itself, or a
  new image with its own validation (`q27_final_image.sh`).
- `make release-check` cannot pass on this host (A100 gates BLOCKED). With a pod result it now also requires the
  result to be a release-mode run of the image itself (`artifact_check.py`). A new tag needs the gate of the
  forensics record (section 10) and the user's explicit approval where a gate is open.
- Tests: `make test` green (316 passed, 1 xfailed at 9a9bcde).

## Known risks of the submitted image (reported)

1. No A100 40GB measurement; 80GB PCIe has more memory bandwidth (decode steps are bandwidth-bound).
2. EMB-SO active in the image, never measured on an A100 (above).
3. Which single-run reference the evaluator uses is not published: against a WARM reference the official sample is
   INVALID for every build measured so far (12-09 finding); against cold references VALID.
4. Internal gates not met (latency 8x, device memory with the pod's foreign blip); official thresholds met.
5. One held-out question is a model tie (ratio 0.2 when it flips); the official set's tie was correct in 22 of 22
   exact runs.

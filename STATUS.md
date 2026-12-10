# STATUS — 2026-12-11 05:15 KST (rc11 release-checked as far as the dev host allows; MTP-W image ready for an A100; pod OFF)

The decision log is `AGENTS.md`; this file is the short current picture. **No measurement exists on the evaluator's card
(A100 40GB PCIe); every A100 number below is from a RunPod A100 80GB PCIe.**

| | |
|---|---|
| official result of v1.3.0 (12-10 12:27 KST) | FAILED on SLO: ~57% of the requests within the limits, 0.0383 req/s (not recorded). Cause **NOT DETERMINED** (hidden workload, no per-request data) |
| submission candidate | `hermes:v1.3.2-rc11` = sha256:724b3ee4..., commit 70aff86 (branch `stable/v1.3.2-rc11`), local only, **not pushed** |
| rc11 on the A100 | 7 runs, 5 workloads: joint SLO 100% in each, 0 errors, accuracy mean >= 0.995, min >= 0.824, peak <= 22.86 GiB; burst 0.2537 req/s, official sample 0.1082 (bound by its arrivals) |
| open internal gate | worst ratio <= 7x: missed on 2 of 3 sample runs (7.75x, 7.25x: 4-6 token answers), returning books 8.00x, burst 8.32x, no reuse 7.76x. The official limit is 10x |
| rc11 against v1.3.0 | throughput equal at equal output length (MODEL 0.252 / 0.251); the gain is SLO margin under overload |
| known risk | MODEL: sustained traffic without reuse above capacity (0.07 req/s) = 63 / 90 / 93% within the SLO for v1.3.0 / rc11 / rc11 + MTP. No build reaches 100% there |
| release check of rc11 | from 70aff86: tests, git, label, validate-image PASS; A100 gates: official VALID 3/3, internal 7x VALID 1/3 -> **NOT cleanly passed** (`artifacts/release_check/20261211-044601-rc11/`, 14 questions in `docs/research/hx_1211/presubmission_rc11.md`) |
| research | native MTP on the A100: 57/60, +2-3%. **MTP-W** (draft head on the end of the prompt, draft layer only on the last 2,176 prompt tokens, 0 kernel compiles while serving): image `hermes:v1.3.4-mtpw2` sha256:9fbe7e57... (44c30e3), validate-image 9/9 PASS, pod bundle ready (`q40_mtpw.sh`); dev GPU 18/19 answers equal, the other a model tie (EXP-087). A100 **NOT MEASURED**, RULE_UNCERTAIN (compliance row 4c) |
| pod | OFF, 0 pods (API 03:52 KST). Used of the approved 192 min: 28.3 + ~157 |
| GitHub | `research/hx-mtpw-1211`, `research/bubble-1210`, `stable/v1.3.2-rc11` pushed 04:58 KST (no image tag) |
| official slot | 12-11 free. A tag needs the user's explicit approval |

Details: `docs/research/hx_1211/root_cause.md`, `experiments/EXPERIMENTS.md` (pod session 2, EXP-080, 083-087).

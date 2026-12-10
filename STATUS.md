# STATUS — 2026-12-11 04:02 KST (rc11 measured on an A100 and within the SLO on five workloads; pod OFF; MTP-W in development)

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
| research | native MTP on the A100: 57/60, +2-3%. Reason found; **MTP-W** (draft head on the end of the prompt) on `research/hx-mtpw-1211`; A100 **NOT MEASURED**, RULE_UNCERTAIN (compliance row 4c) |
| pod | OFF, 0 pods (API 03:52 KST). Used of the approved 192 min: 28.3 + ~157 |
| official slot | 12-11 free. A tag needs the user's explicit approval |

Details: `docs/research/hx_1211/root_cause.md`, `experiments/EXPERIMENTS.md` (pod session 2, EXP-080, 083-085).

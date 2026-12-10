# A100 gates of the v1.3.0 candidate (recorded next to the dev-host release check of hermes:v1.3.0)

The dev-host check (`summary.txt`) cannot run the performance gates (RTX 5080, DEV_CONFIG): tests, git state, image
label and validate-image PASS, gates BLOCKED. The gates below were MEASURED on a RunPod **NVIDIA A100 80GB PCIe** pod
(not the evaluator's 40GB card; process mode, 24 GiB cap by the memory plan) from source commits 10ff2ec / f88bd03,
whose `src/` and `docker/` are identical to the image's commit cb7169f. `official-v130-cold` ran
`configs/candidates/release_v130.yaml` (resolved config identical to `configs/production/submission.yaml`) from empty
Triton / vLLM / inductor caches. Peak = device / own (the pod host adds 0.414 GiB for ~1.5 s every 15 minutes).

| run | gate | verdict | failed checks | QPS | mean / min accuracy ratio | SLO violations | worst TTFT x / TPOT x | peak GiB (device / own) |
|---|---|---|---|---:|---|---:|---|---|
| official-v130-cold | official thresholds, SXM4 cold reference (12-08) | **INVALID** | slo | 0.1082 | 1.0027 / 0.9505 | 1 | 4.337 / 14.75 | 23.156 / 22.769 |
| official-v130-cold | official thresholds, same-pod cold reference | **VALID** | - | 0.1082 | 1.0027 / 0.9505 | 0 | 3.732 / 4.429 | 23.156 / 22.769 |
| official-v130-cold | internal thresholds, SXM4 cold reference | **INVALID** | slo,memory | 0.1082 | 1.0027 / 0.9505 | 1 | 4.337 / 14.75 | 23.156 / 22.769 |
| official-v130-cold | internal thresholds, same-pod cold reference | **INVALID** | memory | 0.1082 | 1.0027 / 0.9505 | 0 | 3.732 / 4.429 | 23.156 / 22.769 |
| official-v130-cold | official thresholds, SXM4 WARM reference (for the record) | **INVALID** | slo | 0.1082 | 1.0009 / 0.9264 | 14 | 38.929 / 20.667 | 23.156 / 22.769 |
| official-exact | official thresholds, SXM4 cold reference (12-08) | **VALID** | - | 0.1082 | 1.0041 / 0.9537 | 0 | 3.876 / 9.778 | 23.16 / 22.771 |
| official-exact | official thresholds, same-pod cold reference | **VALID** | - | 0.1082 | 1.0041 / 0.9537 | 0 | 3.335 / 4.571 | 23.16 / 22.771 |
| official-exact | internal thresholds, SXM4 cold reference | **INVALID** | slo,memory | 0.1082 | 1.0041 / 0.9537 | 1 | 3.876 / 9.778 | 23.16 / 22.771 |
| official-exact | internal thresholds, same-pod cold reference | **INVALID** | memory | 0.1082 | 1.0041 / 0.9537 | 0 | 3.335 / 4.571 | 23.16 / 22.771 |
| official-exact | official thresholds, SXM4 WARM reference (for the record) | **INVALID** | slo | 0.1082 | 1.0022 / 0.9464 | 13 | 30.607 / 19.75 | 23.16 / 22.771 |
| w03-x5-1 | W03 burst, official thresholds, SXM4 references | **VALID** | - | 0.2499 | 1.0012 / 0.8715 | 0 | 9.569 / 6.0 | 22.768 / 22.768 |
| w03-x5-1 | W03 burst, official thresholds, same-pod reference | **VALID** | - | 0.2499 | 1.0012 / 0.8715 | 0 | 8.311 / 6.0 | 22.768 / 22.768 |
| w03-exact-r2 | W03 burst, official thresholds, SXM4 references | **VALID** | - | 0.2529 | 1.0012 / 0.8994 | 0 | 9.699 / 6.0 | 22.766 / 22.766 |
| w03-exact-r2 | W03 burst, official thresholds, same-pod reference | **VALID** | - | 0.2529 | 1.0012 / 0.8994 | 0 | 8.423 / 6.0 | 22.766 / 22.766 |
| w03-exact-r3 | W03 burst, official thresholds, SXM4 references | **VALID** | - | 0.2482 | 1.0026 / 0.9342 | 0 | 9.623 / 5.25 | 23.179 / 22.799 |
| w03-exact-r3 | W03 burst, official thresholds, same-pod reference | **VALID** | - | 0.2482 | 1.0026 / 0.9342 | 0 | 8.358 / 5.25 | 23.179 / 22.799 |

Not passed cleanly, to be decided by the user (same classes of exception as accepted for v1.2.2 on 2026-12-09):
- official sample, SXM4 reference: 1 of 2 runs INVALID on one TPOT ratio of a 5-token answer (14.75x; the BF16
  reference of this pod against the SXM4 reference is itself at 14.31x on that metric); same-pod reference: VALID twice.
- internal thresholds: memory on the device number (23.16 > 23.0 with the foreign blip; own 22.77), TPOT > 8x against
  the SXM4 reference.
- held-out burst: min accuracy ratio 0.2 on en_sum_next/1/0, a tie of the model (first-token logits of A and D equal,
  EXP-062); same in v1.2.1 / v1.2.2.
- no measurement on a real A100 40GB PCIe.

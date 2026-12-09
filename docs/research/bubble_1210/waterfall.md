| run | config | makespan s | saved vs base s | raw QPS | valid QPS (same-pod ref, strict gate) | valid QPS (same-pod ref, own memory) | verdict SXM4 ref / same-pod ref | mean acc | worst acc | SLO viol (SXM4 / same-pod) | worst TTFT x (SXM4 / same-pod) | worst TPOT x (same-pod) | peak GiB (device / own) | recomputed tok |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|---|---:|
| w03-v122-l1 | submission | 286.5 | +0.0 | 0.2094 | - | - | INVALID / INVALID | 1.0027 | 0.9409 | 10 / 4 | 18.653 / 16.049 | 5.5 | 23.764 / 23.764 | 171058 |
| w03-v122-next-1 | exp_v122_next | 237.1 | +49.5 | 0.2531 | 0.2531 | 0.2531 | INVALID / VALID | 1.0013 | 0.7890 | 4 / 0 | 11.08 / 9.606 | 7.092 | 23.859 / 23.859 | 2240 |
| w03-next-nooc-1 | exp_v122_next_nooc | 242.2 | +44.3 | 0.2477 | 0.2477 | 0.2477 | INVALID / VALID | 1.0003 | 0.8525 | 6 / 0 | 10.235 / 8.889 | 6.557 | 23.857 / 23.857 | 67456 |
| w03-next-i18-1 | exp_v122_next_i18 | 249.1 | +37.5 | 0.2409 | - | - | INVALID / INVALID | 0.9993 | 0.8815 | 8 / 1 | 10.178 / 8.863 | 12.047 | 24.191 / 23.808 | 1152 |
| w03-next-i18-sib-1 | exp_v122_next_i18_sib | 246.2 | +40.3 | 0.2437 | 0.2437 | 0.2437 | INVALID / VALID | 0.9999 | 0.8590 | 7 / 0 | 10.07 / 8.746 | 4.993 | 23.799 / 23.799 | 0 |
| w03-next-i18-sib-pin-1 | exp_v122_next_i18_sib_pin | 239.0 | +47.5 | 0.2510 | - | 0.2510 | INVALID / INVALID (memory: foreign blip) | 1.0020 | 0.9415 | 0 / 0 | 9.833 / 8.54 | 5.25 | 24.115 / 23.799 | 0 |
| w03-next-i18-sib-pin-c4096-1 | exp_v122_next_i18_sib_pin_c4096 | 251.6 | +35.0 | 0.2385 | 0.2385 | 0.2385 | INVALID / VALID | 1.0031 | 0.9362 | 7 / 0 | 10.226 / 8.905 | 5.5 | 23.768 / 23.768 | 0 |
| w03-k3-next-i18-sib-1 | exp_v124_k3_next_i18_sib | 252.3 | +34.2 | 0.2378 | - | 0.2378 | INVALID / INVALID (memory: foreign blip) | 1.0005 | 0.9293 | 7 / 0 | 10.31 / 8.954 | 7.092 | 24.076 / 23.803 | 0 |
| w03-k3-next-i18-sib-pin-1 | exp_v124_k3_next_i18_sib_pin | 280.4 | +6.2 | 0.2140 | - | - | INVALID / INVALID | 1.0019 | 0.9043 | 20 / 6 | 11.99 / 10.413 | 8.535 | 23.824 / 23.824 | 0 |
| w03-k3-keep32-next-i18-sib-pin-1 | exp_v124_k3_keep32_next_i18_sib_pin | 276.2 | +10.3 | 0.2172 | 0.2172 | 0.2172 | INVALID / VALID | 0.9984 | 0.8107 | 7 / 0 | 11.018 / 9.569 | 9.331 | 23.705 / 23.705 | 0 |
| w03-v124-k3-1 | v124_k3 | 245.0 | +41.5 | 0.2449 | - | - | INVALID / INVALID | 0.9821 | 0.0909 | 7 / 0 | 10.137 / 8.813 | 8.667 | 23.744 / 23.744 | 0 |
| w03-x1-1 | exp_v130_exact | 259.2 | +27.4 | 0.2315 | 0.2315 | 0.2315 | INVALID / VALID | 1.0012 | 0.9490 | 6 / 0 | 10.158 / 8.822 | 5.887 | 23.701 / 23.701 | 0 |
| w03-x3-1 | exp_v130_exact_bank | 236.3 | +50.2 | 0.2539 | - | 0.2539 | INVALID / INVALID (memory: foreign blip) | 1.0028 | 0.9144 | 0 / 0 | 9.402 / 8.184 | 5.75 | 24.191 / 23.798 | 0 |
| w03-x5-1 | exp_v130_rc_bank | 240.1 | +46.4 | 0.2499 | 0.2499 | 0.2499 | VALID / VALID | 1.0012 | 0.8715 | 0 / 0 | 9.569 / 8.311 | 6.0 | 22.768 / 22.768 | 0 |
| w03-k3-x3-1 | exp_v131_k3_bank | 221.9 | +64.6 | 0.2704 | - | 0.2704 | INVALID / INVALID (memory: foreign blip) | 1.0027 | 0.9474 | 0 / 0 | 8.919 / 7.746 | 5.5 | 24.232 / 23.851 | 0 |
| w03-x1-stepprof | exp_v130_exact.yaml | - | - | - | - | run OK: requests=60 lines=60 errors=0 qps=0.246 | - | - | - | - | - | - | - |
| w03-k3-x5-1 | exp_v131_k3_rc_bank | 225.3 | +61.2 | 0.2663 | 0.2663 | 0.2663 | VALID / VALID | 1.0022 | 0.9051 | 0 / 0 | 9.247 / 8.031 | 5.5 | 22.846 / 22.846 | 0 |
| w03-exact-r2 | exp_v130_rc_bank | 237.2 | +49.3 | 0.2529 | 0.2529 | 0.2529 | VALID / VALID | 1.0012 | 0.8994 | 0 / 0 | 9.699 / 8.423 | 6.0 | 22.766 / 22.766 | 0 |
| w03-exact-r3 | exp_v130_rc_bank | 241.7 | +44.8 | 0.2482 | 0.2482 | 0.2482 | VALID / VALID | 1.0026 | 0.9342 | 0 / 0 | 9.623 / 8.358 | 5.25 | 23.179 / 22.799 | 0 |

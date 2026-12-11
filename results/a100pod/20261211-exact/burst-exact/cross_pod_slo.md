| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| exact2 | A100 80GB PCIe | T2 Burst 60 | Cross-pod A100 80GB PCIe proxy | 0.2451 | 0.0000 | 54/60 | 60/60 | 90% | 13.90x | 3.44x | mean 1.003 min 0.912 PASS | 22.84 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| Cross-pod A100 80GB PCIe proxy | 13.90x | 3.44x | 54/60 | CAPACITY |
| Cross-pod A100 80GB PCIe proxy 0.8x | 17.38x | 4.31x | 54/60 | CAPACITY |
| Cross-pod A100 80GB PCIe proxy 0.7x | 19.86x | 4.92x | 48/60 | CAPACITY |
| Cross-pod A100 80GB PCIe proxy 0.6x | 23.17x | 5.74x | 30/60 | CAPACITY |

### Cross-pod A100 80GB PCIe proxy
reference: results/a100pod/20261211-mtpw/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 1.4, TPOT m >= 0.35 | internal: <= 7x FAIL (48/60 (80%)), <= 6x FAIL (30/60 (50%)), <= 5x FAIL (12/60 (20%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 54/60 (90%), with their TPOT not checked 54/60 (90%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 54/60 (90%) | 54/60 (90%) |
| 0.9 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 54/60 (90%) | 54/60 (90%) |
| 0.8 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 54/60 (90%) | 54/60 (90%) |
| 0.7 | 48/60 (80%) | 60/60 (100%) | 48/60 (80%) | 48/60 (80%) | 54/60 (90%) | 48/60 (80%) |
| 0.6 | 30/60 (50%) | 60/60 (100%) | 30/60 (50%) | 30/60 (50%) | 54/60 (90%) | 30/60 (50%) |
| 0.5 | 12/60 (20%) | 60/60 (100%) | 12/60 (20%) | 12/60 (20%) | 54/60 (90%) | 12/60 (20%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 13.90x | 13.90x | 1 | 3.14x | 3.14x | 0 |
| en_sum_next | 30 | 13.86x | 13.85x | 3 | 1.12x | 1.04x | 0 |
| en_sum_blank | 20 | 13.86x | 13.84x | 2 | 3.44x | 2.38x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/147/0 | en_sum | 120648 | 661 | 234.67 s | 16.88 s | 13.90x |
| TTFT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 234.65 s | 16.93 s | 13.86x |
| TTFT | en_sum_next/147/1 | en_sum_next | 120870 | 15 | 235.00 s | 16.95 s | 13.86x |
| TTFT | en_sum_next/147/2 | en_sum_next | 120843 | 38 | 235.00 s | 16.97 s | 13.85x |
| TTFT | en_sum_blank/147/0 | en_sum_blank | 120720 | 5 | 234.66 s | 16.95 s | 13.84x |
| TPOT | en_sum_blank/14/1 | en_sum_blank | 208571 | 5 | 3.10 ms | 0.90 ms | 3.44x |
| TPOT | en_sum/134/0 | en_sum | 71051 | 803 | 41.80 ms | 13.30 ms | 3.14x |
| TPOT | en_sum/86/0 | en_sum | 117536 | 766 | 41.10 ms | 14.20 ms | 2.89x |
| TPOT | en_sum/32/0 | en_sum | 73727 | 880 | 37.60 ms | 13.30 ms | 2.83x |
| TPOT | en_sum/39/0 | en_sum | 76139 | 808 | 34.80 ms | 13.40 ms | 2.60x |

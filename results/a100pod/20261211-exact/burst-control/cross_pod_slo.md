| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| rc11 | A100 80GB PCIe | T2 Burst 60 | Cross-pod A100 80GB PCIe proxy | 0.2589 | 0.2589 | 60/60 | 60/60 | 100% | 8.25x | 3.48x | mean 1.000 min 0.864 PASS | 22.79 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| Cross-pod A100 80GB PCIe proxy | 8.25x | 3.48x | 60/60 | PASS |
| Cross-pod A100 80GB PCIe proxy 0.8x | 10.31x | 4.34x | 54/60 | CAPACITY |
| Cross-pod A100 80GB PCIe proxy 0.7x | 11.78x | 4.96x | 48/60 | CAPACITY |
| Cross-pod A100 80GB PCIe proxy 0.6x | 13.75x | 5.79x | 36/60 | CAPACITY |

### Cross-pod A100 80GB PCIe proxy
reference: results/a100pod/20261211-mtpw/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.83, TPOT m >= 0.35 | internal: <= 7x FAIL (48/60 (80%)), <= 6x FAIL (36/60 (60%)), <= 5x FAIL (12/60 (20%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) |
| 0.7 | 48/60 (80%) | 60/60 (100%) | 48/60 (80%) | 48/60 (80%) | 60/60 (100%) | 48/60 (80%) |
| 0.6 | 36/60 (60%) | 60/60 (100%) | 36/60 (60%) | 36/60 (60%) | 60/60 (100%) | 36/60 (60%) |
| 0.5 | 12/60 (20%) | 60/60 (100%) | 12/60 (20%) | 12/60 (20%) | 60/60 (100%) | 12/60 (20%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 8.25x | 8.25x | 0 | 3.48x | 3.48x | 0 |
| en_sum_next | 30 | 8.23x | 8.22x | 0 | 1.21x | 1.09x | 0 |
| en_sum_blank | 20 | 8.22x | 8.21x | 0 | 3.00x | 2.00x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/147/0 | en_sum | 120648 | 597 | 139.22 s | 16.88 s | 8.25x |
| TTFT | en_sum_next/147/1 | en_sum_next | 120870 | 15 | 139.49 s | 16.95 s | 8.23x |
| TTFT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 139.21 s | 16.93 s | 8.22x |
| TTFT | en_sum_next/147/2 | en_sum_next | 120843 | 38 | 139.49 s | 16.97 s | 8.22x |
| TTFT | en_sum_blank/147/0 | en_sum_blank | 120720 | 5 | 139.21 s | 16.95 s | 8.21x |
| TPOT | en_sum/147/0 | en_sum | 120648 | 597 | 49.70 ms | 14.30 ms | 3.48x |
| TPOT | en_sum/39/0 | en_sum | 76139 | 789 | 45.60 ms | 13.40 ms | 3.40x |
| TPOT | en_sum/32/0 | en_sum | 73727 | 864 | 43.00 ms | 13.30 ms | 3.23x |
| TPOT | en_sum_blank/5/0 | en_sum_blank | 144504 | 4 | 1.80 ms | 0.60 ms | 3.00x |
| TPOT | en_sum/134/0 | en_sum | 71051 | 914 | 39.20 ms | 13.30 ms | 2.95x |

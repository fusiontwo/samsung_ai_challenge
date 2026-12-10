| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T8 overload: 22 cold requests | R1 BF16 cold uncapped (sequential) | 0.0504 | 0.0504 | 22/22 | 22/22 | 100% | 7.75x | 6.00x | mean 0.995 min 0.824 PASS | 22.86 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (sequential) | 7.75x | 6.00x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.8x | 9.69x | 7.50x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.7x | 11.08x | 8.57x | 16/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.6x | 12.93x | 10.00x | 15/22 | CAPACITY |

### R1 BF16 cold uncapped (sequential)
reference: results/a100pod/20261211-s2/nr-ref
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.78, TPOT m >= 0.6 | internal: <= 7x FAIL (16/22 (73%)), <= 6x FAIL (15/22 (68%)), <= 5x FAIL (12/22 (55%))
tiny answers (<= 6 output tokens): 7 requests, 0 TPOT violations; joint 22/22 (100%), with their TPOT not checked 22/22 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) |
| 0.9 | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) |
| 0.8 | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) |
| 0.7 | 16/22 (73%) | 22/22 (100%) | 16/22 (73%) | 16/22 (73%) | 22/22 (100%) | 16/22 (73%) |
| 0.6 | 15/22 (68%) | 22/22 (100%) | 15/22 (68%) | 15/22 (68%) | 22/22 (100%) | 15/22 (68%) |
| 0.5 | 14/22 (64%) | 20/22 (91%) | 12/22 (55%) | 14/22 (64%) | 20/22 (91%) | 13/22 (59%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 8 | 7.70x | 7.70x | 0 | 5.68x | 5.68x | 0 |
| en_sum_next | 7 | 7.75x | 7.75x | 0 | 1.04x | 1.04x | 0 |
| en_sum_blank | 7 | 7.68x | 7.68x | 0 | 6.00x | 6.00x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum_next/43/0 | en_sum_next | 180141 | 29 | 236.29 s | 30.47 s | 7.75x |
| TTFT | en_sum/112/0 | en_sum | 116145 | 863 | 123.28 s | 16.00 s | 7.70x |
| TTFT | en_sum_next/14/0 | en_sum_next | 208696 | 22 | 294.24 s | 38.24 s | 7.69x |
| TTFT | en_sum_blank/52/0 | en_sum_blank | 201058 | 5 | 277.42 s | 36.12 s | 7.68x |
| TTFT | en_sum/28/0 | en_sum | 185021 | 638 | 241.57 s | 31.82 s | 7.59x |
| TPOT | en_sum_blank/22/0 | en_sum_blank | 93413 | 4 | 3.60 ms | 0.60 ms | 6.00x |
| TPOT | en_sum/39/0 | en_sum | 76139 | 844 | 76.10 ms | 13.40 ms | 5.68x |
| TPOT | en_sum/82/0 | en_sum | 86248 | 672 | 57.50 ms | 13.60 ms | 4.23x |
| TPOT | en_sum_blank/32/0 | en_sum_blank | 73791 | 5 | 9.60 ms | 2.90 ms | 3.31x |
| TPOT | en_sum/86/0 | en_sum | 117536 | 780 | 39.10 ms | 14.20 ms | 2.75x |

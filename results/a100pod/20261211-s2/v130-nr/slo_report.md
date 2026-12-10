| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.0-exact | NVIDIA A100 80GB PCIe | T8 overload: 22 cold requests | R1 BF16 cold uncapped (sequential) | 0.0505 | 0.0505 | 22/22 | 22/22 | 100% | 7.65x | 9.83x | mean 1.008 min 0.880 PASS | 22.89 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (sequential) | 7.65x | 9.83x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.8x | 9.56x | 12.29x | 21/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.7x | 10.93x | 14.05x | 14/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.6x | 12.75x | 16.39x | 14/22 | CAPACITY |

Second reading: TPOT of tiny answers (<= 6 output tokens) not checked (the reference TPOT of such an answer is not reproducible; they stay in the table above)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (sequential) | 7.65x | 7.18x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.8x | 9.56x | 8.97x | 22/22 | PASS |
| R1 BF16 cold uncapped (sequential) 0.7x | 10.93x | 10.26x | 15/22 | CAPACITY |
| R1 BF16 cold uncapped (sequential) 0.6x | 12.75x | 11.96x | 15/22 | CAPACITY |

### R1 BF16 cold uncapped (sequential)
reference: results/a100pod/20261211-s2/nr-ref
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.77, TPOT m >= 0.99 | internal: <= 7x FAIL (14/22 (64%)), <= 6x FAIL (14/22 (64%)), <= 5x FAIL (13/22 (59%))
tiny answers (<= 6 output tokens): 7 requests, 0 TPOT violations; joint 22/22 (100%), with their TPOT not checked 22/22 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) | 22/22 (100%) |
| 0.9 | 22/22 (100%) | 21/22 (95%) | 21/22 (95%) | 22/22 (100%) | 21/22 (95%) | 22/22 (100%) |
| 0.8 | 22/22 (100%) | 21/22 (95%) | 21/22 (95%) | 22/22 (100%) | 21/22 (95%) | 22/22 (100%) |
| 0.7 | 16/22 (73%) | 20/22 (91%) | 14/22 (64%) | 16/22 (73%) | 20/22 (91%) | 15/22 (68%) |
| 0.6 | 16/22 (73%) | 20/22 (91%) | 14/22 (64%) | 16/22 (73%) | 20/22 (91%) | 15/22 (68%) |
| 0.5 | 15/22 (68%) | 20/22 (91%) | 13/22 (59%) | 15/22 (68%) | 20/22 (91%) | 14/22 (64%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 8 | 7.54x | 7.54x | 0 | 7.18x | 7.18x | 0 |
| en_sum_next | 7 | 7.65x | 7.65x | 0 | 1.05x | 1.05x | 0 |
| en_sum_blank | 7 | 7.63x | 7.63x | 0 | 9.83x | 9.83x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum_next/14/0 | en_sum_next | 208696 | 22 | 292.51 s | 38.24 s | 7.65x |
| TTFT | en_sum_blank/52/0 | en_sum_blank | 201058 | 5 | 275.75 s | 36.12 s | 7.63x |
| TTFT | en_sum/28/0 | en_sum | 185021 | 651 | 239.98 s | 31.82 s | 7.54x |
| TTFT | en_sum_next/43/0 | en_sum_next | 180141 | 29 | 229.68 s | 30.47 s | 7.54x |
| TTFT | en_sum/112/0 | en_sum | 116145 | 1200 | 116.72 s | 16.00 s | 7.29x |
| TPOT | en_sum_blank/22/0 | en_sum_blank | 93413 | 4 | 5.90 ms | 0.60 ms | 9.83x |
| TPOT | en_sum/39/0 | en_sum | 76139 | 848 | 96.20 ms | 13.40 ms | 7.18x |
| TPOT | en_sum/82/0 | en_sum | 86248 | 746 | 55.30 ms | 13.60 ms | 4.07x |
| TPOT | en_sum_blank/32/0 | en_sum_blank | 73791 | 5 | 10.00 ms | 2.90 ms | 3.45x |
| TPOT | en_sum/86/0 | en_sum | 117536 | 886 | 48.40 ms | 14.20 ms | 3.41x |

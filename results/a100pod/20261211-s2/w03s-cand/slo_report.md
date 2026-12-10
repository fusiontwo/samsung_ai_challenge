| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T2 burst of the 60 sample requests | R1 BF16 cold uncapped (official definition) | 0.2537 | 0.2537 | 60/60 | 60/60 | 100% | 8.32x | 7.75x | mean 1.001 min 0.941 PASS | 22.75 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.32x | 7.75x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.40x | 9.69x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 11.88x | 11.07x | 41/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 13.86x | 12.92x | 35/60 | CAPACITY |

Second reading: TPOT of tiny answers (<= 6 output tokens) not checked (the reference TPOT of such an answer is not reproducible; they stay in the table above)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.32x | 3.22x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.40x | 4.02x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 11.88x | 4.59x | 42/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 13.86x | 5.36x | 36/60 | CAPACITY |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-s2/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.84, TPOT m >= 0.78 | internal: <= 7x FAIL (41/60 (68%)), <= 6x FAIL (35/60 (58%)), <= 5x FAIL (12/60 (20%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) |
| 0.7 | 42/60 (70%) | 59/60 (98%) | 41/60 (68%) | 42/60 (70%) | 59/60 (98%) | 42/60 (70%) |
| 0.6 | 36/60 (60%) | 59/60 (98%) | 35/60 (58%) | 36/60 (60%) | 59/60 (98%) | 36/60 (60%) |
| 0.5 | 12/60 (20%) | 59/60 (98%) | 12/60 (20%) | 12/60 (20%) | 59/60 (98%) | 12/60 (20%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 8.32x | 8.32x | 0 | 3.22x | 3.22x | 0 |
| en_sum_next | 30 | 8.28x | 8.28x | 0 | 1.01x | 0.97x | 0 |
| en_sum_blank | 20 | 8.30x | 8.29x | 0 | 7.75x | 4.00x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/147/0 | en_sum | 120648 | 669 | 140.13 s | 16.85 s | 8.32x |
| TTFT | en_sum_blank/147/0 | en_sum_blank | 120720 | 5 | 140.12 s | 16.88 s | 8.30x |
| TTFT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 140.12 s | 16.90 s | 8.29x |
| TTFT | en_sum_next/147/2 | en_sum_next | 120843 | 38 | 140.41 s | 16.95 s | 8.28x |
| TTFT | en_sum_next/147/1 | en_sum_next | 120870 | 15 | 140.41 s | 16.95 s | 8.28x |
| TPOT | en_sum_blank/14/1 | en_sum_blank | 208571 | 5 | 3.10 ms | 0.40 ms | 7.75x |
| TPOT | en_sum_blank/43/0 | en_sum_blank | 179950 | 5 | 2.40 ms | 0.60 ms | 4.00x |
| TPOT | en_sum_blank/43/1 | en_sum_blank | 179944 | 4 | 2.50 ms | 0.70 ms | 3.57x |
| TPOT | en_sum/147/0 | en_sum | 120648 | 669 | 46.00 ms | 14.30 ms | 3.22x |
| TPOT | en_sum/39/0 | en_sum | 76139 | 856 | 43.00 ms | 13.40 ms | 3.21x |

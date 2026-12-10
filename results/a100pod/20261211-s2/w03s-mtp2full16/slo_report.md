| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| exp-v133-mtp2full16 | NVIDIA A100 80GB PCIe | T2 burst of the 60 sample requests (mtp2full16) | R1 BF16 cold uncapped (official definition) | 0.2577 | 0.0000 | 60/60 | 57/60 | 95% | 8.45x | 386.86x | mean 1.003 min 0.992 PASS | 23.77 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.45x | 386.86x | 57/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.56x | 483.57x | 52/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 12.07x | 552.65x | 46/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 14.08x | 644.76x | 28/60 | CAPACITY |

Second reading: TPOT of tiny answers (<= 6 output tokens) not checked (the reference TPOT of such an answer is not reproducible; they stay in the table above)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.45x | 3.48x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.56x | 4.36x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 12.07x | 4.98x | 48/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 14.08x | 5.81x | 30/60 | CAPACITY |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-s2/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.85, TPOT m >= 38.69 | internal: <= 7x FAIL (46/60 (77%)), <= 6x FAIL (28/60 (47%)), <= 5x FAIL (10/60 (17%))
tiny answers (<= 6 output tokens): 20 requests, 3 TPOT violations; joint 57/60 (95%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 57/60 (95%) | 57/60 (95%) | 57/60 (95%) | 57/60 (95%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 57/60 (95%) | 57/60 (95%) | 57/60 (95%) | 57/60 (95%) | 60/60 (100%) |
| 0.8 | 54/60 (90%) | 57/60 (95%) | 52/60 (87%) | 52/60 (87%) | 57/60 (95%) | 54/60 (90%) |
| 0.7 | 48/60 (80%) | 57/60 (95%) | 46/60 (77%) | 46/60 (77%) | 57/60 (95%) | 48/60 (80%) |
| 0.6 | 30/60 (50%) | 57/60 (95%) | 28/60 (47%) | 28/60 (47%) | 57/60 (95%) | 30/60 (50%) |
| 0.5 | 12/60 (20%) | 56/60 (93%) | 10/60 (17%) | 10/60 (17%) | 56/60 (93%) | 12/60 (20%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 8.45x | 8.45x | 0 | 2.96x | 2.96x | 0 |
| en_sum_next | 30 | 8.42x | 8.42x | 0 | 3.48x | 3.31x | 0 |
| en_sum_blank | 20 | 8.43x | 8.42x | 0 | 386.86x | 38.79x | 3 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/147/0 | en_sum | 120648 | 904 | 142.32 s | 16.85 s | 8.45x |
| TTFT | en_sum_blank/147/0 | en_sum_blank | 120720 | 5 | 142.31 s | 16.88 s | 8.43x |
| TTFT | en_sum_next/147/2 | en_sum_next | 120843 | 38 | 142.74 s | 16.95 s | 8.42x |
| TTFT | en_sum_next/147/1 | en_sum_next | 120870 | 15 | 142.74 s | 16.95 s | 8.42x |
| TTFT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 142.30 s | 16.90 s | 8.42x |
| TPOT | en_sum_blank/5/0 | en_sum_blank | 144504 | 4 | 270.80 ms | 0.70 ms | 386.86x |
| TPOT | en_sum_blank/5/1 | en_sum_blank | 144504 | 6 | 162.90 ms | 4.20 ms | 38.79x |
| TPOT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 9.00 ms | 0.70 ms | 12.86x |
| TPOT | en_sum_blank/14/1 | en_sum_blank | 208571 | 5 | 2.20 ms | 0.40 ms | 5.50x |
| TPOT | en_sum_next/5/1 | en_sum_next | 144630 | 22 | 44.60 ms | 12.80 ms | 3.48x |

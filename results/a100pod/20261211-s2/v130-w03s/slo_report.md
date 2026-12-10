| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.0-exact | NVIDIA A100 80GB PCIe | T2 burst of the 60 sample requests (v1.3.0) | R1 BF16 cold uncapped (official definition) | 0.2404 | 0.2404 | 60/60 | 60/60 | 100% | 8.71x | 5.75x | mean 1.002 min 0.815 PASS | 22.88 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.71x | 5.75x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.89x | 7.19x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 12.44x | 8.21x | 42/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 14.52x | 9.58x | 23/60 | CAPACITY |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-s2/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.88, TPOT m >= 0.58 | internal: <= 7x FAIL (42/60 (70%)), <= 6x FAIL (23/60 (38%)), <= 5x FAIL (12/60 (20%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) |
| 0.7 | 42/60 (70%) | 60/60 (100%) | 42/60 (70%) | 42/60 (70%) | 60/60 (100%) | 42/60 (70%) |
| 0.6 | 23/60 (38%) | 60/60 (100%) | 23/60 (38%) | 23/60 (38%) | 60/60 (100%) | 23/60 (38%) |
| 0.5 | 12/60 (20%) | 59/60 (98%) | 12/60 (20%) | 12/60 (20%) | 59/60 (98%) | 12/60 (20%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 8.71x | 8.71x | 0 | 3.67x | 3.67x | 0 |
| en_sum_next | 30 | 8.67x | 8.67x | 0 | 1.02x | 1.01x | 0 |
| en_sum_blank | 20 | 8.69x | 8.68x | 0 | 5.75x | 3.50x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/147/0 | en_sum | 120648 | 841 | 146.75 s | 16.85 s | 8.71x |
| TTFT | en_sum_blank/147/0 | en_sum_blank | 120720 | 5 | 146.74 s | 16.88 s | 8.69x |
| TTFT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 146.74 s | 16.90 s | 8.68x |
| TTFT | en_sum_next/147/2 | en_sum_next | 120843 | 38 | 147.02 s | 16.95 s | 8.67x |
| TTFT | en_sum_next/147/1 | en_sum_next | 120870 | 15 | 147.02 s | 16.95 s | 8.67x |
| TPOT | en_sum_blank/14/1 | en_sum_blank | 208571 | 5 | 2.30 ms | 0.40 ms | 5.75x |
| TPOT | en_sum/39/0 | en_sum | 76139 | 965 | 49.20 ms | 13.40 ms | 3.67x |
| TPOT | en_sum_blank/43/0 | en_sum_blank | 179950 | 5 | 2.10 ms | 0.60 ms | 3.50x |
| TPOT | en_sum_blank/5/0 | en_sum_blank | 144504 | 4 | 2.10 ms | 0.70 ms | 3.00x |
| TPOT | en_sum_blank/43/1 | en_sum_blank | 179944 | 4 | 2.10 ms | 0.70 ms | 3.00x |

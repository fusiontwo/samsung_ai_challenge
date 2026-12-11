| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| exp-v134-mtpw | NVIDIA A100 80GB PCIe | T2 burst of the 60 sample requests (w03s-mtpw) | R1 BF16 cold uncapped (official definition) | 0.2844 | 0.2844 | 60/60 | 60/60 | 100% | 7.70x | 3.14x | mean 1.002 min 0.855 PASS | 23.28 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 7.70x | 3.14x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 9.62x | 3.93x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 10.99x | 4.49x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 12.83x | 5.24x | 42/60 | CAPACITY |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-mtpw/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.77, TPOT m >= 0.32 | internal: <= 7x FAIL (54/60 (90%)), <= 6x FAIL (42/60 (70%)), <= 5x FAIL (18/60 (30%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.7 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) |
| 0.6 | 42/60 (70%) | 60/60 (100%) | 42/60 (70%) | 42/60 (70%) | 60/60 (100%) | 42/60 (70%) |
| 0.5 | 18/60 (30%) | 60/60 (100%) | 18/60 (30%) | 18/60 (30%) | 60/60 (100%) | 18/60 (30%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 7.70x | 7.70x | 0 | 2.49x | 2.49x | 0 |
| en_sum_next | 30 | 7.68x | 7.67x | 0 | 0.40x | 0.36x | 0 |
| en_sum_blank | 20 | 7.67x | 7.66x | 0 | 3.14x | 2.88x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/147/0 | en_sum | 120648 | 740 | 129.90 s | 16.88 s | 7.70x |
| TTFT | en_sum_next/147/1 | en_sum_next | 120870 | 15 | 130.14 s | 16.95 s | 7.68x |
| TTFT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 129.89 s | 16.93 s | 7.67x |
| TTFT | en_sum_next/147/2 | en_sum_next | 120843 | 38 | 130.13 s | 16.97 s | 7.67x |
| TTFT | en_sum_blank/147/0 | en_sum_blank | 120720 | 5 | 129.89 s | 16.95 s | 7.66x |
| TPOT | en_sum_blank/43/0 | en_sum_blank | 179950 | 5 | 2.20 ms | 0.70 ms | 3.14x |
| TPOT | en_sum_blank/43/1 | en_sum_blank | 179944 | 4 | 2.30 ms | 0.80 ms | 2.88x |
| TPOT | en_sum_blank/14/1 | en_sum_blank | 208571 | 5 | 2.30 ms | 0.90 ms | 2.56x |
| TPOT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 1.50 ms | 0.60 ms | 2.50x |
| TPOT | en_sum/114/0 | en_sum | 100010 | 1077 | 34.60 ms | 13.90 ms | 2.49x |

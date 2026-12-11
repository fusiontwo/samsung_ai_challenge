| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T2 burst of the 60 sample requests (w03s-base) | R1 BF16 cold uncapped (official definition) | 0.2497 | 0.2497 | 60/60 | 60/60 | 100% | 8.38x | 3.36x | mean 1.002 min 0.909 PASS | 22.79 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.38x | 3.36x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.47x | 4.20x | 54/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.7x | 11.97x | 4.80x | 42/60 | CAPACITY |
| R1 BF16 cold uncapped (official definition) 0.6x | 13.97x | 5.60x | 35/60 | CAPACITY |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-mtpw/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.84, TPOT m >= 0.34 | internal: <= 7x FAIL (42/60 (70%)), <= 6x FAIL (35/60 (58%)), <= 5x FAIL (12/60 (20%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) |
| 0.7 | 42/60 (70%) | 60/60 (100%) | 42/60 (70%) | 42/60 (70%) | 60/60 (100%) | 42/60 (70%) |
| 0.6 | 35/60 (58%) | 60/60 (100%) | 35/60 (58%) | 35/60 (58%) | 60/60 (100%) | 35/60 (58%) |
| 0.5 | 12/60 (20%) | 60/60 (100%) | 12/60 (20%) | 12/60 (20%) | 60/60 (100%) | 12/60 (20%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 8.38x | 8.38x | 0 | 3.36x | 3.36x | 0 |
| en_sum_next | 30 | 8.36x | 8.35x | 0 | 1.12x | 1.02x | 0 |
| en_sum_blank | 20 | 8.36x | 8.34x | 0 | 3.33x | 3.14x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/147/0 | en_sum | 120648 | 936 | 141.44 s | 16.88 s | 8.38x |
| TTFT | en_sum_next/147/1 | en_sum_next | 120870 | 15 | 141.73 s | 16.95 s | 8.36x |
| TTFT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 141.43 s | 16.93 s | 8.36x |
| TTFT | en_sum_next/147/2 | en_sum_next | 120843 | 38 | 141.72 s | 16.97 s | 8.35x |
| TTFT | en_sum_blank/147/0 | en_sum_blank | 120720 | 5 | 141.43 s | 16.95 s | 8.34x |
| TPOT | en_sum/39/0 | en_sum | 76139 | 829 | 45.00 ms | 13.40 ms | 3.36x |
| TPOT | en_sum_blank/5/0 | en_sum_blank | 144504 | 4 | 2.00 ms | 0.60 ms | 3.33x |
| TPOT | en_sum_blank/43/0 | en_sum_blank | 179950 | 5 | 2.20 ms | 0.70 ms | 3.14x |
| TPOT | en_sum/32/0 | en_sum | 73727 | 966 | 40.70 ms | 13.30 ms | 3.06x |
| TPOT | en_sum/48/0 | en_sum | 105032 | 762 | 40.40 ms | 13.90 ms | 2.91x |

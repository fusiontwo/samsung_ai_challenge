| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T6 compound bursts | R1 BF16 cold uncapped (official definition) | 0.1679 | 0.1679 | 60/60 | 60/60 | 100% | 2.54x | 5.00x | mean 1.005 min 1.000 PASS | 22.77 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: capacity)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 2.54x | 5.00x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 3.18x | 6.25x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 3.63x | 7.14x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 4.24x | 8.33x | 60/60 | PASS |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-s2/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.26, TPOT m >= 0.5 | internal: <= 7x PASS (60/60 (100%)), <= 6x PASS (60/60 (100%)), <= 5x PASS (60/60 (100%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.7 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.6 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.5 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 2.54x | 2.54x | 0 | 3.01x | 3.01x | 0 |
| en_sum_next | 30 | 2.47x | 2.27x | 0 | 1.11x | 1.10x | 0 |
| en_sum_blank | 20 | 1.89x | 1.54x | 0 | 5.00x | 3.67x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/48/0 | en_sum | 105032 | 827 | 35.42 s | 13.92 s | 2.54x |
| TTFT | en_sum_next/48/0 | en_sum_next | 105250 | 13 | 34.32 s | 13.92 s | 2.47x |
| TTFT | en_sum_next/48/1 | en_sum_next | 105235 | 30 | 31.50 s | 13.90 s | 2.27x |
| TTFT | en_sum_next/48/2 | en_sum_next | 105263 | 40 | 27.57 s | 13.90 s | 1.98x |
| TTFT | en_sum_blank/48/0 | en_sum_blank | 105110 | 4 | 26.17 s | 13.87 s | 1.89x |
| TPOT | en_sum_blank/43/1 | en_sum_blank | 179944 | 4 | 3.50 ms | 0.70 ms | 5.00x |
| TPOT | en_sum_blank/43/0 | en_sum_blank | 179950 | 5 | 2.20 ms | 0.60 ms | 3.67x |
| TPOT | en_sum/39/0 | en_sum | 76139 | 1065 | 40.30 ms | 13.40 ms | 3.01x |
| TPOT | en_sum_blank/32/1 | en_sum_blank | 73797 | 4 | 6.00 ms | 2.50 ms | 2.40x |
| TPOT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 1.60 ms | 0.70 ms | 2.29x |

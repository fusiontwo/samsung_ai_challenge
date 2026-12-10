| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T1 official sample 0.1 rps (v1.3.2-rc11 | R1 BF16 cold uncapped (official definition) | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 3.30x | 6.75x | mean 1.005 min 0.955 PASS | 22.77 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: release)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.30x | 6.75x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 4.12x | 8.44x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.71x | 9.64x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.50x | 11.25x | 59/60 | FAIL |

Second reading: TPOT of tiny answers (<= 6 output tokens) not checked (the reference TPOT of such an answer is not reproducible; they stay in the table above)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.30x | 1.49x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 4.12x | 1.86x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.71x | 2.12x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.50x | 2.48x | 60/60 | PASS |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-s2/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.33, TPOT m >= 0.68 | internal: <= 7x PASS (60/60 (100%)), <= 6x FAIL (59/60 (98%)), <= 5x FAIL (59/60 (98%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.7 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.6 | 60/60 (100%) | 59/60 (98%) | 59/60 (98%) | 60/60 (100%) | 59/60 (98%) | 60/60 (100%) |
| 0.5 | 60/60 (100%) | 59/60 (98%) | 59/60 (98%) | 60/60 (100%) | 59/60 (98%) | 60/60 (100%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 3.30x | 3.30x | 0 | 1.49x | 1.49x | 0 |
| en_sum_next | 30 | 1.43x | 0.95x | 0 | 1.06x | 1.05x | 0 |
| en_sum_blank | 20 | 0.35x | 0.26x | 0 | 6.75x | 4.14x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/32/0 | en_sum | 73727 | 860 | 28.42 s | 8.62 s | 3.30x |
| TTFT | en_sum_next/32/0 | en_sum_next | 73922 | 11 | 12.38 s | 8.65 s | 1.43x |
| TTFT | en_sum_next/32/1 | en_sum_next | 73902 | 37 | 8.23 s | 8.65 s | 0.95x |
| TTFT | en_sum/5/0 | en_sum | 144436 | 888 | 18.98 s | 21.65 s | 0.88x |
| TTFT | en_sum/134/0 | en_sum | 71051 | 1078 | 7.15 s | 8.21 s | 0.87x |
| TPOT | en_sum_blank/14/1 | en_sum_blank | 208571 | 5 | 2.70 ms | 0.40 ms | 6.75x |
| TPOT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 2.90 ms | 0.70 ms | 4.14x |
| TPOT | en_sum_blank/32/1 | en_sum_blank | 73797 | 4 | 7.30 ms | 2.50 ms | 2.92x |
| TPOT | en_sum_blank/32/0 | en_sum_blank | 73793 | 4 | 7.90 ms | 3.70 ms | 2.13x |
| TPOT | en_sum/14/0 | en_sum | 208473 | 949 | 23.80 ms | 16.00 ms | 1.49x |

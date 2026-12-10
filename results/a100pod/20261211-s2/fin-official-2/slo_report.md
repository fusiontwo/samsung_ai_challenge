| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T1 official sample 0.1 rps (v1.3.2-rc11 | R1 BF16 cold uncapped (official definition) | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 3.23x | 7.25x | mean 1.001 min 0.918 PASS | 22.77 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: release)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.23x | 7.25x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 4.04x | 9.06x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.61x | 10.36x | 59/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.38x | 12.08x | 59/60 | FAIL |

Second reading: TPOT of tiny answers (<= 6 output tokens) not checked (the reference TPOT of such an answer is not reproducible; they stay in the table above)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.23x | 1.51x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 4.04x | 1.88x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.61x | 2.15x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.38x | 2.51x | 60/60 | PASS |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-s2/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.33, TPOT m >= 0.73 | internal: <= 7x FAIL (59/60 (98%)), <= 6x FAIL (59/60 (98%)), <= 5x FAIL (59/60 (98%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.7 | 60/60 (100%) | 59/60 (98%) | 59/60 (98%) | 60/60 (100%) | 59/60 (98%) | 60/60 (100%) |
| 0.6 | 60/60 (100%) | 59/60 (98%) | 59/60 (98%) | 60/60 (100%) | 59/60 (98%) | 60/60 (100%) |
| 0.5 | 60/60 (100%) | 59/60 (98%) | 59/60 (98%) | 60/60 (100%) | 59/60 (98%) | 60/60 (100%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 3.23x | 3.23x | 0 | 1.51x | 1.51x | 0 |
| en_sum_next | 30 | 1.36x | 0.88x | 0 | 1.09x | 1.09x | 0 |
| en_sum_blank | 20 | 0.35x | 0.26x | 0 | 7.25x | 4.14x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/32/0 | en_sum | 73727 | 798 | 27.82 s | 8.62 s | 3.23x |
| TTFT | en_sum_next/32/0 | en_sum_next | 73922 | 11 | 11.78 s | 8.65 s | 1.36x |
| TTFT | en_sum_next/32/1 | en_sum_next | 73902 | 37 | 7.63 s | 8.65 s | 0.88x |
| TTFT | en_sum/5/0 | en_sum | 144436 | 839 | 18.95 s | 21.65 s | 0.88x |
| TTFT | en_sum/134/0 | en_sum | 71051 | 952 | 7.11 s | 8.21 s | 0.87x |
| TPOT | en_sum_blank/14/1 | en_sum_blank | 208571 | 5 | 2.90 ms | 0.40 ms | 7.25x |
| TPOT | en_sum_blank/147/1 | en_sum_blank | 120730 | 4 | 2.90 ms | 0.70 ms | 4.14x |
| TPOT | en_sum_blank/32/0 | en_sum_blank | 73793 | 4 | 6.20 ms | 3.70 ms | 1.68x |
| TPOT | en_sum_blank/14/0 | en_sum_blank | 208559 | 4 | 3.10 ms | 2.00 ms | 1.55x |
| TPOT | en_sum/14/0 | en_sum | 208473 | 922 | 24.10 ms | 16.00 ms | 1.51x |

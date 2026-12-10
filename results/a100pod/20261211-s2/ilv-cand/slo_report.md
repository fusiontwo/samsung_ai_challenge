| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T5 interleave 0.1 rps | R1 BF16 cold uncapped (official definition) | 0.0971 | 0.0971 | 60/60 | 60/60 | 100% | 8.00x | 2.96x | mean 1.003 min 0.920 PASS | 22.79 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: release)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 8.00x | 2.96x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 10.01x | 3.70x | 59/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.7x | 11.43x | 4.23x | 54/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.6x | 13.34x | 4.93x | 52/60 | FAIL |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-s2/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.81, TPOT m >= 0.3 | internal: <= 7x FAIL (54/60 (90%)), <= 6x FAIL (52/60 (87%)), <= 5x FAIL (52/60 (87%))
tiny answers (<= 6 output tokens): 20 requests, 0 TPOT violations; joint 60/60 (100%), with their TPOT not checked 60/60 (100%)

| m | TTFT pass | TPOT pass | Joint (both scaled) | Joint (TTFT ref scaled) | Joint (TPOT ref scaled) | Joint, tiny TPOT not checked |
|---:|---:|---:|---:|---:|---:|---:|
| 1.0 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.9 | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) | 60/60 (100%) |
| 0.8 | 59/60 (98%) | 60/60 (100%) | 59/60 (98%) | 59/60 (98%) | 60/60 (100%) | 59/60 (98%) |
| 0.7 | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) | 54/60 (90%) | 60/60 (100%) | 54/60 (90%) |
| 0.6 | 52/60 (87%) | 60/60 (100%) | 52/60 (87%) | 52/60 (87%) | 60/60 (100%) | 52/60 (87%) |
| 0.5 | 52/60 (87%) | 60/60 (100%) | 52/60 (87%) | 52/60 (87%) | 60/60 (100%) | 52/60 (87%) |

| Kind | Requests | TTFT worst | TTFT p95 | TTFT > limit | TPOT worst | TPOT p95 | TPOT > limit |
|---|---:|---:|---:|---:|---:|---:|---:|
| en_sum | 10 | 8.00x | 8.00x | 0 | 2.87x | 2.87x | 0 |
| en_sum_next | 30 | 7.17x | 4.68x | 0 | 1.26x | 1.24x | 0 |
| en_sum_blank | 20 | 0.04x | 0.04x | 0 | 2.96x | 1.97x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/86/0 | en_sum | 117536 | 926 | 129.98 s | 16.24 s | 8.00x |
| TTFT | en_sum/114/0 | en_sum | 100010 | 970 | 102.47 s | 12.93 s | 7.93x |
| TTFT | en_sum/39/0 | en_sum | 76139 | 782 | 71.12 s | 8.99 s | 7.91x |
| TTFT | en_sum/32/0 | en_sum | 73727 | 904 | 65.14 s | 8.62 s | 7.56x |
| TTFT | en_sum/48/0 | en_sum | 105032 | 776 | 101.47 s | 13.92 s | 7.29x |
| TPOT | en_sum_blank/32/1 | en_sum_blank | 73797 | 4 | 7.40 ms | 2.50 ms | 2.96x |
| TPOT | en_sum/147/0 | en_sum | 120648 | 869 | 41.00 ms | 14.30 ms | 2.87x |
| TPOT | en_sum/134/0 | en_sum | 71051 | 991 | 37.20 ms | 13.30 ms | 2.80x |
| TPOT | en_sum/32/0 | en_sum | 73727 | 904 | 37.30 ms | 13.40 ms | 2.78x |
| TPOT | en_sum/48/0 | en_sum | 105032 | 776 | 38.20 ms | 13.90 ms | 2.75x |

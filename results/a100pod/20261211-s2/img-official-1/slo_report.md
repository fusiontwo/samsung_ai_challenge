| Version | Hardware | Workload | Reference | Raw QPS | Valid QPS | TTFT Pass | TPOT Pass | Joint SLO | Worst TTFT | Worst TPOT | Accuracy | Peak Memory |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1.3.2-parity | NVIDIA A100 80GB PCIe | T1 official sample 0.1 rps (image | R1 BF16 cold uncapped (official definition) | 0.1082 | 0.1082 | 60/60 | 60/60 | 100% | 3.08x | 7.75x | mean 1.000 min 0.868 PASS | 22.75 GiB |

SLO safety (reference multiplied by m = as if it were faster; workload class: release)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.08x | 7.75x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 3.85x | 9.69x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.40x | 11.07x | 59/60 | FAIL |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.14x | 12.92x | 59/60 | FAIL |

Second reading: TPOT of tiny answers (<= 6 output tokens) not checked (the reference TPOT of such an answer is not reproducible; they stay in the table above)
| Reference | TTFT Max | TPOT Max | Joint Pass | Status |
|---|---:|---:|---:|---|
| R1 BF16 cold uncapped (official definition) | 3.08x | 1.56x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.8x | 3.85x | 1.95x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.7x | 4.40x | 2.22x | 60/60 | PASS |
| R1 BF16 cold uncapped (official definition) 0.6x | 5.14x | 2.59x | 60/60 | PASS |

### R1 BF16 cold uncapped (official definition)
reference: results/a100pod/20261211-s2/ref-cold
request set: prompt lengths equal for all ids (prompt hashes not available)
robust margin (smallest reference multiplier that still passes 100%): TTFT m >= 0.31, TPOT m >= 0.78 | internal: <= 7x FAIL (59/60 (98%)), <= 6x FAIL (59/60 (98%)), <= 5x FAIL (59/60 (98%))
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
| en_sum | 10 | 3.08x | 3.08x | 0 | 1.56x | 1.56x | 0 |
| en_sum_next | 30 | 1.22x | 0.87x | 0 | 1.09x | 1.06x | 0 |
| en_sum_blank | 20 | 0.35x | 0.26x | 0 | 7.75x | 2.52x | 0 |

| Metric | Request | Kind | In tokens | Out tokens | Candidate | Reference | Ratio |
|---|---|---|---:|---:|---:|---:|---:|
| TTFT | en_sum/32/0 | en_sum | 73727 | 838 | 26.56 s | 8.62 s | 3.08x |
| TTFT | en_sum_next/32/0 | en_sum_next | 73922 | 11 | 10.52 s | 8.65 s | 1.22x |
| TTFT | en_sum/5/0 | en_sum | 144436 | 619 | 19.63 s | 21.65 s | 0.91x |
| TTFT | en_sum/134/0 | en_sum | 71051 | 1074 | 7.14 s | 8.21 s | 0.87x |
| TTFT | en_sum_next/5/0 | en_sum_next | 144619 | 23 | 18.93 s | 21.82 s | 0.87x |
| TPOT | en_sum_blank/14/1 | en_sum_blank | 208571 | 5 | 3.10 ms | 0.40 ms | 7.75x |
| TPOT | en_sum_blank/32/1 | en_sum_blank | 73797 | 4 | 6.30 ms | 2.50 ms | 2.52x |
| TPOT | en_sum_blank/32/0 | en_sum_blank | 73793 | 4 | 6.70 ms | 3.70 ms | 1.81x |
| TPOT | en_sum_blank/14/0 | en_sum_blank | 208559 | 4 | 3.20 ms | 2.00 ms | 1.60x |
| TPOT | en_sum/14/0 | en_sum | 208473 | 838 | 24.90 ms | 16.00 ms | 1.56x |

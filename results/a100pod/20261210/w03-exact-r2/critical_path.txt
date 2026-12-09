# Critical path — results/a100pod/20261210/w03-exact-r2

Traced engine span 236.7 s (client makespan 237.2 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 143 | 99.4 | 42.0% | 953831 | 226 | 4.6 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 3394 | 58.0 | 24.5% | 0 | 7081 | 1.3 |
| prefill-only | 41 | 43.8 | 18.5% | 284510 | 0 | 0.0 |
| decode-only, nothing waiting | 902 | 14.7 | 6.2% | 0 | 960 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 679 | 11.9 | 5.0% | 0 | 679 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 235 | 7.1 | 3.0% | 0 | 397 | 1.1 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 78 | 1.7 | 0.7% | 0 | 178 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2429 | 16.79 | 15.6 | 16.5 |
| 2 | 1804 | 18.56 | 15.5 | 16.6 |
| 3 | 1000 | 17.44 | 16.5 | 17.9 |
| 4 | 13 | 19.92 | 20.0 | 23.7 |
| 5 | 41 | 21.03 | 20.0 | 28.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 19.9 | 44.8 | 711 | 19.9-21.4 | 1.5 |
| 134 | 71317 | 29.1 | 64.3 | 856 | 29.1-29.1 | -0.0 |
| 39 | 76354 | 48.4 | 97.5 | 1116 | 49.4-49.4 | 1.0 |
| 32 | 73946 | 58.0 | 87.4 | 917 | 58.0-58.0 | -0.0 |
| 114 | 100237 | 72.3 | 109.8 | 1074 | 72.3-73.0 | 0.7 |
| 48 | 105283 | 100.5 | 130.8 | 731 | 100.5-100.5 | -0.0 |
| 86 | 117763 | 117.6 | 147.6 | 724 | 117.6-117.6 | -0.0 |
| 147 | 120930 | 141.2 | 175.0 | 862 | 141.2-141.5 | 0.3 |
| 43 | 180141 | 180.3 | 202.1 | 701 | 180.2-180.3 | -0.0 |
| 14 | 208723 | 223.0 | 237.2 | 848 | 223.0-223.0 | -0.0 |

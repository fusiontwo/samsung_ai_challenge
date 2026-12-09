# Critical path — results/a100pod/20261210/w03-k3-x5-r2

Traced engine span 221.1 s (client makespan 221.9 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 162 | 119.2 | 53.9% | 1063427 | 351 | 5.6 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2395 | 42.9 | 19.4% | 0 | 6881 | 0.9 |
| prefill-only | 25 | 24.7 | 11.2% | 174914 | 0 | 0.0 |
| decode-only, nothing waiting | 878 | 14.4 | 6.5% | 0 | 936 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 718 | 12.3 | 5.6% | 0 | 1136 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 196 | 5.5 | 2.5% | 0 | 318 | 0.5 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 101 | 2.0 | 0.9% | 0 | 178 | 0.2 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1422 | 16.62 | 16.1 | 16.6 |
| 2 | 665 | 20.03 | 14.6 | 18.4 |
| 3 | 2146 | 17.89 | 15.7 | 17.0 |
| 4 | 13 | 19.9 | 20.9 | 23.5 |
| 5 | 41 | 21.1 | 20.1 | 28.1 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.5 | 53.3 | 712 | 20.5-22.0 | 1.5 |
| 134 | 71317 | 29.9 | 67.6 | 1016 | 29.9-29.9 | -0.0 |
| 32 | 73946 | 39.6 | 84.4 | 1138 | 39.6-39.6 | -0.0 |
| 39 | 76354 | 57.1 | 102.9 | 890 | 57.9-57.9 | 0.8 |
| 114 | 100237 | 75.6 | 125.7 | 992 | 75.5-77.2 | 1.7 |
| 48 | 105283 | 92.4 | 145.8 | 1014 | 92.4-92.4 | -0.0 |
| 86 | 117763 | 111.9 | 156.5 | 756 | 111.8-111.8 | -0.0 |
| 147 | 120930 | 134.5 | 185.3 | 723 | 134.5-135.1 | 0.6 |
| 43 | 180141 | 165.3 | 202.0 | 754 | 165.3-165.3 | -0.0 |
| 14 | 208723 | 208.2 | 221.9 | 824 | 208.1-208.2 | -0.0 |

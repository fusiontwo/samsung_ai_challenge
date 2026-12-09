# Critical path — results/a100pod/20261210/w03-x1-1

Traced engine span 258.7 s (client makespan 259.2 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 713 | 149.3 | 57.7% | 1034051 | 1530 | 2.4 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2359 | 46.5 | 18.0% | 0 | 6005 | 4.2 |
| prefill-only | 29 | 30.2 | 11.7% | 204290 | 0 | 0.0 |
| decode-only, nothing waiting | 1051 | 17.3 | 6.7% | 0 | 1109 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 774 | 12.6 | 4.9% | 0 | 906 | 0.1 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 94 | 2.0 | 0.8% | 0 | 142 | 0.6 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 31 | 0.8 | 0.3% | 0 | 75 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2018 | 16.21 | 15.7 | 17.3 |
| 2 | 701 | 23.08 | 16.2 | 74.7 |
| 3 | 1561 | 19.0 | 17.3 | 18.8 |
| 4 | 11 | 20.29 | 20.8 | 23.2 |
| 5 | 18 | 23.77 | 25.45 | 27.8 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.1 | 57.3 | 772 | 20.0-20.8 | 0.7 |
| 134 | 71317 | 30.4 | 79.0 | 1007 | 30.4-31.8 | 1.4 |
| 32 | 73946 | 43.3 | 91.7 | 983 | 43.3-45.4 | 2.2 |
| 39 | 76354 | 64.2 | 115.0 | 967 | 64.4-64.4 | 0.2 |
| 114 | 100237 | 83.6 | 144.9 | 1014 | 83.5-83.9 | 0.3 |
| 48 | 105283 | 102.0 | 130.9 | 734 | 102.3-103.8 | 1.8 |
| 86 | 117763 | 125.3 | 181.4 | 826 | 125.3-126.6 | 1.4 |
| 147 | 120930 | 147.9 | 202.9 | 659 | 147.9-148.3 | 0.4 |
| 43 | 180141 | 196.3 | 230.8 | 827 | 196.3-196.3 | -0.0 |
| 14 | 208723 | 242.4 | 259.2 | 997 | 242.4-242.4 | -0.0 |

# Critical path — results/a100pod/20261210/w03-k3-x5-1

Traced engine span 224.8 s (client makespan 225.3 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 158 | 115.4 | 51.3% | 1063427 | 311 | 4.6 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2543 | 47.8 | 21.3% | 0 | 7000 | 1.5 |
| prefill-only | 25 | 24.7 | 11.0% | 174914 | 0 | 0.0 |
| decode-only, nothing waiting | 982 | 16.0 | 7.1% | 0 | 1040 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 725 | 12.6 | 5.6% | 0 | 1123 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 242 | 6.5 | 2.9% | 0 | 398 | 0.8 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 79 | 1.7 | 0.8% | 0 | 183 | 0.1 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1463 | 16.79 | 16.1 | 16.4 |
| 2 | 1124 | 22.12 | 14.4 | 90.7 |
| 3 | 1934 | 16.95 | 15.7 | 16.6 |
| 4 | 13 | 19.83 | 20.6 | 23.4 |
| 5 | 35 | 21.11 | 19.5 | 28.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.2 | 53.7 | 746 | 20.2-21.7 | 1.5 |
| 134 | 71317 | 29.4 | 68.0 | 1058 | 29.4-29.4 | -0.0 |
| 39 | 76354 | 39.8 | 68.1 | 975 | 40.3-40.3 | 0.5 |
| 32 | 73946 | 57.7 | 104.4 | 1006 | 57.7-57.7 | -0.0 |
| 114 | 100237 | 75.8 | 125.8 | 1022 | 75.8-76.7 | 0.9 |
| 48 | 105283 | 90.7 | 132.4 | 903 | 90.7-90.7 | -0.0 |
| 86 | 117763 | 113.0 | 158.6 | 819 | 113.0-113.6 | 0.7 |
| 147 | 120930 | 134.6 | 186.6 | 854 | 134.6-134.9 | 0.3 |
| 43 | 180141 | 166.9 | 203.7 | 763 | 166.9-166.9 | -0.0 |
| 14 | 208723 | 209.9 | 225.3 | 928 | 209.8-209.9 | -0.0 |

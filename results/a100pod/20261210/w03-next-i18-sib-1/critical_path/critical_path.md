# Critical path — results/a100pod/20261210/w03-next-i18-sib-1

Traced engine span 245.6 s (client makespan 246.2 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 748 | 145.6 | 59.3% | 1034051 | 1457 | 6.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2227 | 40.0 | 16.3% | 0 | 5970 | 2.6 |
| prefill-only | 29 | 30.1 | 12.2% | 204290 | 0 | 0.0 |
| decode-only, nothing waiting | 874 | 14.3 | 5.8% | 0 | 954 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 600 | 10.1 | 4.1% | 0 | 992 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 82 | 3.8 | 1.5% | 0 | 102 | 0.5 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 74 | 1.7 | 0.7% | 0 | 131 | 0.7 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1356 | 17.07 | 16.1 | 16.5 |
| 2 | 780 | 19.17 | 17.0 | 18.5 |
| 3 | 1677 | 18.39 | 17.4 | 18.2 |
| 4 | 18 | 19.15 | 19.0 | 21.7 |
| 5 | 26 | 27.32 | 20.2 | 29.1 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.0 | 55.0 | 648 | 20.0-20.6 | 0.6 |
| 134 | 71317 | 30.7 | 77.5 | 901 | 30.7-32.0 | 1.3 |
| 32 | 73946 | 43.4 | 92.3 | 1046 | 43.5-45.5 | 2.1 |
| 39 | 76354 | 61.9 | 107.1 | 850 | 62.1-62.1 | 0.3 |
| 114 | 100237 | 81.9 | 127.6 | 1036 | 81.9-82.1 | 0.3 |
| 48 | 105283 | 99.5 | 162.2 | 1153 | 99.5-99.5 | -0.0 |
| 86 | 117763 | 117.3 | 142.9 | 738 | 117.3-118.2 | 0.9 |
| 147 | 120930 | 146.6 | 199.8 | 751 | 146.6-146.9 | 0.3 |
| 43 | 180141 | 187.8 | 220.8 | 659 | 187.9-189.4 | 1.6 |
| 14 | 208723 | 232.5 | 246.2 | 842 | 232.5-232.5 | -0.0 |

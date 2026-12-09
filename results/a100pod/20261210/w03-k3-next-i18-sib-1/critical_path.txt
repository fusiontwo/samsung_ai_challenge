# Critical path — results/a100pod/20261210/w03-k3-next-i18-sib-1

Traced engine span 251.9 s (client makespan 252.3 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 1118 | 172.9 | 68.6% | 1087843 | 2815 | 6.4 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 1479 | 26.8 | 10.6% | 0 | 4115 | 2.1 |
| prefill-only | 20 | 19.2 | 7.6% | 150498 | 0 | 0.0 |
| decode-only, nothing waiting | 1136 | 19.1 | 7.6% | 0 | 1645 | 0.6 |
| decode-only, blocked, held (S3, all waiting) | 266 | 4.8 | 1.9% | 0 | 767 | 0.1 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 196 | 4.8 | 1.9% | 0 | 278 | 1.9 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 80 | 4.3 | 1.7% | 0 | 129 | 0.3 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1047 | 16.97 | 16.1 | 16.6 |
| 2 | 556 | 22.02 | 17.2 | 19.0 |
| 3 | 1463 | 18.5 | 15.8 | 19.0 |
| 4 | 65 | 19.3 | 17.1 | 20.9 |
| 5 | 25 | 25.08 | 20.7 | 28.1 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.0 | 65.4 | 818 | 20.0-20.5 | 0.5 |
| 134 | 71317 | 29.5 | 72.5 | 767 | 29.5-31.0 | 1.6 |
| 32 | 73946 | 43.2 | 99.6 | 1016 | 43.4-45.6 | 2.4 |
| 39 | 76354 | 64.7 | 123.1 | 859 | 66.3-67.3 | 2.6 |
| 114 | 100237 | 81.3 | 150.8 | 1006 | 81.7-83.4 | 2.1 |
| 48 | 105283 | 102.6 | 146.7 | 702 | 102.6-102.6 | -0.0 |
| 86 | 117763 | 126.7 | 225.5 | 982 | 126.7-126.7 | -0.0 |
| 147 | 120930 | 150.1 | 213.1 | 676 | 150.1-150.4 | 0.3 |
| 43 | 180141 | 190.6 | 241.4 | 837 | 191.1-192.1 | 1.5 |
| 14 | 208723 | 233.8 | 252.3 | 1104 | 233.8-233.8 | -0.0 |

# Critical path — results/a100pod/20261210/w03-next-i18-sib-pin-c4096-1

Traced engine span 250.8 s (client makespan 251.5 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 879 | 157.1 | 62.6% | 1077361 | 2031 | 8.4 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2292 | 43.6 | 17.4% | 0 | 5555 | 5.1 |
| prefill-only | 50 | 22.1 | 8.8% | 160980 | 0 | 0.0 |
| decode-only, nothing waiting | 896 | 14.8 | 5.9% | 0 | 918 | 0.9 |
| decode-only, blocked, held (S3, all waiting) | 677 | 11.1 | 4.4% | 0 | 856 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 70 | 1.3 | 0.5% | 0 | 128 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 31 | 0.7 | 0.3% | 0 | 75 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1842 | 15.95 | 15.8 | 16.4 |
| 2 | 754 | 18.22 | 16.0 | 18.5 |
| 3 | 1314 | 20.12 | 17.4 | 18.2 |
| 4 | 40 | 32.33 | 18.5 | 111.8 |
| 5 | 16 | 42.11 | 23.05 | 94.3 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.0 | 62.3 | 811 | 20.0-21.8 | 1.9 |
| 134 | 71317 | 32.0 | 86.0 | 902 | 32.0-33.8 | 1.8 |
| 32 | 73946 | 45.5 | 98.9 | 888 | 45.7-47.2 | 1.7 |
| 39 | 76354 | 66.2 | 121.2 | 830 | 66.2-67.7 | 1.6 |
| 114 | 100237 | 85.7 | 153.1 | 980 | 86.5-87.7 | 1.9 |
| 48 | 105283 | 104.2 | 135.4 | 745 | 104.5-106.1 | 1.8 |
| 86 | 117763 | 129.9 | 181.0 | 861 | 129.9-129.9 | -0.0 |
| 147 | 120930 | 148.2 | 202.9 | 906 | 148.2-150.2 | 1.9 |
| 43 | 180141 | 190.3 | 232.7 | 789 | 190.3-190.3 | -0.0 |
| 14 | 208723 | 236.7 | 251.5 | 870 | 236.6-237.2 | 0.5 |

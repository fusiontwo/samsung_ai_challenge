# Critical path — results/a100pod/20261210/w03-k3-keep32-next-i18-sib-pin-1

Traced engine span 275.4 s (client makespan 276.3 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 1153 | 179.5 | 65.2% | 1087843 | 4316 | 7.8 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 834 | 33.7 | 12.2% | 0 | 3421 | 2.3 |
| prefill-only | 20 | 19.8 | 7.2% | 150498 | 0 | 0.0 |
| decode-only, nothing waiting | 913 | 16.7 | 6.1% | 0 | 1641 | 1.0 |
| decode-only, blocked, held (S3, all waiting) | 75 | 13.4 | 4.9% | 0 | 169 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 205 | 7.8 | 2.8% | 0 | 310 | 2.5 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 53 | 4.6 | 1.7% | 0 | 167 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 669 | 20.63 | 16.0 | 17.4 |
| 2 | 605 | 35.75 | 16.7 | 177.7 |
| 3 | 210 | 35.23 | 18.2 | 175.5 |
| 4 | 124 | 84.35 | 21.35 | 220.2 |
| 5 | 138 | 63.52 | 20.1 | 202.3 |
| 6 | 312 | 34.81 | 17.6 | 173.2 |
| 7 | 18 | 28.14 | 19.75 | 21.2 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 21.0 | 111.8 | 859 | 21.0-21.6 | 0.7 |
| 134 | 71317 | 33.5 | 152.8 | 1047 | 33.8-35.3 | 1.9 |
| 32 | 73946 | 46.7 | 175.9 | 1115 | 46.8-48.3 | 1.6 |
| 39 | 76354 | 59.6 | 158.7 | 903 | 59.8-61.6 | 2.0 |
| 114 | 100237 | 82.9 | 199.2 | 997 | 83.4-84.9 | 1.9 |
| 48 | 105283 | 108.2 | 204.4 | 843 | 108.2-112.5 | 4.4 |
| 86 | 117763 | 126.2 | 224.9 | 746 | 126.2-126.8 | 0.6 |
| 147 | 120930 | 160.4 | 264.8 | 804 | 160.4-160.8 | 0.4 |
| 43 | 180141 | 200.7 | 270.7 | 874 | 200.7-200.7 | -0.0 |
| 14 | 208723 | 260.0 | 276.3 | 855 | 260.0-262.5 | 2.5 |

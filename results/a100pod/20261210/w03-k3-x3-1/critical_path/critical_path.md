# Critical path — results/a100pod/20261210/w03-k3-x3-1

Traced engine span 221.2 s (client makespan 221.9 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 164 | 112.0 | 50.6% | 1087843 | 403 | 5.4 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 1256 | 29.2 | 13.2% | 0 | 3367 | 0.6 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 913 | 22.5 | 10.2% | 0 | 3051 | 0.8 |
| decode-only, nothing waiting | 1252 | 20.7 | 9.4% | 0 | 1579 | 0.5 |
| prefill-only | 20 | 19.3 | 8.7% | 150498 | 0 | 0.0 |
| decode-only, blocked, held (S3, all waiting) | 622 | 12.0 | 5.4% | 0 | 1361 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 148 | 5.5 | 2.5% | 0 | 312 | 0.0 |
| empty/idle | 2 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1122 | 17.41 | 16.1 | 16.8 |
| 2 | 1213 | 22.42 | 14.6 | 17.9 |
| 3 | 1332 | 21.66 | 15.7 | 23.0 |
| 4 | 477 | 18.13 | 17.1 | 17.8 |
| 5 | 41 | 21.12 | 20.1 | 28.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.3 | 60.3 | 697 | 20.3-21.8 | 1.5 |
| 134 | 71317 | 29.5 | 73.0 | 943 | 29.5-29.5 | -0.0 |
| 39 | 76354 | 40.0 | 79.7 | 910 | 41.0-41.0 | 1.0 |
| 32 | 73946 | 49.6 | 96.8 | 985 | 49.6-49.6 | -0.0 |
| 114 | 100237 | 74.5 | 143.0 | 924 | 74.4-75.4 | 0.9 |
| 48 | 105283 | 89.6 | 128.4 | 681 | 89.6-89.6 | -0.0 |
| 86 | 117763 | 106.3 | 174.1 | 920 | 106.3-106.3 | -0.0 |
| 147 | 120930 | 129.9 | 193.8 | 899 | 129.8-130.1 | 0.3 |
| 43 | 180141 | 159.9 | 206.8 | 935 | 159.9-159.9 | -0.0 |
| 14 | 208723 | 201.7 | 221.9 | 1200 | 201.7-201.7 | -0.0 |

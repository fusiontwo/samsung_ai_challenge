# Critical path — results/a100pod/20261210/w03-x3-1

Traced engine span 235.8 s (client makespan 236.3 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 152 | 105.6 | 44.8% | 1037315 | 291 | 4.9 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2540 | 51.4 | 21.8% | 0 | 6750 | 1.8 |
| prefill-only | 28 | 29.6 | 12.6% | 201026 | 0 | 0.0 |
| decode-only, nothing waiting | 1093 | 18.4 | 7.8% | 0 | 1151 | 0.9 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 579 | 15.7 | 6.7% | 0 | 1124 | 1.0 |
| decode-only, blocked, held (S3, all waiting) | 648 | 14.3 | 6.1% | 0 | 700 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 31 | 0.7 | 0.3% | 0 | 76 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1904 | 19.17 | 16.1 | 17.5 |
| 2 | 1277 | 20.56 | 15.9 | 18.0 |
| 3 | 1527 | 20.46 | 17.4 | 19.0 |
| 4 | 138 | 19.4 | 17.95 | 21.0 |
| 5 | 41 | 29.3 | 19.8 | 28.4 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.1 | 55.8 | 893 | 20.1-21.5 | 1.4 |
| 134 | 71317 | 29.4 | 76.9 | 1066 | 29.4-29.4 | -0.0 |
| 32 | 73946 | 39.4 | 86.6 | 1028 | 39.4-39.4 | -0.0 |
| 39 | 76354 | 61.2 | 106.5 | 854 | 62.2-62.2 | 1.0 |
| 114 | 100237 | 74.7 | 118.5 | 943 | 74.7-78.8 | 4.1 |
| 48 | 105283 | 92.0 | 126.8 | 837 | 92.0-92.0 | -0.0 |
| 86 | 117763 | 119.8 | 160.2 | 910 | 119.8-119.8 | -0.0 |
| 147 | 120930 | 136.7 | 179.6 | 862 | 136.7-137.7 | 0.9 |
| 43 | 180141 | 175.5 | 207.3 | 681 | 175.5-175.5 | -0.0 |
| 14 | 208723 | 218.5 | 236.3 | 1039 | 218.4-218.5 | -0.0 |

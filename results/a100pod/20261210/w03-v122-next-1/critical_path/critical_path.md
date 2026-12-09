# Critical path — results/a100pod/20261210/w03-v122-next-1

Traced engine span 236.3 s (client makespan 237.1 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 467 | 128.5 | 54.4% | 1034506 | 1080 | 10.5 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 1853 | 36.6 | 15.5% | 0 | 4930 | 2.3 |
| prefill-only | 28 | 29.2 | 12.3% | 206075 | 0 | 0.0 |
| decode-only, nothing waiting | 992 | 16.2 | 6.9% | 0 | 1072 | 0.5 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 709 | 13.7 | 5.8% | 0 | 1362 | 3.1 |
| decode-only, blocked, held (S3, all waiting) | 682 | 11.6 | 4.9% | 0 | 1045 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 29 | 0.6 | 0.2% | 0 | 72 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1582 | 16.3 | 16.1 | 16.4 |
| 2 | 1195 | 18.79 | 15.9 | 18.5 |
| 3 | 1457 | 19.69 | 17.2 | 18.6 |
| 4 | 13 | 18.51 | 17.5 | 23.4 |
| 5 | 17 | 33.07 | 26.1 | 88.6 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 21.4 | 53.4 | 579 | 19.3-21.9 | 0.5 |
| 134 | 71317 | 30.7 | 91.1 | 1023 | 31.2-31.8 | 1.0 |
| 32 | 73946 | 42.2 | 77.7 | 834 | 42.6-43.7 | 1.5 |
| 39 | 76354 | 59.5 | 110.9 | 1001 | 59.8-60.0 | 0.5 |
| 114 | 100237 | 81.6 | 139.4 | 941 | 81.5-83.5 | 2.0 |
| 48 | 105283 | 98.7 | 125.6 | 701 | 98.7-99.9 | 1.2 |
| 86 | 117763 | 120.6 | 150.7 | 870 | 121.6-155.6 | 34.9 |
| 147 | 120930 | 141.7 | 187.1 | 943 | 141.7-142.0 | 0.3 |
| 43 | 180141 | 177.5 | 209.8 | 728 | 177.5-177.5 | -0.0 |
| 14 | 208723 | 221.4 | 237.1 | 960 | 221.4-221.4 | -0.0 |

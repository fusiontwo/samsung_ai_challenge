# Critical path — results/a100pod/20261210/w03-v122-l1

Traced engine span 286.9 s (client makespan 286.5 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 840 | 150.6 | 52.5% | 1044707 | 1459 | 9.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2833 | 53.4 | 18.6% | 0 | 6584 | 8.6 |
| prefill-only | 49 | 51.4 | 17.9% | 364692 | 0 | 0.0 |
| decode-only, nothing waiting | 1209 | 19.8 | 6.9% | 0 | 1289 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 582 | 9.6 | 3.3% | 0 | 583 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 67 | 1.3 | 0.5% | 0 | 72 | 0.4 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 30 | 0.6 | 0.2% | 0 | 74 | 0.1 |
| empty/idle (waiting>0) | 1 | 0.1 | 0.0% | 0 | 0 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2260 | 16.61 | 16.0 | 16.5 |
| 2 | 1070 | 18.0 | 15.9 | 17.4 |
| 3 | 1370 | 19.17 | 17.1 | 18.1 |
| 4 | 7 | 20.53 | 18.5 | 23.4 |
| 5 | 12 | 26.75 | 27.25 | 27.9 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.0 | 57.4 | 745 | 20.8-23.6 | 3.6 |
| 134 | 71317 | 33.1 | 78.0 | 890 | 33.1-34.4 | 1.3 |
| 32 | 73946 | 47.8 | 93.9 | 963 | 47.8-137.9 | 90.1 |
| 39 | 76354 | 65.3 | 113.3 | 1004 | 65.4-66.8 | 1.4 |
| 114 | 100237 | 83.9 | 126.1 | 960 | 83.9-85.8 | 1.9 |
| 48 | 105283 | 102.4 | 136.1 | 773 | 102.4-140.3 | 37.9 |
| 147 | 120930 | 127.9 | 178.5 | 948 | 127.8-128.9 | 1.1 |
| 86 | 117763 | 152.8 | 197.5 | 809 | 153.1-153.5 | 0.8 |
| 43 | 180141 | 193.9 | 235.4 | 811 | 193.9-193.9 | -0.0 |
| 14 | 208723 | 267.3 | 286.5 | 1177 | 267.3-267.3 | -0.0 |

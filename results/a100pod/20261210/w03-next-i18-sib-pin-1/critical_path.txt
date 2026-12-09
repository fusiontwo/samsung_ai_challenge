# Critical path — results/a100pod/20261210/w03-next-i18-sib-pin-1

Traced engine span 238.3 s (client makespan 239.0 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 574 | 137.2 | 57.6% | 1034051 | 1280 | 6.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2219 | 39.9 | 16.7% | 0 | 5950 | 1.7 |
| prefill-only | 29 | 30.1 | 12.6% | 204290 | 0 | 0.0 |
| decode-only, nothing waiting | 920 | 15.1 | 6.3% | 0 | 1000 | 0.6 |
| decode-only, blocked, held (S3, all waiting) | 786 | 13.2 | 5.6% | 0 | 1257 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 94 | 2.1 | 0.9% | 0 | 170 | 0.5 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 30 | 0.7 | 0.3% | 0 | 74 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1359 | 15.99 | 16.1 | 16.5 |
| 2 | 1058 | 17.69 | 16.4 | 17.7 |
| 3 | 1582 | 18.47 | 17.4 | 18.2 |
| 4 | 20 | 26.66 | 19.45 | 67.1 |
| 5 | 30 | 24.88 | 20.4 | 28.2 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.2 | 57.0 | 755 | 20.2-20.8 | 0.6 |
| 134 | 71317 | 30.9 | 76.6 | 827 | 30.9-32.1 | 1.2 |
| 32 | 73946 | 43.8 | 94.1 | 1095 | 43.8-45.0 | 1.3 |
| 39 | 76354 | 63.9 | 109.1 | 807 | 64.1-64.1 | 0.2 |
| 114 | 100237 | 81.1 | 126.4 | 1011 | 81.1-81.4 | 0.3 |
| 48 | 105283 | 101.2 | 139.2 | 749 | 101.2-101.2 | -0.0 |
| 86 | 117763 | 119.1 | 163.4 | 862 | 119.1-120.0 | 0.8 |
| 147 | 120930 | 143.2 | 190.2 | 924 | 143.1-143.5 | 0.3 |
| 43 | 180141 | 178.7 | 212.9 | 833 | 178.7-178.7 | -0.0 |
| 14 | 208723 | 224.5 | 239.0 | 888 | 224.5-224.5 | -0.0 |

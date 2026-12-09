# Critical path — results/a100pod/20261210/w03-k3-next-i18-sib-pin-1

Traced engine span 279.8 s (client makespan 280.3 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 1018 | 170.3 | 60.9% | 1087843 | 2584 | 4.3 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 1536 | 44.7 | 16.0% | 0 | 4427 | 2.8 |
| prefill-only | 20 | 19.2 | 6.9% | 150498 | 0 | 0.0 |
| decode-only, nothing waiting | 1036 | 17.8 | 6.4% | 0 | 1809 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 201 | 12.4 | 4.4% | 0 | 600 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 77 | 9.1 | 3.3% | 0 | 168 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 282 | 6.2 | 2.2% | 0 | 535 | 2.1 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 595 | 17.67 | 15.6 | 17.9 |
| 2 | 862 | 30.82 | 17.2 | 171.1 |
| 3 | 1514 | 32.87 | 16.9 | 165.7 |
| 4 | 127 | 19.4 | 17.9 | 24.5 |
| 5 | 34 | 30.06 | 20.85 | 29.9 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.0 | 78.4 | 899 | 20.0-20.5 | 0.5 |
| 134 | 71317 | 29.6 | 90.0 | 955 | 29.6-31.1 | 1.5 |
| 32 | 73946 | 44.6 | 99.1 | 890 | 44.9-47.1 | 2.4 |
| 39 | 76354 | 76.4 | 146.0 | 774 | 80.2-80.2 | 3.7 |
| 114 | 100237 | 92.5 | 175.3 | 969 | 92.5-92.8 | 0.3 |
| 48 | 105283 | 118.2 | 170.7 | 777 | 118.2-119.5 | 1.2 |
| 86 | 117763 | 150.3 | 243.1 | 1065 | 150.2-150.2 | -0.0 |
| 147 | 120930 | 174.6 | 254.5 | 661 | 174.5-174.8 | 0.3 |
| 43 | 180141 | 211.9 | 275.2 | 1148 | 211.9-211.9 | -0.0 |
| 14 | 208723 | 263.1 | 280.3 | 1004 | 263.1-263.1 | -0.0 |

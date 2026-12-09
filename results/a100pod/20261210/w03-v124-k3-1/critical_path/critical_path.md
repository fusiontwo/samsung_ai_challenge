# Critical path — results/a100pod/20261210/w03-v124-k3-1

Traced engine span 244.8 s (client makespan 245.0 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 1032 | 166.6 | 68.0% | 1086289 | 2693 | 4.2 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 1765 | 35.5 | 14.5% | 0 | 4509 | 7.0 |
| prefill-only | 20 | 18.6 | 7.6% | 152052 | 0 | 0.0 |
| decode-only, nothing waiting | 968 | 16.3 | 6.6% | 0 | 1401 | 0.6 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 83 | 3.9 | 1.6% | 0 | 125 | 0.7 |
| decode-only, blocked, held (S3, all waiting) | 222 | 3.8 | 1.6% | 0 | 619 | 0.1 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 4 | 0.1 | 0.0% | 0 | 8 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 929 | 17.45 | 16.1 | 16.5 |
| 2 | 648 | 22.44 | 17.15 | 82.9 |
| 3 | 1435 | 18.56 | 15.7 | 17.8 |
| 4 | 11 | 24.47 | 17.7 | 24.5 |
| 5 | 17 | 28.03 | 21.3 | 30.4 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 18.9 | 61.4 | 783 | 19.7-21.3 | 2.4 |
| 32 | 73946 | 29.8 | 71.0 | 798 | 30.3-31.9 | 2.1 |
| 134 | 71317 | 42.1 | 95.5 | 953 | 42.1-42.8 | 0.7 |
| 39 | 76354 | 63.2 | 120.5 | 863 | 63.2-64.9 | 1.7 |
| 114 | 100237 | 82.1 | 143.8 | 979 | 82.3-84.2 | 2.1 |
| 48 | 105283 | 100.6 | 157.2 | 859 | 100.6-102.0 | 1.4 |
| 86 | 117763 | 125.7 | 208.5 | 857 | 125.7-125.7 | -0.0 |
| 147 | 120930 | 147.6 | 220.8 | 654 | 147.6-148.6 | 1.0 |
| 43 | 180141 | 187.5 | 235.5 | 717 | 187.5-188.7 | 1.2 |
| 14 | 208723 | 229.3 | 245.0 | 936 | 229.3-229.3 | -0.0 |

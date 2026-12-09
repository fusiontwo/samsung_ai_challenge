# Critical path — results/a100pod/20261210/w03-next-i18-1

Traced engine span 248.5 s (client makespan 249.0 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 775 | 147.6 | 59.4% | 1036913 | 1427 | 14.1 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2698 | 49.7 | 20.0% | 0 | 6127 | 4.0 |
| prefill-only | 28 | 28.9 | 11.6% | 202580 | 0 | 0.0 |
| decode-only, nothing waiting | 774 | 12.7 | 5.1% | 0 | 854 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 520 | 8.7 | 3.5% | 0 | 527 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 30 | 0.6 | 0.3% | 0 | 74 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 8 | 0.2 | 0.1% | 0 | 14 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1656 | 16.99 | 15.7 | 16.3 |
| 2 | 1236 | 17.64 | 15.7 | 17.0 |
| 3 | 1104 | 18.16 | 17.0 | 17.9 |
| 4 | 8 | 20.34 | 18.55 | 23.4 |
| 5 | 24 | 23.68 | 22.75 | 28.1 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 19.2 | 52.1 | 658 | 20.0-22.5 | 3.2 |
| 134 | 71317 | 29.7 | 77.5 | 993 | 29.8-31.3 | 1.6 |
| 32 | 73946 | 44.1 | 91.2 | 954 | 44.1-63.4 | 19.3 |
| 39 | 76354 | 63.4 | 104.6 | 809 | 63.9-65.9 | 2.6 |
| 114 | 100237 | 82.5 | 136.4 | 950 | 82.8-84.7 | 2.2 |
| 48 | 105283 | 100.3 | 122.7 | 666 | 105.7-105.7 | 5.4 |
| 86 | 117763 | 126.1 | 190.2 | 873 | 126.1-126.1 | -0.0 |
| 147 | 120930 | 147.1 | 171.1 | 659 | 147.3-149.4 | 2.4 |
| 43 | 180141 | 186.3 | 225.9 | 738 | 186.3-186.3 | -0.0 |
| 14 | 208723 | 236.9 | 249.0 | 742 | 236.9-236.9 | -0.0 |

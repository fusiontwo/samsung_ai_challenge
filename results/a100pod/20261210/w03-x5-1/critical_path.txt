# Critical path — results/a100pod/20261210/w03-x5-1

Traced engine span 239.6 s (client makespan 240.1 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 145 | 99.0 | 41.3% | 950567 | 232 | 5.1 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 3329 | 57.9 | 24.2% | 0 | 7041 | 1.4 |
| prefill-only | 41 | 44.6 | 18.6% | 287774 | 0 | 0.0 |
| decode-only, nothing waiting | 989 | 16.1 | 6.7% | 0 | 1047 | 0.5 |
| decode-only, blocked, held (S3, all waiting) | 771 | 13.3 | 5.6% | 0 | 771 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 246 | 7.0 | 2.9% | 0 | 426 | 1.1 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 78 | 1.7 | 0.7% | 0 | 178 | 0.1 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2405 | 16.88 | 15.7 | 16.4 |
| 2 | 2057 | 17.66 | 15.6 | 16.4 |
| 3 | 894 | 18.12 | 16.5 | 17.9 |
| 4 | 13 | 19.82 | 20.1 | 23.3 |
| 5 | 41 | 21.15 | 20.1 | 28.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.1 | 46.1 | 777 | 20.1-21.6 | 1.5 |
| 134 | 71317 | 29.6 | 68.0 | 1059 | 29.6-29.6 | -0.0 |
| 32 | 73946 | 49.9 | 96.7 | 932 | 49.9-49.9 | -0.0 |
| 39 | 76354 | 59.3 | 87.4 | 812 | 60.3-60.3 | 1.1 |
| 114 | 100237 | 76.0 | 112.2 | 962 | 76.0-77.7 | 1.7 |
| 48 | 105283 | 99.1 | 128.9 | 678 | 99.1-99.1 | -0.0 |
| 86 | 117763 | 119.9 | 151.4 | 809 | 119.9-119.9 | -0.0 |
| 147 | 120930 | 139.3 | 174.5 | 957 | 139.3-139.6 | 0.3 |
| 43 | 180141 | 180.2 | 203.6 | 793 | 180.2-180.2 | -0.0 |
| 14 | 208723 | 224.6 | 240.1 | 935 | 224.5-224.6 | -0.0 |

# Critical path — results/a100pod/20261210/w03-next-nooc-1

Traced engine span 241.6 s (client makespan 242.2 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 385 | 112.1 | 46.4% | 940874 | 873 | 3.7 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 2979 | 53.7 | 22.2% | 0 | 7302 | 4.8 |
| prefill-only | 49 | 49.6 | 20.5% | 364923 | 0 | 0.0 |
| decode-only, nothing waiting | 1132 | 18.5 | 7.7% | 0 | 1212 | 0.5 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 230 | 7.1 | 2.9% | 0 | 411 | 1.8 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 30 | 0.6 | 0.2% | 0 | 73 | 0.0 |
| empty/idle (waiting>0) | 1 | 0.1 | 0.0% | 0 | 0 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1603 | 16.39 | 16.1 | 16.4 |
| 2 | 1251 | 18.32 | 16.1 | 18.0 |
| 3 | 1211 | 19.29 | 17.4 | 18.3 |
| 4 | 262 | 17.83 | 17.7 | 18.7 |
| 5 | 42 | 21.75 | 20.2 | 28.2 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 21.2 | 57.6 | 675 | 19.1-21.7 | 0.5 |
| 134 | 71317 | 30.7 | 88.5 | 1001 | 30.8-32.2 | 1.5 |
| 32 | 73946 | 42.8 | 89.7 | 976 | 43.1-44.3 | 1.5 |
| 39 | 76354 | 67.0 | 112.2 | 940 | 67.3-67.3 | 0.2 |
| 114 | 100237 | 84.2 | 129.4 | 950 | 91.5-92.3 | 8.1 |
| 48 | 105283 | 103.9 | 147.6 | 913 | 103.9-103.9 | -0.0 |
| 86 | 117763 | 126.0 | 154.5 | 733 | 126.0-126.9 | 0.9 |
| 147 | 120930 | 149.0 | 189.2 | 864 | 149.0-149.3 | 0.3 |
| 43 | 180141 | 180.0 | 192.5 | 738 | 180.0-180.0 | -0.0 |
| 14 | 208723 | 224.3 | 242.2 | 1100 | 224.3-224.3 | -0.0 |

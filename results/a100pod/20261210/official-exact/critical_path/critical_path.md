# Critical path — results/a100pod/20261210/official-exact

Traced engine span 549.6 s (client makespan 54.3 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| prefill-only | 187 | 402.1 | 73.2% | 1160699 | 0 | 0.0 |
| decode-only, nothing waiting | 8658 | 127.5 | 23.2% | 0 | 8777 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 812 | 13.0 | 2.4% | 0 | 812 | 0.0 |
| mixed | 30 | 6.7 | 1.2% | 77618 | 30 | 0.0 |
| empty/idle | 31 | 0.2 | 0.0% | 0 | 0 | 0.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2 | 0.0 | 0.0% | 0 | 2 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 9396 | 14.81 | 14.4 | 16.1 |
| 2 | 44 | 16.99 | 16.45 | 18.5 |
| 3 | 26 | 18.96 | 21.65 | 22.2 |
| 4 | 1 | 25.5 | 25.5 | 25.5 |
| 5 | 5 | 26.56 | 27.6 | 27.8 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 134 | 71337 | 7.2 | 21.6 | 932 | 0.2-2.7 | -4.4 |
| 39 | 76396 | 7.7 | 21.6 | 943 | 0.3-0.4 | -7.3 |
| 114 | 100256 | 11.1 | 25.6 | 896 | 0.3-6.1 | -5.1 |
| 48 | 105263 | 11.6 | 21.4 | 689 | 0.3-0.4 | -11.2 |
| 86 | 117791 | 13.4 | 28.2 | 894 | 0.3-0.6 | -12.8 |
| 147 | 120873 | 14.2 | 25.5 | 763 | 0.4-3.5 | -10.7 |
| 5 | 144726 | 18.9 | 31.9 | 782 | 0.4-18.2 | -0.7 |
| 43 | 180116 | 24.6 | 38.8 | 789 | 0.4-2.0 | -22.6 |
| 32 | 73922 | 28.5 | 42.0 | 921 | 0.3-12.5 | -16.0 |
| 14 | 208710 | 32.0 | 54.3 | 953 | 10.0-24.4 | -7.5 |

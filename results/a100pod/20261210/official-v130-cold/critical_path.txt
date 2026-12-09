# Critical path — results/a100pod/20261210/official-v130-cold

Traced engine span 550.5 s (client makespan 57.7 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| prefill-only | 187 | 399.3 | 72.5% | 1160699 | 0 | 0.0 |
| decode-only, nothing waiting | 8676 | 127.8 | 23.2% | 0 | 8795 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 1013 | 16.3 | 3.0% | 0 | 1013 | 0.0 |
| mixed | 31 | 6.9 | 1.3% | 77618 | 31 | 0.0 |
| empty/idle | 31 | 0.2 | 0.0% | 0 | 0 | 0.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2 | 0.0 | 0.0% | 0 | 2 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 9615 | 14.84 | 14.4 | 16.2 |
| 2 | 44 | 16.95 | 16.5 | 18.5 |
| 3 | 26 | 19.02 | 21.45 | 22.2 |
| 4 | 1 | 25.9 | 25.9 | 25.9 |
| 5 | 5 | 26.82 | 27.7 | 28.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 134 | 71337 | 7.2 | 22.0 | 966 | 0.2-2.7 | -4.4 |
| 39 | 76396 | 7.7 | 21.1 | 897 | 0.3-0.5 | -7.2 |
| 114 | 100256 | 11.2 | 25.5 | 892 | 0.3-6.1 | -5.1 |
| 48 | 105263 | 11.5 | 23.6 | 853 | 0.3-0.3 | -11.1 |
| 86 | 117791 | 13.4 | 27.0 | 804 | 0.2-0.6 | -12.8 |
| 147 | 120873 | 14.2 | 24.7 | 705 | 0.4-3.5 | -10.7 |
| 5 | 144726 | 20.1 | 32.7 | 758 | 0.4-19.4 | -0.7 |
| 43 | 180116 | 24.5 | 39.2 | 824 | 0.4-1.9 | -22.6 |
| 32 | 73922 | 31.9 | 45.5 | 932 | 0.3-15.9 | -16.0 |
| 14 | 208710 | 32.1 | 57.7 | 1151 | 10.1-24.5 | -7.5 |

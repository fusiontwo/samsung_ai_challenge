# Critical path — results/a100pod/20261209/w03-v122oc

Traced engine span 216.3 s (client makespan 216.7 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 448 | 114.1 | 52.7% | 1038001 | 992 | 8.6 |
| decode-only, blocked, kv-full | 2367 | 39.6 | 18.3% | 0 | 5658 | 1.2 |
| prefill-only | 28 | 26.1 | 12.1% | 205844 | 0 | 0.0 |
| decode-only, nothing waiting | 1173 | 18.4 | 8.5% | 0 | 1253 | 0.5 |
| decode-only, blocked, kv-free | 853 | 18.2 | 8.4% | 0 | 1640 | 4.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1756 | 15.83 | 15.5 | 15.8 |
| 2 | 1180 | 17.66 | 15.1 | 17.7 |
| 3 | 1414 | 17.83 | 16.7 | 17.3 |
| 4 | 18 | 46.32 | 22.35 | 85.9 |
| 5 | 24 | 26.45 | 24.7 | 27.5 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 17.1 | 48.9 | 641 | 17.9-19.5 | 2.4 |
| 32 | 73946 | 27.7 | 68.8 | 915 | 27.9-29.2 | 1.4 |
| 134 | 71317 | 37.1 | 79.7 | 902 | 37.1-37.8 | 0.7 |
| 39 | 76354 | 54.4 | 98.8 | 866 | 54.6-54.6 | 0.2 |
| 114 | 100237 | 72.5 | 127.0 | 1034 | 72.4-74.1 | 1.6 |
| 48 | 105283 | 88.7 | 112.6 | 652 | 89.0-90.1 | 1.4 |
| 86 | 117763 | 107.7 | 136.2 | 944 | 109.9-140.3 | 32.6 |
| 147 | 120930 | 129.1 | 167.4 | 772 | 129.1-129.3 | 0.2 |
| 43 | 180141 | 159.8 | 188.6 | 696 | 159.8-159.8 | -0.0 |
| 14 | 208723 | 198.9 | 216.7 | 1141 | 198.9-198.9 | -0.0 |

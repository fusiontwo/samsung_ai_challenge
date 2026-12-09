# Critical path — results/a100pod/20261209/w03-v122oc-k4

Traced engine span 251.8 s (client makespan 252.1 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 1332 | 128.3 | 51.0% | 1032497 | 2562 | 2.5 |
| decode-only, blocked, kv-full | 2397 | 42.5 | 16.9% | 0 | 4616 | 2.3 |
| decode-only, blocked, kv-free | 1128 | 39.9 | 15.9% | 0 | 2086 | 6.0 |
| prefill-only | 30 | 26.4 | 10.5% | 205844 | 0 | 0.0 |
| decode-only, nothing waiting | 933 | 14.7 | 5.8% | 0 | 1013 | 0.5 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2302 | 18.0 | 15.0 | 16.7 |
| 2 | 1142 | 27.04 | 15.1 | 85.3 |
| 3 | 947 | 23.08 | 16.7 | 71.8 |
| 4 | 40 | 25.62 | 17.7 | 71.4 |
| 5 | 25 | 22.08 | 20.5 | 27.3 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 17.0 | 55.6 | 906 | 17.9-19.9 | 2.9 |
| 32 | 73946 | 32.2 | 75.2 | 998 | 32.8-35.4 | 3.2 |
| 134 | 71317 | 44.4 | 86.6 | 936 | 44.4-46.4 | 2.0 |
| 39 | 76354 | 61.1 | 107.9 | 830 | 61.3-61.3 | 0.1 |
| 114 | 100237 | 77.8 | 132.5 | 1024 | 78.2-80.6 | 2.8 |
| 48 | 105283 | 98.3 | 123.2 | 624 | 98.3-101.6 | 3.2 |
| 86 | 117763 | 125.2 | 174.1 | 948 | 125.1-125.1 | -0.0 |
| 147 | 120930 | 147.2 | 195.1 | 931 | 147.2-150.6 | 3.4 |
| 43 | 180141 | 187.3 | 227.5 | 1200 | 187.2-187.2 | -0.0 |
| 14 | 208723 | 237.9 | 252.1 | 901 | 237.9-237.9 | -0.0 |

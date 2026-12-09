# Critical path — results/a100pod/20261209/w03-v122-r2

Traced engine span 218.5 s (client makespan 218.8 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 391 | 114.3 | 52.3% | 1040241 | 913 | 8.1 |
| decode-only, blocked, kv-full | 2516 | 42.6 | 19.5% | 0 | 6234 | 1.8 |
| prefill-only | 28 | 26.7 | 12.2% | 205844 | 0 | 0.0 |
| decode-only, blocked, kv-free | 841 | 19.2 | 8.8% | 0 | 1528 | 4.2 |
| decode-only, nothing waiting | 1001 | 15.7 | 7.2% | 0 | 1081 | 0.6 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1400 | 16.79 | 15.5 | 15.7 |
| 2 | 1494 | 16.77 | 15.6 | 16.8 |
| 3 | 1412 | 18.48 | 16.7 | 17.5 |
| 4 | 34 | 29.55 | 17.7 | 89.6 |
| 5 | 16 | 31.02 | 25.85 | 72.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 17.3 | 51.5 | 783 | 18.3-20.7 | 3.3 |
| 32 | 73946 | 27.7 | 71.6 | 909 | 28.2-29.3 | 1.6 |
| 134 | 71317 | 40.3 | 85.3 | 919 | 40.3-41.5 | 1.2 |
| 39 | 76354 | 57.7 | 102.1 | 837 | 58.0-59.0 | 1.2 |
| 114 | 100237 | 75.4 | 128.8 | 1031 | 75.4-77.1 | 1.8 |
| 48 | 105283 | 92.0 | 115.4 | 645 | 92.0-92.7 | 0.7 |
| 86 | 117763 | 111.2 | 137.6 | 776 | 112.8-141.8 | 30.5 |
| 147 | 120930 | 130.9 | 175.4 | 1107 | 130.9-131.1 | 0.2 |
| 43 | 180141 | 161.8 | 193.1 | 799 | 161.8-161.8 | -0.0 |
| 14 | 208723 | 203.6 | 218.8 | 969 | 203.6-203.6 | -0.0 |

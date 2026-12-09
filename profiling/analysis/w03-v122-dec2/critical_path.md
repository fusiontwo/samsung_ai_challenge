# Critical path — results/a100pod/20261209/w03-v122-dec2

Traced engine span 217.5 s (client makespan 216.9 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 346 | 115.5 | 53.1% | 1037021 | 785 | 11.3 |
| decode-only, blocked, kv-full | 2813 | 45.4 | 20.9% | 0 | 6391 | 2.7 |
| prefill-only | 28 | 28.6 | 13.1% | 205844 | 0 | 0.3 |
| decode-only, nothing waiting | 999 | 15.1 | 6.9% | 0 | 1079 | 0.4 |
| decode-only, blocked, kv-free | 436 | 12.9 | 5.9% | 0 | 856 | 4.6 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1698 | 16.88 | 14.9 | 15.4 |
| 2 | 1077 | 17.19 | 15.2 | 16.8 |
| 3 | 1435 | 16.14 | 15.4 | 16.2 |
| 4 | 11 | 17.34 | 16.5 | 21.0 |
| 5 | 24 | 20.85 | 20.1 | 24.3 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 18.4 | 48.9 | 694 | 19.6-21.4 | 3.1 |
| 32 | 73946 | 29.9 | 68.1 | 896 | 30.5-31.5 | 1.6 |
| 134 | 71317 | 41.4 | 79.3 | 793 | 41.4-129.1 | 87.6 |
| 39 | 76354 | 55.8 | 94.7 | 855 | 129.9-131.2 | 75.5 |
| 114 | 100237 | 75.9 | 125.0 | 1055 | 133.3-168.8 | 92.8 |
| 48 | 105283 | 87.2 | 109.2 | 702 | 95.7-95.8 | 8.6 |
| 86 | 117763 | 106.1 | 146.3 | 836 | 109.8-109.8 | 3.7 |
| 147 | 120930 | 127.2 | 163.7 | 598 | 127.2-127.6 | 0.4 |
| 43 | 180141 | 160.6 | 191.8 | 735 | 160.6-160.6 | -0.0 |
| 14 | 208723 | 202.3 | 216.9 | 967 | 202.3-202.3 | -0.0 |

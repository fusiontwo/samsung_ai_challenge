# Critical path — results/a100pod/20261209/w03-v122oc-k6

Traced engine span 230.7 s (client makespan 231.0 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 1026 | 133.2 | 57.7% | 1034918 | 2074 | 2.3 |
| decode-only, blocked, kv-full | 2314 | 37.7 | 16.3% | 0 | 5183 | 1.5 |
| prefill-only | 28 | 26.1 | 11.3% | 205844 | 0 | 0.0 |
| decode-only, blocked, kv-free | 625 | 17.5 | 7.6% | 0 | 845 | 5.8 |
| decode-only, nothing waiting | 1035 | 16.3 | 7.0% | 0 | 1115 | 0.5 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1845 | 16.89 | 15.4 | 15.7 |
| 2 | 1170 | 18.93 | 15.1 | 17.7 |
| 3 | 905 | 18.42 | 16.2 | 17.8 |
| 4 | 27 | 28.19 | 17.7 | 72.7 |
| 5 | 27 | 25.23 | 20.1 | 27.1 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 17.0 | 51.5 | 717 | 17.7-20.2 | 3.2 |
| 32 | 73946 | 31.3 | 73.4 | 835 | 31.3-32.5 | 1.2 |
| 134 | 71317 | 45.0 | 88.9 | 886 | 45.0-45.0 | -0.0 |
| 39 | 76354 | 57.5 | 103.3 | 883 | 57.5-58.6 | 1.1 |
| 114 | 100237 | 77.1 | 115.6 | 880 | 77.1-79.0 | 1.9 |
| 48 | 105283 | 95.5 | 127.8 | 706 | 95.5-96.2 | 0.7 |
| 86 | 117763 | 115.8 | 162.2 | 743 | 116.2-117.4 | 1.6 |
| 147 | 120930 | 141.6 | 184.2 | 844 | 142.1-144.1 | 2.5 |
| 43 | 180141 | 175.4 | 205.0 | 739 | 175.4-175.4 | -0.0 |
| 14 | 208723 | 215.3 | 231.0 | 1003 | 215.3-215.3 | -0.0 |

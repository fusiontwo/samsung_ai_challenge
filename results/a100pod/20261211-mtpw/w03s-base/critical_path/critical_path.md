# Critical path — results/a100pod/20261211-mtpw/w03s-base

Traced engine span 239.7 s (client makespan 240.3 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 147 | 98.2 | 109.4 | 45.6% | 950696 | 236 | 5.4 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 3289 | 57.5 | 51.5 | 21.5% | 0 | 6993 | 2.1 |
| prefill-only | 44 | 45.0 | 45.2 | 18.8% | 287621 | 0 | 0.0 |
| decode-only, nothing waiting | 838 | 13.8 | 13.8 | 5.8% | 0 | 929 | 0.4 |
| decode-only, blocked, held (S3, all waiting) | 750 | 13.2 | 11.8 | 4.9% | 0 | 750 | 0.1 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 419 | 9.9 | 6.3 | 2.6% | 0 | 705 | 1.4 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 107 | 2.2 | 1.9 | 0.8% | 0 | 237 | 0.2 |
| empty/idle | 1 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 11.4 s of 98 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2269 | 15.52 | 15.6 | 16.5 |
| 2 | 2226 | 15.5 | 15.5 | 16.3 |
| 3 | 819 | 16.57 | 16.4 | 18.5 |
| 4 | 31 | 20.96 | 19.5 | 25.5 |
| 5 | 41 | 20.12 | 20.3 | 25.4 |
| 6 | 7 | 31.9 | 32.4 | 32.8 |
| 7 | 9 | 23.91 | 24.9 | 26.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 19.9 | 46.6 | 807 | 19.9-20.9 | 1.0 |
| 134 | 71337 | 30.1 | 67.4 | 990 | 30.1-30.1 | -0.0 |
| 32 | 73922 | 49.5 | 88.8 | 966 | 49.5-49.5 | -0.0 |
| 39 | 76396 | 60.2 | 97.5 | 829 | 61.1-61.1 | 0.9 |
| 114 | 100256 | 76.3 | 113.1 | 989 | 76.3-78.6 | 2.3 |
| 48 | 105263 | 100.3 | 131.0 | 762 | 100.3-100.3 | -0.0 |
| 86 | 117791 | 120.9 | 153.7 | 910 | 120.9-120.9 | -0.0 |
| 147 | 120873 | 141.4 | 176.1 | 936 | 141.4-141.7 | 0.3 |
| 43 | 180116 | 182.1 | 205.7 | 787 | 182.0-182.1 | -0.0 |
| 14 | 208710 | 227.1 | 240.3 | 814 | 227.1-227.1 | -0.0 |

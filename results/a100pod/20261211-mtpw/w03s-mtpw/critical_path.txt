# Critical path — results/a100pod/20261211-mtpw/w03s-mtpw

Traced engine span 210.4 s (client makespan 211.0 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefill-only | 184 | 137.5 | 154.6 | 73.5% | 1238866 | 0 | 5.3 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 1750 | 39.8 | 31.5 | 15.0% | 0 | 8778 | 0.3 |
| decode-only, nothing waiting | 484 | 9.3 | 9.3 | 4.4% | 0 | 1560 | 0.1 |
| decode-only, blocked, held (S3, all waiting) | 417 | 9.3 | 7.7 | 3.7% | 0 | 1251 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 360 | 14.0 | 6.7 | 3.2% | 0 | 1953 | 0.1 |
| empty/idle (waiting>0) | 1 | 0.6 | 0.6 | 0.3% | 0 | 0 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 17.1 s of 101 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 1705 | 18.12 | 18.2 | 20.2 |
| 2 | 1156 | 18.28 | 18.3 | 20.7 |
| 3 | 128 | 19.85 | 19.0 | 24.9 |
| 4 | 5 | 27.28 | 25.5 | 27.8 |
| 5 | 7 | 30.46 | 29.2 | 37.9 |
| 6 | 7 | 35.71 | 35.7 | 38.2 |
| 7 | 2 | 25.6 | 25.6 | 25.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 19.9 | 35.9 | 633 | 19.8-20.3 | 0.4 |
| 134 | 71337 | 28.2 | 52.3 | 816 | 28.2-28.4 | 0.3 |
| 32 | 73922 | 42.1 | 69.2 | 976 | 42.1-42.1 | -0.0 |
| 39 | 76396 | 50.7 | 80.7 | 1133 | 53.3-54.0 | 3.3 |
| 114 | 100256 | 71.8 | 109.0 | 1077 | 71.8-72.7 | 0.9 |
| 48 | 105263 | 86.6 | 97.3 | 759 | 86.6-87.1 | 0.6 |
| 86 | 117791 | 107.8 | 128.9 | 793 | 107.8-108.0 | 0.2 |
| 147 | 120873 | 129.9 | 152.9 | 740 | 129.9-130.1 | 0.2 |
| 43 | 180116 | 162.2 | 178.0 | 877 | 162.2-162.2 | -0.0 |
| 14 | 208710 | 202.3 | 211.0 | 988 | 202.2-202.2 | -0.0 |

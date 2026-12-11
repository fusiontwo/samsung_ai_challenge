# Critical path — results/a100pod/20261211-exact/burst-control

Traced engine span 231.3 s (client makespan 231.8 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 149 | 99.4 | 107.9 | 46.6% | 953960 | 239 | 5.4 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2966 | 50.6 | 46.0 | 19.9% | 0 | 6322 | 2.4 |
| prefill-only | 42 | 43.4 | 43.6 | 18.8% | 284357 | 0 | 0.0 |
| decode-only, nothing waiting | 950 | 15.6 | 15.6 | 6.7% | 0 | 1041 | 0.6 |
| decode-only, blocked, held (S3, all waiting) | 667 | 11.5 | 10.4 | 4.5% | 0 | 667 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 402 | 8.7 | 6.0 | 2.6% | 0 | 674 | 1.5 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 107 | 2.1 | 1.9 | 0.8% | 0 | 237 | 0.6 |
| empty/idle | 1 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 8.6 s of 102 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2224 | 15.53 | 15.6 | 16.6 |
| 2 | 2055 | 15.34 | 15.4 | 16.1 |
| 3 | 725 | 16.4 | 16.3 | 17.7 |
| 4 | 31 | 20.7 | 19.5 | 25.0 |
| 5 | 39 | 19.84 | 20.0 | 25.2 |
| 6 | 8 | 30.26 | 31.45 | 32.3 |
| 7 | 9 | 23.51 | 24.6 | 25.7 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 19.7 | 44.7 | 719 | 19.6-20.6 | 1.0 |
| 134 | 71337 | 29.6 | 65.4 | 914 | 29.6-29.6 | -0.0 |
| 32 | 73922 | 47.4 | 84.6 | 864 | 47.4-47.4 | -0.0 |
| 39 | 76396 | 58.0 | 94.0 | 789 | 58.8-58.8 | 0.8 |
| 114 | 100256 | 73.9 | 109.4 | 945 | 73.9-76.3 | 2.3 |
| 48 | 105263 | 96.7 | 129.1 | 894 | 96.7-96.7 | -0.0 |
| 86 | 117791 | 116.9 | 147.2 | 770 | 116.9-116.9 | -0.0 |
| 147 | 120873 | 139.2 | 168.8 | 597 | 139.2-139.5 | 0.3 |
| 43 | 180116 | 173.9 | 196.1 | 703 | 173.8-173.9 | -0.0 |
| 14 | 208710 | 216.6 | 231.8 | 926 | 216.6-216.6 | -0.0 |

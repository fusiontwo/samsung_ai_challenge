# Critical path — results/a100pod/20261211-s2/mmpp-cand

Traced engine span 330.5 s (client makespan 357.4 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefill-only | 108 | 138.8 | 139.0 | 42.0% | 720656 | 0 | 48.6 |
| decode-only, nothing waiting | 5970 | 91.5 | 88.2 | 26.7% | 0 | 7041 | 3.0 |
| mixed | 102 | 55.7 | 66.1 | 20.0% | 517661 | 108 | 2.2 |
| decode-only, blocked, held (S3, all waiting) | 2251 | 39.7 | 32.8 | 9.9% | 0 | 2624 | 0.9 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 147 | 2.2 | 2.2 | 0.7% | 0 | 190 | 0.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 87 | 1.4 | 1.4 | 0.4% | 0 | 174 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 42 | 1.2 | 0.8 | 0.2% | 0 | 104 | 0.2 |
| empty/idle | 10 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 10.5 s of 84 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 7127 | 14.55 | 14.3 | 16.0 |
| 2 | 1204 | 15.54 | 15.4 | 16.5 |
| 3 | 103 | 17.02 | 17.2 | 20.6 |
| 4 | 36 | 18.51 | 18.85 | 19.5 |
| 5 | 15 | 21.65 | 20.3 | 25.7 |
| 6 | 8 | 20.38 | 20.25 | 22.2 |
| 7 | 3 | 30.03 | 30.6 | 30.6 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 45.0 | 59.5 | 832 | 45.0-52.6 | 7.7 |
| 14 | 208710 | 90.5 | 106.4 | 927 | 90.5-124.2 | 33.7 |
| 32 | 73922 | 131.7 | 145.3 | 917 | 131.7-148.8 | 17.1 |
| 39 | 76396 | 156.8 | 199.7 | 1065 | 158.0-158.0 | 1.1 |
| 43 | 180116 | 193.9 | 217.8 | 800 | 193.9-193.9 | 0.0 |
| 48 | 105263 | 219.5 | 231.5 | 827 | 219.5-219.5 | 0.0 |
| 86 | 117791 | 263.3 | 289.4 | 813 | 264.0-268.4 | 5.0 |
| 114 | 100256 | 283.4 | 300.1 | 1036 | 283.6-293.7 | 10.3 |
| 134 | 71337 | 321.4 | 354.4 | 1200 | 321.4-321.4 | 0.0 |
| 147 | 120873 | 345.1 | 357.4 | 767 | 345.1-346.2 | 1.1 |

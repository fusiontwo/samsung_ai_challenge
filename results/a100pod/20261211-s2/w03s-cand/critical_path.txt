# Critical path — results/a100pod/20261211-s2/w03s-cand

Traced engine span 236.0 s (client makespan 236.5 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 149 | 97.7 | 109.4 | 46.4% | 950696 | 232 | 4.7 |
| prefill-only | 43 | 44.7 | 45.0 | 19.1% | 287621 | 0 | 0.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2816 | 49.8 | 44.5 | 18.8% | 0 | 6233 | 1.4 |
| decode-only, nothing waiting | 1006 | 16.5 | 16.5 | 7.0% | 0 | 1097 | 0.4 |
| decode-only, blocked, held (S3, all waiting) | 683 | 12.2 | 10.7 | 4.6% | 0 | 683 | 0.1 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 526 | 12.7 | 7.9 | 3.4% | 0 | 796 | 1.7 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 109 | 2.3 | 1.9 | 0.8% | 0 | 241 | 0.1 |
| empty/idle | 1 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 11.9 s of 100 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2266 | 15.67 | 15.8 | 16.5 |
| 2 | 2012 | 15.58 | 15.5 | 17.4 |
| 3 | 770 | 16.55 | 16.4 | 18.5 |
| 4 | 34 | 20.59 | 19.5 | 25.2 |
| 5 | 37 | 20.51 | 20.7 | 25.5 |
| 6 | 10 | 28.47 | 30.9 | 32.7 |
| 7 | 7 | 25.4 | 25.7 | 26.9 |
| 8 | 2 | 22.0 | 22.0 | 21.8 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 20.0 | 44.1 | 669 | 20.0-21.0 | 1.0 |
| 134 | 71337 | 30.0 | 66.7 | 924 | 30.0-30.0 | -0.0 |
| 39 | 76396 | 47.8 | 84.6 | 856 | 49.0-49.0 | 1.2 |
| 32 | 73922 | 59.0 | 97.4 | 968 | 59.0-59.0 | -0.0 |
| 114 | 100256 | 74.7 | 104.4 | 823 | 74.7-75.6 | 0.9 |
| 48 | 105263 | 99.9 | 129.7 | 691 | 99.9-99.9 | -0.0 |
| 86 | 117791 | 117.4 | 151.0 | 920 | 117.4-117.4 | -0.0 |
| 147 | 120873 | 140.1 | 170.8 | 669 | 140.1-140.4 | 0.3 |
| 43 | 180116 | 176.8 | 199.4 | 721 | 176.8-176.8 | -0.0 |
| 14 | 208710 | 220.6 | 236.5 | 982 | 220.6-220.6 | -0.0 |

# Critical path — results/a100pod/20261211-exact/burst-exact

Traced engine span 243.6 s (client makespan 244.8 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 139 | 11.0 | 100.2 | 41.1% | 894326 | 202 | 0.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 3609 | 107.3 | 54.2 | 22.2% | 0 | 6012 | 6.8 |
| prefill-only | 51 | 50.5 | 51.5 | 21.1% | 343991 | 0 | 0.0 |
| decode-only, blocked, held (S3, all waiting) | 1015 | 23.3 | 16.4 | 6.7% | 0 | 1015 | 0.6 |
| decode-only, nothing waiting | 694 | 10.2 | 10.1 | 4.1% | 0 | 748 | 0.5 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 612 | 38.3 | 8.9 | 3.7% | 0 | 954 | 1.8 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 141 | 3.0 | 2.4 | 1.0% | 0 | 373 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 90.2 s of 131 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 3400 | 15.23 | 15.4 | 16.2 |
| 2 | 2301 | 14.85 | 15.2 | 15.5 |
| 3 | 181 | 15.13 | 15.5 | 16.6 |
| 4 | 29 | 15.36 | 15.8 | 16.6 |
| 5 | 36 | 20.2 | 20.5 | 25.5 |
| 6 | 5 | 31.5 | 32.5 | 32.6 |
| 7 | 9 | 22.86 | 22.4 | 25.6 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 19.4 | 43.7 | 685 | 19.4-20.4 | 1.0 |
| 134 | 71337 | 29.7 | 63.2 | 803 | 29.6-29.7 | -0.0 |
| 32 | 73922 | 46.7 | 79.8 | 880 | 46.7-46.7 | -0.0 |
| 39 | 76396 | 57.5 | 85.5 | 808 | 58.4-58.4 | 0.9 |
| 114 | 100256 | 80.3 | 115.4 | 1012 | 80.3-81.8 | 1.5 |
| 48 | 105263 | 96.9 | 127.2 | 860 | 96.8-96.8 | -0.0 |
| 86 | 117791 | 123.0 | 154.4 | 766 | 123.0-123.0 | -0.0 |
| 43 | 180116 | 159.5 | 181.5 | 724 | 159.5-159.5 | -0.0 |
| 14 | 208710 | 202.7 | 226.4 | 1045 | 202.7-202.7 | -0.0 |
| 147 | 120873 | 234.7 | 244.8 | 661 | 234.7-235.0 | 0.3 |

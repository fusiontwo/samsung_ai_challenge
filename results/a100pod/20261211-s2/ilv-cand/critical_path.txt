# Critical path — results/a100pod/20261211-s2/ilv-cand

Traced engine span 591.2 s (client makespan 618.1 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| empty/idle | 1803 | 331.0 | 331.0 | 56.0% | 0 | 0 | 223.6 |
| mixed | 147 | 94.0 | 106.0 | 17.9% | 927483 | 195 | 4.9 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 3314 | 56.7 | 51.9 | 8.8% | 0 | 4269 | 0.7 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 3079 | 53.7 | 46.3 | 7.8% | 0 | 4849 | 1.2 |
| prefill-only | 86 | 45.2 | 45.8 | 7.8% | 310834 | 0 | 1.1 |
| decode-only, nothing waiting | 563 | 8.5 | 8.2 | 1.4% | 0 | 563 | 0.5 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 87 | 1.7 | 1.5 | 0.2% | 0 | 99 | 0.2 |
| empty/idle (waiting>0) | 130 | 0.5 | 0.5 | 0.1% | 0 | 0 | 0.0 |

Attribution: 12.7 s of 120 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 4951 | 15.26 | 15.0 | 16.2 |
| 2 | 1447 | 15.26 | 15.3 | 15.7 |
| 3 | 645 | 15.86 | 15.8 | 16.2 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 45.0 | 72.5 | 751 | 221.5-519.7 | 474.7 |
| 14 | 208710 | 86.9 | 111.9 | 1151 | 276.1-528.9 | 442.0 |
| 32 | 73922 | 112.1 | 145.8 | 904 | 124.6-550.4 | 438.3 |
| 39 | 76396 | 121.4 | 145.7 | 782 | 126.7-564.3 | 442.9 |
| 134 | 71337 | 132.2 | 169.0 | 991 | 218.4-611.3 | 479.2 |
| 48 | 105263 | 153.7 | 183.4 | 776 | 153.7-566.1 | 412.4 |
| 114 | 100256 | 170.1 | 199.0 | 970 | 170.9-606.9 | 436.8 |
| 86 | 117791 | 190.3 | 213.4 | 926 | 190.3-598.1 | 407.8 |
| 147 | 120873 | 219.4 | 255.0 | 869 | 220.0-618.1 | 398.7 |
| 43 | 180116 | 259.5 | 274.4 | 796 | 259.5-565.2 | 305.7 |

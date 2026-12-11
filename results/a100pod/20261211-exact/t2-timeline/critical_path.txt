# Critical path — /root/hermes/results/a100pod/20261211-exact/t2-timeline

Traced engine span 239.5 s (client makespan 239.8 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 150 | 97.4 | 109.0 | 45.5% | 953960 | 242 | 1.0 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 3135 | 56.2 | 49.0 | 20.4% | 0 | 6570 | 3.0 |
| prefill-only | 42 | 44.3 | 44.5 | 18.6% | 284357 | 0 | 0.0 |
| decode-only, nothing waiting | 1031 | 17.2 | 17.2 | 7.2% | 0 | 1122 | 0.6 |
| decode-only, blocked, held (S3, all waiting) | 704 | 12.6 | 11.2 | 4.7% | 0 | 704 | 0.1 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 440 | 9.3 | 6.6 | 2.8% | 0 | 753 | 1.8 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 126 | 2.5 | 2.1 | 0.9% | 0 | 243 | 1.2 |
| empty/idle | 1 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 11.8 s of 108 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2513 | 15.75 | 15.8 | 16.6 |
| 2 | 2052 | 15.4 | 15.5 | 16.0 |
| 3 | 785 | 16.57 | 16.4 | 17.8 |
| 4 | 33 | 21.08 | 19.9 | 25.3 |
| 5 | 35 | 19.4 | 19.5 | 22.3 |
| 6 | 8 | 31.64 | 31.35 | 33.1 |
| 7 | 9 | 23.5 | 24.8 | 25.7 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 19.4 | 45.0 | 744 | 19.4-20.3 | 1.0 |
| 134 | 71337 | 29.3 | 65.2 | 897 | 29.3-29.3 | -0.0 |
| 32 | 73922 | 47.8 | 86.3 | 966 | 47.8-47.8 | -0.0 |
| 39 | 76396 | 58.5 | 94.2 | 820 | 59.6-59.6 | 1.1 |
| 114 | 100256 | 74.5 | 109.6 | 946 | 74.5-75.3 | 0.8 |
| 48 | 105263 | 97.6 | 130.7 | 915 | 97.6-97.6 | -0.0 |
| 86 | 117791 | 117.3 | 148.3 | 784 | 117.3-117.3 | -0.0 |
| 147 | 120873 | 140.9 | 173.5 | 757 | 140.9-141.8 | 0.9 |
| 43 | 180116 | 178.7 | 201.7 | 739 | 178.7-178.7 | -0.0 |
| 14 | 208710 | 223.0 | 239.8 | 1007 | 223.0-223.0 | -0.0 |

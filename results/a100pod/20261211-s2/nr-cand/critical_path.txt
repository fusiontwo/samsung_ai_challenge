# Critical path — results/a100pod/20261211-s2/nr-cand

Traced engine span 409.9 s (client makespan 436.7 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefill-only | 195 | 181.4 | 182.0 | 44.4% | 1407923 | 0 | 4.3 |
| mixed | 201 | 140.8 | 154.8 | 37.8% | 1348820 | 221 | 5.9 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2587 | 44.4 | 40.0 | 9.8% | 0 | 4087 | 0.2 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 1316 | 27.0 | 18.9 | 4.6% | 0 | 1347 | 0.3 |
| decode-only, nothing waiting | 669 | 10.5 | 10.4 | 2.5% | 0 | 669 | 0.0 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 241 | 5.6 | 3.6 | 0.9% | 0 | 241 | 0.0 |
| empty/idle (waiting>0) | 3 | 0.2 | 0.2 | 0.0% | 0 | 0 | 0.0 |
| empty/idle | 2 | 0.1 | 0.1 | 0.0% | 0 | 0 | 0.0 |

Attribution: 14.6 s of 168 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 3281 | 14.7 | 14.5 | 15.8 |
| 2 | 1531 | 16.08 | 16.2 | 16.4 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 82 | 86248 | 78.3 | 116.9 | 672 | --- | - |
| 142 | 134650 | 111.4 | 141.0 | 888 | --- | - |
| 147 | 120648 | 129.2 | 158.4 | 911 | --- | - |
| 39 | 76139 | 148.1 | 212.2 | 844 | --- | - |
| 86 | 117536 | 231.8 | 262.2 | 780 | --- | - |
| 5 | 144436 | 252.5 | 279.3 | 709 | --- | - |
| 112 | 116145 | 301.6 | 335.3 | 863 | --- | - |
| 28 | 185021 | 426.8 | 436.7 | 638 | --- | - |
| 83 | 122595 | - | - | None | 41.7-41.7 | - |
| 140 | 155607 | - | - | None | 62.0-62.0 | - |
| 14 | 208696 | - | - | None | 344.5-344.5 | - |
| 43 | 180141 | - | - | None | 288.0-288.0 | - |
| 32 | 73791 | - | - | None | 69.5-69.5 | - |
| 22 | 93413 | - | - | None | 90.7-90.7 | - |
| 29 | 196657 | - | - | None | 372.5-372.5 | - |
| 114 | 100210 | - | - | None | 172.5-172.5 | - |
| 52 | 201058 | - | - | None | 401.5-401.5 | - |
| 123 | 88520 | - | - | None | 161.1-161.1 | - |
| 95 | 85963 | - | - | None | 192.4-192.4 | - |
| 48 | 105110 | - | - | None | 206.4-206.4 | - |
| 134 | 71155 | - | - | None | 183.1-183.1 | - |
| 12 | 93004 | - | - | None | 218.4-218.4 | - |

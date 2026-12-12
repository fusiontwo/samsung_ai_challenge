# Critical path — results/a100pod/20261212-dec-ab/dec-k45-t8

Traced engine span 410.1 s (client makespan 437.2 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefill-only | 189 | 174.3 | 174.8 | 42.6% | 1356923 | 0 | 4.4 |
| mixed | 209 | 141.2 | 163.2 | 39.8% | 1399820 | 458 | 3.9 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2681 | 46.6 | 40.0 | 9.8% | 0 | 8024 | 0.2 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 1668 | 38.5 | 22.5 | 5.5% | 0 | 3414 | 0.1 |
| decode-only, nothing waiting | 634 | 9.4 | 9.3 | 2.3% | 0 | 1268 | 0.0 |
| empty/idle (waiting>0) | 2 | 0.1 | 0.1 | 0.0% | 0 | 0 | 0.0 |
| empty/idle | 2 | 0.1 | 0.1 | 0.0% | 0 | 0 | 0.0 |

Attribution: 22.6 s of 187 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 3611 | 13.81 | 13.7 | 14.8 |
| 2 | 1370 | 16.05 | 16.1 | 16.3 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 82 | 86248 | 77.8 | 117.2 | 705 | --- | - |
| 142 | 134650 | 110.0 | 142.5 | 1167 | --- | - |
| 147 | 120648 | 127.6 | 154.2 | 1021 | --- | - |
| 39 | 76139 | 149.0 | 204.8 | 779 | --- | - |
| 86 | 117536 | 220.5 | 260.3 | 836 | --- | - |
| 5 | 144436 | 252.7 | 280.0 | 737 | --- | - |
| 112 | 116145 | 300.6 | 338.8 | 1200 | --- | - |
| 28 | 185021 | 428.2 | 437.2 | 685 | --- | - |
| 83 | 122595 | - | - | None | 41.6-41.6 | - |
| 140 | 155607 | - | - | None | 61.6-61.6 | - |
| 14 | 208696 | - | - | None | 346.1-346.1 | - |
| 43 | 180141 | - | - | None | 287.1-287.1 | - |
| 32 | 73791 | - | - | None | 69.1-69.1 | - |
| 22 | 93413 | - | - | None | 89.4-89.4 | - |
| 29 | 196657 | - | - | None | 374.0-374.0 | - |
| 114 | 100210 | - | - | None | 181.3-181.3 | - |
| 52 | 201058 | - | - | None | 402.8-402.8 | - |
| 123 | 88520 | - | - | None | 159.2-159.2 | - |
| 95 | 85963 | - | - | None | 194.0-194.0 | - |
| 48 | 105110 | - | - | None | 207.2-207.2 | - |
| 134 | 71155 | - | - | None | 169.2-169.2 | - |
| 12 | 93004 | - | - | None | 231.3-231.3 | - |

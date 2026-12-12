# Critical path — results/a100pod/20261212-dec-ab/dec-t8

Traced engine span 409.3 s (client makespan 436.3 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 219 | 147.0 | 170.3 | 41.6% | 1463586 | 462 | 4.4 |
| prefill-only | 181 | 167.7 | 168.2 | 41.1% | 1293159 | 0 | 4.3 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2510 | 43.9 | 37.0 | 9.0% | 0 | 7034 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 1799 | 41.1 | 24.3 | 5.9% | 0 | 3656 | 0.3 |
| decode-only, nothing waiting | 634 | 9.4 | 9.3 | 2.3% | 0 | 1268 | 0.0 |
| empty/idle (waiting>0) | 2 | 0.1 | 0.1 | 0.0% | 0 | 0 | 0.0 |
| empty/idle | 2 | 0.1 | 0.1 | 0.0% | 0 | 0 | 0.0 |

Attribution: 23.7 s of 198 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 3906 | 13.81 | 13.7 | 14.8 |
| 2 | 1036 | 16.07 | 16.1 | 16.3 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 82 | 86248 | 77.9 | 111.4 | 600 | --- | - |
| 142 | 134650 | 110.0 | 151.9 | 1148 | --- | - |
| 147 | 120648 | 127.5 | 141.0 | 844 | --- | - |
| 39 | 76139 | 147.5 | 210.3 | 868 | --- | - |
| 86 | 117536 | 219.8 | 257.2 | 640 | --- | - |
| 5 | 144436 | 252.3 | 280.5 | 783 | --- | - |
| 112 | 116145 | 300.5 | 338.0 | 1183 | --- | - |
| 28 | 185021 | 427.3 | 436.3 | 685 | --- | - |
| 83 | 122595 | - | - | None | 41.6-41.6 | - |
| 140 | 155607 | - | - | None | 61.6-61.6 | - |
| 14 | 208696 | - | - | None | 345.3-345.3 | - |
| 43 | 180141 | - | - | None | 287.0-287.0 | - |
| 32 | 73791 | - | - | None | 69.1-69.1 | - |
| 22 | 93413 | - | - | None | 89.7-89.7 | - |
| 29 | 196657 | - | - | None | 373.2-373.2 | - |
| 114 | 100210 | - | - | None | 182.2-182.2 | - |
| 52 | 201058 | - | - | None | 402.0-402.0 | - |
| 123 | 88520 | - | - | None | 157.7-157.7 | - |
| 95 | 85963 | - | - | None | 169.8-169.8 | - |
| 48 | 105110 | - | - | None | 204.9-204.9 | - |
| 134 | 71155 | - | - | None | 192.6-192.6 | - |
| 12 | 93004 | - | - | None | 231.0-231.0 | - |

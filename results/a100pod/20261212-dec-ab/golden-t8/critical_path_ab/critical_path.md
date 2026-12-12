# Critical path — results/a100pod/20261212-dec-ab/golden-t8

Traced engine span 407.1 s (client makespan 434.1 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefill-only | 189 | 176.7 | 177.0 | 43.5% | 1355173 | 0 | 5.9 |
| mixed | 211 | 143.0 | 160.9 | 39.5% | 1401568 | 450 | 4.8 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2478 | 42.9 | 38.6 | 9.5% | 0 | 7370 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 1475 | 34.9 | 21.1 | 5.2% | 0 | 3006 | 0.0 |
| decode-only, nothing waiting | 587 | 9.2 | 9.2 | 2.3% | 0 | 1174 | 0.0 |
| empty/idle (waiting>0) | 3 | 0.2 | 0.2 | 0.0% | 0 | 0 | 0.0 |
| empty/idle | 2 | 0.1 | 0.1 | 0.0% | 0 | 0 | 0.0 |

Attribution: 18.2 s of 171 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 3305 | 14.63 | 14.5 | 15.7 |
| 2 | 1235 | 16.62 | 16.7 | 17.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 82 | 86248 | 77.9 | 116.9 | 761 | --- | - |
| 142 | 134650 | 109.9 | 152.1 | 1060 | --- | - |
| 147 | 120648 | 127.5 | 138.5 | 705 | --- | - |
| 39 | 76139 | 146.3 | 206.7 | 797 | --- | - |
| 86 | 117536 | 218.6 | 255.9 | 719 | --- | - |
| 5 | 144436 | 250.5 | 273.0 | 585 | --- | - |
| 112 | 116145 | 296.5 | 332.4 | 1200 | --- | - |
| 28 | 185021 | 425.0 | 434.1 | 633 | --- | - |
| 83 | 122595 | - | - | None | 41.1-41.1 | - |
| 140 | 155607 | - | - | None | 61.7-61.7 | - |
| 14 | 208696 | - | - | None | 342.9-342.9 | - |
| 43 | 180141 | - | - | None | 282.9-282.9 | - |
| 32 | 73791 | - | - | None | 68.5-68.5 | - |
| 22 | 93413 | - | - | None | 89.6-89.6 | - |
| 29 | 196657 | - | - | None | 370.8-370.8 | - |
| 114 | 100210 | - | - | None | 181.2-181.2 | - |
| 52 | 201058 | - | - | None | 399.7-399.7 | - |
| 123 | 88520 | - | - | None | 156.8-156.8 | - |
| 95 | 85963 | - | - | None | 168.5-168.5 | - |
| 48 | 105110 | - | - | None | 203.7-203.7 | - |
| 134 | 71155 | - | - | None | 189.7-189.7 | - |
| 12 | 93004 | - | - | None | 229.4-229.4 | - |

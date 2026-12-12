# Critical path — results/a100pod/20261212-prefill-micro/base-nr-trace

Traced engine span 411.3 s (client makespan 438.4 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 219 | 151.1 | 169.3 | 41.2% | 1477728 | 462 | 4.5 |
| prefill-only | 179 | 166.6 | 167.0 | 40.6% | 1279015 | 0 | 4.9 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 2949 | 51.6 | 45.8 | 11.1% | 0 | 8566 | 0.1 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 1401 | 32.6 | 19.8 | 4.8% | 0 | 2830 | 0.6 |
| decode-only, nothing waiting | 587 | 9.2 | 9.2 | 2.2% | 0 | 1174 | 0.0 |
| empty/idle (waiting>0) | 3 | 0.2 | 0.2 | 0.0% | 0 | 0 | 0.0 |
| empty/idle | 2 | 0.1 | 0.1 | 0.0% | 0 | 0 | 0.0 |

Attribution: 18.6 s of 169 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 3589 | 14.58 | 14.5 | 15.7 |
| 2 | 1348 | 16.65 | 16.7 | 17.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 82 | 86248 | 77.6 | 116.5 | 757 | --- | - |
| 142 | 134650 | 109.6 | 139.2 | 1010 | --- | - |
| 147 | 120648 | 127.1 | 160.3 | 848 | --- | - |
| 39 | 76139 | 158.1 | 228.0 | 921 | --- | - |
| 86 | 117536 | 230.7 | 258.5 | 722 | --- | - |
| 5 | 144436 | 250.8 | 279.3 | 1024 | --- | - |
| 112 | 116145 | 302.6 | 337.2 | 1107 | --- | - |
| 28 | 185021 | 429.3 | 438.4 | 633 | --- | - |
| 83 | 122595 | - | - | None | 41.1-41.1 | - |
| 140 | 155607 | - | - | None | 61.5-61.5 | - |
| 14 | 208696 | - | - | None | 347.7-347.7 | - |
| 43 | 180141 | - | - | None | 289.1-289.1 | - |
| 32 | 73791 | - | - | None | 68.3-68.3 | - |
| 22 | 93413 | - | - | None | 89.4-89.4 | - |
| 29 | 196657 | - | - | None | 375.4-375.4 | - |
| 114 | 100210 | - | - | None | 150.1-150.1 | - |
| 52 | 201058 | - | - | None | 404.1-404.1 | - |
| 123 | 88520 | - | - | None | 168.5-168.5 | - |
| 95 | 85963 | - | - | None | 188.2-188.2 | - |
| 48 | 105110 | - | - | None | 201.9-201.9 | - |
| 134 | 71155 | - | - | None | 177.2-177.2 | - |
| 12 | 93004 | - | - | None | 214.6-214.6 | - |

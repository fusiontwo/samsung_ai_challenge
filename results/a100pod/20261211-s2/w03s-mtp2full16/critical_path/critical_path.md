# Critical path — results/a100pod/20261211-s2/w03s-mtp2full16

Traced engine span 231.8 s (client makespan 232.8 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| prefill-only | 2937 | 230.9 | 230.9 | 99.6% | 1252281 | 0 | 9.6 |
| empty/idle (waiting>0) | 1 | 1.0 | 1.0 | 0.4% | 0 | 0 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 0.0 s of 0 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (main-thread timers (HERMES_SCHED_PROF)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 22.9 | 41.4 | 682 | 22.9-24.4 | 1.5 |
| 134 | 71337 | 33.0 | 59.6 | 867 | 33.0-33.5 | 0.5 |
| 32 | 73922 | 48.2 | 76.1 | 865 | 48.2-48.2 | -0.0 |
| 39 | 76396 | 58.0 | 88.3 | 944 | 60.6-61.5 | 3.5 |
| 114 | 100256 | 79.5 | 121.8 | 1026 | 79.5-80.6 | 1.0 |
| 48 | 105263 | 95.1 | 105.9 | 715 | 95.1-95.8 | 0.6 |
| 86 | 117791 | 118.3 | 140.8 | 774 | 118.3-118.9 | 0.6 |
| 147 | 120873 | 142.3 | 168.5 | 904 | 142.3-142.7 | 0.4 |
| 43 | 180116 | 179.7 | 195.4 | 796 | 179.7-179.7 | -0.0 |
| 14 | 208710 | 224.2 | 232.8 | 939 | 224.2-224.2 | -0.0 |

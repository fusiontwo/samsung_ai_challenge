# Critical path — results/a100pod/20261211-s2/v130-w03s

Traced engine span 249.2 s (client makespan 249.6 s from t0). Exclusive classes:

| class | steps | wall s as logged | wall s attributed | share (attributed) | prefill tok | decode tok | logged wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|---:|
| mixed | 143 | 99.3 | 108.8 | 43.6% | 950696 | 226 | 5.1 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 3725 | 62.2 | 57.9 | 23.2% | 0 | 7716 | 2.0 |
| prefill-only | 41 | 44.6 | 44.7 | 17.9% | 287621 | 0 | 0.0 |
| decode-only, nothing waiting | 1031 | 16.9 | 16.9 | 6.8% | 0 | 1100 | 0.4 |
| decode-only, blocked, held (S3, all waiting) | 958 | 16.7 | 15.0 | 6.0% | 0 | 958 | 0.1 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 273 | 7.6 | 4.2 | 1.7% | 0 | 463 | 1.8 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 107 | 2.1 | 1.8 | 0.7% | 0 | 206 | 0.4 |
| empty/idle | 1 | 0.0 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Attribution: 9.7 s of 85 decode-only steps in front of a prefill-carrying step are the launch of that step and count for it (decode-step model, > 2x (no main-thread timers in this trace)).

Decode-only step wall time (attributed) by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2830 | 15.52 | 15.6 | 16.3 |
| 2 | 2261 | 15.55 | 15.6 | 16.0 |
| 3 | 955 | 16.4 | 16.5 | 17.7 |
| 4 | 10 | 20.45 | 20.9 | 23.3 |
| 5 | 37 | 20.89 | 20.1 | 28.0 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144726 | 19.9 | 44.8 | 709 | 19.9-20.9 | 1.0 |
| 134 | 71337 | 29.1 | 68.3 | 1083 | 29.1-29.1 | -0.0 |
| 39 | 76396 | 48.5 | 95.9 | 965 | 49.5-49.5 | 1.0 |
| 32 | 73922 | 58.5 | 87.2 | 866 | 58.5-58.5 | -0.0 |
| 114 | 100256 | 76.3 | 114.1 | 1078 | 76.3-78.1 | 1.8 |
| 48 | 105263 | 98.7 | 136.3 | 1200 | 98.7-98.7 | -0.0 |
| 86 | 117791 | 121.9 | 154.7 | 900 | 121.9-121.9 | -0.0 |
| 147 | 120873 | 146.7 | 179.7 | 841 | 146.7-147.0 | 0.3 |
| 43 | 180116 | 185.5 | 212.3 | 984 | 185.5-185.5 | -0.0 |
| 14 | 208710 | 233.3 | 249.6 | 985 | 233.3-233.3 | -0.0 |

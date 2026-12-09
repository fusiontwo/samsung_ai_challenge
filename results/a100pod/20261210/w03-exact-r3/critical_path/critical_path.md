# Critical path — results/a100pod/20261210/w03-exact-r3

Traced engine span 241.0 s (client makespan 241.7 s from t0). Exclusive classes:

| class | steps | wall s | share | prefill tok | decode tok | wall s with a short request decoding |
|---|---:|---:|---:|---:|---:|---:|
| mixed | 141 | 97.5 | 40.5% | 950567 | 211 | 4.5 |
| decode-only, blocked, kv-paced (admitted prefill waits for blocks) | 3307 | 57.0 | 23.6% | 0 | 6853 | 0.9 |
| prefill-only | 41 | 44.6 | 18.5% | 287774 | 0 | 0.0 |
| decode-only, nothing waiting | 1115 | 18.2 | 7.5% | 0 | 1173 | 0.4 |
| decode-only, blocked, held (S3, all waiting) | 687 | 12.0 | 5.0% | 0 | 687 | 0.0 |
| decode-only, blocked, policy (S6 budget/sprint, other) | 314 | 10.0 | 4.2% | 0 | 554 | 0.8 |
| decode-only, blocked, kv-admission (head prompt does not fit) | 78 | 1.7 | 0.7% | 0 | 178 | 0.0 |
| empty/idle | 1 | 0.0 | 0.0% | 0 | 0 | 0.0 |

Decode-only step wall time by decode requests in the step:

| decode reqs | steps | mean ms | p50 ms | p95 ms |
|---:|---:|---:|---:|---:|
| 1 | 2531 | 16.98 | 15.8 | 16.5 |
| 2 | 2089 | 19.11 | 15.6 | 16.5 |
| 3 | 826 | 17.29 | 16.5 | 17.9 |
| 4 | 13 | 19.86 | 20.2 | 23.4 |
| 5 | 41 | 21.06 | 20.0 | 28.1 |

Books (leader = en_sum; gap = last sibling first token - leader first token):

| book | prompt tok | leader first s | leader done s | leader out tok | siblings first s | gap s |
|---:|---:|---:|---:|---:|---|---:|
| 5 | 144713 | 20.3 | 47.1 | 842 | 20.3-21.8 | 1.4 |
| 134 | 71317 | 29.4 | 62.0 | 881 | 29.4-29.4 | -0.0 |
| 39 | 76354 | 50.7 | 88.2 | 913 | 51.7-51.7 | 1.0 |
| 32 | 73946 | 60.3 | 88.2 | 830 | 60.3-60.3 | -0.0 |
| 114 | 100237 | 73.9 | 109.6 | 931 | 73.9-74.9 | 0.9 |
| 48 | 105283 | 99.7 | 129.7 | 710 | 99.7-99.7 | -0.0 |
| 86 | 117763 | 117.4 | 149.7 | 862 | 117.4-117.4 | -0.0 |
| 147 | 120930 | 140.1 | 175.3 | 936 | 140.1-140.4 | 0.3 |
| 43 | 180141 | 181.1 | 203.2 | 709 | 181.1-181.1 | -0.0 |
| 14 | 208723 | 224.2 | 241.7 | 1061 | 224.2-224.2 | -0.0 |

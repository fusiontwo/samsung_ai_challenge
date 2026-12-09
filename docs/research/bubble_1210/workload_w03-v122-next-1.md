# Workload characterization - results/a100pod/20261210/w03-v122-next-1

## Request level

| group | n | input tok min / p50 / max | max_tokens | generated min / p50 / max | generated / max_tokens | TTFT s p50 / max | e2e s p50 / max |
|---|---:|---|---:|---|---:|---|---|
| all | 60 | 71051 / 117536 / 208723 | 128/1200 | 4 / 22 / 1023 | 0.52 | 98.7 / 221.4 | 99.4 / 237.1 |
| long output (max_tokens >= 512) | 10 | 71051 / 117536 / 208473 | 1200 | 579 / 941 / 1023 | 0.71 | 98.7 / 221.4 | 139.4 / 237.1 |
| short output | 50 | 71155 / 117603 / 208723 | 128 | 4 / 18 / 52 | 0.14 | 98.7 / 221.4 | 98.7 / 221.9 |

Input tokens 7189701, generated 9501 (prefill : decode = 757 : 1 by tokens); engine: prefix hit 5951360 tokens (82.8% of the input, host tier 117504), computed in prefill 1238341, preempted requests 1.

## Prefix families (offline grouping by book id)

| family | requests | shared prefix tok (min prompt) | leader first token s | members first token s (min - max) | worst member wait after leader s | long-output generated | long-output done s |
|---|---:|---:|---:|---|---:|---:|---:|
| 5 | 6 | 144436 | 21.4 | 19.3 - 21.9 | 0.5 | 579 | 53.4 |
| 134 | 6 | 71051 | 30.7 | 31.2 - 31.8 | 1.0 | 1023 | 91.1 |
| 32 | 6 | 73727 | 42.2 | 42.6 - 43.7 | 1.5 | 834 | 77.7 |
| 39 | 6 | 76139 | 59.5 | 59.8 - 60.0 | 0.5 | 1001 | 110.9 |
| 114 | 6 | 100010 | 81.6 | 81.5 - 83.5 | 2.0 | 941 | 139.4 |
| 48 | 6 | 105032 | 98.7 | 98.7 - 99.9 | 1.2 | 701 | 125.6 |
| 86 | 6 | 117536 | 120.6 | 121.6 - 155.6 | 34.9 | 870 | 150.7 |
| 147 | 6 | 120648 | 141.7 | 141.7 - 142.0 | 0.3 | 943 | 187.1 |
| 43 | 6 | 179868 | 177.5 | 177.5 - 177.5 | -0.0 | 728 | 209.8 |
| 14 | 6 | 208473 | 221.4 | 221.4 - 221.4 | -0.0 | 960 | 237.1 |

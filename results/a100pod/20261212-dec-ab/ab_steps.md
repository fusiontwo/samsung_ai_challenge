| metric | golden | conv_merge | conv_merge_k45 |
|---|---:|---:|---:|
| requests / errors | 22 / 0 | 22 / 0 | 22 / 0 |
| client duration s / QPS | 434.1 / 0.0507 | 436.33 / 0.0504 | 437.19 / 0.0503 |
| accuracy (mean) | 0.7615 | 0.7648 | 0.7728 |
| generated tokens | 6697 | 6988 | 7367 |
| engine span s | 407.05 | 409.29 | 410.12 |
| generated tokens / engine s | 16.45 | 17.07 | 17.96 |
| decode-only 1 row: n / p50 ms / mean ms | 3305 / 14.5 / 19.87 | 3906 / 13.7 / 19.455 | 3611 / 13.7 / 19.315 |
| decode-only 2 row: n / p50 ms / mean ms | 1235 / 16.7 / 17.324 | 1036 / 16.1 / 17.025 | 1370 / 16.1 / 17.131 |
| decode-only 3 row: n / p50 ms / mean ms | 0 / nan / None | 0 / nan / None | 0 / nan / None |
| decode-only steps / mean rows | 4540 / 1.272 | 4942 / 1.21 | 4981 / 1.275 |
| full chunk alone: n / p50 ms | 172 / 936.2 | 167 / 936.8 | 174 / 933.8 |
| full chunk + rides: n / p50 ms | 119 / 755.8 | 108 / 731.1 | 111 / 765.9 |
| time in decode-only, blocked, kv-paced (admitted prefill waits for blocks) (s) | 38.64 | 36.97 | 40.0 |
| time in decode-only, blocked, policy (S6 budget/sprint, other) (s) | 21.06 | 24.3 | 22.55 |
| time in decode-only, nothing waiting (s) | 9.2 | 9.34 | 9.35 |
| time in empty/idle (s) | 0.06 | 0.06 | 0.05 |
| time in empty/idle (waiting>0) (s) | 0.17 | 0.12 | 0.11 |
| time in mixed (s) | 160.89 | 170.28 | 163.23 |
| time in prefill-only (s) | 177.04 | 168.22 | 174.83 |

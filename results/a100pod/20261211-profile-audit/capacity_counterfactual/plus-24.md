[MODEL] T2 v132 seed 0: QPS 0.2312 | R1 joint 54/60 worst TTFT 10.57x TPOT 3.78x | R2 joint 9/60 worst TTFT 231.3x TPOT 3.78x | decode rows 1.61, decode-only 105.3 s
[MODEL] T2 v132 seed 1: QPS 0.2413 | R1 joint 60/60 worst TTFT 9.99x TPOT 4.23x | R2 joint 10/60 worst TTFT 223.6x TPOT 4.23x | decode rows 1.72, decode-only 94.9 s
[MODEL] T2 v132 seed 2: QPS 0.2400 | R1 joint 60/60 worst TTFT 9.90x TPOT 3.91x | R2 joint 10/60 worst TTFT 227.0x TPOT 3.91x | decode rows 1.75, decode-only 95.5 s
[MODEL] T2 v132 seed 3: QPS 0.2343 | R1 joint 54/60 worst TTFT 10.49x TPOT 3.48x | R2 joint 9/60 worst TTFT 240.4x TPOT 3.48x | decode rows 1.79, decode-only 102.0 s
MODEL (ctrl_sim: real controller code, simulated A100 80GB PCIe costs) - not a measurement

R1 = simulated cold single run, R2 = simulated warm single run (prefix resident); joint = TTFT and TPOT within 10x; '@ x0.9 / x0.8 / x0.7' = joint pass count if the reference were that much faster on both metrics; tolerance = 10 / max(worst TTFT, worst TPOT) against R1; 'TPOT at any stop' = worst mean TPOT had an answer ended at any token behind the first 7; pass counts are sums over the seeds, worst ratios the maximum over the seeds.

| scenario | policy | QPS | R1 joint | R1 worst TTFT | R1 worst TPOT | R1 TPOT at any stop | R1 tolerance | R1 joint @ x0.9 / x0.8 / x0.7 | R2 joint | R2 worst TTFT | R2 worst TPOT | R2 joint @ x0.9 / x0.8 / x0.7 | decode rows | decode-only s | notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T2 | v132 | 0.2367 | 228/240 | 10.57x sum | 4.23x sum | 6.69x | 0.946 | 210 / 168 / 90 | 38/240 | 240.4x blank | 4.23x sum | 35 / 28 / 15 | 1.72 | 99.4 | R1: prefix_queued 10, cold_queued 2; R2: prefix_queued 180, prefix_in_flight 20, cold_queued 2 |

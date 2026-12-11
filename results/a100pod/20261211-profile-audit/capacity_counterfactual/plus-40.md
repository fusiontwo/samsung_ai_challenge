[MODEL] T2 v132 seed 0: QPS 0.2485 | R1 joint 60/60 worst TTFT 9.73x TPOT 3.72x | R2 joint 10/60 worst TTFT 227.7x TPOT 3.72x | decode rows 2.05, decode-only 86.8 s
[MODEL] T2 v132 seed 1: QPS 0.2476 | R1 joint 60/60 worst TTFT 9.71x TPOT 4.52x | R2 joint 10/60 worst TTFT 220.7x TPOT 4.52x | decode rows 1.89, decode-only 87.9 s
[MODEL] T2 v132 seed 2: QPS 0.2458 | R1 joint 60/60 worst TTFT 9.71x TPOT 4.25x | R2 joint 10/60 worst TTFT 225.0x TPOT 4.25x | decode rows 1.90, decode-only 89.3 s
[MODEL] T2 v132 seed 3: QPS 0.2390 | R1 joint 54/60 worst TTFT 10.17x TPOT 3.64x | R2 joint 9/60 worst TTFT 240.8x TPOT 3.64x | decode rows 1.93, decode-only 96.1 s
MODEL (ctrl_sim: real controller code, simulated A100 80GB PCIe costs) - not a measurement

R1 = simulated cold single run, R2 = simulated warm single run (prefix resident); joint = TTFT and TPOT within 10x; '@ x0.9 / x0.8 / x0.7' = joint pass count if the reference were that much faster on both metrics; tolerance = 10 / max(worst TTFT, worst TPOT) against R1; 'TPOT at any stop' = worst mean TPOT had an answer ended at any token behind the first 7; pass counts are sums over the seeds, worst ratios the maximum over the seeds.

| scenario | policy | QPS | R1 joint | R1 worst TTFT | R1 worst TPOT | R1 TPOT at any stop | R1 tolerance | R1 joint @ x0.9 / x0.8 / x0.7 | R2 joint | R2 worst TTFT | R2 worst TPOT | R2 joint @ x0.9 / x0.8 / x0.7 | decode rows | decode-only s | notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T2 | v132 | 0.2452 | 234/240 | 10.17x sum | 4.52x sum | 6.83x | 0.983 | 210 / 180 / 96 | 39/240 | 240.8x blank | 4.52x sum | 35 / 30 / 16 | 1.94 | 90.0 | R1: prefix_queued 5, cold_queued 1; R2: prefix_queued 180, prefix_in_flight 20, cold_queued 1 |

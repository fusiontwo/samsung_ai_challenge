[MODEL] T2 v132 seed 0: QPS 0.2315 | R1 joint 54/60 worst TTFT 10.52x TPOT 3.48x | R2 joint 9/60 worst TTFT 230.7x TPOT 3.48x | decode rows 1.63, decode-only 104.6 s
[MODEL] T2 v132 seed 1: QPS 0.2391 | R1 joint 54/60 worst TTFT 10.14x TPOT 3.98x | R2 joint 9/60 worst TTFT 222.3x TPOT 3.98x | decode rows 1.68, decode-only 96.7 s
[MODEL] T2 v132 seed 2: QPS 0.2372 | R1 joint 54/60 worst TTFT 10.12x TPOT 3.68x | R2 joint 9/60 worst TTFT 229.1x TPOT 3.68x | decode rows 1.69, decode-only 98.5 s
[MODEL] T2 v132 seed 3: QPS 0.2332 | R1 joint 54/60 worst TTFT 10.56x TPOT 3.40x | R2 joint 9/60 worst TTFT 239.3x TPOT 3.40x | decode rows 1.78, decode-only 102.9 s
MODEL (ctrl_sim: real controller code, simulated A100 80GB PCIe costs) - not a measurement

R1 = simulated cold single run, R2 = simulated warm single run (prefix resident); joint = TTFT and TPOT within 10x; '@ x0.9 / x0.8 / x0.7' = joint pass count if the reference were that much faster on both metrics; tolerance = 10 / max(worst TTFT, worst TPOT) against R1; 'TPOT at any stop' = worst mean TPOT had an answer ended at any token behind the first 7; pass counts are sums over the seeds, worst ratios the maximum over the seeds.

| scenario | policy | QPS | R1 joint | R1 worst TTFT | R1 worst TPOT | R1 TPOT at any stop | R1 tolerance | R1 joint @ x0.9 / x0.8 / x0.7 | R2 joint | R2 worst TTFT | R2 worst TPOT | R2 joint @ x0.9 / x0.8 / x0.7 | decode rows | decode-only s | notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T2 | v132 | 0.2353 | 216/240 | 10.56x sum | 3.98x sum | 6.68x | 0.947 | 210 / 168 / 90 | 36/240 | 239.3x blank | 3.98x sum | 35 / 28 / 15 | 1.69 | 100.7 | R1: prefix_queued 20, cold_queued 4; R2: prefix_queued 180, prefix_in_flight 20, cold_queued 4 |

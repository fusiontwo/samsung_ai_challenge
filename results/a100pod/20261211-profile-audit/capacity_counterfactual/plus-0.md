[MODEL] T2 v132 seed 0: QPS 0.2316 | R1 joint 54/60 worst TTFT 10.53x TPOT 3.41x | R2 joint 9/60 worst TTFT 241.6x TPOT 3.41x | decode rows 1.61, decode-only 105.3 s
[MODEL] T2 v132 seed 1: QPS 0.2380 | R1 joint 54/60 worst TTFT 10.22x TPOT 3.95x | R2 joint 9/60 worst TTFT 224.2x TPOT 3.95x | decode rows 1.66, decode-only 97.6 s
[MODEL] T2 v132 seed 2: QPS 0.2371 | R1 joint 54/60 worst TTFT 10.12x TPOT 3.54x | R2 joint 9/60 worst TTFT 238.8x TPOT 3.54x | decode rows 1.67, decode-only 99.4 s
[MODEL] T2 v132 seed 3: QPS 0.2339 | R1 joint 54/60 worst TTFT 10.53x TPOT 3.26x | R2 joint 9/60 worst TTFT 238.5x TPOT 3.26x | decode rows 1.79, decode-only 102.5 s
MODEL (ctrl_sim: real controller code, simulated A100 80GB PCIe costs) - not a measurement

R1 = simulated cold single run, R2 = simulated warm single run (prefix resident); joint = TTFT and TPOT within 10x; '@ x0.9 / x0.8 / x0.7' = joint pass count if the reference were that much faster on both metrics; tolerance = 10 / max(worst TTFT, worst TPOT) against R1; 'TPOT at any stop' = worst mean TPOT had an answer ended at any token behind the first 7; pass counts are sums over the seeds, worst ratios the maximum over the seeds.

| scenario | policy | QPS | R1 joint | R1 worst TTFT | R1 worst TPOT | R1 TPOT at any stop | R1 tolerance | R1 joint @ x0.9 / x0.8 / x0.7 | R2 joint | R2 worst TTFT | R2 worst TPOT | R2 joint @ x0.9 / x0.8 / x0.7 | decode rows | decode-only s | notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| T2 | v132 | 0.2351 | 216/240 | 10.53x sum | 3.95x sum | 6.73x | 0.949 | 198 / 164 / 75 | 36/240 | 241.6x blank | 3.95x sum | 33 / 28 / 13 | 1.68 | 101.2 | R1: prefix_queued 20, cold_queued 4; R2: prefix_queued 180, prefix_in_flight 20, cold_queued 4 |

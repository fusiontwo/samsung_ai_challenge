# Load-capacity curves

`capacity_curve.csv` rows are tagged. MODEL = `benchmarks/sim/ctrl_sim.py` (the real SLO controller in a loop with a
simulated A100 80GB PCIe; on T8 it runs ~12% slower than the measured golden run: 0.0440 simulated vs 0.0499 measured
raw QPS), never an A100 result.

First curve (2026-12-12, MODEL): golden controller options (`v135-rc7` preset = v1.3.5's S14 + S12/S13 options) on
Poisson traffic over long documents without prefix reuse (PN, 60 requests per seed, 3 seeds). Raw throughput
saturates at ~0.048 req/s; the joint SLO against the cold single-run reference holds 100% up to ~0.03 req/s offered and
degrades from 0.04 (TTFT of requests whose cold prefill waited in the queue). The official v1.3.5 result (0.045 req/s,
every request valid) sits at this knee: compatible with a finite or near-capacity scenario, not with sustained
overload of this family. A hint for the evaluator's workload families, not a determination of the official scenario.
To be replaced by measured points (A100) per offered rate.

# HERMES v2 (v1.0.2): designed from the scoring rule up

Status: design + implementation 2026-12-04/05. Evidence labels: **[model]** = `benchmarks/sim/a100_sim.py` with
analytic A100 constants (not a measurement); **[dev]** = measured on the RTX 5080 dev GPU (weight offload, eager);
**[src]** = read in the vLLM v0.34.0 source. No A100 number exists. Literature: `docs/research/sota_2025/` (57 entries,
4 surveys, each source opened) plus `docs/research/literature_matrix.md`.

## 1. What actually decides the ranking
Score = QPS = completed / (last completion − start), **only if** zero errors, ROUGE mean ≥ 95 % and every request
≥ 60 % of the BF16 baseline, and TTFT, TPOT ≤ 10× an interference-free single run (aggregation unpublished; we design
for the strictest reading: every request).

1. **At the sample arrival process (Poisson 0.1 req/s), QPS is arrival-bound.** [model] Every valid system finishes ≈1 s
   after the last arrival: QPS 0.1082 for stock vLLM and for HERMES alike. Ranking at this load is decided by
   **validity**, then by a sub-second tail.
2. **Stock vLLM is not valid on the strict reading.** vLLM schedules running requests in admission order and a running
   cold prefill takes the whole 8192-token step [src: `scheduler.py` running loop]. A short question (≈20 output tokens)
   that decodes next to it gets one token per 0.5–2 s step. [model] worst TPOT 27× single run at 0.1 req/s, 70× at
   2×. [dev] 9× (EXP-007). Mean over requests stays 3×, so a mean-aggregated SLO would pass, a per-request one fails.
3. **Under heavier private load** (rate unknown) QPS becomes throughput-bound and TTFT (queueing) becomes the binding
   SLO. [model] at 4–6× the sample rate stock's worst TTFT reaches 6–11× (cold single run), TPOT 72×.
4. **The "warm" single-run reading is unattainable by anyone**: a follow-up question arrives while its document's
   first request is still prefilling (≈20 s), while its cached single-run TTFT is ≈0.3 s. So the organizers' single run
   must be a cold one per request, or the SLO is aggregated. We optimise the cold reading and keep follow-up TTFT minimal.

**Therefore v2's objective: keep every request's TPOT and TTFT far inside 10× at any load, lose as little
throughput as possible doing it, and never recompute a document prefix.**

## 2. Components
| # | Component | Where | Status |
|---|---|---|---|
| S6 | **Metric-exact SLO controller**: online step-time model + per-request mean-TPOT credit + TTFT-pressure coupling | `src/hermes/scheduler/slo_controller.py` | new |
| S5 | Budget reservation for cached ("ready") waiting requests, now inside S6's allowance | same file | revised |
| S7 | Shortest-remaining-prefill-first among running prefills; decodes first | same file | new |
| S3 | In-flight prefix deferral + junction checkpoint (hybrid GDN) | `prefix_defer.py` | v1 (unchanged) |
| T1 | Host KV tier: vLLM native `OffloadingConnector` (KV + GDN checkpoints) in a private pinned buffer (no /dev/shm), 32 GiB capped by the cgroup | `launch.py::host_kv_plan`, plugin `HERMES_HOSTKV_PRIVATE` | new |
| M1 | Host-resident input embedding (−1.89 GiB GPU) | `vllm_plugin.py` | v1 |
| K1 | FP8 e4m3 KV (capacity: 262K context + 2 concurrent documents under 24 GiB) | config | v1 |

### S6 in one paragraph
Each step: (1) predict step time from its shape with a ridge-regularised online regression
`t = c0 + c1·tokens + c2·Σn(start+n/2) + c3·decode_ctx` (decode-only steps have their own model); it self-calibrates on
any GPU, which matters because we cannot profile the A100. (2) For each decoding request i with n_i tokens after the
in-flight step and first token at f_i, the step may last at most `Δ_i = κ·d_i·n_i − (T_start − f_i)`, where d_i is the
predicted batch-1 decode step at i's context (its single-run TPOT). Respecting min Δ_i keeps the client's TPOT
`(t_last − t_first)/(n−1)` ≤ κ·d_i **at every possible stopping point** (EOS can come at any token). (3) The prefill
allowance is the largest chunk whose predicted time fits (closed-form root, attention is quadratic in the chunk);
the step's token budget becomes #decodes + allowance. (4) When projected TTFT of queued work approaches the bound
(overload), κ rises from 4.5 to 6.5: TPOT margin is spent to protect TTFT, never past it.

## 3. Evidence
### Model (A100 constants, sample workload scaled in rate; `results/sim/`)
| rate | policy | QPS | worst TTFT/single (cold) | worst TPOT/single | mean TPOT/single |
|---|---|---|---|---|---|
| ×1 | stock v1.0.1 | 0.1082 | 2.3 | **27.0** | 3.0 |
| ×1 | HERMES v2 | 0.1082 | 2.3 | **4.5** | 1.4 |
| ×2 | stock | 0.2153 | 4.1 | 69.9 | 15.3 |
| ×2 | HERMES v2 | 0.2160 | 2.7 | 4.5 | 2.5 |
| ×4 | stock | 0.2954 | 6.4 | 71.6 | 43.1 |
| ×4 | HERMES v2 | 0.2852 | 5.3 | 6.5 | 4.4 |
| ×6 | stock | 0.2959 | **11.2** | 71.6 | 43.1 |
| ×6 | HERMES v2 | 0.2886 | 5.4 | 6.5 | 5.2 |
With a 1.5× FP8-attention penalty and 1200-token summaries the picture is the same (stock ×6: TTFT 13.9×, TPOT 89×;
HERMES 5.6×, 6.5×). Cost of validity at saturation: −2 to −3.5 % QPS vs stock, which is invalid there.

### Dev GPU (RTX 5080, weight offload; functional + relative evidence, `experiments/EXPERIMENTS.md`)
- **EXP-008/008b/008c** (2 books interleaved, rate 0.3, 2 seeds): 0 errors; short-request TTFT −34 % / −20 % vs v1.0.1
  settings (mean 15.2→10.0 s, 22.6→18.0 s), identical prefill work, TPOT bounded by κ_eff × own decode step (worst
  6.1× under the TTFT-pressure κ of 6.2; 4.5× without pressure, EXP-011). The online step model predicts mixed steps
  within ~5–15 % after ~20 steps. Two leaks found and fixed (first token in flight; EOS not counted by the client).
- **EXP-009/009b** (3 books revisited after GPU eviction, sequential): host tier halves prefill work (742K→377K
  tokens), short TTFT max 39.8→0.9 s, +35 % req/s, 18/18 outputs bit-identical, also with docker's default
  64 MiB /dev/shm (private pinned buffer).
- **EXP-010** (CUDA graphs + async scheduling + host tier, 25 concurrent requests): 0 errors.
- **EXP-011/011b** (revisit under Poisson load, concurrent restore): see EXPERIMENTS.md.

## 4. Relation to prior work (honest novelty)
- Closest: **SLOWeave** (arXiv 2609.07883, 2026): per-step binary search of the largest chunk under the tightest
  per-token decode deadline, with a profiled cost table. **TaiChi** (2025): per-request *mean* TPOT, latency shifting
  across multi-instance P-heavy/D-heavy pools. **semi-PD**, **SLOs-Serve**, **QoServe**: SLO-aware chunking/budgets.
- Ours differs in: (a) the constraint is the client's exact per-request mean-TPOT over *all stopping points* (credit
  banking), not a per-token deadline; (b) an online-calibrated cost model with the quadratic attention term, so it needs
  no profiling on the target GPU; (c) TTFT-pressure coupling of the TPOT margin; (d) integration with in-flight prefix
  deferral and junction checkpoints for a hybrid GDN model (S3) and SRPT for cached follow-ups. Each element has
  precedent; the combination for this metric is ours. We do not claim more.

## 5. Risks and what remains unmeasured
- A100 step-time constants (the controller calibrates online; the prior only matters for the first steps).
- Organizer single-run TPOT may be lower than our own decode step (κ is applied to *our* predicted decode time).
  κ 4.5 (6.5 under TTFT pressure) leaves 35–55 % margin to 10× even if our decode is 10–30 % slower than theirs.
- FP8 KV accuracy per request (dev proxy mean 0.994, min 0.917, EXP-004/006). Short multiple-choice answers can flip
  under any numeric change, including batch composition, for every team.
- Host KV tier: vLLM tests it only on a pure-Mamba model; enabled only if the dev revisit test passes with 0 errors and
  identical outputs.

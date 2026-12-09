# Track G: independent audit of the W03 makespan (lower bounds + calibrated estimate)

2026-12-10. Script: `benchmarks/analysis/w03_bound_audit.py` (stdlib only, read-only, no GPU, no network).
Every number below is printed by that script; nothing is typed in by hand except the quotes marked QUOTED.

```
.venv/bin/python benchmarks/analysis/w03_bound_audit.py               # repo files + local checkpoint headers
.venv/bin/python benchmarks/analysis/w03_bound_audit.py --exact-trie  # + tokenizer and the locally cached dataset (offline)
```

Numbers are from the `--exact-trie` run. Where the default run differs (it uses a lower bound of the unique tokens
instead of the exact count) the default value is given in parentheses. Snapshot: the run records synced to the repo
by 2026-12-10 00:12 KST. The script reads every `results/a100pod/*/ledger.tsv`, so later runs appear when it is re-run.

**Labels.** M = MEASURED (read from a run record), D = DERIVED (computed by the script from M and A inputs),
A = ASSUMED (a constant we did not measure).

**GPUs.** Three cards appear, and they are not interchangeable:

| name here | card | what exists |
|---|---|---|
| SXM4-80 | A100-SXM4-80GB, RunPod, 24 GiB launcher cap | all runs of 2026-12-08 and 12-09, incl. the best valid run |
| PCIe-80 | A100 80GB PCIe, RunPod, 24 GiB launcher cap | two W03 runs of 2026-12-10 (`results/a100pod/20261210`) |
| evaluator | A100 40GB PCIe | **no measurement**; every evaluator number is D from A constants |

W03 = 60 official requests in one burst, 10 books x (1 summary, max_tokens 1200; 3 "next" + 2 "blank", max_tokens 128),
temperature 0. QPS = 60 / makespan. Target 0.7 QPS = 85.7 s. Best measured VALID run: 216.75 s = 0.2768 QPS
(M, SXM4-80, `results/a100pod/20261209/w03-v122oc`).

## 0. Result

| question | makespan | QPS | label |
|---|---:|---:|---|
| hard floor, evaluator (datasheet peak, perfect overlap, exact computation) | 88.9 s | 0.675 | D from A |
| hard floor, SXM4-80 | 87.1 s | 0.688 | D from A |
| serial-kernel floor (FLOP-bound and bandwidth-bound work do not overlap), evaluator / SXM4-80 | 113.6 / 106.2 s | 0.528 / 0.565 | D from A |
| practical floor, SXM4-80, exact BF16 KV (best measured kernels, no stall, no overhead) | 152.3 s (151.5) | 0.394 (0.396) | D from M |
| practical floor, PCIe-80, int8 KV as measured | 165.6 s (164.8) | 0.362 (0.364) | D from M |
| practical floor, evaluator, if it reaches the FLOP rate of the SXM4-80 | 159.6 s (158.8) | 0.376 (0.378) | D from M + A |
| practical floor, evaluator, with the FLOP rate measured on the PCIe-80 | 174.5 s (173.6) | 0.344 (0.346) | D from M + A |
| KV-capacity stall removed, everything else as today (SXM4-80): optimistic / expected / conservative | 166.0 / 190.3 / 213.8 s | 0.362 / 0.315 / 0.281 | D (model) |
| measured best valid | 216.75 s | 0.2768 | M, SXM4-80 |

**0.7 QPS is not reachable with exact computation.** It is above the hard ceiling of the evaluator card (0.675). It is
1.78x the practical ceiling of the SXM4-80, 1.86x that of the evaluator (2.04x with the FLOP rate of the PCIe-80), and
2.53x the measured best valid run (D).

## 1. Inputs

| input | value | label | source |
|---|---|---|---|
| layers | 32 = 24 Gated DeltaNet + 8 full attention; the last layer is full attention | M | `config.json` + safetensors headers of the local checkpoint (`~/models/Qwen3.5-9B`); equal to the defaults of `src/hermes/memory/budget.py` (checked by the script) |
| widths | hidden 4096, MLP 12288, 16 Q heads / 4 KV heads x 256, vocab 248,320 | M | same |
| dense work per token, all layers | 6,918,504,448 MACs = 13.837 GFLOP (MLP 4,831,838,208; GDN projections 1,616,904,192; attention projections 469,762,048) | D | tensor shapes |
| dense work, minimum for a prompt token that emits nothing | 6,717,177,856 MACs = 13.434 GFLOP (last layer: only k_proj + v_proj are needed) | D | tensor shapes |
| LM head, per emitting row | 2.034 GFLOP | D | tensor shapes |
| attention per (query, key) pair | 16,384 FLOP per layer; 131,072 for 8 layers; 114,688 for 7 (last layer dead for non-emitting rows) | D | tensor shapes |
| GDN recurrence | >= 0.55 % of the dense MACs; **not counted** (keeps every floor low) | D | tensor shapes |
| weights read per decode step | 14.783 GiB = 15.873 GB (decoder layers + final norm + LM head) | D | safetensors headers |
| BF16 KV per context token | 32,768 B | D | tensor shapes |
| BF16 tensor-core peak | 312 TFLOPS | A | NVIDIA A100 datasheet; same constant as `benchmarks/sim/hard_sim.py` |
| HBM bandwidth | 1.555 TB/s (evaluator), 2.039 TB/s (SXM4-80) | A | task statement / card specifications; never measured by us |
| HBM bandwidth of the PCIe-80 | NOT AVAILABLE in the repo | - | the vendor datasheet would provide it |

## 2. Work that must be done

Requests 60, input tokens 7,189,701, output tokens 9,484 (M, SXM4-80, `requests.jsonl` of the main run).

| tokens that go through the model in prefill | tokens | causal (q,k) pairs per attention layer | label / source |
|---|---:|---:|---|
| lower bound: longest prompt of each book | 1,199,407 | 81,483,668,217 | D, `requests.jsonl` |
| **exact per-book token trie** (sha256 of all 60 rebuilt prompts equals the run's `trace.json`) | **1,205,206** | **82,183,521,103** | D, `--exact-trie` |
| upper bound: sum(inputs) - 5 x shared prefix | 1,206,451 | 82,332,538,413 | D, + `results/workload_analysis/official_sample.json` |
| stock BF16 engine, computed (576-token blocks) | 1,217,733 | - | M, SXM4-80, `results/a100pod/20261208/w03-ref/metrics.prom` |
| HERMES v1.2.2, computed (1088-token blocks) | 1,238,341 | - | M, SXM4-80, `metrics.prom` of the main run |
| HERMES v1.2.2, scheduled incl. recomputation | 1,243,845 | 8.646e10 | M step trace / D |

Two different books share only a 43-token template header (D); it is not deduplicated (0.017 s at the peak rate).

| FLOPs (exact minimum) | value | label |
|---|---:|---|
| prefill, dense | 1.6191e16 (1.6113e16) = 63.2 % | D |
| prefill, attention (7 layers) | 9.4255e15 (9.3452e15) = 36.8 % | D |
| prefill, 60 emitting rows (last layer + LM head) | 1.46e11 | D |
| **prefill total** | **2.5617e16 (2.5459e16)** | D |
| decode (9,671 tokens of the BF16 reference run `w03-ref`) | 3.074e14 = 1.2 % of prefill | D from M |

Summary length under BF16/BF16 (M, SXM4-80, stock engine, one request at a time, three reference runs
`results/a100pod/20261208/{w03-ref,ref-single,ref-single-cold}`): 609 to 1200 tokens; it changes between runs of the
same engine (book 39: 741 / 741 / 1200). Shortest: book 48, 609 tokens. The floors use the shortest summary of each book.

## 3. Rates

Prefill kernel line, fitted on the first book of a run (16 prefill-only chunks of 7616 tokens, one request, nothing
decoding): `dt = a*n + b*n*(pos + n/2)`. M step trace -> D.

| run | GPU | kernels | a us/token | b s/pair | max err s | dense TFLOPS | attention TFLOPS (7 layers) |
|---|---|---|---:|---:|---:|---:|---:|
| w03-v122oc (main) | SXM4-80 | I-14 | 62.04 | 6.220e-10 | 0.058 | 216.6 = 69.4 % of peak | 184.4 = 59.1 % |
| w03-v122-r2 | SXM4-80 | I-14 | 63.25 | 6.443e-10 | 0.065 | 212.4 | 178.0 |
| w03-v122-l1 (production config) | **PCIe-80** | I-14 | 70.41 | 6.827e-10 | 0.061 | 190.8 | 168.0 |
| w03-v122-next-1 | **PCIe-80** | I-14 | 70.26 | 6.827e-10 | 0.068 | 191.2 | 168.0 |
| w03-v102 | SXM4-80 | FP8, no SEG-FA2 | 59.81 | 1.126e-09 | 0.007 | 224.6 | 101.8 |
| w03-v106 | SXM4-80 | FP8 + SEG-FA2 + K3 | 84.56 | 3.291e-10 | 0.614 | 158.9 | 348.5 (fit not usable) |
| w03-v121b | SXM4-80 | I-14, older | 95.03 | 3.431e-10 | 1.084 | 141.4 | 334.3 (fit not usable) |

* **The PCIe-80 runs the same kernels slower than the SXM4-80:** dense rate -11.9 % / -11.7 %, attention rate -8.9 %
  (two runs, both fits good). The cause is not measured. The evaluator is also a PCIe card.
* The fits of w03-v106 and w03-v121b are poor (max error 0.6 and 1.1 s); the split into dense and attention is not
  identified there (an attention rate above the peak is an artefact). They stay in the table but are not used.

Whole-run prefill rate (all prefill steps, exact-minimum FLOP basis, D from M):

| run | GPU | prefill steps | wall s | TFLOPS | share of peak | makespan | QPS |
|---|---|---:|---:|---:|---:|---:|---:|
| w03-v122oc | SXM4-80 | 476 | 140.2 | 189.9 | 60.9 % | 216.75 s | 0.2768 |
| w03-v122-next-1 | PCIe-80 | 495 | 157.6 | 168.5 | 54.0 % | 237.1 s | 0.2531 |
| w03-v122-l1 | PCIe-80 | 889 | 202.0 | 149.4 | 47.9 % | 286.5 s | 0.2094 |

Decode-only steps: `dt = d0 + d1 * context/100K`. M -> D.

| run | GPU | KV | steps | d0 ms | d1 ms per 100K | weight-read floor (SXM4-80) / d0 |
|---|---|---|---:|---:|---:|---:|
| w03-v122oc | SXM4-80 | int8 per token-head | 3804 | 12.58 | 1.289 | 61.9 % |
| w03-v122-r2 | SXM4-80 | int8 per token-head | 3734 | 12.61 | 1.266 | 61.7 % |
| w03-v121b | SXM4-80 | int8 per token-head | 4133 | 12.86 | 1.225 | 60.6 % |
| w03-v122-l1 | PCIe-80 | int8 per token-head | 4004 | 12.90 | 1.476 | 60.4 % |
| w03-v122-next-1 | PCIe-80 | int8 per token-head | 3661 | 12.91 | 1.449 | 60.3 % |
| w03-v106 | SXM4-80 | fp8_e4m3 | 3001 | 12.05 | 0.787 | 64.6 % |
| w03-v102 | SXM4-80 | fp8_e4m3 | 4185 | 11.89 | 0.882 | 65.5 % |
| w03-b1 (stock, BF16 KV; 18 failed requests in that run) | SXM4-80 | BF16 | 5979 | 11.81 | 1.597 | 65.9 % |

Bandwidth floors per decode step (D from A): weights 7.78 ms (SXM4-80) / 10.21 ms (evaluator); BF16 KV 1.61 / 2.11 ms
per 100K context. The stock engine's BF16 KV read (1.597 ms) is already at the SXM4-80's bandwidth limit.

NOT AVAILABLE: the unprofiled cuBLAS GEMM ceiling on an A100 (`benchmarks/micro/hw_ceiling.py`, never run on a pod);
any rate on the evaluator card (needs one run on an A100 40GB PCIe); a measured HBM bandwidth of any card; a BF16-KV
decode fit on the PCIe-80 (its cold reference run `results/a100pod/20261210/ref-single-cold` was still running, with no
result files, when this audit ran).

## 4. Lower bounds

**Hard floor** = max( all FLOPs / peak, best-order chain ). Chain: the 10 summary prompts share one FLOP budget, so
the last one cannot be prefilled before the sum of their prefill FLOPs / peak; that book's summary then needs N
sequential steps, each reading the weights and its own BF16 KV once. Order by Jackson's rule (longest tail first).
Everything else (other requests, other summaries' decode) is assumed to cost no time.

| GPU | prefill FLOPs / peak | all FLOPs / peak | 10 summary prompts at peak | tail of the last summary | **hard floor** | QPS | label |
|---|---:|---:|---:|---:|---:|---:|---|
| evaluator | 82.1 s (81.6) | 83.1 s (82.6) | 81.4 s | 7.6 s (book 48, 609 tok x 12.42 ms) | **88.9 s** | **0.675** | D from A |
| SXM4-80 | 82.1 s (81.6) | 83.1 s (82.6) | 81.4 s | 5.8 s | 87.1 s | 0.688 | D from A |

* Ignoring the KV bytes (weights only): tail 6.2 s, floor 87.6 s, 0.685 QPS (evaluator, D).
* The evaluator floor stays above 85.7 s as long as the last summary has more than 349 tokens (shortest in any BF16
  reference run: 609, M).
* Margin over the target: +3.8 %. It rests on two A constants (312 TFLOPS, 1.555 TB/s) and on standard matrix
  multiplication. It is a bound, not something a real kernel reaches.

**Serial-kernel floor** (FLOPs / peak + bandwidth-bound decode work, no overlap in time; true for one CUDA stream,
not a law of physics): 113.6 s = 0.528 QPS evaluator (113.0), 106.2 s = 0.565 QPS SXM4-80 (105.7). D from A.

**Practical floor** = best measured kernel line of a card on the exact unique tokens + shortest last summary at the
measured decode step + the KV reads of all other decode tokens. No stall, no recomputation, no per-step overhead,
no warm-up.

| case | prefill kernel | last summary | other KV reads | makespan | QPS | label |
|---|---:|---:|---:|---:|---:|---|
| SXM4-80, int8 KV as measured (not exact) | 125.9 s (125.1) | 8.5 s | 14.3 s | 148.7 s (147.9) | 0.404 | D from M |
| **SXM4-80, BF16 KV (exact)** | 125.9 s | 8.7 s | 17.7 s | **152.3 s (151.5)** | **0.394** | D from M |
| PCIe-80, int8 KV as measured (not exact) | 140.8 s (139.9) | 8.8 s | 16.1 s | 165.6 s (164.8) | 0.362 | D from M |
| evaluator, BF16 KV, FLOP rate of the SXM4-80, decode scaled by 2.039/1.555 | 125.9 s | 10.5 s | 23.2 s | 159.6 s (158.8) | 0.376 | D from M + A |
| **evaluator, BF16 KV, FLOP rate of the PCIe-80, same decode** | 140.8 s | 10.5 s | 23.2 s | **174.5 s (173.6)** | **0.344** | D from M + A |

SXM4-80 prefill kernel 125.9 s = dense 74.8 s + attention 51.1 s. Cross-check with a different exact engine: the
stock BF16 engine's cold single-request TTFT of the 10 summary prompts sums to 152.5 s (M, SXM4-80, `ref-single-cold`).
Neither evaluator row is a measurement of the evaluator card.

## 5. Estimate model

**Model A (accounting).** `T = a*U_c + b*Pairs_c + o*n_pf + d0*n_do + d1*sum(N*L)/1e5 + w`

| parameter | meaning |
|---|---|
| U_c, Pairs_c | prefill tokens incl. recomputation and their (q,k) pairs |
| n_pf, n_do | steps with prefill; decode-only steps |
| sum(N*L) | output tokens x context, over all requests (each decode token reads its KV once) |
| a, b, o | dense time per token, attention time per pair, overhead per prefill step |
| d0, d1 | decode-only step: fixed part, part per 100K context |
| w | client makespan minus step time |

| kernels | calibration run (SXM4-80) | a us | b s/pair | o ms (fit -> totals) | d0 ms (fit -> totals) | d1 ms | w s |
|---|---|---:|---:|---:|---:|---:|---:|
| I-14 | w03-v122oc | 57.63 | 6.022e-10 | 29.1 -> 34.0 | 12.58 -> 14.05 | 1.289 | 0.38 |
| FP8 + SEG-FA2 | w03-v106 | 53.60 | 5.868e-10 | 54.7 -> 55.4 | 12.05 -> 13.04 | 0.787 | 0.51 |

a, b, d1 are least-squares fits on steps. o and d0 are then re-set so that the calibration run's totals are reproduced,
so **the calibration run is exact by construction** and is not counted as validation. Three levels for the main run's
own parameters: optimistic 200.9 s (first-book kernel line, no per-step overhead), expected 216.8 s, conservative
223.5 s (expected / (1 - 3.0 %)).

**Model B (step simulator).** Same coefficients; simulates the KV pool (blocks from the run's log), the TPOT pacing
rule (kappa), the sprint and overcommit admission. Inputs per run: book order, output lengths, flags, and the measured
recomputation. It predicts n_pf and n_do instead of taking them. TTFT validity is not modelled.

**Validation, all runs with a `w03cold` gate line** in `results/a100pod/*/ledger.tsv` (plus the main run, whose ledger
line is lost: gate from `gates_w03cold.json` in its run dir). Measured columns are M; A and B are D. GPU is SXM4-80
unless the row says PCIe-80.

| run | kernels | gate | QPS | makespan s | blocked s | model A s (error) | model B s (error) | note |
|---|---|---|---:|---:|---:|---:|---:|---|
| 1209/w03-v122oc | I-14 | VALID | 0.2768 | 216.8 | 57.8 | 216.8 (0.0 %) | 215.1 (-0.8 %) | calibration run |
| 1209/w03-v122-r2 | I-14 | INVALID | 0.2742 | 218.8 | 61.8 | 214.8 (-1.8 %) | 213.5 (-2.4 %) | repeat |
| 1209/w03-v122-dec2 | I-14 | INVALID | 0.2766 | 216.9 | 58.3 | 210.4 (-3.0 %) | 209.3 (-3.5 %) | |
| 1209/w03-v122 | I-14 | INVALID | 0.2560 | 234.3 | 57.2 | 233.6 (-0.3 %) | 223.7 (-4.6 %) | recompute 144K tokens |
| 1209/w03-v122oc-k6 | I-14 | VALID | 0.2597 | 231.0 | 55.2 | 229.7 (-0.6 %) | 214.6 (-7.1 %) | kappa 6 |
| 1209/w03-v122oc-k4 | I-14 | INVALID | 0.2380 | 252.1 | 82.4 | 248.5 (-1.4 %) | 228.1 (-9.5 %) | kappa 4 |
| 1210/w03-v122-next-1 | I-14 | INVALID | 0.2531 | 237.1 | 62.4 | 215.0 (-9.3 %) | 213.5 (-9.9 %) | **PCIe-80**; coefficients are from the SXM4-80 |
| 1210/w03-v122-l1 | I-14 | INVALID | 0.2094 | 286.5 | 65.0 | 252.7 (-11.8 %) | 240.5 (-16.1 %) | **PCIe-80**, production config; recompute 171K |
| 1208/w03-v121b | I-14 older | INVALID | 0.2473 | 242.6 | 58.7 | 235.6 (-2.9 %) | 230.6 (-5.0 %) | v1.2.1; recompute 159K |
| 1208/w03-v121 | I-14 older | INVALID | 0.2283 | 262.8 | 81.7 | 231.5 (-11.9 %) | 228.4 (-13.1 %) | recompute 145K |
| 1208/w03-v120b | I-14 older | INVALID | 0.2159 | 277.9 | 82.9 | 232.2 (-16.5 %) | 216.2 (-22.2 %) | recompute 109K |
| 1208/w03-v106 | FP8+SEG+K3 | INVALID | 0.3314 | 181.1 | 39.3 | 181.1 (0.0 %) | not modelled | calibration run |
| 1208/w03-k8 | FP8+SEG+K3 | INVALID | 0.3233 | 185.6 | 40.1 | 185.2 (-0.2 %) | not modelled | |
| 1208/w03-v105guard | FP8+SEG+K3 | INVALID | 0.3179 | 188.8 | 36.4 | 192.5 (+2.0 %) | not modelled | |
| 1208/w03-sprint | FP8+SEG+K3 | INVALID | 0.3098 | 193.7 | 40.7 | 196.8 (+1.6 %) | not modelled | recompute 103K |
| 1208/w03-v110a | FP8+SEG+K3 | INVALID | 0.3054 | 196.5 | 44.3 | 198.5 (+1.0 %) | not modelled | |
| 1208/w03-v108 | FP8+SEG+K3 | INVALID | 0.3003 | 199.8 | 40.5 | 206.5 (+3.3 %) | not modelled | recompute 79K |
| 1208/w03-oc | FP8+SEG+K3 | INVALID | 0.2953 | 203.2 | 39.5 | 208.6 (+2.7 %) | not modelled | |
| 1208/w03-v110b | FP8+SEG+K3 | INVALID | 0.2952 | 203.3 | 43.4 | 208.7 (+2.7 %) | not modelled | recompute 78K |
| 1208/w03-v105m8 | FP8+SEG+K3 | INVALID | 0.2812 | 213.3 | 46.5 | 218.6 (+2.5 %) | not modelled | recompute 169K |
| 1208/w03-v105safe | FP8+SEG+K3 | INVALID | 0.2729 | 219.8 | 40.7 | 225.9 (+2.8 %) | not modelled | recompute 317K |
| 1208/w03-v106b | FP8+SEG+K3 | INVALID | 0.2579 | 232.7 | 53.0 | 201.4 (-13.4 %) | not modelled | |
| 1208/w03-prod | FP8+SEG+K3 | INVALID | 0.2538 | 236.4 | 37.9 | 200.9 (-15.0 %) | not modelled | recompute 199K |
| 1208/w03-v107 | FP8+SEG+K3 | INVALID | 0.2470 | 242.9 | 68.0 | 217.6 (-10.4 %) | not modelled | |
| 1208/w03-uni8 | FP8+SEG+K3 | INVALID | 0.2230 | 269.1 | 79.7 | 244.8 (-9.0 %) | not modelled | |
| 1208/w03-v102 | FP8, no SEG, no K3 | INVALID | 0.2508 | 239.3 | 48.5 | 241.8 (+1.1 %) | not modelled | prefill coefficients from this run itself: tests only the decode terms |
| 1208/w03-b1 | stock vLLM | INVALID | 0.2250 | 186.7 | 71.6 | not modelled | not modelled | 18 failed requests; concurrent prefill |
| 1208/w03-kvi8 | other | INVALID | 0.0686 | 874.7 | 83.9 | not modelled | not modelled | only run of its kernel line |
| 1208/w03-kvtq | other | INVALID | 0.1208 | 496.8 | 158.6 | not modelled | not modelled | only run of its kernel line |
| 1208/sample-burst-v105all | FP8+SEG+K3 | INVALID | 0.3310 | 181.3 | - | NOT AVAILABLE | NOT AVAILABLE | no step trace in its server.log |
| 1208/w03-skip31, w03-skip3_31, w03-v109, w03-v120 | - | GATE_ERROR | - | - | - | NOT AVAILABLE | NOT AVAILABLE | no result files in the repo |

| out-of-sample error (D) | runs | mean abs | median | worst | bias |
|---|---:|---:|---:|---:|---:|
| model A, I-14, SXM4-80 (same kernels and card as the calibration run) | 5 | 1.4 % | 1.4 % | -3.0 % (w03-v122-dec2) | -1.4 % |
| model A, I-14, **PCIe-80** | 2 | 10.5 % | 10.5 % | -11.8 % (w03-v122-l1) | -10.5 % |
| model A, I-14 older kernels | 3 | 10.4 % | 11.9 % | -16.5 % (w03-v120b) | -10.4 % |
| model A, FP8 + SEG-FA2 + K3 | 13 | 5.1 % | 2.7 % | -15.0 % (w03-prod) | -2.3 % |
| model A, FP8 without SEG-FA2 and K3 | 1 | 1.1 % | 1.1 % | +1.1 % (w03-v102) | +1.1 % |
| model B, I-14, SXM4-80 | 5 | 5.4 % | - | -9.5 % (w03-v122oc-k4) | -5.4 % |
| model B, I-14, **PCIe-80** | 2 | 13.0 % | - | -16.1 % (w03-v122-l1) | -13.0 % |
| model B, I-14 older kernels | 3 | 13.4 % | - | -22.2 % (w03-v120b) | -13.4 % |

How to read these errors:

* Model A takes the measured step counts and token counts of each run as inputs. Its error says whether the
  coefficients transfer to another run; it does **not** show that the model can predict a schedule.
* Model B predicts the schedule and is biased low on every run (-0.8 % to -22.2 %). It under-predicts the cost of
  tighter pacing (kappa 6: -7.1 %, kappa 4: -9.5 %).
* **The coefficients do not transfer between cards.** Calibrated on the SXM4-80, both models are 9 to 16 % too fast for
  the PCIe-80, in line with its slower kernel line (section 3).
* Both models also miss by 10 to 22 % on configurations whose kernels or recomputation differ from the calibration
  run (older I-14 kernels, w03-prod, w03-v106b, w03-v107, w03-uni8).

## 6. If the KV-capacity stall were removed and everything else stayed

Phases of the main run (M step trace, SXM4-80; classification D):

| phase | steps | wall s | share | decode tokens |
|---|---:|---:|---:|---:|
| steps with prefill | 476 | 140.2 | 64.7 % | 992 |
| decode-only, requests waiting, pool >= 95 % full (**KV stall**) | 2231 | 36.7 | 16.9 % | 5407 |
| decode-only, requests waiting, pool < 95 % (sprint, pacing, restore) | 989 | 21.0 | 9.7 % | 1891 |
| decode-only, nothing waiting (tail) | 1173 | 18.4 | 8.5 % | 1253 |
| not in the step trace | - | 0.4 | 0.2 % | 0 |

The 36.7 s cannot all disappear: the 5407 tokens emitted in those steps still need a step each and still read their
KV (7.5 s). What can go is the per-step cost, 31.4 s, if those tokens ride in steps that exist anyway.

| variant (D) | makespan | QPS |
|---|---:|---:|
| A1: model A without the 2231 KV-stall steps; other blocked steps stay | 185.4 s | 0.324 |
| A2: model A with the tail as the only decode-only steps | 171.5 s | 0.350 |
| B1: model B, pool unlimited, same controller (scaled so that the base case equals the measured run) | 195.2 s | 0.307 |
| B2: model B, pool unlimited, no TPOT pacing | 166.0 s | 0.362 |

| level | makespan | QPS | vs measured | definition |
|---|---:|---:|---:|---|
| optimistic | 166.0 s | 0.362 | +31 % | min(A2, B2). B2 puts 4 requests over the 10x TPOT line in the model, so this is an upper limit of the gain, not a VALID schedule |
| **expected** | **190.3 s** | **0.315** | **+14 %** | mean(A1, B1) |
| conservative | 213.8 s | 0.281 | +1 % | max(A1, B1) x (1 + 9.5 %), the worst out-of-sample error of model B on the same kernels and card |

Why the gain is smaller than the 36.7 s of stall: in B1 the memory stall goes from 42.8 s to 0, but prefill grows from
145.2 s in 597 steps to 161.4 s in 937 steps, because more summaries decode at once and the pacing rule cuts the
prefill chunks. Evidence from measured runs points the same way: the FP8 runs with K3 (approximate KV eviction) still
show 36 to 47 s of blocked decode-only time (w03-v102 without K3: 48.5 s; w03-v106 with K3: 39.3 s; not an isolated
A/B, the two builds differ in more than K3).

These levels are for the SXM4-80. On a PCIe card the absolute numbers are lower (section 3). An unlimited pool is the
hypothetical the question asks for; it is not feasible under 24 GiB with exact KV.

## 7. What would have to be true for 0.7

Target 85.7 s. All D; evaluator card unless stated.

1. **Exact computation, datasheet peak:** the 10 summary prompts must be prefilled in 78.1 s, which is 325 TFLOPS
   sustained = 104.1 % of the 312 TFLOPS peak, with no idle time and every other piece of work hidden behind it.
   Measured over a whole run: 190 TFLOPS = 60.9 % (SXM4-80), 168 TFLOPS = 54.0 % (PCIe-80).
2. **Or fewer FLOPs.** Share of the exact prefill FLOPs that must not be executed:

| sustained prefill rate | TFLOPS | decode cost = hard minimum (7.6 s) | decode cost = practical, SXM4-80 (26.4 s) | decode cost = practical, evaluator-scaled (33.7 s) |
|---|---:|---:|---:|---:|
| whole run, PCIe-80, w03-v122-next-1 (54.0 %) | 168 | 49 % | 61 % | 66 % |
| first-book kernel line, PCIe-80 (58.3 %) | 182 | 44 % | 58 % | 63 % |
| whole run, SXM4-80, w03-v122oc (60.9 %) | 190 | 42 % | 56 % | 61 % |
| first-book kernel line, SXM4-80 (65.2 %) | 203 | 38 % | 53 % | 59 % |
| 80 % | 250 | 24 % | 42 % | 49 % |
| 90 % | 281 | 14 % | 35 % | 43 % |
| 100 % (datasheet peak, never idle) | 312 | 5 % | 28 % | 37 % |

3. **Sparse or skipped attention alone is not enough.** At the SXM4-80 kernel line, removing *all* prefill attention
   (not exact) leaves dense 74.8 s + decode 26.4 s = 101.2 s. Dense work (63.2 % of the prefill FLOPs) would have to be
   cut as well, i.e. tokens or layers not computed. The rules forbid changing or ignoring the prompt.
4. **Or kernels above the hardware peak:** keeping every exact FLOP and the practical decode cost needs 138 % of the
   tensor-core peak for dense and attention together (SXM4-80 today: 69.4 % / 59.1 %).
5. **Or a different question:** another card, another workload (shorter books, a prefix shared between books), or a
   scoring rule that is not 60 / makespan of this burst. None of these is in our hands.

## 8. Differences vs the existing estimate

Existing = `benchmarks/analysis/w03_floor.py` (run by the script on the same run dir) and
`profiling/reports/bottleneck_root_causes.md`, plus the JSON files they rest on. Both were read only after sections
1 to 7 were fixed. All rows are for the SXM4-80 run `w03-v122oc`.

Disclosure: I was not fully blind. During data discovery I read `profiling/analysis/prefill_chunk_model.json` and
`profiling/analysis/w03-v122oc/{critical_path.md,decode_step_model.json}`, and a grep showed three lines of other
documents (QUOTED: "prefill floor at 312 TFLOPS 87.6 s" in `docs/research/hermes_next_r1.md`; "ceiling ~0.69 QPS" in
`docs/research/qps_deepdive2/BRIEF.md`; "16.6 PFLOP of GEMM + 10.7 PFLOP of attention" in
`docs/design/hermes_v3_design.md`). My fits are recomputed from the raw step traces by my own code.

| quantity | existing | this audit | difference | reason |
|---|---:|---:|---:|---|
| **prefill at 312 TFLOPS** | 87.6 s | 82.1 s (81.6) | **-6.3 %** | existing counts the work this run executed; mine is the minimum exact work |
| - prefill tokens | 1.2438 M | 1.2052 M | -3.1 % | existing: step-trace total incl. block-granular recomputation; mine: exact trie |
| - dense GFLOP per prompt token | 13.837 | 13.434 | -2.9 % | mine drops the last layer's MLP and q/o projections for rows that emit nothing (exact) |
| - dense PFLOP | 17.21 | 16.19 | -5.9 % | product of the two rows above |
| - (q,k) pairs per layer | 86.78 G | 82.18 G | -5.3 % | existing spreads the engine's recomputation (938 tokens per follow-up) at full depth; the trie has 166 tokens per follow-up |
| - attention PFLOP (7 layers) | 9.95 | 9.43 | -5.3 % | same FLOP per pair; the difference is the pairs |
| - GDN recurrence PFLOP | 0.157 (0.5 s) | not counted | - | left out to keep the bound low |
| hard floor incl. decode, evaluator | not combined (87.6 s prefill; 8.9 s decode printed separately, SXM4-80 bandwidth, longest output) | 88.9 s | +1.5 % vs 87.6 | mine adds a chain: shortest reference summary, weights + BF16 KV, evaluator bandwidth |
| floor at this build's kernels, SXM4-80 | ~145 s (0.41) | 148.7 s int8 KV / 152.3 s BF16 KV | +2.5 % / **+5.0 %** | mine adds the KV reads of the other requests' decode tokens (14.3 / 17.7 s) and uses a shorter last summary (8.5 s vs 15-18 s) |
| same, evaluator | not stated | 159.6 s | **+10.1 %** | decode is bandwidth-bound; the evaluator card has 76.3 % of the SXM4-80's bandwidth. With the PCIe-80 FLOP rate: 174.5 s |
| prefill rate, dense part | 214.6 TFLOPS | 216.6 | +0.9 % | - |
| prefill rate, attention | 184.4 TFLOPS | 184.4 | 0.0 % | - |
| decode step, fixed part | 12.16 ms | 12.58 ms | +3.4 % | - |
| decode step, per 100K context | 1.613 ms | 1.289 ms | **-20.1 %** | existing fits a third term (-0.201 ms per decoding request) that is collinear with context. Both reproduce the measured step means: 15.20 vs 15.16 ms (n=1), 15.82 vs 15.82 (n=2), 16.08 vs 16.19 (n=3) |
| blocked time, pool full / not full | 39.6 / 18.2 s (>= 90 %) | 36.7 / 21.0 s (>= 95 %) | **-7.3 % / +15.5 %** | threshold only: at 90 % my classifier gives 39.6 / 18.2. Total 57.8 s in both |
| KV capacity what-if | 199.8 s (pool x2, 31.7 s blocked left) | 195.2 s (pool unlimited, B1); expected 190.3 s | -2.3 % / -4.7 % | different what-ifs; the existing report has no "stall fully removed" case |
| simulator error on the kappa-4 run | -11.3 % | -9.5 % | - | same weakness in both simulators |

Summary of the comparison: the two estimates agree on the conclusion and on the measured rates. The existing
"87.6 s floor" is not a floor of the workload (it prices recomputation and work that exact computation can skip), and
it has no decode term; the two errors nearly cancel (87.6 vs 88.9 s). The existing "~145 s" practical floor is for the
SXM4-80; for the evaluator it is 159.6 s at the same FLOP rate and 174.5 s at the PCIe-80's FLOP rate.

## 9. Limits of this audit

* No number was measured on the evaluator card. The PCIe-80 runs show that a PCIe A100 can be 9 to 12 % slower than
  the SXM4-80 on the same kernels; whether the 40GB PCIe card matches the PCIe-80 is NOT AVAILABLE.
* 312 TFLOPS and both bandwidths are specification values, not measurements.
* The hard floor assumes standard matrix multiplication and counts no GDN recurrence, norms or sampling.
* Summary length is not a constant of the workload (609 to 1200 tokens across BF16 runs).
* Model B checks TPOT only as a final mean and does not model TTFT, the sibling stall or preemption.
* Which admission rule blocks each step is not in the SXM4-80 traces (needs step trace v2).
* One run per configuration except the main run and its repeat (216.75 vs 218.8 s). Two runs on the PCIe-80.

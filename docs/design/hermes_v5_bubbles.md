# HERMES v5 — where the GPU time goes ("bubbles") and what we did about it (2026-12-08)

User directive (2026-12-08 ~16:40 KST): observe where bubbles form, considering kernel and workload characteristics,
and attack them, without A100 access. Everything below is either measured on the dev GPU (RTX 5080 16 GB, 84 SMs;
**relative evidence only**) or computed with the A100 cost model (`benchmarks/sim/hard_sim.py`, **[model]**).

## 1. Three levels of observation

| level | tool | what it can see on the dev box |
|---|---|---|
| kernel | `benchmarks/kernels/bubble_bench.py` (torch profiler + CUDA events, no weight offload) | per piece of a prefill step: wall vs GPU-busy, kernel count, achieved TFLOP/s, host syncs |
| engine | `scripts/run_bench.sh` client `profile:` + `configs/experiments/dev/dev_v5_profile.yaml` (vLLM torch profiler), `benchmarks/evaluation/bubble_trace.py` | idle gaps between kernels / steps, CPU op active during each large gap, kernel time by category, per-step stats |
| workload | A100 model components (`components_s`, `breakdown` in `results/sim/hard_v5/*.json`) | where a saturated A100 spends its time: linear, attention, GDN, decode-only steps, small-prefill steps, per-step overhead |

## 2. Observations

### 2.1 Kernel level (`results/dev-rtx5080/bubble_bench/`)
| piece | GPU idle | efficiency | note |
|---|---|---|---|
| MLP GEMMs, 7616 tokens | 1% | 107 TFLOP/s | no bubble |
| SEG-FA2 dense, 7616 rows @ 64K / 196K | 0.1% | 101 TFLOP/s | FA2 98% of the time, merge 1.8%, gather 0.6% |
| SEG-FA2, **256 rows** @ 64K / 196K (short question on a cached book) | 1-3% | **67-69 TFLOP/s** | under-occupied: 256 rows = 4 q-blocks x 16 heads = 64 CTAs (76% of 84 SMs; 59% of an A100's 108) |
| SEG-FA2, 1024 rows | 0.5% | 77 TFLOP/s | 256 CTAs = 3.05 waves (wave quantization) |
| GDN (FLA chunked), 7616 / 1024 tokens | **14% / 49%** | — | 7 Triton launches per layer, launch gaps |
| SPA r20 @ 64K | **12%** | — | host syncs in the selector (`.tolist()`) stall the launch queue |

### 2.2 Engine level (EXP-050, `results/dev-rtx5080/exp050-profile-mixed/bubbles.json`)
Mixed load (2 held-out books, burst of questions), v1.0.3 features on the dev GPU: **GPU idle 0.8%** of the 21.2 s
window. Large gaps (>= 0.1 ms) total 119 ms: CPU embedding gather (`index_select`, HERMES_EMBED_ON_CPU) ~5 ms per
prefill step, scheduler / input preparation between steps ~2 ms, a few D2H copies. The dev GPU is never starved: it
is saturated by the weight offload (Memcpy HtoD 29% of kernel time; decode-only steps 230 ms instead of ~15 ms on an
A100), so engine-level idle time is NOT where the dev box (or, by the model, the A100) loses throughput.

### 2.3 Workload level [model] (`results/sim/hard_v5/matrix_calibrated.json`, policy v3-k3p)
Saturated hard scenarios, share of makespan (v1.0.3 -> v5c-r20):
- linear layers 42-49% -> 50-57% (weights read every step + GEMMs);
- attention 29-44% -> 12-28% (SPA);
- **decode-only steps 13-30% -> 18-34%**: steps with no prefill read all 16 GB of weights for a handful of tokens
  (arithmetic-intensity bubble, not idle time); mostly the tail of a burst, when only long generations remain;
- small-prefill steps (question suffixes) 16-46%: memory-bound, plus the FA2 occupancy loss of 2.1;
- per-step CPU overhead 6-8%; GDN 5-7%; decode KV reads 1-13%.

The schedule itself is not the lever: TPOT guard kappa 4.5 -> 7.5 and chunk 7616 -> 12288 change QPS by +-1-3%
(`results/sim/hard_v5/kappa_chunk_sweep.json`).

## 3. Attacks

| bubble | fix | status | effect |
|---|---|---|---|
| FA2 under-occupancy on short chunks (2.1) | **SEG-FA2 KV packing** (`HERMES_SEG_FA2_PACK_ROWS`, default 2048): one FA2 varlen call covers p sub-segments of the gathered keys, each a "sequence" with a copy of the queries; p chosen for the best wave efficiency; exact (LSE merge); off for LL-DCE row subsets (bit identity kept) | implemented, 6 GPU tests | dev: **x3.2** at <= 64 rows, **x1.14-1.25** at 256-1024 rows (`bubble_bench/qtail_pack.json`) |
| SPA selector host syncs (2.1) | fixed keep fraction -> k known on the host: no `.tolist()`, top-k instead of a full sort | implemented | removes the 12% idle at 64K (adaptive TAU mode still syncs once) |
| GDN launch gaps | (not attacked: GDN is 5-7% of the A100 step; gaps are ~15% of that at full chunks -> <1%) | open | — |
| CPU embedding gather | (not attacked: ~0.5-1% of an A100 prefill step) | open | — |
| decode-only steps | schedule knobs do not help (2.3); cascade (shared-prefix) decode attention would cut the KV part only (decode_kv 1-13%) | open | — |
| attention FLOPs | SPA (GRAY), see `hermes_v5_spa.md` | dev evidence, not safe yet | — |

## 4. A100 projection of the packing [model] (`results/sim/hard_v5/matrix_pack.json`, policy v3-k3p)
The cost model now has an FA2 occupancy term (`CostX.attn_sms`, `attn_pack`): a short prefill piece runs at the
wave efficiency of its CTAs on 108 SMs; packing raises it (gain capped at the dev-measured x3.2). With the occupancy
modelled, v1.0.3 itself is 2-11% slower than the old model said; packing recovers it (QPS, violating requests):

| scenario | v1.0.3 no occ model | v1.0.3 [occ] | + KV packing | v5c-r20 + packing |
|---|---|---|---|---|
| sample-x1 | 0.1082 (0) | 0.1082 (0) | 0.1082 (0) +0.0% | 0.1082 (0) +0.0% |
| sample-x3 | 0.2950 (0) | 0.2774 (0) | 0.2915 (0) +5.1% | 0.3102 (0) +11.8% |
| sample-burst | 0.2937 (0) | 0.2735 (0) | 0.2896 (0) +5.9% | 0.3277 (0) +19.8% |
| long10-burst | 0.1507 (0) | 0.1358 (2) | 0.1477 (0) +8.8% | 0.1746 (0) +28.6% |
| dist20-burst | 0.2515 (24) | 0.2328 (42) | 0.2486 (24) +6.8% | 0.2845 (6) +22.2% |
| hard-long20-burst | 0.1449 (60) | 0.1348 (72) | 0.1429 (60) +6.1% | 0.1791 (48) +32.9% |
| hard-dist40-r0.3 | 0.2425 (0) | 0.2284 (0) | 0.2418 (0) +5.9% | 0.2506 (0) +9.7% |
| hard-dist40-r1.0 | 0.2599 (141) | 0.2321 (180) | 0.2570 (134) +10.7% | 0.2992 (120) +28.9% |
| hard-sumheavy-burst | 0.2152 (6) | 0.2100 (18) | 0.2142 (11) +2.0% | 0.2460 (0) +17.1% |
| hard-maxlen-burst | 0.1302 (12) | 0.1236 (18) | 0.1289 (12) +4.2% | 0.1600 (0) +29.4% |
| hard-mixed-r0.5 | 0.2245 (18) | 0.2131 (27) | 0.2223 (19) +4.3% | 0.2658 (9) +24.7% |
| hard-cold60-burst | 0.0552 (49) | 0.0509 (50) | 0.0546 (49) +7.3% | 0.0593 (49) +16.5% |
| hard-interleave40-burst | 0.2418 (186) | 0.2199 (192) | 0.2388 (186) +8.6% | 0.2826 (186) +28.5% |

Memory is not the lever either [model] (`pool_sweep.json`): +128K KV tokens (~4.5 GiB at FP8) gives +2-5.5%.
Dev end-to-end check of the packing: EXP-052 (official sample, 0 errors, 50/50 short answers identical, mean ratio
0.9998) and EXP-053 (hard burst, 20/20 identical).

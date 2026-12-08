# Hard scenario suite + SPA (sparse prefill attention) [model]

**Everything here is [model]**: `benchmarks/sim/hard_sim.py`, A100 cost constants are estimates; no GPU was used
(CPU-only simulation, 2026-12-08). Use for relative comparisons and failure modes only, never as A100 results.

v1.0.3 (submitted) = cost `v4-lldce` (SEG-FA2 + LL-DCE, pool 454K FP8-KV tokens) + policy `v3-k3p` (EDF + S3 defer
+ TPOT guard 4.5x + host tier 1.9M tokens + K3 pressure trigger). SPA presets `v5-spa-rXX` = `v4-lldce` + SPA with
`spa_rho` = XX/100, pool 450K (4K tokens of SPA scratch); `v5-spa-r10-min64k` uses `spa_min_ctx` 65536.
SPA cost (CostX.spa_*): pieces with context s >= spa_min_ctx and chunk n > 1024: last 1024 rows dense, other rows
attend sink 1024 + window 4096 + rho * (s - 5120) context keys + causal chunk part at eta 0.92; selector 64 rows x s
keys QK-only at 0.3 f_attn + 60 us host sync per (piece, layer); 7 full-row layers (LL-DCE). Accuracy is NOT modeled:
a smaller rho is always faster here; the usable rho must come from the accuracy gate.

Reproduce: `.venv/bin/python benchmarks/sim/hard_sim.py --scenarios hard-long20-burst hard-dist40-r0.3
hard-dist40-r1.0 hard-sumheavy-burst hard-cold60-burst hard-maxlen-burst hard-interleave40-burst hard-mixed-r0.5
sample-x1 sample-burst long10-burst dist20-burst --costs v4-lldce v5-spa-r05 v5-spa-r10 v5-spa-r20 v5-spa-r30
v5-spa-r10-min64k --policies v3-k3p v3 --json results/sim/hard_v5/matrix.json` (~15 min CPU).

## Hard scenarios (all feasible against the 450K/454K pool; longest prompt 255.6K)

Books: 86 of 103 longbook_sum_eng books fit MAX_LEN; 21 are >= 180K tokens, 12 are < 80K. "burst" = all at t=0.

| scenario | definition | seed | reqs | unique prefill tokens |
|---|---|---:|---:|---:|
| hard-long20-burst | 20 random books >= 180K, 1 summary + 5 short each, book order | 101 | 120 | 4.35M |
| hard-dist40-r0.3 | 40 random books, 6 req/book, Poisson 0.3 req/s | 102 | 240 | 5.51M |
| hard-dist40-r1.0 | 40 random books, 6 req/book, Poisson 1.0 req/s | 103 | 240 | 5.50M |
| hard-sumheavy-burst | 15 random books, 3 summaries (max_tokens 1200, out 900) + 3 short each | 104 | 90 | 2.10M |
| hard-cold60-burst | 60 distinct books, 1 request each (every 6th a summary), no prefix reuse | 105 | 60 | 7.84M |
| hard-maxlen-burst | the 12 longest books that fit (208K-255K), 6 req/book | 106 | 72 | 2.79M |
| hard-interleave40-burst | 40 random books, 6 req/book, round-robin across books | 107 | 240 | 5.85M |
| hard-mixed-r0.5 | 12 books < 80K + 12 books > 180K alternating, round-robin, Poisson 0.5 | 108 | 144 | 3.52M |

## Results, policy v3-k3p (v1.0.3 policy). viol = requests with TTFT or TPOT > 10x single run; viol > 0 = invalid run

| scenario | cost | QPS | makespan s | viol | max TTFT x | max TPOT x | QPS / HW bound |
|---|---|---:|---:|---:|---:|---:|---:|
| hard-long20-burst | v4-lldce | 0.1449 | 828 | 60 | 17.5 | 4.3 | 0.44 |
| hard-long20-burst | v5-spa-r05 | 0.1946 | 617 | 42 | 12.9 | 4.3 | 0.60 |
| hard-long20-burst | v5-spa-r10 | 0.1906 | 630 | 42 | 13.2 | 4.3 | 0.58 |
| hard-long20-burst | v5-spa-r20 | 0.1830 | 656 | 48 | 13.7 | 4.3 | 0.56 |
| hard-long20-burst | v5-spa-r30 | 0.1755 | 684 | 48 | 14.3 | 4.3 | 0.54 |
| hard-long20-burst | v5-spa-r10-min64k | 0.1863 | 644 | 42 | 13.5 | 4.3 | 0.57 |
| hard-dist40-r0.3 | v4-lldce | 0.2425 | 990 | 0 | 7.0 | 4.5 | 0.83 |
| hard-dist40-r0.3 | v5-spa-r05 | 0.2666 | 900 | 0 | 6.3 | 4.4 | 0.91 |
| hard-dist40-r0.3 | v5-spa-r10 | 0.2630 | 913 | 0 | 5.1 | 4.5 | 0.90 |
| hard-dist40-r0.3 | v5-spa-r20 | 0.2628 | 913 | 0 | 5.1 | 4.3 | 0.90 |
| hard-dist40-r0.3 | v5-spa-r30 | 0.2546 | 943 | 0 | 5.9 | 4.4 | 0.87 |
| hard-dist40-r0.3 | v5-spa-r10-min64k | 0.2544 | 944 | 0 | 5.9 | 4.4 | 0.87 |
| hard-dist40-r1.0 | v4-lldce | 0.2599 | 923 | 141 | 23.1 | 4.5 | 0.44 |
| hard-dist40-r1.0 | v5-spa-r05 | 0.3122 | 769 | 121 | 17.8 | 4.3 | 0.52 |
| hard-dist40-r1.0 | v5-spa-r10 | 0.3088 | 777 | 122 | 18.1 | 4.3 | 0.52 |
| hard-dist40-r1.0 | v5-spa-r20 | 0.3004 | 799 | 126 | 18.9 | 4.3 | 0.50 |
| hard-dist40-r1.0 | v5-spa-r30 | 0.2928 | 820 | 126 | 19.6 | 4.4 | 0.49 |
| hard-dist40-r1.0 | v5-spa-r10-min64k | 0.2929 | 819 | 120 | 19.6 | 4.5 | 0.49 |
| hard-sumheavy-burst | v4-lldce | 0.2152 | 418 | 6 | 10.6 | 4.3 | 0.37 |
| hard-sumheavy-burst | v5-spa-r05 | 0.2589 | 348 | 0 | 9.3 | 4.3 | 0.44 |
| hard-sumheavy-burst | v5-spa-r10 | 0.2556 | 352 | 0 | 9.4 | 4.3 | 0.43 |
| hard-sumheavy-burst | v5-spa-r20 | 0.2493 | 361 | 0 | 9.6 | 4.3 | 0.42 |
| hard-sumheavy-burst | v5-spa-r30 | 0.2434 | 370 | 0 | 9.7 | 4.3 | 0.41 |
| hard-sumheavy-burst | v5-spa-r10-min64k | 0.2492 | 361 | 0 | 9.7 | 4.3 | 0.42 |
| hard-cold60-burst | v4-lldce | 0.0552 | 1087 | 49 | 27.5 | 4.5 | 0.52 |
| hard-cold60-burst | v5-spa-r05 | 0.0615 | 975 | 49 | 25.7 | 4.5 | 0.58 |
| hard-cold60-burst | v5-spa-r10 | 0.0611 | 982 | 49 | 25.8 | 4.5 | 0.57 |
| hard-cold60-burst | v5-spa-r20 | 0.0603 | 995 | 49 | 26.0 | 4.5 | 0.57 |
| hard-cold60-burst | v5-spa-r30 | 0.0595 | 1009 | 49 | 26.3 | 4.5 | 0.56 |
| hard-cold60-burst | v5-spa-r10-min64k | 0.0602 | 997 | 49 | 26.4 | 4.5 | 0.56 |
| hard-maxlen-burst | v4-lldce | 0.1302 | 553 | 12 | 11.5 | 4.3 | 0.44 |
| hard-maxlen-burst | v5-spa-r05 | 0.1698 | 424 | 0 | 8.7 | 4.3 | 0.57 |
| hard-maxlen-burst | v5-spa-r10 | 0.1662 | 433 | 0 | 8.9 | 4.3 | 0.56 |
| hard-maxlen-burst | v5-spa-r20 | 0.1597 | 451 | 0 | 9.3 | 4.3 | 0.54 |
| hard-maxlen-burst | v5-spa-r30 | 0.1540 | 467 | 0 | 9.7 | 4.3 | 0.52 |
| hard-maxlen-burst | v5-spa-r10-min64k | 0.1621 | 444 | 0 | 9.2 | 4.3 | 0.55 |
| hard-interleave40-burst | v4-lldce | 0.2418 | 993 | 186 | 22.7 | 4.5 | 0.44 |
| hard-interleave40-burst | v5-spa-r05 | 0.2985 | 804 | 186 | 18.4 | 4.3 | 0.54 |
| hard-interleave40-burst | v5-spa-r10 | 0.2933 | 818 | 186 | 18.7 | 4.3 | 0.53 |
| hard-interleave40-burst | v5-spa-r20 | 0.2836 | 846 | 186 | 19.4 | 4.3 | 0.52 |
| hard-interleave40-burst | v5-spa-r30 | 0.2752 | 872 | 186 | 20.0 | 4.4 | 0.50 |
| hard-interleave40-burst | v5-spa-r10-min64k | 0.2826 | 849 | 186 | 19.5 | 4.5 | 0.51 |
| hard-mixed-r0.5 | v4-lldce | 0.2245 | 642 | 18 | 14.5 | 4.3 | 0.47 |
| hard-mixed-r0.5 | v5-spa-r05 | 0.2824 | 510 | 6 | 13.9 | 4.3 | 0.60 |
| hard-mixed-r0.5 | v5-spa-r10 | 0.2777 | 519 | 7 | 14.0 | 4.3 | 0.59 |
| hard-mixed-r0.5 | v5-spa-r20 | 0.2677 | 538 | 11 | 14.1 | 4.3 | 0.57 |
| hard-mixed-r0.5 | v5-spa-r30 | 0.2609 | 552 | 12 | 14.2 | 4.3 | 0.55 |
| hard-mixed-r0.5 | v5-spa-r10-min64k | 0.2705 | 532 | 10 | 14.6 | 4.3 | 0.57 |
| sample-x1 | v4-lldce | 0.1082 | 555 | 0 | 1.2 | 2.6 | 1.00 |
| sample-x1 | v5-spa-r05 | 0.1082 | 555 | 0 | 0.9 | 2.2 | 1.00 |
| sample-x1 | v5-spa-r10 | 0.1082 | 555 | 0 | 0.9 | 2.6 | 1.00 |
| sample-x1 | v5-spa-r20 | 0.1082 | 555 | 0 | 0.9 | 2.5 | 1.00 |
| sample-x1 | v5-spa-r30 | 0.1082 | 555 | 0 | 0.9 | 2.5 | 1.00 |
| sample-x1 | v5-spa-r10-min64k | 0.1082 | 555 | 0 | 1.0 | 2.5 | 1.00 |
| sample-burst | v4-lldce | 0.2937 | 204 | 0 | 7.8 | 4.5 | 0.41 |
| sample-burst | v5-spa-r05 | 0.3427 | 175 | 0 | 7.1 | 4.3 | 0.48 |
| sample-burst | v5-spa-r10 | 0.3391 | 177 | 0 | 7.1 | 4.3 | 0.47 |
| sample-burst | v5-spa-r20 | 0.3321 | 181 | 0 | 7.2 | 4.3 | 0.46 |
| sample-burst | v5-spa-r30 | 0.3234 | 186 | 0 | 7.3 | 4.3 | 0.45 |
| sample-burst | v5-spa-r10-min64k | 0.3282 | 183 | 0 | 7.5 | 4.3 | 0.46 |
| long10-burst | v4-lldce | 0.1507 | 398 | 0 | 9.0 | 4.3 | 0.44 |
| long10-burst | v5-spa-r05 | 0.1882 | 319 | 0 | 7.1 | 4.3 | 0.55 |
| long10-burst | v5-spa-r10 | 0.1851 | 324 | 0 | 7.2 | 4.3 | 0.54 |
| long10-burst | v5-spa-r20 | 0.1793 | 335 | 0 | 7.5 | 4.3 | 0.53 |
| long10-burst | v5-spa-r30 | 0.1735 | 346 | 0 | 7.7 | 4.3 | 0.51 |
| long10-burst | v5-spa-r10-min64k | 0.1809 | 332 | 0 | 7.4 | 4.3 | 0.53 |
| dist20-burst | v4-lldce | 0.2515 | 477 | 24 | 10.8 | 4.5 | 0.43 |
| dist20-burst | v5-spa-r05 | 0.3064 | 392 | 6 | 10.0 | 4.3 | 0.52 |
| dist20-burst | v5-spa-r10 | 0.2992 | 401 | 6 | 10.1 | 4.3 | 0.51 |
| dist20-burst | v5-spa-r20 | 0.2897 | 414 | 6 | 10.2 | 4.3 | 0.49 |
| dist20-burst | v5-spa-r30 | 0.2827 | 424 | 6 | 10.3 | 4.3 | 0.48 |
| dist20-burst | v5-spa-r10-min64k | 0.2899 | 414 | 6 | 10.3 | 4.3 | 0.50 |

## Relative QPS of SPA vs v4-lldce (v3-k3p), and v3 (no K3) for reference

The last two columns give v3's QPS, its change vs v3-k3p on the same cost, and its violations.

| scenario | n | v5-spa-r05 | v5-spa-r10 | v5-spa-r20 | v5-spa-r30 | v5-spa-r10-min64k | v3 (no K3) v4-lldce | v3 v5-spa-r10 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| hard-long20-burst | 120 | +34.3% | +31.5% | +26.3% | +21.1% | +28.5% | 0.1281 (-11.6%, viol 66) | 0.1674 (-12.2%, viol 48) |
| hard-dist40-r0.3 | 240 | +9.9% | +8.4% | +8.4% | +5.0% | +4.9% | 0.2278 (-6.1%, viol 0) | 0.2541 (-3.4%, viol 0) |
| hard-dist40-r1.0 | 240 | +20.1% | +18.8% | +15.6% | +12.7% | +12.7% | 0.2369 (-8.9%, viol 156) | 0.2847 (-7.8%, viol 132) |
| hard-sumheavy-burst | 90 | +20.3% | +18.8% | +15.8% | +13.1% | +15.8% | 0.2021 (-6.1%, viol 25) | 0.2367 (-7.4%, viol 6) |
| hard-cold60-burst | 60 | +11.5% | +10.7% | +9.2% | +7.8% | +9.0% | 0.0544 (-1.4%, viol 49) | 0.0616 (+0.8%, viol 49) |
| hard-maxlen-burst | 72 | +30.4% | +27.7% | +22.7% | +18.3% | +24.5% | 0.1144 (-12.2%, viol 24) | 0.1478 (-11.1%, viol 6) |
| hard-interleave40-burst | 240 | +23.5% | +21.3% | +17.3% | +13.8% | +16.9% | 0.2149 (-11.1%, viol 186) | 0.2646 (-9.8%, viol 186) |
| hard-mixed-r0.5 | 144 | +25.8% | +23.7% | +19.3% | +16.3% | +20.5% | 0.2050 (-8.7%, viol 29) | 0.2538 (-8.6%, viol 12) |
| sample-x1 | 60 | -0.0% | -0.0% | -0.0% | -0.0% | -0.0% | 0.1082 (+0.0%, viol 0) | 0.1082 (+0.0%, viol 0) |
| sample-burst | 60 | +16.7% | +15.5% | +13.1% | +10.1% | +11.8% | 0.2705 (-7.9%, viol 0) | 0.3018 (-11.0%, viol 0) |
| long10-burst | 60 | +24.8% | +22.8% | +18.9% | +15.1% | +20.0% | 0.1372 (-8.9%, viol 0) | 0.1752 (-5.3%, viol 0) |
| dist20-burst | 120 | +21.8% | +19.0% | +15.2% | +12.4% | +15.3% | 0.2263 (-10.0%, viol 42) | 0.2723 (-9.0%, viol 6) |

## SLO validity: v1.0.3 vs SPA (violations, v3-k3p)

| scenario | v1.0.3 viol (v4-lldce, v3-k3p) | valid with SPA (viol per r05/r10/r20/r30/r10-min64k) |
|---|---:|---|
| hard-long20-burst | 60 / 120 | 42/42/48/48/42 |
| hard-dist40-r0.3 | 0 / 240 | 0/0/0/0/0 |
| hard-dist40-r1.0 | 141 / 240 | 121/122/126/126/120 |
| hard-sumheavy-burst | 6 / 90 | 0/0/0/0/0 |
| hard-cold60-burst | 49 / 60 | 49/49/49/49/49 |
| hard-maxlen-burst | 12 / 72 | 0/0/0/0/0 |
| hard-interleave40-burst | 186 / 240 | 186/186/186/186/186 |
| hard-mixed-r0.5 | 18 / 144 | 6/7/11/12/10 |
| sample-x1 | 0 / 60 | 0/0/0/0/0 |
| sample-burst | 0 / 60 | 0/0/0/0/0 |
| long10-burst | 0 / 60 | 0/0/0/0/0 |
| dist20-burst | 24 / 120 | 6/6/6/6/6 |

* Invalid for v1.0.3: hard-long20-burst, hard-dist40-r1.0, hard-sumheavy-burst, hard-cold60-burst,
  hard-maxlen-burst, hard-interleave40-burst, hard-mixed-r0.5, dist20-burst.
* SPA makes valid (every rho tested): **hard-sumheavy-burst** (6 -> 0) and **hard-maxlen-burst** (12 -> 0).
* SPA reduces but does not remove: dist20-burst 24 -> 6, hard-mixed-r0.5 18 -> 6 (r05), hard-long20-burst 60 -> 42,
  hard-dist40-r1.0 141 -> 120. Unchanged: hard-cold60-burst 49, hard-interleave40-burst 186 (31 of 40 books lose all
  6 requests on TTFT, also with SPA).
* All violations are TTFT; max TPOT x stays <= 4.5 everywhere (TPOT guard).
* hard-cold60-burst cannot be valid for **any exact-attention system** in this model: all of its prefill must finish
  before the last first token, so max TTFT x >= 563 s (dense prefill at 312 TFLOP/s peak) / 46.5 s (largest single-run
  TTFT) = 12.1. hard-interleave40-burst has the same bound at 9.8 (borderline). Linear layers alone give 7.5 and 5.9,
  so only lower-FLOP attention (SPA-like) can, in principle, make them valid. Burst bounds for the others: long20 7.9,
  maxlen 5.2, dist20 4.8, sumheavy 3.8.

## Pure-hardware lower bound (`hw_lower_bound`)

Unique prefill FLOPs (each book prefix once + each request's own suffix; 2 * p_lin per token + exact dense causal
attention in 7 layers; GDN scan FLOPs ignored) at 312 TFLOP/s; decode KV bytes (full prompt + produced context per
decode token, FP8 16 KiB/token) at 1.555 TB/s; makespan LB = max(prefill, decode, last arrival). Weight reads,
overheads and kernel efficiency are ignored, so the bound is loose for decode-heavy cases (sumheavy). The bound is
for exact attention: SPA's fraction can approach or exceed what a dense engine can reach.

| scenario | reqs | prefill PFLOP | t_prefill s | decode KV TB | t_decode s | last arrival s | LB QPS | v1.0.3 frac | SPA-r10 frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hard-long20-burst | 120 | 114.9 | 368 | 71.27 | 46 | 0 | 0.326 | 0.44 | 0.58 |
| hard-dist40-r0.3 | 240 | 126.9 | 407 | 90.22 | 58 | 819 | 0.293 | 0.83 | 0.90 |
| hard-dist40-r1.0 | 240 | 125.6 | 403 | 89.98 | 58 | 249 | 0.596 | 0.44 | 0.52 |
| hard-sumheavy-burst | 90 | 47.7 | 153 | 94.74 | 61 | 0 | 0.588 | 0.37 | 0.43 |
| hard-cold60-burst | 60 | 175.7 | 563 | 23.20 | 15 | 0 | 0.107 | 0.52 | 0.57 |
| hard-maxlen-burst | 72 | 75.8 | 243 | 45.72 | 29 | 0 | 0.296 | 0.44 | 0.56 |
| hard-interleave40-burst | 240 | 136.2 | 437 | 95.77 | 62 | 0 | 0.550 | 0.44 | 0.53 |
| hard-mixed-r0.5 | 144 | 85.5 | 274 | 57.56 | 37 | 304 | 0.473 | 0.47 | 0.59 |
| sample-x1 | 60 | 26.1 | 84 | 19.76 | 13 | 554 | 0.108 | 1.00 | 1.00 |
| sample-burst | 60 | 26.1 | 84 | 19.76 | 13 | 0 | 0.716 | 0.41 | 0.47 |
| long10-burst | 60 | 55.1 | 177 | 34.70 | 22 | 0 | 0.340 | 0.44 | 0.54 |
| dist20-burst | 120 | 64.0 | 205 | 45.29 | 29 | 0 | 0.585 | 0.43 | 0.51 |

## Where the time goes: the 2 hardest scenarios (+ long20), v3-k3p, seconds of GPU step time

Hardest = most SLO violations / provably or nearly infeasible: hard-cold60-burst and hard-interleave40-burst.
Components sum to the makespan (busy 1.00); "linear" = max(weight read, GEMM), "decode-only steps" / "prefill steps"
split the same time by step type.

#### hard-cold60-burst
| cost | makespan | busy | linear | attn dense | SPA tail | SPA sparse | SPA selector | SPA sync | GDN | decode KV | overhead | decode-only steps s | prefill steps s | recomp M | restored M | K3 compressed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4-lldce | 1087 | 1.00 | 502 | 431 | 0 | 0 | 0 | 0 | 78 | 11 | 65 | 7 | 1080 | 0.00 | 0.00 | 9 |
| v5-spa-r10 | 982 | 1.00 | 502 | 276 | 22 | 25 | 2 | 0 | 78 | 11 | 65 | 8 | 974 | 0.00 | 0.00 | 9 |
| v5-spa-r05 | 975 | 1.00 | 502 | 276 | 22 | 18 | 2 | 0 | 78 | 11 | 65 | 8 | 967 | 0.00 | 0.00 | 9 |

#### hard-interleave40-burst
| cost | makespan | busy | linear | attn dense | SPA tail | SPA sparse | SPA selector | SPA sync | GDN | decode KV | overhead | decode-only steps s | prefill steps s | recomp M | restored M | K3 compressed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4-lldce | 993 | 1.00 | 456 | 366 | 0 | 0 | 0 | 0 | 60 | 46 | 66 | 129 | 863 | 0.12 | 0.00 | 33 |
| v5-spa-r10 | 818 | 1.00 | 480 | 90 | 40 | 44 | 4 | 0 | 60 | 46 | 53 | 171 | 648 | 0.34 | 0.22 | 33 |
| v5-spa-r05 | 804 | 1.00 | 481 | 87 | 40 | 33 | 4 | 0 | 60 | 46 | 53 | 171 | 633 | 0.34 | 0.22 | 33 |

#### hard-long20-burst
| cost | makespan | busy | linear | attn dense | SPA tail | SPA sparse | SPA selector | SPA sync | GDN | decode KV | overhead | decode-only steps s | prefill steps s | recomp M | restored M | K3 compressed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v4-lldce | 828 | 1.00 | 348 | 358 | 0 | 0 | 0 | 0 | 44 | 32 | 46 | 114 | 714 | 0.05 | 0.00 | 19 |
| v5-spa-r10 | 630 | 1.00 | 363 | 60 | 42 | 44 | 4 | 0 | 44 | 32 | 40 | 138 | 491 | 0.27 | 0.22 | 19 |
| v5-spa-r05 | 617 | 1.00 | 363 | 60 | 42 | 31 | 4 | 0 | 44 | 32 | 40 | 138 | 478 | 0.27 | 0.22 | 19 |

Notes:
* After SPA the **linear layers are the largest cost** (51-59% of makespan); attention (dense + all SPA parts) drops
  from 37-43% to 22-24% (33% on cold60). Further prefill gains need fewer tokens or cheaper GEMMs, not attention.
* **hard-cold60-burst: SPA reaches only 26% of prefill tokens.** 48% of prefill tokens run in chunks of <= 1024
  tokens (the TPOT guard throttles prefill while the summaries/shorts decode: 728 of 974 prefill-step seconds are
  steps with < chunk/2 tokens), where the 1024-row dense tail covers the whole chunk and SPA does not apply; 26% are
  below spa_min_ctx. Hence only +11% QPS, versus +31% on long20 (72% of tokens on the SPA path).
* K3 + SPA: with SPA, K3 (pressure) releases more prefixes earlier: recompute 0.05M -> 0.27M and restore 0 -> 0.22M on
  long20 (interleave40 0.12 -> 0.34M / 0.22M), still net positive: v3 (no K3) is 1-12% slower than v3-k3p across the matrix; the only exception is cold60 with
  SPA-r10 (v3 +0.8%, same violations).

## Tail on non-final chunks and higher keep fractions [model]

`spa_tail_mid` (HERMES_SPA_TAIL_MID): the 1024-row dense tail is kept only on a prompt's final chunk (piece end ==
prompt length; the engine passes the flag per piece); earlier chunks use `spa_tail_mid` rows (`tm0` = 0, `tm128` =
128). Default `spa_tail_mid=None` = spa_tail, so every earlier result is unchanged (re-run spot checks identical).
rho 0.35 / 0.50 added because real attention looks diffuse on dev (keeping 50% of distant blocks still gives ~2-9%
output error per layer). Policy v3-k3p; cell = QPS gain vs v4-lldce (violations). JSON: `matrix_tail_rho.json`.

| scenario | v4-lldce QPS (viol) | v5-spa-r20 | v5-spa-r20-tm0 | v5-spa-r20-tm128 | v5-spa-r35 | v5-spa-r50 |
|---|---:|---:|---:|---:|---:|---:|
| hard-long20-burst | 0.1449 (60) | +26.3% (48) | +38.0% (36) | +34.9% (42) | +18.6% (48) | +11.1% (54) |
| hard-cold60-burst | 0.0552 (49) | +9.2% (49) | +30.8% (48) | +24.3% (48) | +7.1% (49) | +5.0% (49) |
| hard-maxlen-burst | 0.1302 (12) | +22.7% (0) | +38.9% (0) | +35.2% (0) | +16.3% (0) | +10.7% (6) |
| hard-mixed-r0.5 | 0.2245 (18) | +19.3% (11) | +30.1% (3) | +27.5% (4) | +14.1% (13) | +8.7% (18) |
| hard-dist40-r1.0 | 0.2599 (141) | +15.6% (126) | +26.1% (97) | +21.6% (108) | +11.0% (126) | +6.4% (126) |
| sample-burst | 0.2937 (0) | +13.1% (0) | +21.3% (0) | +19.2% (0) | +8.3% (0) | +4.7% (0) |
| long10-burst | 0.1507 (0) | +18.9% (0) | +34.2% (0) | +29.8% (0) | +12.9% (0) | +6.1% (0) |
| dist20-burst | 0.2515 (24) | +15.2% (6) | +27.5% (0) | +24.5% (0) | +11.0% (6) | +7.3% (18) |

* **The smaller non-final tail is worth more than lowering rho.** At rho 0.20, tm0 adds +8 to +22 points over the
  1024-row tail and beats rho 0.05 with the full tail everywhere (long20 +38.0% vs +34.3%, cold60 +30.8% vs +11.5%).
  It works because the TPOT guard cuts prefill into chunks <= 1024 tokens, which only take the SPA path once the tail
  shrinks. On cold60, dense attention falls from 276 s to 27 s, but the selector rises from 2 s to 37 s: each small
  chunk pays a full 64-row x s selector pass plus sync.
* **Validity:** with r20-tm0, dist20-burst becomes valid (6 -> 0); mixed-r0.5 18 -> 3, long20 60 -> 36, dist40-r1.0
  141 -> 97. maxlen is valid from r20 on, but r50 breaks it again (6). cold60 stays invalid (48-49) whatever the
  setting.
* **Higher keep fractions lose most of the gain:** r35 brings +7 to +19%, r50 +5 to +11%. r50 no longer fixes
  hard-mixed (18) or dist20 (18).
* tm0 / tm128 change accuracy too: rows of non-final chunks feed the next layers' KV. That has to be measured with the
  real accuracy gate.

## Calibrated presets (2026-12-08, after the dev measurements)
`v5c-*`: SPA executor efficiency 0.80 per kept key (dev kernel bench, `results/dev-rtx5080/spa_bench/`), fixed keep
fraction rho (the operating points measured for accuracy in EXP-037..047), `-tm0` = no dense tail on non-final chunks.
Policy v3-k3p. `matrix_calibrated.json`. QPS gain vs v4-lldce (= v1.0.3), violating requests in brackets:

| scenario | v1.0.3 [v4-lldce] QPS (viol) | v5c-r30 | v5c-r20 | v5c-r10 | v5c-r20-tm0 | v5c-r10-tm0 |
|---|---|---|---|---|---|---|
| sample-x1 | 0.1082 (0) | -0.0% (0) | -0.0% (0) | -0.0% (0) | -0.0% (0) | -0.0% (0) |
| sample-x3 | 0.2950 (0) | +4.9% (0) | +5.2% (0) | +5.6% (0) | +5.5% (0) | +5.9% (0) |
| sample-burst | 0.2937 (0) | +8.0% (0) | +12.1% (0) | +14.8% (0) | +19.5% (0) | +24.2% (0) |
| long10-burst | 0.1507 (0) | +12.7% (0) | +17.4% (0) | +21.7% (0) | +31.1% (0) | +40.5% (0) |
| dist20-burst | 0.2515 (24) | +10.8% (6) | +13.9% (6) | +17.6% (6) | +25.1% (0) | +31.5% (0) |
| hard-long20-burst | 0.1449 (60) | +18.4% (48) | +24.2% (48) | +30.1% (42) | +34.7% (42) | +44.7% (30) |
| hard-dist40-r0.3 | 0.2425 (0) | +4.1% (0) | +4.8% (0) | +7.9% (0) | +9.6% (0) | +12.3% (0) |
| hard-dist40-r1.0 | 0.2599 (141) | +10.7% (126) | +14.5% (126) | +17.8% (122) | +23.3% (96) | +30.1% (85) |
| hard-sumheavy-burst | 0.2152 (6) | +11.6% (0) | +14.6% (0) | +17.9% (0) | +20.7% (0) | +25.6% (0) |
| hard-maxlen-burst | 0.1302 (12) | +16.1% (0) | +20.8% (0) | +26.3% (0) | +35.5% (0) | +45.8% (0) |
| hard-mixed-r0.5 | 0.2245 (18) | +13.9% (13) | +18.1% (11) | +22.6% (8) | +27.7% (4) | +34.5% (3) |
| hard-cold60-burst | 0.0552 (49) | +7.0% (49) | +8.6% (49) | +10.3% (49) | +27.9% (48) | +36.3% (48) |
| hard-interleave40-burst | 0.2418 (186) | +11.7% (186) | +15.8% (186) | +20.2% (186) | +24.8% (180) | +31.4% (174) |

## FA2 occupancy + SEG-FA2 KV packing (2026-12-08 evening)
`v4-lldce-occ` = v1.0.3 with the FA2 occupancy term (108 SMs), `v4-lldce-pack` = + KV packing (exact),
`v5c-r20-pack` = + SPA r20. `matrix_pack.json`; table in `docs/design/hermes_v5_bubbles.md` §4.
`kappa_chunk_sweep.json`: TPOT guard kappa 4.5/6/7.5 x chunk 7616/12288 (+-1-3%: not a lever).
`pool_sweep.json`: KV pool +0/32K/64K/128K tokens (sensitivity of QPS to memory).

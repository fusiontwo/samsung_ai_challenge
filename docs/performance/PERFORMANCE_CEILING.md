# Performance ceiling of HERMES (Qwen3.5-9B, one A100, 24 GiB) — 2026-12-12

Tags: **M80** = MEASURED-A100-80GB (pod file named), **NOM** = NOMINAL datasheet, **MOD** = MODEL (arithmetic or
schedule model of `profiling/ceiling/`). Nothing was measured on the A100 40GB PCIe evaluator card. CPU only, no new
GPU measurement. Reproduce (repo root, records checkout via `HERMES_RECORDS_ROOT`, default the main checkout):

```
python profiling/ceiling/model_inventory.py   # -> operator_inventory.json
python profiling/ceiling/ceilings.py          # -> performance_ceiling.json, kernel_roofline.csv, amdahl.csv (~20 s)
python profiling/ceiling/audit.py             # -> t8_interval_audit.json, performance_audit.json
```

Hook: when `results/a100pod/20261212-core-ab/base-nr-trace` (golden T8 with step trace) exists, `ceilings.py` fits
its step model from it and `audit.py` adds its interval audit (`golden_trace`); neither it nor `micro/` existed at
02:35 KST, so nothing from the 12-12 pod is used here.

## 1. Operator inventory (from `config.json` + safetensors headers; `operator_inventory.json`)

Verified from the checkpoint: 32 layers = 24 Gated DeltaNet + 8 full attention (3 GDN, then 1 attention, 8 times),
hidden 4096, FFN 12288, vocab 248,320, LM head untied.

| Block (count) | Operators as served (shape [N, K]) | Weight bytes per layer | GEMM FLOPs / token / layer | Other |
|---|---|---:|---:|---|
| GDN layer (24) | in_proj_qkvz [12288, 4096]; in_proj_ba [64, 4096]; conv1d 8192 ch x 4; L2 norm / gates; chunked delta rule; gated RMSNorm; out_proj [4096, 4096] | 134.8 MB | 134.7 M | 16 key / 32 value heads x 128; state 32 x 128 x 128 FP32 = 2 MiB per layer; chunk 64: 5.85 M FLOPs / token / layer (BF16 tensor-core dots, `chunk_delta_h.py:163`) |
| Attention layer (8) | qkv [10240, 4096] (q 8192 = 16 heads x 256 x 2 incl. output gate; k, v 1024 each); q / k norm + RoPE on 64 of 256 dims; o_proj [4096, 4096] | 117.4 MB | 117.4 M | 16,384 FLOPs per causal pair per layer; GQA 16 : 4; KV INT8 per token-head 2,080 B / token / layer |
| MLP (32) | gate_up [24576, 4096], SiLU x mul, down [4096, 12288] | 302.0 MB | 302.0 M | |
| Head | final norm, lm_head [248320, 4096], sampler | 2.03 GB | 2.03 G per sampled row | |
| Embedding | [248320, 4096] in pinned host memory (production) | 2.03 GB | 0 | 8 KB PCIe H2D per token |
| MTP (`mtp.*`, not loaded) | pre_fc_norm_embedding, pre_fc_norm_hidden, fc [4096, 8192], ONE full-attention layer (trunk shapes) + MLP, norm; no own embedding / LM head | 486.6 MB | | needs its own KV |
| Vision (not loaded) | 27 blocks | 912.0 MB | | |

Totals (MOD on header bytes): checkpoint 19,306,216,416 B = sum over the 399 operators (test
`tests/unit/test_model_inventory.py`); one decode step reads 15.873 GB (decoder 13.839 + LM head 2.034); a prompt
token costs 13.837 GFLOP of GEMM (13.434 with last-layer elimination), 140.5 MFLOP of GDN chunk math and 131,072 FLOPs
per causal pair over 8 layers (114,688 under last-layer elimination); KV 16,640 B / token; GDN + conv state 51.5 MB per
sequence.

One step, per-operator roofline (`rates.py`; kernels of a step run back to back):

| Step | NOM 40GB (312 TF/s, 1,555 GB/s) | M80 best rates (per operator) | Serving now (M80 fit, rc11 T8 trace) |
|---|---:|---:|---:|
| 7,616 prompt rows, context 0 | 0.377 s | 0.517 s | 0.577 s |
| 7,616 rows, context 65,280 | 0.560 s | 0.825 s | 0.914 s |
| 7,616 rows, context 195,840 | 0.925 s | 1.441 s | 1.587 s |
| decode, 1 row, context 100K | 11.35 ms | 11.45 ms (40GB proj. 14.25) | 14.43 ms |

Serving fit (M80 step times, MOD fit, median error 0.9%): prompt step = 73.2 us x tokens + 0.677 ns x causal pairs +
12.6 ms x decode rows riding the chunk; decode-only step = 13.1 ms + 13.1 ms / Mtok of context. Measured-best rates
used (M80): GEMM 216.7-240.1 TF/s at M = 7,616 (`results/a100pod/20261210/hw_ceiling_pcie.json`), prompt attention
183-187 TF/s (`20261211-architecture/a100_pcie_host_prefill_fixed.json`, `20261210/bubble_bench_pcie_c7616.json`), GDN
4.33 us / token in serving (`20261211-architecture/critical_path.csv`), HBM read 1,784 GB/s, decode GEMV 1,505 GB/s
(10.54 ms per weight pass), PCIe 15.4 / 16.3 GB/s. Serving attention runs at 169 TF/s (fit), GEMM at 224 TF/s. FA2
without L2 reuse has 128 FLOP/B, below the 40GB ridge (200 FLOP/B): its 40GB rate depends on an L2 hit rate that was
never measured.

## 2. Four ceilings per workload (QPS = requests / (first arrival -> last completion); `performance_ceiling.json`)

| Workload | Measured (M80, golden) | Theoretical (NOM 40GB) | Empirical (M80; 40GB proj.) | SOTA notes | Integrated: finite / capacity / SLO-constrained |
|---|---:|---:|---:|---:|---|
| T8: 22 docs 71-209K tok, no reuse, Poisson 0.1 | **0.0531** (414.2 s; client 0.0499) | 0.0975 | 0.0689; 0.0676 | 0.0740 | current kernels 0.0545 / 0.0555 / **0.0411**; 40GB proj. 0.0528 / 0.0539 / 0.0398; best rates 0.0614 / 0.0631 / 0.0509; nominal 0.0837 / 0.0873 / 0.0749 |
| T2: 60 req = 10 books x 6 at once, 83% reuse | **0.2519** (238.2 s) | 0.525 | 0.385; 0.370 | 0.432 | current 0.2547 (= capacity); 40GB proj. 0.2376; best rates 0.3014; nominal 0.3839; all 60 within SLO |
| Public sample: Poisson 0.1, same 60 | **0.1082** | 0.1092 | 0.1091 | 0.1091 | 0.1091 everywhere: arrival-bound (60 / 549.6 s = 0.1092) |

All ceilings are MOD. Theoretical / Empirical / SOTA: real arrivals and token counts, no KV limit, no SLO pacing,
decode rows ride prompt chunks. SOTA = empirical + fused SwiGLU (dev measurement), FlashInfer GDN (-11%, M80) and the
model's MTP at 2.24 tokens per pass (dev measurement); UNKNOWN beyond that (`sota_per_operator`). Integrated: KV pool
286,261 tokens (golden `server.log`; 263 pages of 1,088), TPOT pacing at 9.7x the reference TPOT line, EDF, prefix
defer; capacity = 110 T8 documents queued at t = 0; SLO-constrained = largest Poisson rate with every request of a
110-request T8 stream within 10x TTFT (reference fit, M80, 130 cold prompts: 7.98 s x (n / 100K) + 4.99 s x
(n / 100K)^2, error <= 2.4%) and 10x TPOT (11.86 ms + 19.86 ms / Mtok), two seeds. The schedule model reproduces the
measured makespans at production kappa 6: T8 rc11 -1.9%, T8 golden -1.3%, T2 golden -0.7% (`calibration`).
At most 3 T8 documents fit the pool at once (the 3 smallest); 71% of document pairs fit together.

## 3. Audits from raw traces

**(a) T8 414 s** (`t8_interval_audit.json`). The rc11 trace (`20261211-s2/nr-cand`, 410.2 s from first send) tiles
100.0% of its wall clock with mutually exclusive intervals (anchor uncertainty -0.02/+0.05 s): send -> first step 0.58 s;
prompt-carrying steps 336.5 s attributed (prefill-only 181.7 + mixed 154.8); decode-only 72.9 s = kv-paced 40.0 +
policy 18.9 + nothing waiting 10.4 + kv-admission 3.6; idle 0.25 s. The record's four numbers
(`docs/research/hx_1212/bubble_inventory.md` section 2) come from two builds and overlap: 337 and 40 are rc11 trace
classes; "23-25 s decode-only" is the rc9 controller counter `decode_only_steps` (1,757) printed at update 5,000, a
snapshot that counts pacing decisions also inside KV-paced steps (rc11: counter 1,988 against 1,316 'policy' steps in
the whole trace, so >= 672 overlap); the 9.1 s tail (rc9 client) lies inside the decode-only class. For the golden
414.2 s only the tail (2.2%) is measured; the calibrated model explains 409.0 s (98.7%); **5.2 s (1.3%) UNKNOWN**.
The KV-wait seconds are decode work, not idle: removing the KV limit saves 9.7 s in the model, not 37 s.

**(b) 82.08 s floor** (`performance_audit.json`). Reproduced to 0.01 s from the inventory for the record's counts
(1,204,793 tokens, 8.217e10 pairs: dense 16.186 PFLOP + attention 9.424 PFLOP at 312 TF/s). It holds only as a
compute floor for the IDEAL prefix trie at the nominal peak: the executed work (1,238,317 tokens, 8.599e10 pairs) gives
84.93 s; + GDN chunk math and LM head 85.49 s; the per-operator roofline of every executed prompt chunk (memory-bound
operators included) is 91.3 s at NOM 40GB and 136.0 s at M80 best rates; serving took ~154 s. At the pods' ~1.2 GHz
clock the peak is ~266 TF/s (MOD), the 40GB card's sustained clock is UNKNOWN. Decode, tail and host time are outside it.

**(c) 22 / 337 s = 0.0653.** T8 prompt work alone (MOD): serving fit 332.8 s -> 0.0661; NOM 40GB 203.8 s -> 0.1079;
M80 best rates 301.4 s -> 0.0730 (40GB proj. 0.0725); SOTA 290.7 s -> 0.0757. These bound QPS only if decode costs
nothing on the critical path; with the decode work and the pool, see the Integrated column (0.0545-0.0837).

## 4. Levers (`amdahl.csv`; one at a time on the calibrated current system, kappa 6, golden pool; MOD)

Baseline model: T8 409.0 s (0.0538), T2 236.6 s (0.2536).

| # | Lever (assumption) | T8 critical-path s | T8 QPS | T2 s | T2 QPS |
|---:|---|---:|---:|---:|---:|
| 1 | 3 tokens per decode pass (speculation, same pass cost) | 51.4 | 0.0615 | 56.7 | 0.3335 |
| 2 | prompt GEMM at nominal 312 TF/s (now 224) | 42.9 | 0.0601 | 21.2 | 0.2785 |
| 3 | 2 tokens per decode pass | 39.0 | 0.0595 | 42.6 | 0.3093 |
| 4 | prompt attention at the GEMM's fraction of nominal (169 -> 224 TF/s) | 34.1 | 0.0587 | 18.4 | 0.2750 |
| 5 | prompt step = per-operator sum at best rates (remove 5.3 us / token host, launch, idle) | 16.6 | 0.0561 | 3.6 | 0.2575 |
| 6 | fused SwiGLU (act_mul gone, gate_up -8.1%) | 10.5 | 0.0552 | 4.4 | 0.2584 |
| 7 | end tail removed | 9.8 | 0.0551 | 17.6 | 0.2740 |
| 8 | KV-capacity wait removed (unbounded pool) | 9.7 | 0.0551 | 24.3 | 0.2826 |
| 9 | +1.0 GiB KV pool (+52K tokens) | 7.0 | 0.0547 | 11.5 | 0.2666 |
| 10 | GEMM at the isolated best rate | 4.0 | 0.0543 | 1.8 | 0.2555 |
| 11 | decode row riding a chunk at its marginal 1.7 ms (now 12.6 ms) | 2.9 | 0.0542 | 2.8 | 0.2567 |
| 12 | GDN launch gaps removed (23%) | 2.8 | 0.0542 | 1.3 | 0.2550 |
| 13 | +0.5 GiB KV pool | 0.3 | 0.0538 | 0.0 | 0.2536 |

Combined, simulated jointly (not summed): **C1** exact software (6 + 12 + 11 + 0.5 GiB): T8 -17.2 s -> 0.0562, T2 -8.8 s
-> 0.2634. **C2** = C1 + 2 tokens per decode pass: T8 0.0622, T2 0.3243. **C3** = C2 + attention at the GEMM fraction
+ per-chunk overhead removed: T8 0.0718, T2 0.3679. All keep 22/22 and 60/60 within the SLO in the model. On T8 the
prompt work is 82% of the makespan: no scheduling lever reaches the T8 empirical ceiling (0.0689); per-token prompt
cost (GEMM, attention, per-chunk overhead) and decode passes are the only large terms.

## 5. Contradictions with the records

1. `docs/research/hx_1212/bubble_inventory.md` section 2 vs `t8_interval_audit.json`: its T8 parts are from rc11 and
   rc9, are not exclusive, and the 23-25 s comes from a counter snapshot (above).
2. Same file, sections 2-3 ("290,799-token pool"): the golden build has 286,261 tokens (`20261211-rc9-holdout/
   release-no-reuse/server.log`, `20261211-rc9-core/release-burst/server.log`); 290,799 is rc11 / 12-10.
3. Same file, row 2 ("+24 pages = -11 s on T2", MOD) vs this model: +0.5 GiB (~24 pages) = 0.0 s, +1.0 GiB = -11.5 s.
   Both are models; the threshold depends on which books fit together.
4. `results/a100pod/20261211-profile-audit/kernel_roofline.csv` rows C05+C10 / C06 and `bubble_inventory.md:48-49`:
   `observed_s` 74.16 / 61.41 s is executed work (1,238,317 tokens), `conditional_floor_s` 51.88 / 30.21 s uses the
   ideal-trie FLOPs (16.186 / 9.424 PFLOP). On executed work the floors are 53.32 / 31.61 s, the gaps 20.8 / 29.8 s
   (not 22.3 / 31.2).
5. `docs/research/hx_1211/break_local_optimum.md:27` gives the executed counts (1,238,317 tokens, 8.599e10 pairs) and
   then "82.08 s" and "2.21 PFLOP more to cut for 75 s"; line 91 labels the 82.08 s as exact-trie. On the executed
   work the floor is 84.93 s and reaching 75 s needs 3.10 PFLOP cut (26.50 - 23.40), not 2.21.
6. Bubble inventory "decode-only ... 10.5 ms floor": 10.54 ms is the M80 GEMV time on the 80GB card; the NOM 40GB floor
   is 10.2 ms, the bandwidth-scaled 40GB projection of the measurement 13.1 ms. Its "reachable peak ~280 TF/s" at
   ~1.2 GHz is 266 TF/s at 1.2 GHz (280 needs ~1.27 GHz).
7. `docs/research/sota_2025/B_hybrid_models.md:150` ("FlashInfer GDN is SM90 and SM10x/12x only") vs
   `results/a100pod/20261210/bubble_bench_pcie_c7616.json` (`gdn-flashinfer T=7616` ran on the A100 80GB PCIe through
   vLLM's wrapper, 1.439 vs 1.619 ms; `benchmarks/kernels/bubble_bench.py:124`). Both can hold: vLLM's backend
   selection returns "triton" on SM80, the kernel itself runs. Agreement with the Triton output is not recorded in that
   file, so the SOTA regime's -11% GDN is a speed figure only.

## 6. UNKNOWN

40GB card: sustained SM clock under 250 W, HBM rate, L2 behaviour of FA2 (40 MB L2 on both, but less HBM headroom),
PCIe on the evaluator host. Golden (rc9) step-level split of T8 (5.2 s unexplained; pending pod trace). Hardware DRAM
counters on any A100. Cost of a speculative pass with 2-3 verified tokens and its acceptance on long summaries (levers
1 and 3 assume the same pass cost). Fused SwiGLU on an A100. Whether the official workload resembles T8 (the score
0.045 lies between the modelled SLO-constrained rate 0.040-0.041 and the capacity 0.054-0.056 of T8-like streams).

## 7. A100 micro-benchmarks that replace NOM / MOD figures

| Quantity | Shapes | Script |
|---|---|---|
| sustained BF16 GEMM per real shape | M in {1088, 2176, 3264, 4352, 7616, 7617-7620, 15232} x [24576,4096], [4096,12288], [12288,4096], [4096,4096], [10240,4096], [64,4096], [248320,4096] | `benchmarks/micro/hw_ceiling.py` (gemm; measures 1088 and 7616 only); cuBLAS vs cuBLASLt: `benchmarks/micro/bf16_blas_dispatch_bench.py --rows 1088 7616` (db09554, research branches, not on this branch) |
| fused gate_up + SiLU x mul | M = 7616, [24576, 4096] | gap (dev-only A/B in `20261211-profile-audit`) |
| HBM read / copy | 2 GiB | `hw_ceiling.py` (hbm) |
| L2 hit rate and DRAM bytes of FA2 | 7,616 rows x context 65,280 / 195,840, hd 256, GQA 4 | gap: Nsight Compute `lts__t_sector_hit_rate.pct`, `dram__bytes_read.sum` |
| prompt attention per shape | rows 1088 / 2176 / 4352 / 7616 x context 0-200K | `benchmarks/micro/attn_seg_bench.py --ctx 65280 195840 --seg 32768`, `benchmarks/kernels/attn_prefill_bench.py`; rows below 7,616 are a gap |
| decode attention split-KV (int8 per token-head) | 1-8 rows x context 50K / 100K / 200K | `benchmarks/micro/pth_decode_bench2.py`, `pth_decode_mq_bench.py` |
| GDN prompt chunk (+ FlashInfer output check) | T = 7616 / 1088, 32 heads | `benchmarks/kernels/bubble_bench.py` (gdn, gdn-flashinfer; timed 12-10, output agreement a gap) |
| PCIe H2D / D2H pinned | 256 MiB; 8 KB x 7616 gathers | `hw_ceiling.py` (pcie), `benchmarks/microbench/pcie_bw.py` |
| kernel launch and CUDA-graph replay overhead | empty kernel; decode graph batch 1 / 2 / 4 replay vs eager | gap |
| decode row riding a prompt chunk | 7616 rows + D = 0 / 1 / 2 / 4 decode rows | gap (`benchmarks/kernels/overlap_bench.py` covers two streams, not one mixed step) |
| clock / power under load | SM clock, power draw, enforced limit at 100 ms during a GEMM loop and a decode loop | gap (`benchmarks/evaluation/nvml_sampler.py` samples memory only) |
| serving step trace of golden T8 | the T8 workload on v1.3.5 with `HERMES_SCHED_PROF` | `results/a100pod/20261212-core-ab/base-nr-trace` (hook above; replaces the rc11 fit and the 5.2 s UNKNOWN) |

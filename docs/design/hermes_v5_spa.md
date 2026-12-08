# HERMES v5: SPA (sparse prefill attention) and the hard-scenario suite (2026-12-08)

Status: implemented behind a flag, dev-measured, **not released**. Labels: **[model]** `benchmarks/sim/hard_sim.py`
(A100 estimates), **[dev]** RTX 5080 16 GB (relative evidence only), **[src]** vLLM v0.34.0 source.
Compliance: **GRAY** (compliance matrix row 13b). The user asked on 2026-12-08 to target the gray zone and the saturated
regime; that is a decision to develop it, not to release it. A release with SPA needs the user's explicit approval of
that tag (and, ideally, an organizer answer on approximate attention). The production config has no SPA, and a test
keeps it that way (`tests/compliance/test_configs.py::test_spa_gray_guard`).

## 1. Why
At the official sample rate every valid system scores ~0.108 QPS (arrival-bound). Ranking is decided by the private
scenarios, which are presumably heavier, i.e. by throughput at saturation and by staying inside the per-request
TTFT/TPOT limits. After SEG-FA2 + LL-DCE, the [model] time split of a saturated long-book run is linear layers ~45-50%,
prefill attention ~37-43%, GDN ~5%, rest overhead/decode. Attention is the only large term that is not fixed by the
rules (weights stay BF16 -> GEMM FLOPs are fixed), and its cost grows with the context: an 8K chunk at position 150K
spends ~1.4x more FLOPs in the 8 attention layers than in all linear layers.

## 2. Mechanism (`src/hermes/kernels/spa.py`, `src/hermes/engine/spa_patch.py`)
Runs inside the SEG-FA2 prefill wrapper (same FP8->BF16 scratch, same FA2 non-paged kernel, same exact LSE merge).
For each prefill request chunk (c rows at cached context P) and each attention layer except the last:
- **eligible** only if P >= 32K (HERMES_SPA_MIN_CTX); shallower chunks are dense.
- **dense rows:** the last 1024 rows of the chunk (HERMES_SPA_TAIL): on the prompt's final chunk these are the
  instruction/question and the rows vLLM samples; the last layer (LL-DCE layer) is always dense.
  `HERMES_SPA_TAIL_MID` can shrink the tail of non-final chunks (needs K3's request map; default = TAIL).
- **sparse rows** [0, c-1024): exact attention over sink [0, 1024) + local window [P-4096, P) + the chunk itself
  (causal) + the selected 64-token key blocks of the middle.
- **selection** per chunk and KV head: 64 sampled query rows (strided, incl. first and last); a Triton kernel computes,
  for every 64-token block, each sampled row's block log-sum-exp of the exact scaled logits (QK only, K read once);
  block mass = exp(blse - row lse); importance = max over the KV head's 4 query heads of the mean mass over rows; keep
  the smallest k such that **every** query head keeps >= TAU = 0.95 of its sampled mass, clipped to
  [2%, 50%] of the middle blocks. Per-head selections differ (each KV head gathers its own blocks; one FA2 call serves
  all heads because k is shared). One host sync per (chunk, layer) sizes the gather.
- Positions need no care: vLLM caches post-RoPE K, and every selected block lies before the chunk.
- **Zero-error:** any exception disables SPA for good (log once) and the call is served dense by SEG-FA2.
- **Memory:** 25.5 MiB of fixed buffers (+64 MiB in shadow mode), reserved by the launcher like the SEG scratch.
- **Shadow mode** (`spa: shadow`): the served output is the dense one; SPA runs beside it and logs the relative L2
  error of the sparse rows per layer: a no-risk way to measure selection quality on real data.

Tests: `tests/correctness/test_spa.py` (7, GPU): block-LSE kernel vs torch; executor exact for a given per-head selection
(fp32 masked reference, 2 gather segments); keep-everything == dense; concentrated attention keeps <= 10% of blocks at
rel. error < 3%; through the FlashInfer wrapper the dense tail rows and shallow requests are unchanged and the last
layer stays dense; injected error -> dense, SEG-FA2 stays on; shadow output == dense.

## 3. Hard-scenario suite [model] (`results/sim/hard_v5/README.md`)
Eight scenarios built to break v1.0.3: 20 long books (>= 180K) in a burst; 40 books at 0.3 and 1.0 req/s;
summary-heavy (3 summaries per book); 60 cold books with no prefix reuse; the 12 longest books (208K-255K); 40 books
interleaved; short/long mix at 0.5 req/s. v1.0.3 is SLO-invalid on seven of the eight (all but dist40-r0.3); every
violation is TTFT (TPOT stays <= 4.5x). QPS of v1.0.3 (violating requests) and the change with SPA at three keep
fractions rho of the middle context (policy v3-k3p = v1.0.3's):

| scenario | v1.0.3 QPS (viol.) | + SPA rho 0.20 | + SPA rho 0.10 | + SPA rho 0.05 |
|---|---|---|---|---|
| hard-long20-burst | 0.1449 (60/120) | +26.3% (48) | +31.5% (42) | +34.3% (42) |
| hard-dist40-r0.3 | 0.2425 (0/240) | +8.4% (0) | +8.4% (0) | +9.9% (0) |
| hard-dist40-r1.0 | 0.2599 (141/240) | +15.6% (126) | +18.8% (122) | +20.1% (121) |
| hard-sumheavy-burst | 0.2152 (6/90) | +15.8% (**0**) | +18.8% (**0**) | +20.3% (**0**) |
| hard-maxlen-burst | 0.1302 (12/72) | +22.7% (**0**) | +27.7% (**0**) | +30.4% (**0**) |
| hard-mixed-r0.5 | 0.2245 (18/144) | +19.3% (11) | +23.7% (7) | +25.8% (6) |
| hard-interleave40-burst | 0.2418 (186/240) | +17.3% (186) | +21.3% (186) | +23.5% (186) |
| hard-cold60-burst | 0.0552 (49/60) | +9.2% (49) | +10.7% (49) | +11.5% (49) |
| sample-burst | 0.2937 (0/60) | +13.1% (0) | +15.5% (0) | +16.7% (0) |
| long10-burst | 0.1507 (0/60) | +18.9% (0) | +22.8% (0) | +24.8% (0) |
| dist20-burst | 0.2515 (24/120) | +15.2% (6) | +19.0% (6) | +21.8% (6) |
| sample-x1 (official rate) | 0.1082 (0/60) | 0.0% | 0.0% | 0.0% |

Findings:
- Two scenario classes become valid with SPA (summary-heavy, max-length books); several others lose violations.
- **cold60 and interleave40 are infeasible for any exact-attention system** in the model: with all requests at t=0 the
  last first token waits for all prefill; peak-FLOP prefill alone is 12.1x (cold60) / 9.8x (interleave40) of the
  largest single-run TTFT. A scenario of that kind cannot be in a fair private set, or the TTFT rule is aggregated.
- After SPA the linear layers dominate (51-59% of makespan); attention falls from 37-43% to 22-24%.
- rho is not free: the sim does not model accuracy. The usable operating point comes from the dev accuracy runs (§4).

## 4. Dev measurements
(filled in from EXP-036.. below; RTX 5080, eager + weight offload, max_model_len 224000 since the desktop now holds
~0.7 GiB of the card.)

### 4.1 EXP-036: selection quality on real data (shadow mode, held-out books, `results/dev-rtx5080/exp036-*`)
Shadow mode serves the dense output and evaluates SPA beside it on the same inputs (8 held-out books, seed 21, cold
prefill of each book, 250 chunk-layer calls at 32K-218K context). Relative L2 error of the sparse rows' attention output
vs dense, and kept keys (fraction of the dense key count), chunk-level selection (one block set per chunk and KV head):

| TAU (mass kept per query head) | kept keys, ctx < 64K | 64-128K | >= 128K | rel. error mean (max) |
|---|---|---|---|---|
| 0.90 | 0.770 | 0.744 | 0.742 | 0.030 (0.052) |
| 0.95 | 0.866 | 0.847 | 0.845 | 0.019 (0.036) |
| 0.98 | 0.937 | 0.925 | 0.923 | 0.011 (0.022) |
| 0.995 | 0.981 | 0.975 | 0.975 | 0.005 (0.013) |

Oracle diagnostics on the same calls (fraction of 64-token blocks needed to reach TAU of the context mass):
| TAU | one sampled row on its own | 8 sampled rows sharing a selection | chunk (64 rows, as implemented) |
|---|---|---|---|
| 0.90 | 0.285 | 0.458 | ~0.74 |
| 0.95 | 0.404 | 0.598 | ~0.85 |
| 0.98 | 0.549 | 0.740 | ~0.93 |

Per layer (TAU 0.90): error 0.031-0.039 in layers 3-15, 0.025 in 19-23, 0.016 in layer 27 (the deepest is the most
concentrated). Earlier build (EXP-036b, coverage normalized over the distant context only, keep capped at 50%):
53% of the keys kept, error 0.027-0.078 per layer.

Reading: **the full-attention layers of Qwen3.5-9B attend diffusely on these books, and the diffuseness does not
fall with depth** (the kept fraction is the same at 40K and at 200K). Even a per-row oracle at 64-token granularity
needs 29% of the blocks for 90% of the mass; a chunk-shared selection needs 74%. Mass-preserving SPA therefore saves
only 15-25% of prefill attention at a 2-3% per-layer output error, which the [model] turns into a few % of QPS. The
large QPS numbers of §3 need rho ~0.1-0.2, i.e. dropping ~30-60% of the attention mass of the sparse rows: whether the
task scores tolerate that is an end-to-end question (§4.2), not something the mass criterion can promise.

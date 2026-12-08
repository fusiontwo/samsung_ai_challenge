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

### 4.2 EXP-037/038: does accuracy tolerate dropping most of the mass? (official client, 60 requests)
SPA with a **fixed** keep fraction of 20% of the middle blocks (TAU off; 24.6% of the dense attention keys incl. sink,
window and tail) vs the same image dense: 0 errors both; accuracy 0.8498 vs 0.8482 (mean ratio 1.002, per-request min
0.900, a summary); **all 50 short answers identical to dense**; summaries 0.3996 vs 0.3903 (summaries differ between
any two runs, EXP-025). The mass criterion of §4.1 is therefore far stricter than the task scores: the rows of the
chunk carry the book forward through the residual stream and 7 other attention layers, and the answers are read by
the dense question rows.

### 4.3 EXP-039: keep fraction x dense tail on held-out books (closed loop, concurrency 1)
7 held-out books (seed 31; 85K-183K tokens), per book 2 next-sentence + 2 fill-in-the-blank questions (24 requests; the
first request of a book is its cold prefill, the others hit the prefix cache):

| config | errors | accuracy (dense 0.9026) | outputs identical to dense | cold-prefill TTFT vs dense (183K book; all 7) | SPA keys kept |
|---|---|---|---|---|---|
| r20 (tail 1024 everywhere) | 0 | 0.9392 | 23/24 | x0.832; sum x0.872 | 26.6% |
| r10 | 0 | 0.9392 | 23/24 | x0.785; sum x0.840 | 17.4% |
| r20 + TAIL_MID 0 | 0 | 0.9392 | 23/24 | x0.774; sum x0.834 | 26.6% |
| **r10 + TAIL_MID 0** | 0 | 0.9392 | 23/24 | **x0.751; sum x0.816** | 17.4% |

The one differing answer (en_sum_next/123/1, a multiple-choice next-passage question) is the same in all four SPA runs:
dense picks D (score 0.12), every SPA variant picks B (score 1.0). One flip, in SPA's favour, is noise-level evidence. TAIL_MID 0 crashed in its first build (an empty dense-tail call, CUDA invalid argument): SPA disabled itself,
the run was served dense with 0 errors and 24/24 identical outputs (archive/exp039a) -> fixed + regression test.
The dev GPU streams 3 of 4 decoder layers' weights over PCIe every step (16 GB card), so attention is a smaller share
of a prefill step than on the A100; the kernel-level speedup is the transferable number (§4.4).

### 4.4 Kernel bench (one chunk of 7616 rows, one attention layer; `benchmarks/kernels/spa_bench.py`, RTX 5080)
| context | dense SEG-FA2 | SPA r0.4 | SPA r0.2 | SPA r0.1 | selector |
|---|---|---|---|---|---|
| 32K | 48.9 ms | x1.51 | x1.90 | x2.14 | 0.8 ms |
| 64K | 86.3 ms | x1.60 | x2.15 | x2.53 | 1.5 ms |
| 128K | 169.0 ms | x1.71 | x2.36 | x2.96 | 2.7 ms |
| 196K | 256.5 ms | x1.78 | x2.52 | x3.16 | 4.0 ms |
(dense 1024-row tail included, as served.) Derived executor efficiency per kept key ~0.80 of the dense path; selector
~1.5% of dense. These calibrate the A100 model (§5).

## 5. A100 projection [model, calibrated: `results/sim/hard_v5/matrix_calibrated.json`]
Cost presets `v5c-*` = v1.0.3 (v4-lldce) + SPA with executor efficiency 0.80 (§4.4), policy v3-k3p (v1.0.3's):

| scenario | v1.0.3 [v4-lldce] QPS (viol) | v5c-r20 | v5c-r10 | v5c-r20-tm0 | v5c-r10-tm0 |
|---|---|---|---|---|---|
| sample-x1 | 0.1082 (0) | -0.0% (0) | -0.0% (0) | -0.0% (0) | -0.0% (0) |
| sample-x3 | 0.2950 (0) | +5.2% (0) | +5.6% (0) | +5.5% (0) | +5.9% (0) |
| sample-burst | 0.2937 (0) | +12.1% (0) | +14.8% (0) | +19.5% (0) | +24.2% (0) |
| long10-burst | 0.1507 (0) | +17.4% (0) | +21.7% (0) | +31.1% (0) | +40.5% (0) |
| dist20-burst | 0.2515 (24) | +13.9% (6) | +17.6% (6) | +25.1% (0) | +31.5% (0) |
| hard-long20-burst | 0.1449 (60) | +24.2% (48) | +30.1% (42) | +34.7% (42) | +44.7% (30) |
| hard-dist40-r0.3 | 0.2425 (0) | +4.8% (0) | +7.9% (0) | +9.6% (0) | +12.3% (0) |
| hard-dist40-r1.0 | 0.2599 (141) | +14.5% (126) | +17.8% (122) | +23.3% (96) | +30.1% (85) |
| hard-sumheavy-burst | 0.2152 (6) | +14.6% (0) | +17.9% (0) | +20.7% (0) | +25.6% (0) |
| hard-maxlen-burst | 0.1302 (12) | +20.8% (0) | +26.3% (0) | +35.5% (0) | +45.8% (0) |
| hard-mixed-r0.5 | 0.2245 (18) | +18.1% (11) | +22.6% (8) | +27.7% (4) | +34.5% (3) |
| hard-cold60-burst | 0.0552 (49) | +8.6% (49) | +10.3% (49) | +27.9% (48) | +36.3% (48) |
| hard-interleave40-burst | 0.2418 (186) | +15.8% (186) | +20.2% (186) | +24.8% (180) | +31.4% (174) |

Reading [model]: r10 + TAIL_MID 0 gives **+24% QPS on the official sample replayed as a burst, +31-46% on long-book
bursts, +30% at 1 req/s over 40 books**, and turns dist20-burst, sumheavy and maxlen valid; at the official arrival
rate (sample-x1) nothing changes (arrival-bound, 0.1082). cold60 and interleave40 stay invalid for every system (all
requests at t=0, the TTFT limit cannot be met even at peak FLOPs; §3).

### 5.1 With FA2 occupancy and SEG-FA2 KV packing (`results/sim/hard_v5/matrix_pack.json`)
The cost model gained an FA2 occupancy term (short prefill pieces under-fill 108 SMs; `docs/design/hermes_v5_bubbles.md`).
On that basis v1.0.3 + KV packing (exact, no GRAY) is +2-11% and v5c-r20 + packing +10-33% over v1.0.3 in the
saturated scenarios (sample-burst +19.8%, long10-burst +28.6%, hard-long20 +32.9%, hard-maxlen +29.4%, all [model]);
sample-x1 unchanged (arrival-bound).

### 5.2 Accuracy risk after EXP-040..056 (dev, official sample unless noted; dense-vs-dense min ratio 0.87-0.91)
| run | setting | min per-request ratio | note |
|---|---|---|---|
| EXP-037 / 045 / 047 | r20 (x3) | 0.900 / 0.793 / **0.260** | EXP-047: one degenerate summary (lost the book, looped to max tokens) |
| EXP-040 / 043 | r10-tm0 / r20-tm0 | 0.677 / 0.800 | tm0 = no dense rows on non-final chunks |
| EXP-044 / 046 | r10 / r30 | 0.889 / 0.856 | |
| EXP-055 | r20, 6 held-out summaries (12 books) | 0.954 (mean 0.993) | vs EXP-054 dense |
| EXP-056 | r20 + mean-Delta | see EXPERIMENTS.md | queued behind a foreign GPU job |
All 50 short answers of the official sample were identical to dense in every r20/r10 run; the risk is concentrated in
long free-form summaries, rare (1 of ~45 SPA summaries) but catastrophic for the per-request >= 0.6 rule.
Shadow grids (EXP-048/049/051, per-layer attention-output rel. error, r20): 1 group 0.107, 8 row groups 0.094 (+23%
selector/executor time), row-Delta 0.121 (worse), mean-Delta 0.102 with the bias (error of the mean output) 0.044 ->
0.016. Row groups do not beat simply keeping more (r30 0.085).

## 6. Decision state
- Candidate: `configs/candidates/v5_spa.yaml` (r20 + dense tail on every chunk, gray_ack = the user's directive,
  **release not approved**; r10-tm0 was dropped after EXP-040, and EXP-047 shows r20 is not yet safe for summaries).
  The exact part of v5 (SEG-FA2 KV packing, on by default in the SEG-FA2 kernel) carries no GRAY risk. Production unchanged (v1.0.3). A release with SPA needs the user's explicit approval of that tag.
- A100 checks when access exists (`scripts/a100_campaign.sh` §5b): official + single run of the candidate, the three
  hard held-out scenarios with v1.0.3 and v5; accuracy gates vs the BF16 reference.
- Open: an organizer answer on approximate prefill attention (the rules allow attention-backend changes and KV
  eviction under the accuracy condition and do not name sparse attention).

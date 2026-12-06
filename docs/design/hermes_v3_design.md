# HERMES v3: throughput at saturation (design, 2026-12-05)

Status: design + first implementation. Labels: **[model]** `benchmarks/sim/hard_sim.py` (A100 cost estimates, not a
measurement), **[dev]** measured on the RTX 5080 (SM120; relative evidence only), **[src]** read in vLLM v0.34.0.
No A100 number exists. Research: `docs/research/qps_deepdive/` (5 clusters, 20+ works read at implementation level).

## 1. Why v3
v1.0.2 was designed for the public sample (Poisson 0.1 req/s), where QPS is arrival-bound (0.108 for every valid
system). The private scenarios are undisclosed and presumably heavier. At saturation, QPS = prefill throughput:
the sample's 1.2M unique prompt tokens cost 16.6 PFLOP of GEMM + 10.7 PFLOP of attention; at 100% of 312 TFLOP/s the
ceiling is ~0.69 QPS; [model] v1.0.2 reaches ~0.24 (sample burst, FP8 attention penalty 1.3).

Where the time goes at saturation [model, sample burst, v1.0.2]:
| item | share | lever |
|---|---|---|
| GEMM (cuBLAS, ~75% of peak) | ~35% | fixed (weights BF16; cluster C: all fusions together +4-6%) |
| attention, FP8 KV via FlashInfer (in-kernel FP8->BF16, ~1.3x slower) | ~35% | **SEG-FA2** (below); sparse prefill (GRAY) |
| decode-only steps while KV memory is full (summary decodes hold a book's KV) | ~15% | capacity / scheduling (open) |
| GDN chain (Triton, 7 kernels) | ~5% | FlashInfer SM80 fused kernel (+1.5%, untestable here) |
| per-step overhead, final decode tail | ~10% | async scheduling (on), tail is unavoidable (~12 s) |

## 2. Components (v3 candidate `configs/candidates/v3_segfa2_edf.yaml`)
| # | Component | Status | Evidence |
|---|---|---|---|
| K2 | **SEG-FA2**: keep FP8 KV storage; per prefill request and layer, dequantize cached context in 32K-token segments into a BF16 scratch (Triton gather), run FA2's *non-paged* tuned hdim-256 kernel (context: non-causal; chunk: causal bottom-right), merge partials exactly (LSE, fp32 accumulator). Installed by replacing vLLM's FlashInfer prefill wrapper class; decode unchanged. 320 MiB scratch (+64 MiB during the A/B), reserved in the launcher's memory plan | implemented | [dev] max error vs fp32 reference <= FlashInfer's own (6.8e-5 vs 7.6e-5 at 70K ctx); **1.29-1.34x faster** than FlashInfer-FP8 at 8K chunks, 0-196K context, still 1.13-1.30x at 256-4352-token chunks; dequant+merge overhead ~0 (`results/dev-rtx5080/attn_bench/`); end to end book 5: gates VALID, mean ratio 0.998, min 0.977 (v1.0.2: 0.994 / 0.917) |
| K2b | **Zero-error wrapper**: FlashInfer is planned every step as the fallback; any Python exception in SEG setup/plan/run logs once, switches the process to FlashInfer for good, serves the call with FlashInfer | implemented | `tests/correctness/test_seg_fa2_patch.py` 3/3 (GPU; matches FlashInfer on a mixed batch, A/B decides, injected error falls back without raising); FAIL-0005 |
| K2a | **Online A/B on the serving GPU**: first 16 prefill attention calls with >=16K context run both paths (CUDA events, no host sync), compare outputs; keep SEG only if >=3% faster and outputs agree (rel L2 <= 0.02, max/max <= 0.05; an absolute threshold rejected an exact kernel, EXP-014a) | implemented | [dev] in the real server: 1.29-1.30x, rel L2 2.9e-3 -> SEG-FA2 chosen (EXP-014/015/016/017); protects against SEG being slower on the A100 (unmeasurable for us) |
| S8 | **EDF admission of cold documents** (deadline = arrival + 10 x predicted cold single-run prefill; the 1x key of the first build mis-ordered documents with different arrivals) in the SLO controller | implemented, 2 unit tests | [model] v1.0.2 admits FCFS: burst max TTFT 21.9x single (invalid) -> 9.3x with EDF; 6x rate 11.8x -> 9.2x. The sim's EDF existed only in `a100_sim.py` (cluster D finding) |
| — | S6 SLO controller, S3 prefix deferral, host KV tier, host embedding | unchanged from v1.0.2 | `docs/design/hermes_v2_design.md` |

## 3. Expected effect [model, `hard_sim.py`, constants calibrated by the research clusters]
| scenario | v1.0.2 as implemented | v3 (SEG-FA2 + EDF) | v3 + fused GDN (not enabled) |
|---|---|---|---|
| sample x1 (public) | 0.1082, valid | 0.1082, valid | 0.1082 |
| sample x3 | 0.2388 | 0.2598 (+8.8%) | 0.2634 |
| sample x6 | 0.2424, **invalid** (TTFT 11.8x) | 0.2614, valid | 0.2652 |
| sample burst | 0.2431, **invalid** (TTFT 21.9x) | 0.2603, valid (8.9x) | 0.2637 |
| 10 random books, burst | 0.1969, **invalid** (20.0x) | 0.2119, valid | 0.2146 |
| 20 books, 0.5 req/s | 0.2036, **invalid** (18.9x) | 0.2215, valid | 0.2242 |
| 10 long books (>=180K), burst | 0.1172, invalid | 0.1301, invalid (10.5x) | 0.1316 |
Ranking-relevant reading: v3 is +7-11% QPS at saturation and turns several scenario classes from invalid to valid.

## 4. Not in v3 (and why)
- **Sparse prefill attention** (cluster A, +18-62% [EST]): GRAY under the rules (approximate attention compute) and a
  per-request ROUGE-floor risk on 128-token answers; no published code supports chunked prefill + hdim 256 + GQA.
  Needs a user decision; first step would be an attention-mass measurement harness on held-out books.
- **Fused SM80 GDN prefill** (cluster C, +1.5%): changes rounding (fp16 inverse) and the checkpoint path; cannot run
  on the dev GPU; an A100 crash would invalidate the submission.
- **BF16 KV** (cluster B): the 209K-token sample book does not fit under our 22.8 GiB budget; -16% QPS otherwise.
- **Larger chunks** (B, E): activation memory costs KV capacity; -5 to -13% QPS.
- **Spatial decode/prefill multiplexing** (Nexus/DuetServe class): [model] +10-13% optimistic, ~0 or negative with
  pessimistic interference constants; needs a measurement and a large vLLM change.

## 5. Open items, ranked by [model] value
1. Decode-only stalls when KV is full (~15% of burst makespan). vLLM v0.34 admits a request only if its whole
   input fits (`scheduler_reserve_full_isl=True`, [src] `config/scheduler.py:202`), so the stall is real.
   Pause-instead-of-preempt (incremental admission, at most 1-2 partial cold documents) gave **-5% to +2%** in
   `hard_sim.py` (`v3-incr`), with extra TTFT violations at max_partial=1 (sample burst 11.1x): inconclusive, not in
   v3. Cluster D's own model showed +2.4-6.6%; the difference is in how partial documents share the step budget.
2. Per-step overhead of the controller's small steps (cluster D: the -2 to -3.5% controller cost is the 8 ms/step
   charge; measure with nsys).
3. A100 access: every [model] number above, the FP8 penalty, the A/B decision.

## 6. Dev end-to-end evidence (RTX 5080, official client, 60 requests; functional/relative only)
| run | image / config | errors | duration s | accuracy | max TTFT s |
|---|---|---|---|---|---|
| EXP-012 | v1.0.2 | 0 | 1243 | 0.8453 | 578 |
| EXP-018 | v1.0.2 re-run | 0 | 1394 | 0.8462 | 801 |
| EXP-015 | v3 (SEG + EDF 1x) | 0 | 1493 | 0.8460 | 886 |
| EXP-016 | v3, EDF off | 0 | 1711 | 0.8473 | 1038 |
| EXP-017 | v3 (SEG + EDF 10x, 320 MiB scratch) | 0 | 1574 | 0.8481 | 1091 |
Reading: on the dev GPU the official sample is ~2x over capacity (KV pool ~280K tokens vs a 208K book plus
neighbours), so makespan is dominated by memory-blocked single-request decode steps, not attention; v1.0.2 alone
varies 1243-1394 s run to run. Prefill work is identical in all runs (1,238,318 tokens). EXP-019 (v1.0.2 with the KV
budget reduced by the SEG scratch only) separates KV-capacity loss from the kernel. The A100 (24 GiB cap, ~474K-token
pool) is not memory-bound on this sample; there the [model] gain comes from attention time.

## 7. Cycle 2 (2026-12-05): where the remaining time goes, and what does not fix it [model, `hard_sim.py`]
Makespan breakdown, v3 policy, SEG-FA2 costs (new `breakdown` field in `hard_sim.py`):
| scenario | makespan | ideal prefill (8K chunks, no decode) | prefill steps | **decode-only steps** |
|---|---|---|---|---|
| sample-burst | 230 s | 157 s | 174 s | **56.5 s (25%)** |
| dist10-burst | 283 s | 200 s | 214 s | 69.2 s (24%) |
| long10-burst | 461 s | 344 s | 361 s | 100.6 s (22%) |
Decode-only steps happen mid-run while 95-147K tokens are free and 180-208K-token books wait (whole-input admission),
plus a ~17 s final summary tail. Root cause by Little's law: a summary decode holds its whole book for 60+ s (1000+
tokens under the TPOT guard) against ~15 s of prefill residency, so the KV pool is mostly occupied by decoding books.
Lossless scheduling variants tried, all within +-3% (model noise level):
| variant | sample-burst | dist10-burst | long10-burst |
|---|---|---|---|
| v3 | 0.2603 | 0.2119 | 0.1301 |
| incremental admission, 1 partial (sim bug fixed: first chunk was double-reserved) | 0.2654 | 0.2174 | 0.1307 |
| TPOT guard kappa 2.5 / 9 | 0.2670 / 0.2583 | 0.2172 / 0.2152 | 0.1321 / 0.1298 |
| DSP: pause a decoding summary (KV already in host tier), prefill the waiting book, restore (kappa_dsp 8.5) + incr | 0.2683 | 0.2154 | 0.1282 |
DSP lesson: TPOT is a completion-time mean and the output length is unknown, so a pause can only spend the slack of the
tokens already produced; a projection over max_tokens (first sim version) gave -18%.
Model-free n-gram speculation (prompt lookup, no draft model) measured offline on our real outputs
(`benchmarks/spec/ngram_acceptance.py`, `results/workload_analysis/ngram_acceptance_exp017.json`): next-sentence
answers 3.9-5.7x fewer decode steps (they copy an option from the prompt), summaries only 1.07-1.21x, blanks 1.0-1.8x.
The summaries are what hold memory and form the tail, so this is a +~2% lever.
Conclusion: lossless scheduling is near its ceiling in this model (~0.27 sample-burst). The remaining structural levers
are (a) shrinking the KV held by long decodes (KV eviction/compression: ALLOWED by the rules if accuracy holds; model
+9-17%), (b) fewer prefill attention FLOPs (sparse prefill: GRAY), (c) kernel efficiency.

## 8. K3: decode-time KV block selection + release (implemented 2026-12-05, `src/hermes/engine/kv_compress.py`)
Rules: KV-cache management including eviction is allowed provided the accuracy condition holds (accuracy-gated).
Only long-output requests are touched (prompt >= 32K and max_tokens >= 512: the summaries, which hold the pool).
1. Scores: in the SEG-FA2 prefill wrapper, on the request's final prompt chunk, every attention layer adds the
   softmax mass (exact row LSE) that the last 64 prompt queries give each 1088-token block.
2. Selection (first decode step, once): block 0, the last 2 prompt blocks + everything after, and the top-scored
   blocks (optionally a uniform share `HERMES_KVC_MIX` for coverage) up to max(64K tokens, KEEP_FRAC x prompt).
3. Decode view: the FlashInfer metadata builder gets, for those rows, the kept blocks + tail and the shorter
   seq_len on *every* decode step (keys carry RoPE; the new token is written via the unchanged slot mapping).
4. Release: after >= 2 compacted steps and 3 s, the scheduler nulls and frees the dropped blocks (vLLM's own
   sliding-window mechanism); safety preemption if a freed request could ever be read uncompacted.
Validation: FAIL-0008 found and fixed (compaction was applied on the first decode step only); audit mode checks
stale reads of reallocated blocks, slot/seq_len/table agreement and row mapping on every step: 0 violations in
3340 steps with 383 blocks released (EXP-024). [dev] official sample, same session: duration 1314 -> 1024 s (-22%,
QPS +28%); accuracy 0.8484 -> 0.8457; summaries -4.5% ROUGE (EXP-023, release off, shows the same loss: the loss is
the compression, not the release); worst request 0.70x of v3 (internal target 0.80): selection sweep in EXP-025.

### 8.1 K3 in the A100 model (`benchmarks/sim/hard_sim.py`, policies v3-k3*, MODEL not measurement)
Release modelled conservatively: the book prefix is released only when the decoding summary is its last holder, and
the fragmented prefix no longer counts as a cache hit (later requests of the book restore it from the host tier).
`results/sim/hard_v3/k3_keep_sweep.json`, cost preset v3-segfa2:
| scenario | v3 | K3 keep 50% (64K floor) | keep 30% (32K) | keep 20% (16K) |
|---|---|---|---|---|
| sample-x1 (official rate) | 0.1082 | 0.1082 (arrival-bound) | 0.1082 | 0.1082 |
| sample-burst | 0.2603 | 0.2832 (+8.8%) | 0.2936 (+12.8%) | 0.3013 (+15.8%) |
| dist20-burst | 0.2166 (42 SLO viol.) | 0.2408 (+11%, 30) | 0.2536 (+17%, 18) | 0.2557 (18) |
| dist20-burst-interleave | 0.2167 (60 viol.) | 0.2399 (48) | 0.2536 (12) | 0.2550 (12) |
| long10-burst | 0.1301 (12 viol.) | 0.1428 (+10%, 0) | 0.1463 (+12%, 0) | 0.1475 (0) |
Where the time goes after K3 (sample-burst, keep 30%): decode-only steps 56.5 -> 25.8 s; prefill steps 179 s vs
157 s ideal prefill. Per 110K-token book the model's prefill is linear layers 7.0 s (GEMM at 70% of peak),
attention 5.1 s, GDN 1.1 s: the remaining lossless headroom is kernel efficiency (~10-15%); the TPOT guard kappa
(4.5/6/8) is flat (+-1%). Next lever by size: keep fraction (accuracy-gated, EXP-029/030 on held-out books).

### 8.2 K3 dev evidence after the fixes (EXP-027/028, RTX 5080, relative only)
Official sample on the SM80 decode path (native FlashInfer wrapper): -17.7% duration, accuracy unchanged.
Stress (QPS vs v3): held-out closed-loop revisit +39%, held-out burst +30%, long-book burst +6.6%, short-book
summary-heavy -12.6% (longer outputs by chance + negligible release -> `MIN_DROP_FRAC` 0.25 now skips such requests).
0 errors, 0 audit violations in every run. A100-only defect (FULL-graph padded rows) fixed before any A100 use;
graph-mode check on dev: EXP-031. Open: keep fraction (held-out single-run accuracy EXP-029/030).

### 8.3 Trigger: memory pressure only (2026-12-05)
K3 loses context on some documents (books 86 and 5 of the sample, down to 0.66x of v3 per request), so it runs only
when memory is short: the keep set is decided on the first decode step where a waiting request does not fit
(uncached prompt > free blocks). Model: no request compressed at the official arrival rate, QPS within 0.5% of
always-on in burst scenarios. EXPERIMENTS.md "EXP-026 + K3 accuracy root cause".

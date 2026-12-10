# Experiment registry

Every row: ID · question · GPU · configs (hash in each result's `provenance.json`) · workload · result · verdict.
GPU "5080" = RTX 5080 16GB dev host with dev-only weight offload + eager mode: functional/relative evidence only.

## EXP-001 — official requests, single run, book 5 (functional)
- GPU 5080 · `experiments/dev/dev_submission.yaml` (FP8 KV, host embedding, prefetch offload 3/4 layers, eager)
- Workload: first 6 official requests (book 5, 144K tokens), one at a time.
- Result (`results/dev-rtx5080/single-fp8-cpuembed-book5`): 0 errors; ROUGE mean 0.891 (summary 0.344, 5 short 1.000);
  cold TTFT 41.4 s; cached TTFT 0.80–0.91 s; prefix hit 143,616 tokens per follow-up (132 × 1088-token blocks).
- Verdict: serving path functional, hybrid prefix caching effective for sequential reuse. Accuracy ratio needs the
  BF16 reference (EXP-004).

## EXP-002 — S3 in-flight prefix deferral, same-book burst
- GPU 5080 · base `dev_submission.yaml` vs `dev_submission_defer.yaml` · loadgen `--books ids:5 --rate 0.2 --seed 11`
  (6 requests within ~25 s, all arriving during the 43 s cold prefill), fresh server per arm.
- Result (`results/dev-rtx5080/ab-defer-book5-r0.2/{base,defer}`):

| arm | errors | prefill tokens computed | cached fraction | queue time Σ | TTFT req2..6 (s) | summary out_tok | req/s |
|---|---|---|---|---|---|---|---|
| base | 0 | 149,370 | 0.828 | 92.1 s | 38.1 26.1 24.7 20.5 15.1 | 854 | 0.0234 |
| defer | 0 | 149,370 | 0.828 | 88.6 s | 37.3 25.3 23.8 19.7 14.2 | 657 | 0.0302 |

- Finding: **no duplicate prefill in stock vLLM 0.34 for this pattern**. A long cold prefill saturates the 8192-token
  step budget, so later requests wait in the queue and then hit the cache. The deferral hold fired once and changed
  nothing measurable (TTFT −0.8 s is within run noise; the req/s gap comes from the summary length, 657 vs 854 tokens).
- Side finding: the same temperature-0 prompt produced different summaries in the two arms (ROUGE 0.397 vs 0.328) —
  batch-dependent numerics. Per-request accuracy must be judged with run-to-run variance in mind.
- Verdict: S3 stays **off** by default (no evidence of benefit). The observed cost is head-of-line blocking:
  cached short requests wait 14–38 s behind a cold prefill → EXP-003.

## EXP-003 — head-of-line blocking across books (`long_prefill_token_threshold`)
- GPU 5080 · base vs `dev_submission_lpt2048.yaml` · loadgen `--books ids:134,32 --order interleave --rate 0.3 --seed 21`
  (12 requests, 2 books × 6, arrivals interleaved within ~36 s; fresh server per arm)
- Result (`results/dev-rtx5080/ab-hol-2books-interleave/{base,lpt2048,lpt2048-defer}`):

| arm | errors | prefill tokens computed | cached fraction | preemptions | queue Σ | prefill Σ | TTFT short reqs (s) | req/s |
|---|---|---|---|---|---|---|---|---|
| base | 0 | 152,257 | 0.825 | 0 | 128 s | 61 s | 6.9–27.2 | 0.0519 |
| lpt2048 | 0 | **510,209** | **0.414** | 3 | 326 s | 512 s | 64.2–81.3 | 0.0344 |
| lpt2048 + S3 defer | 0 | 152,257 | 0.825 | 0 | 136 s | 87 s | 1.5–32.0 | 0.0392 |

- Finding: capping per-step prefill lets the second book's cold prefill and the follow-up requests run concurrently with
  the first cold prefill. The follow-ups start before any GDN checkpoint for their prefix exists, so they **re-prefill
  the whole book**. That is the duplicate-prefill pathology S3 targets. Stock vLLM avoids it only by accident: the
  8192-token budget is saturated by one cold prefill, which serialises everything (HOL blocking, but cache-friendly).
- S3 arm: 2 holds, both set a junction in the running owner (70,720 / 72,896 tokens = block-floored shared prefix);
  prefill work and cached fraction return **exactly** to the base values; preemptions 3 → 0.
- Short-request TTFT (10 requests): base mean 15.2 s / max 27.2; lpt2048 70.7 / 81.3; lpt2048+S3 16.0 / 32.0.
  Book 134 (first) gets faster (blank requests 1.5–3.7 s vs 6.9–12.9 s) and book 32 slower: the cap now shares
  steps between both cold prefills instead of finishing one first. Max TPOT rises 372 → 557 ms (decode shares steps
  with 2048-token prefill chunks under dev weight offload); still < 10× single-run TPOT (~230 ms).
- req/s is confounded: summary lengths differ between arms (842/876 vs 1200/864 tokens at temperature 0,
  batch-dependent numerics) and on this GPU decode is ~4 tok/s, so one extra 330 tokens costs ~75 s of makespan.
- Verdict: `long_prefill_token_threshold` alone **rejected** (3.4× prefill work). S3 is **validated as a mechanism**
  (eliminates the duplicate prefill completely and is a no-op when nothing is duplicated, EXP-002) but the cap+S3
  combination shows **no net win on the dev GPU**. Both stay off in production; cap+S3 goes into the A100 campaign as a
  candidate (`candidates/fp8kv_cpuembed_lpt_defer.yaml`), where prefill is ~10× faster relative to decode and the
  trade-off can differ.
- Method note: for scheduler A/Bs, compare prefill work, cached fraction and TTFT distributions; req/s from a single
  12-request trace is dominated by summary-length noise. Repeat with ≥3 seeds before claiming a QPS change.

## EXP-004 — FP8 KV accuracy proxy vs BF16/BF16 (book 5, single run)
- GPU 5080 · reference `experiments/dev/dev_ref_bf16.yaml` (BF16 weights, BF16 KV, bit-exact host embedding, FAIL-0005)
  vs EXP-001 (FP8 e4m3 KV). Same 6 official requests, one at a time.
- Result (`results/dev-rtx5080/single-fp8-cpuembed-book5/gates_vs_devref.json`): 0 errors; **mean ratio 0.994,
  min ratio 0.917** (`en_sum/5/0`: 0.344 vs 0.375); all 5 short requests 1.000 in both. SLO proxy PASS.
  Gate verdict INVALID only because that run had no NVML sampler (memory unmeasured ⇒ fail, by design).
- Variance context: the FP8 config scored the same summary 0.344 (EXP-001), 0.397 and 0.328 (EXP-002 arms): a spread
  of 0.07, larger than the FP8-vs-BF16 gap (0.031). One sample cannot separate KV precision from batch-dependent
  numerics.
- Verdict: no evidence that FP8 KV breaks accuracy on a 144K-token book; both the official (0.95/0.60) and internal
  (0.98/0.80) accuracy thresholds pass on this sample. **The release gate still needs the A100 BF16 reference over all
  60 requests**, and the summary score needs repeated runs (≥3) to estimate its variance.

## EXP-005 — SGLang v0.5.23 baseline image (B2), functional start
- GPU 5080 · `hermes-baseline:b2-sglang` built from the locally loaded image
  (`--build-arg SGLANG_BASE=lmsysorg/sglang@sha256:f7876bef…`, see Dockerfile note) · dev-only
  `--cpu-offload-gb 6 --disable-cuda-graph`, context 16384, `--cap-drop ALL`, read-only model.
- Result: ready in ~17 s after weight load; `tests/integration/test_api.py` 5/5 pass (SSE framing, exact max_tokens,
  determinism, EOS, no re-templating).
- A100-relevant observation: SGLang sizes the GDN ("mamba") state pool separately and **caps max_running_requests by
  it** (here 2: 13 slots, 5 per request for prefix-cache checkpoints). Under 24GiB on A100 its knobs
  (`--mamba-full-memory-ratio`, `--max-mamba-cache-size`; not `--mamba-ssm-dtype bfloat16`, which changes numerics)
  must be set for a fair B2. No performance claim.

## EXP-006 — where does summary ROUGE variance come from?
- GPU 5080 · `dev_ref_bf16` (BF16 KV) and `dev_submission` (FP8 KV) · request `en_sum/5/0` (144K tokens, max 1200).
- Repeats (`results/dev-rtx5080/exp006-variance/`), each on a fresh server:

| config | condition | output tokens | ROUGE |
|---|---|---|---|
| FP8 KV | single, cold (EXP-001, r1, r2) | 637, 637, 637 | 0.344, 0.344, 0.344 |
| BF16 KV | single, cold (EXP-004, r2) | 774, 774 | 0.375, 0.375 |
| BF16 KV | burst trace seed 11 (as EXP-002) | 809 | 0.366 |
| FP8 KV | burst trace seed 11, base / S3 arm (EXP-002) | 854 / 657 | 0.397 / 0.328 |

- Finding: **identical conditions reproduce bit-identical output**; variance comes only from batch
  composition/chunking (different kernels and reduction orders per step). For BF16 the spread across conditions was
  0.366–0.375. For FP8 it was 0.328–0.397.
- FP8/BF16 ratio under matched conditions: single 0.917; burst 1.085 (base) and 0.896 (S3 arm). All are above the
  internal 0.80 floor. The FP8 effect is a reshuffle of a long generation, not a systematic loss.
- Risk noted for the release gate: the short tasks (next sentence, fill-in-the-blank) scored 1.000 everywhere here.
  If the official per-request floor (≥60% of the baseline's score) applies to them, a single flipped short answer
  would be ratio 0. That failure is possible under *any* batching, even BF16 vs BF16, so it must be measured on the
  A100 over all 60 requests with ≥3 repetitions.

## EXP-007 — S5 ready-request budget reservation (+ cache-aware admission + S3)
- GPU 5080 · base `dev_submission.yaml` vs `dev_submission_s5.yaml` · 2-book interleave (books 134, 32, rate 0.3) with
  seeds 21 and 22; same-book burst (book 5, seed 11). Fresh server per run; 0 errors everywhere.

| trace | arm | prefill computed | cached | queue Σ | short TTFT mean / p50 / max (s) | max TPOT (ms) | summary out | req/s |
|---|---|---|---|---|---|---|---|---|
| seed 21 | base | 152,257 | 0.825 | 128 s | 15.2 / 13.1 / 27.2 | 372 | 842, 876 | 0.0519 |
| seed 21 | cap2048+S3 (EXP-003) | 152,257 | 0.825 | 136 s | 16.0 / 16.8 / 32.0 | 557 | 1200, 864 | 0.0392 |
| seed 21 | **S5** | 152,257 | 0.825 | **78 s** | **9.6 / 9.6 / 21.4** | 950 | 892, 998 | 0.0467 |
| seed 22 | base | 152,279 | 0.825 | 203 s | 22.6 / 21.5 / 30.8 | 807 | 846, 768 | 0.0547 |
| seed 22 | **S5** | 152,279 | 0.825 | **140 s** | **16.0 / 16.7 / 30.5** | **2102** | 968, 858 | 0.0489 |
| book-5 burst | S5 | 149,370 | 0.828 | 88 s | = S3 arm of EXP-002 (bit-identical outputs) | 241 | 657 | 0.0318 |

- TTFT: S5 lowers short-request TTFT by 37% / 29% and queue time by 39% / 31% with no extra prefill work. On the
  same-book burst it changes nothing (no request is "ready" while the shared prefix is still being prefilled), as designed.
- **TPOT cost**: requests admitted earlier decode in the same steps as the other book's cold prefill chunks. Max TPOT
  950 / 2102 ms, the latter 9× the single-run TPOT (~230 ms). On the A100 a decode-only step is ~10× shorter than here
  while a mixed step with an 8K prefill chunk is not, so the ratio would be **worse**. The same effect already exists
  in stock vLLM (base 807 ms in seed 22): **a TPOT-SLO risk for any config with large prefill chunks.**
- req/s lower for S5 in both seeds, but S5 also produced longer summaries in both (998 vs 876, 968 vs 846 tokens at
  ~4 tok/s on this GPU); not separable here.
- Verdict: S5 works as a TTFT mechanism but **must not ship without a TPOT guard**. Not in production. Next (S6): while
  any request is decoding, bound the prefill tokens per step so a mixed step stays under a TPOT budget derived from
  the single-run TPOT; tune on the A100.

## EXP-008 — S6 metric-exact SLO controller (+S5 inside it, SRPT, cache-aware admission, S3)
- GPU 5080 · `dev_submission_s6.yaml` · same traces as EXP-007 (books 134+32 interleaved, rate 0.3, seeds 21/22).
  0 errors everywhere. Single-run TPOT on this GPU ≈ 230 ms.

| trace | arm | short TTFT mean / max (s) | max TPOT (ms) / × single | req/s | prefill computed |
|---|---|---|---|---|---|
| seed 21 | base (EXP-007) | 15.2 / 27.2 | 372 / 1.6 | 0.0519 | 152,257 |
| seed 21 | S5 (EXP-007) | 9.6 / 21.4 | 950 / 4.1 | 0.0467 | 152,257 |
| seed 21 | S6 v0 (first token lag bug) | 9.8 / 22.3 | 1344 / 5.8 | 0.0480 | 152,257 |
| seed 21 | **S6 (008b)** | **10.0 / 24.0** | **1279 / 5.6** | 0.0515 | 152,257 |
| seed 22 | base (EXP-007) | 22.6 / 30.8 | 807 / 3.5 | 0.0547 | 152,279 |
| seed 22 | S5 (EXP-007) | 16.0 / 30.5 | 2102 / 9.1 | 0.0489 | 152,279 |
| seed 22 | S6 v0 | 16.4 / 31.6 | 1667 / 7.2 | 0.0527 | 152,279 |
| seed 22 | **S6 (008b)** | **18.0 / 33.9** | **1408 / 6.1** | 0.0472 | 152,279 |

- S6 v0 had two leaks, both fixed in 008b: (1) with async scheduling the step after a request's first token is
  planned before that token is observed → treat an unobserved first token as arriving at the in-flight step's end;
  (2) the client does not count the text-less EOS step → constrain on n−1 intervals.
- EXP-008c (seed 22, per-step trace `HERMES_SLO_TRACE=1`): after ~20 steps the online model predicts mixed steps
  within ~5–15 % (e.g. pred 1.606 s / actual 1.582 s; 1.733 / 1.780) and decode steps within ~13 %. The residual
  TPOT above 4.5× is **by design**: this trace overloads the dev GPU, projected TTFT pressure raised κ to 5.8–6.5
  (logged), and every request's TPOT stayed ≤ κ_eff × its single-run decode (worst 6.1× ≤ 6.5×).
- On this GPU a decode step (~230 ms, weight offload) is only ~8× cheaper than an 8K prefill step, so stock vLLM
  cannot show its A100 failure here (A100 model: decode ~17 ms vs 1–2 s mixed step → stock worst TPOT 27–72×).
  What the dev GPU verifies: the controller runs inside vLLM 0.34 with async scheduling, calibrates online, bounds
  TPOT by κ_eff, keeps the TTFT gain of S5 and changes no output (accuracy means equal to base within batch noise).

## EXP-009 — host KV tier (vLLM native OffloadingConnector) on a revisit workload
- GPU 5080 · `dev_submission_s6.yaml` vs `dev_submission_s6_hostkv.yaml` (8 GiB host tier) · books 5, 48, 86
  (366K unique tokens > 313K-token GPU pool), order `revisit` (all first halves, then all second halves), closed
  loop, 1 request at a time, max_tokens 128 (functional test, deterministic batch = 1).

| arm | errors | prefill computed | cached fraction | short TTFT mean / max | req/s |
|---|---|---|---|---|---|
| S6, GPU cache only | 0 | 742,281 | 0.663 | 6.9 / 39.8 s | 0.0547 |
| **S6 + host tier** | 0 | **376,713** | **0.829** | **0.7 / 0.9 s** | **0.0737 (+35 %)** |

- **18/18 outputs bit-identical** between the arms: restored KV + GDN state = recomputed. 6.1 GB restored with
  0.12 s total transfer time (PCIe 5 dev host; A100 PCIe 4 ≈ 2× slower, still ≪ recompute).
- vLLM 0.34 backs the tier with an mmap file in /dev/shm and refuses to start if /dev/shm is too small (docker
  default 64 MiB; the evaluator's flags are unpublished). Fix: plugin `HERMES_HOSTKV_PRIVATE` switches to vLLM's
  per-rank pinned-tensor path (single GPU: nothing to share). EXP-009b re-runs the host arm without `--ipc=host`.
- **EXP-009b** (same as the host arm, but docker default 64 MiB /dev/shm, no `--ipc=host`; private pinned tier):
  starts normally, 0 errors, prefill 376,713, short TTFT 0.7 / 0.9 s, **18/18 outputs bit-identical** to the GPU-only arm.

## EXP-010 — CUDA-graph mode smoke: S6 + async scheduling + graphs + host tier
- GPU 5080 · `dev_prod_graph_s6_hostkv.yaml` (production path, graphs on, UVA dev offload 6 GiB, 32K context, 4 GiB host
  tier, no `--ipc=host`) · `scripts/dev/graph_smoke.py`: 4 documents × 20K tokens × 6 requests + 1 repeat, Poisson 1 req/s.
- 25/25 requests, **0 errors**, "Breakable CUDA graph enabled", 1.49 GB stored to the host tier (no reloads: no eviction).
- This dev path is pathologically slow at prefill (UVA weights, ~2 s per 1K tokens; FAIL-0003), so the offered load is
  ~7× capacity: TTFT up to 380 s (queueing), TPOT ≤ 1.17 s = 6.5× the 0.18 s decode step = κ_max, as designed.
- The repeated prompt gave a different (equally valid) answer: different batch composition (EXP-006), not a defect.
- **EXP-011** (books 5, 48, 86 revisit, Poisson 0.08, 1200-token summaries): both arms 0 errors, TPOT ≤ 4.52× (κ = 4.5,
  no TTFT pressure), but no reload happened (the GPU pool held the books at this rate) — same prefill in both arms.
- **EXP-011b** (4 books 5, 48, 86, 43 revisit, Poisson 0.08, max_tokens 300; host tier 8 GiB on the dev PC):
  24 requests, **0 errors with concurrent restores** (1.76 GB CPU→GPU, 11.3 GB GPU→CPU), TPOT ≤ 4.97×. Prefill
  999,618 tokens for 546K unique: the 8 GiB dev tier holds < 4 books (~3.3 GB each incl. GDN checkpoints), so LRU
  evicted from the host tier too; production uses 32 GiB (~10 books).

## EXP-012 — official client, unmodified, on the v1.0.2 path (dev GPU)
- GPU 5080 · `dev_submission.yaml` (= v1.0.2 production + dev offload; host tier clamped to dev RAM) · official
  `bench.py` (60 requests, Poisson 0.1, seed 20261201) · docker default /dev/shm.
- **60/60, 0 errors**, accuracy mean 0.8453, prefill 1,238,318 tokens (cached fraction 0.828 = no duplicate prefill;
  the A100 model's 1.24M), host tier 20.8 GB stored / 1.28 GB restored, TPOT ≤ 5.67× the dev single-run decode
  (κ raised under TTFT pressure: this GPU is ~2× too slow for the arrival rate, so TTFT is queueing, dev-only),
  peak GPU 14.03 GiB (dev cap 15.4).

## v1.0.2 release-check (dev host) — 2026-12-04 21:16 KST
- `hermes:v1.0.2` id `sha256:2e70fbe2…` from commit f2f31d9: tests PASS, git clean PASS, image from HEAD PASS,
  validate-image PASS (offline startup 108 s, cap-drop ALL, ro model, restart 90 s, no secrets/data, plugin = source),
  A100 gates BLOCKED (DEV_CONFIG). Graph-mode API tests 5/5 (dev_prod_graph.yaml = production + dev UVA; S6, S3,
  host tier 10 GiB clamped, docker default /dev/shm). `artifacts/release_check/20261204-211610/`.

## EXP-013 — HERMES v3 kernels: attention microbenchmarks and SEG-FA2 (dev GPU, 2026-12-05)
- **Attention microbench** (`benchmarks/kernels/attn_prefill_bench.py`, one full-attention layer shape: 16 Q / 4 KV
  heads, hdim 256, causal chunk C after P cached tokens, paged KV; `results/dev-rtx5080/attn_bench/attn_prefill_bench.json`):
  at C=8192, P=32K-196K: FA2-BF16 ~87 TF/s, FlashInfer-BF16 ~94 TF/s, **FlashInfer-FP8 ~70 TF/s (1.33-1.36x slower
  than FlashInfer-BF16)**; C=2048 is ~10% less efficient than 8192. SM120, not SM80: relative evidence only.
- **FP8->BF16 gather+dequant** of a whole 196K context (K and V, one layer): 3.4 ms vs 287-388 ms attention per 8K chunk.
- **SEG-FA2 kernel** (`benchmarks/kernels/seg_fa2_bench.py`, `results/dev-rtx5080/attn_bench/seg_fa2_bench.json`):
  max |error| vs an fp32 reference over the dequantized KV <= FlashInfer-FP8's own (e.g. 6.8e-5 vs 7.6e-5 at P=70K,
  C=8192; unaligned P and C included); **1.29-1.34x faster than FlashInfer-FP8** at C=8192, P=0-196K
  (196K: 370.7 -> 285.3 ms), i.e. FlashInfer-BF16 speed: dequant + merge overhead ~0.
- **End to end** (`dev_v3_segfa2.yaml` = v1.0.2 dev path + `seg_fa2`; book 5, 6 official requests, single run;
  `results/dev-rtx5080/exp013-segfa2-single-book5`): 0 errors, gates vs the dev BF16 reference **VALID**,
  mean ratio **0.998**, min **0.977** (v1.0.2 FP8 path: 0.994 / 0.917); summary length 778 tokens (BF16 ref 774,
  FP8-FlashInfer 637). First-request TTFT 46.9 s vs 41.4 s: Triton JIT of the two new kernels (~14.5 s, measured)
  on the first prefill -> fixed by `do_not_specialize` on token counts + a warm-up at wrapper construction
  (before the server reports ready); afterwards no recompilation for any chunk/context length.
- **Small chunks** (`results/dev-rtx5080/attn_bench/seg_fa2_small_chunks.json`): SEG-FA2 stays faster than
  FlashInfer-FP8 down to C=256 (1.13-1.18x) and is 1.23-1.30x at C>=1088, P=16K-196K: the per-call context
  dequantization never dominates, so no per-request routing is needed.
- **FAIL-0005 (fixed before any release)**: the first A/B build crashed the engine on the first long prefill
  (`KeyError` on an uninitialised counter inside `plan()`; 5/6 requests errored, `exp014` deleted). Fix = a
  zero-error architecture for the patch: FlashInfer is planned on every step as the fallback; any Python exception in
  SEG setup/plan/run logs once, switches the process to FlashInfer for good and serves the call with FlashInfer.
  `tests/correctness/test_seg_fa2_patch.py` (GPU, vLLM image) drives the patched wrapper the way vLLM does
  (global indptr offsets, 2-D out views, mixed batch) and injects an error: 3/3 pass. It also caught a second bug
  (A/B decision popped a buffer still needed in the same call; caught by the fallback, then fixed).
- **EXP-014a/015a** (A/B build, dev; archived under `results/dev-rtx5080/archive/`): 0 errors on book 5 single run and
  on the official client (60/60, accuracy 0.8527 vs v1.0.2's 0.8453 in EXP-012). The online A/B measured SEG-FA2
  **1.29x faster** than FlashInfer in the real server (652 vs 839 ms over 16 calls; 621 vs 800 ms) but **rejected**
  it: absolute max |diff| 0.5. Real attention outputs reach |x| ~ 100, where one bf16 ulp is 0.5, so an absolute
  threshold rejects an exact kernel. Criterion changed to relative error (rel L2 <= 0.02, max/max <= 0.05). The
  fallback itself behaved as designed (FlashInfer for the rest of the run, 0 errors).

## EXP-014..018 — v3 dev runs (SEG-FA2 + online A/B; EDF), 2026-12-05
- **EXP-014** (book 5 single run, relative A/B criterion): A/B chose **SEG-FA2 (1.29x faster** in the real server, rel
  L2 2.9e-3, rel max 6.1e-3); 0 errors; gates vs dev BF16 reference VALID (mean 0.998 class, min 0.977).
- **EXP-015** (official client, SEG-FA2 + EDF with deadline arrival + 1x single, the buggy factor): 60/60, 0 errors,
  accuracy 0.846 (v1.0.2 EXP-012: 0.8453), A/B 1.30x -> SEG-FA2, peak GPU 13.85 GiB (dev cap 15.4).
  Duration 1493 s vs EXP-012's 1243 s.
- **EXP-016** (same, EDF off): 60/60, 0 errors, accuracy 0.8473, duration **1711 s**. EDF is not the cause.
- Diagnosis: same prefill work in all runs (1,238,318 computed tokens); the extra time is in **single-request decode
  steps** (vLLM iteration histogram, steps with 1 token: 816 / 1803 / 2972), i.e. the other requests were waiting
  (memory, host-tier loads). On the dev GPU the KV pool is ~4.4 GiB (~280K FP8 tokens) and is 2x overloaded at the
  official rate, so 0.375 GiB of SEG scratch (~24K tokens) is large there, and run-to-run variance of this overloaded
  schedule is itself large (EXP-015 vs 016 differ by 220 s with the same kernels). Actions: scratch cut to 320 MiB
  (segment 16K: no speed loss; a 4096-query split would save 96 MiB more but costs ~6% attention speed,
  `results/dev-rtx5080/attn_bench/seg_fa2_qchunk.json`); EDF deadline fixed to arrival + 10x single (unit test);
  EXP-018 re-runs the submitted v1.0.2 image to measure the variance.
- **FAIL-0006** (operator error): a kernel microbenchmark run concurrently with EXP-017's server start took GPU
  memory; vLLM refused to start (KV for 262K did not fit). Rule: one GPU job at a time on the dev host.
- **EXP-017** (v3: SEG-FA2 + EDF 10x, scratch 320 MiB): 60/60, 0 errors, accuracy 0.8481, duration 1574 s, max TTFT
  1091 s, A/B -> SEG-FA2, peak GPU 13.90 GiB. **EXP-018** (v1.0.2 image re-run): 60/60, 0 errors, accuracy 0.8462,
  duration 1394 s (EXP-012: 1243 s) -> v1.0.2's own run-to-run spread on this overloaded dev schedule is ~150 s.
  v3 is slower on the dev GPU by ~180-330 s; not yet separated into KV-capacity loss vs kernel/EDF effects.
- **EXP-019 not run (FAIL-0007, host)**: unattended-upgrades replaced the NVIDIA userspace with 580.196 at 2026-12-05
  06:39 KST while the loaded kernel module is 580.178 -> `Failed to initialize NVML: Driver/library version mismatch`;
  no GPU until the host is rebooted. Pending after reboot: EXP-019 (`dev_submission_minus_segscratch.yaml`).

## EXP-019..020 — capacity ablation and K3 (KV block selection), 2026-12-05 (after the host reboot)
- Host rebooted (driver 580.196). The same configs now get more KV: GPU KV pool per run, tokens:
  v1.0.2 EXP-012/018 (old driver) 307K/306K, v3 EXP-015/017 284K/289K (-6%: SEG scratch), EXP-019 (v1.0.2 with
  memory_cap 15.08 instead of 15.4, new driver) **319K**. So EXP-019 is *not* the intended "v1.0.2 minus scratch"
  ablation; it is a post-reboot v1.0.2 baseline: 60/60, 0 errors, accuracy 0.8467, duration 1355 s, max TTFT 670 s.
  A foreign GPU process (another project, `dixtral-gpu`) appeared in 1 of 95 15-s samples.
  Rule: compare only runs from the same driver/session; every new variant gets a same-session baseline.
- **EXP-020** (v3 + K3 select+free, first build, official client): 60/60, 0 errors, duration 1203 s vs 1314 s for
  v3 in the same session (EXP-021), but accuracy 0.8248 (summaries 0.250 vs 0.392): 5/10 summaries degenerate
  ("Netherductductduct...") after ~80 tokens identical to v3, and run to 1200 tokens. **Invalid; the -8.4% is not a
  result** (it includes degenerate outputs).
- **FAIL-0008 root cause (code level, `kv_compress.compact`)**: compaction was gated on `r["scores"]`, which the same
  function deleted after deciding the keep set, so only the *first* decode step read the compacted table. Every later
  step read the original block table, whose dropped blocks the scheduler freed 3 s later (`free_dropped`); once a
  freed block was reallocated to another request and overwritten, the summary attended to foreign KV. This explains
  all observations: identical text for ~80 tokens (= the 3 s free delay at the dev TPOT), corruption only in the 5
  summaries whose freed blocks were reallocated before they finished, the other 5 within run-to-run noise of v3,
  and all non-summary requests exact (ratio 1.000). It also means compression itself was never measured in EXP-020.
- **Fix + guards**: the keep set is decided once and applied on every decode step; blocks are freed only after the
  worker compacted the request on >= 2 steps and 3 s passed (pending host-tier stores); the metadata rows must match
  the recorded request rows (per-row query lengths) or nothing is compacted, and a batch with a freed request but
  no row mapping raises -> the scheduler preempts freed requests instead of letting them read a stale table.
  Audit mode `HERMES_KVC_AUDIT=1` checks every step: any page written by one row inside another row's read range
  (stale reference to a reallocated block), a freed request read without compaction, and the new token's slot
  vs the last read position (seq_lens / slot_mapping / block table agreement). Unit tests cover the FAIL-0008
  regression (compaction on every step), row-mapping rejection, the audit detecting a simulated stale read, and the
  free preconditions. Also fixed: config inheritance replaced nested dicts (a child `hermes.env` dropped the
  parent's env keys) -> recursive merge + test.

## EXP-021..025 — K3 after the FAIL-0008 fix: controlled separation of the failure hypotheses (dev GPU, 2026-12-05)
Same driver session, official client unmodified, 60 requests, RTX 5080 (functional/relative only, not A100 claims).
| Run | config | compress | free | audit | duration | acc | summary mean | per-req ratio vs v3 (mean / min) |
|---|---|---|---|---|---|---|---|---|
| EXP-019 | v1.0.2 | - | - | - | 1355 s | 0.8467 | 0.396 | 0.998 / 0.80 (a blank) |
| EXP-021 | v3 (SEG-FA2 + EDF) | - | - | - | 1314 s | 0.8484 | 0.3915 | baseline |
| EXP-023 | v3 + K3 | on | off | on | 1464 s | 0.8494 | 0.3725 | 0.998 / 0.768 |
| EXP-024 | v3 + K3 | on | on | on | **1024 s (-22%, QPS +28%)** | 0.8457 | 0.375 | 0.993 / 0.697 |
- Hypotheses from the directive, each isolated:
  1. *stale reference / reallocated freed block*: audit (every decode step, 3340 steps, 383 blocks released and
     reallocated in EXP-024) found 0 reads of pages written by another row and 0 freed-uncompacted reads.
  2. *row mapping under concurrency*: rows are checked against per-row query lengths each step; 0 mismatches
     (`skipped_unmapped` 0), batches of up to 26 rows.
  3. *seq_lens / slot_mapping / table after compaction*: the audit checks that each decode row's new-token slot is
     the page/offset right after its last read position: 0 mismatches.
  4. *CUDA async race / block lifetime*: blocks are released only after >= 2 compacted steps (the scheduler runs
     one step ahead with async scheduling) and 3 s (pending host-tier stores); 0 violations; outputs never
     degenerate (EXP-020's signature is gone).
  5. *context loss from compression itself*: EXP-023 (compress, never free) loses the same as EXP-024 (summary mean
     0.3725 vs 0.375) -> the remaining loss is the compression policy, not memory safety.
  Short-output requests (never compressed): EXP-024 vs EXP-021 identical text on all 30 short requests with ids
  `*/1..*/n` (checked subset); for scale, v1.0.2 vs v3 is 29/30.
- EXP-023 is slower than v3 (1464 s): compression without release keeps all memory and adds the scoring pass.
  The QPS gain comes entirely from releasing memory (more summaries decode together, fewer decode-only steps:
  engine steps 4680 -> 3338, queue time sum 16744 -> 8200 s, prefill time unchanged 418 -> 440 s).
- **EXP-025** selection sweep, the 10 sample summaries one at a time (batch 1 is deterministic: the identical
  outputs of k50m50 and k65m50 on books where both keep the same 64K floor confirm it), vs v3 in the same session:
  | selection | summary mean | ratio mean / min |
  |---|---|---|
  | v3 (no compression) | 0.3938 | - |
  | keep 50%, top-score only (m0) | 0.3887 | 0.992 / 0.855 |
  | **keep 50%, half uniform + half top-score (m50)** | **0.3972** | **1.016 / 0.870** |
  | keep 65%, m50 | 0.3803 | 0.966 / 0.837 |
  More kept blocks is not better: greedy continuations diverge chaotically once any logit changes, and ROUGE-Lsum of
  a 1000-token summary moves +-0.05 between two exact runs of v3 at different batch shapes (en_sum/86: 0.334 single,
  0.380 official; en_sum/48: 0.318 / 0.353). The per-request floor of the rule (0.60) is far from every observation;
  the internal 0.80 target was missed once (EXP-024, 0.697, m0) under concurrency. Default -> MIX 0.5.

## EXP-027..028 — K3 (MIX 0.5) on the A100 decode path and the stress matrix (dev GPU, 2026-12-05)
Image hermes:v3kvc3, K3 = keep max(64K, 50%), half uniform / half top-score, release + audit on. Same session as
EXP-021. RTX 5080: relative numbers only. Pairs run back to back; foreign GPU processes logged per run (none
overlapped a measurement window except one 15-s sample in S1-kvc and S3-v3).
- **EXP-027** official client, FlashInfer *native* decode wrapper forced (`use_trtllm_attention: false`, the SM80
  path): 60/60, 0 errors, **1082 s vs 1314 s for v3 (-17.7%)**, accuracy 0.8486 (v3 0.8484), summaries 0.3924 (v3
  0.3915), per-request min ratio 0.857. Audit 3677 steps, 383 blocks released, 0 violations. (The v3 baseline used
  the XQA decode; a native-decode v3 baseline was not run.)
- **EXP-028** stress matrix, `benchmarks/stress/loadgen.py --seed 7`, v3 vs v3+K3:
  | scenario | n | v3 duration | K3 duration | QPS | accuracy v3 / K3 | summary ratio mean / min | audit viol. |
  |---|---|---|---|---|---|---|---|
  | S2 long books 180-204K (27,28,29,46,52,56), burst | 36 | 1337.7 s | 1254.7 s | **+6.6%** | 0.8491 / 0.8516 | 1.003 / 0.805 | 0 |
  | S4 short books ~70K, summary-heavy, burst | 16 | 564.7 s | 646.2 s | **-12.6%** | 0.5418 / 0.5516 | 1.038 / 0.946 | 0 |
  | S3 held-out 6, closed loop 6, revisit order | 24 | 710.0 s | 510.7 s | **+39%** | 0.8842 / 0.8835 | 0.998 / 0.901 | 0 |
  | S1 held-out 8, burst, interleaved | 36 | 1020.2 s | 784.7 s | **+30%** | 0.8525 / 0.8492 | 0.991 / 0.682 | 0 |
  All 0 errors, no K3 disable, no safety preemption.
- S4 regression, root cause: not overhead. The K3 run generated 22% more summary tokens (7054 vs 5721; one hit the
  1200 cap without repetition: max 6-gram count 1) in a decode-bound workload, and ~70K books under the 64K floor
  release only 10-18% of their prompt (59 blocks in total). Output length is not systematically longer under K3
  (shorter in 6 of 8 paired runs). Fix: `HERMES_KVC_MIN_DROP_FRAC` (default 0.25) -> requests whose release would be
  < 25% of the prompt are not compressed at all (no risk without a memory gain); A100 model QPS unchanged.
- Accuracy tail, all summary pairs so far: v3 vs v3 at different batch shapes (control, n=30): ratio mean 1.007,
  sd 0.099, min 0.801; K3 m50 vs v3 (n=44): mean 1.013, sd 0.117, min 0.682 (S1 en_sum/50), 1 of 44 below 0.80.
  Mean indistinguishable; the tail is slightly wider. The rule floor is 0.60 vs the BF16 reference.
- **A100 path defect found by code reading (fixed, not reachable on the eager dev runs above)**: with FULL CUDA
  graphs vLLM builds attention metadata for `num_reqs_after_padding` rows; K3 treated the extra rows as a row-mapping
  failure, so on A100 it would have skipped compaction on every pure-decode step and, once blocks were released,
  disabled itself and preempted the released requests. Fixed (real rows compacted, padded rows untouched,
  regression test). Second guard: XQA/trtllm decode with FULL graphs replays the captured block-table address, so
  K3 disables itself there before releasing anything (A100 does not use that path). New audit check
  `audit_plan_mismatch`: the native wrapper's planned page counts / last-page lengths must match the compacted
  lengths. Graph-mode verification on the dev GPU: EXP-031.

## EXP-026 + K3 accuracy root cause per book -> pressure-triggered K3 (2026-12-05 evening)
- **EXP-026** (rerun of the start that a foreign GPU process broke; archived as exp026a): official client, XQA decode,
  K3 m50 + release + audit: 60/60, 0 errors, **1005.5 s vs 1314 s (-23.5%)**, accuracy 0.8443 (v3 0.8484),
  summaries 0.3666, per-request min ratio 0.660 (en_sum/86). Audit 3150 steps, 383 blocks released, 0 violations.
- Summary score per book over every official-sample run (v1.0.2, v3 x2 configurations, K3 x6 variants): the K3 loss is
  concentrated in two books, in every K3 variant (both decode paths, batch 1 and concurrent): book 86 (117K tokens)
  0.251-0.335 with K3 vs 0.334-0.380 without; book 5 (144K) 0.275-0.373 vs 0.349-0.414. The others are within the
  no-K3 spread. So it is context loss of the compression itself on some documents (not a memory-safety or
  decode-path defect: audit clean, native decode and XQA alike). Worst seen 0.66x of v3 -- too close to the 0.60
  rule floor to accept as an always-on policy.
- **Fix: compress only under memory pressure** (`HERMES_KVC_TRIGGER=pressure`, default). The keep set is decided at
  the first decode step on which one of the first 8 waiting requests does not fit (prompt minus expected cache hit,
  as the SLO controller computes it, needs more blocks than are free); until then the request decodes over its full
  context and keeps its scores. Once decided, the keep set stays (its blocks may be released). A KV-usage threshold
  was tried first in the model and fails (long10-burst +1% instead of +10%: a cold book needs ~1/3 of the pool, so
  requests wait at 70% usage).
- A100 model (`hard_sim`, v3-k3p = pressure trigger), QPS always-on vs pressure: sample-x1 (official rate) 0.1082 /
  0.1082 with **0 requests compressed** under pressure (7 always-on); sample-burst 0.2828 / 0.2812; dist20-r0.5
  0.2412 / 0.2406; dist20-burst 0.2400 / 0.2393; long10-burst 0.1428 / 0.1423. I.e. the gain is kept where memory
  is short and accuracy exposure disappears where it is not. On the 16 GB dev GPU memory is always short, so dev
  runs compress about as before (EXP-032 re-checks official + S1 + S4 with the final code).
- Also new: `HERMES_KVC_MIN_DROP_FRAC` 0.25 (S4), FULL-graph padding fix + trtllm/graph guard + plan audit.
  Unit/GPU tests: tests/correctness/test_kv_compress.py 13 (pressure trigger, padded batch, small release added).

## EXP-033..035 — round-2 deep dive: LL-DCE, KVX, v1.0.3 (dev GPU, 2026-12-06)
Research: `docs/research/qps_deepdive2/README.md` (4 tracks, ~30 works). A100 numbers are [model] (`hard_sim.py`).
- **LL-DCE** (exact; layer 31 prefill attention only for the last 2 rows per request, bit-identical to the full call;
  1 row takes FA2's GQA-packed path and differs by 1 ulp). Unit/GPU tests 20/20. [model] +4.2% sample-burst, +4.6%
  dist20-burst (SLO viol. 36 -> 24), +5.9% long10-burst (`results/sim/hard_v4/lldce.json`).
  **EXP-033** single run book 5 (`results/dev-rtx5080/exp033-*`): first try had LL-DCE paused by vLLM's own
  prompt-logprob warmup (guard fixed: pause while such a request lives instead of disabling). v3 / v3 repeat / v3+LL-DCE:
  cold TTFT 39.46 / 38.95 / 37.34 s (-5%); 5 short answers identical in all three; the summary differs between the two
  v3 runs as well (timing-dependent chunking), so summary text is not evidence either way.
- **KVX** (K3-exact on the CPU; AVX2 FP8 kernel, host function on a side stream, LSE merge). Tests 4/4 (float64
  reference, merge == full FlashInfer decode, FlashInfer LSE is base 2, async path). Dev CPU 38 GB/s (14 threads).
  [model] net negative: -21% vs K3 at 120 GB/s (-7% with a 110K CPU-token cap), parity +1..3% only at ~300 GB/s:
  the TPOT guard forces many short steps and each pays the full CPU pass (DRAM ~11x slower than HBM).
  EXP-034 (dev e2e smoke) was killed by host memory pressure before it ran; KVX stays OFF.
- **EXP-035** v1.0.3 image, dev K3+LL-DCE together, single book 5 x2: 0 errors, LL-DCE active, K3 scored 8 layers.
  Graph-mode API tests 5/5 (K3 disables itself on SM120's XQA FULL-graph decode, by design).
- Reference for v1.0.3's K3 part: EXP-032 (official client, dev): 1042 s vs v3 1314 s (-21%), accuracy 0.8476,
  per-request min ratio 0.909 vs v3.


## EXP-036..039 — v5: SPA sparse prefill attention (GRAY, row 13b) on the dev GPU (2026-12-08)
User directive 2026-12-08: target the gray zone and the saturated regime. Design: `docs/design/hermes_v5_spa.md`.
Image hermes:v5spa (dev builds of commit 2a941b0+), dev configs `configs/experiments/dev/dev_v5_*.yaml`; all dev runs
now use max_model_len 224000 (the desktop holds ~0.7 GiB of the card; 262144 no longer fits: exp036a, startup error).
RTX 5080, eager + weight offload: relative evidence only.
- **EXP-036** shadow sweep (served output dense; SPA evaluated beside it), 4 held-out books (seed 21), 250
  chunk-layer calls at 32K-218K context. Chunk-shared selection, TAU 0.90/0.95/0.98/0.995 -> kept keys 0.74/0.85/
  0.93/0.98, attention-output rel. error 0.030/0.019/0.011/0.005 (max 0.052). Kept fraction independent of depth.
  Per-row oracle (64-token blocks): 0.29/0.40/0.55/0.72. -> attention of the 8 full layers is diffuse; a
  mass-preserving selection saves little. exp036b (old criterion, distant-context normalization) and exp036c
  (aborted to add the oracle) archived with notes.
- **EXP-037 vs EXP-038** official client, SPA fixed keep 20% of the middle blocks (TAU off) vs dense, same image:
  60/60, 0 errors both. Accuracy 0.8498 vs 0.8482, mean ratio 1.002, min 0.900 (en_sum/134). **All 50 short answers
  (en_sum_next, en_sum_blank) identical to dense**; summaries 0.3996 vs 0.3903 (summaries differ between any two
  runs). SPA kept 21% of blocks = 24.6% of dense attention keys (500+ calls, 0 errors). Duration 1115 s vs 982 s: the
  dev run is decode/memory-bound and queue-dominated (v1.0.2 alone varied 1243-1394 s), so duration is not a prefill
  measurement -> EXP-039 measures cold prefill at concurrency 1. `ab_compare.py` output: exp037/ab_vs_exp038.json.
- **EXP-039** held-out short tasks (7 books seed 31, 24 requests, closed loop concurrency 1), dense vs SPA r20 / r10 /
  r20+TAIL_MID 0 / r10+TAIL_MID 0: 0 errors everywhere; accuracy 0.9026 dense vs 0.9392 for all four SPA runs; 23/24
  outputs identical, the one difference (en_sum_next/123/1) is the same B-vs-D choice in all SPA runs (SPA right).
  Cold-prefill TTFT of the 183K book x0.832 / 0.785 / 0.774 / **0.751**; sum over the 7 books x0.872 / 0.840 / 0.834 /
  **0.816** (dev prefill steps also stream offloaded weights over PCIe, so attention is a smaller share than on the
  A100). exp039a (archived): TAIL_MID 0 first build called FA2 with an empty tail -> CUDA invalid argument -> SPA
  self-disabled, run served dense, 0 errors (fallback works); fixed + test `test_patch_tail_mid_zero_on_non_final_chunk`.
- **Kernel bench** (`benchmarks/kernels/spa_bench.py`, `results/dev-rtx5080/spa_bench/`): one 7616-row chunk, one
  layer: r0.1 x2.14 (32K) .. x3.16 (196K), r0.2 x1.90 .. x2.52, r0.4 x1.51 .. x1.78 vs dense SEG-FA2; selector 0.8-4.0
  ms (~1.5%). Executor efficiency per kept key ~0.80 -> A100 model presets `v5c-*` (`results/sim/hard_v5/
  matrix_calibrated.json`): r10+TAIL_MID 0 +24% sample-burst, +41% long10-burst, +45% hard-long20, +46% hard-maxlen,
  +30% hard-dist40-r1.0 [model]; 0% at the official rate.

## EXP-040..056 — v5 SPA accuracy grid, GPU-bubble observation, SEG-FA2 KV packing (dev GPU, 2026-12-08)
RTX 5080, eager + weight offload: relative evidence only. Design: `docs/design/hermes_v5_spa.md` §5.1-5.2,
`docs/design/hermes_v5_bubbles.md`. A/B files: `results/dev-rtx5080/exp0NN-*/ab_*.json` (`ab_compare.py`).
- **Official sample, SPA settings vs EXP-038 dense** (60 requests each, 0 errors everywhere): r10-tm0 (EXP-040) min
  ratio 0.677 (canonical-name reversion on a name-substituted book); r20-tm0 (043) 0.800; r10 (044) 0.889; r20 (045)
  0.793; r30 (046) 0.856; **r20 repeat (047) 0.260**: one degenerate summary (lost the book, looped to max tokens).
  Short answers identical to dense in all runs. -> SPA's risk is rare catastrophic summary drift; not release-safe.
- **EXP-041** held-out hard burst (10 books, 40 questions, interleaved): r10-tm0 / r20 duration x0.79 / x0.86 vs
  dense, 20/20 outputs identical. **EXP-042** graph-mode smoke with SPA + LL-DCE: 0 errors.
- **EXP-048/049/051** shadow grids (held-out, served dense; per-layer attention-output rel. L2 at r20): 1 group 0.107,
  8 row groups 0.094, row-Delta 0.121 (worse), mean-Delta 0.102 with mean-output bias 0.044 -> 0.016; r10 0.139/
  0.126/0.162/0.122; r30 1 group 0.085.
- **EXP-050** engine profile (vLLM torch profiler, mixed load): GPU idle 0.8%; large gaps = CPU embedding gather
  (~5 ms per prefill step) + step scheduling; dev is offload-bound (HtoD 29% of kernel time). `bubbles.json`.
- **Kernel bubbles** (`bubble_bench/`): GEMM and dense SEG-FA2 ~0-1% idle; short chunks (256 rows) on long contexts
  run FA2 at 67 TFLOP/s vs 101 (64 CTAs on 84 SMs); GDN 14% idle at 7616 tokens (launch gaps); SPA selector host
  syncs 12% idle at 64K (removed: fixed keep without host sync).
- **SEG-FA2 KV packing** (exact; `qtail_pack.json`): x3.2 at <= 64 rows, x1.14-1.25 at 256-1024 rows. Tests:
  `tests/correctness/test_seg_fa2_pack.py` (6) + full correctness suite 43/43. First build failed with
  `cu_seqlens_k must have shape (batch_size + 1)` when a packed segment was followed by an unpacked one (shared
  `cu_q` name) -> fixed + regression test; packing is off for LL-DCE row subsets (keeps bit identity).
  **EXP-052** official sample, v1.0.3 features + packing vs EXP-038: 0 errors, mean ratio 0.9998, min 0.825 (a
  summary; dense-vs-dense range), all 50 short answers identical. **EXP-053** hard burst + packing: 20/20 identical,
  duration 192 vs 189 s (dev is offload-bound; the A100 effect is [model] +2-11%, `results/sim/hard_v5/matrix_pack.json`).
- **EXP-054/055** 12 held-out books, summaries only (6 requests, concurrency 4): dense vs r20, 0 errors, mean ratio
  0.993, min 0.954, duration x0.95.
- **EXP-056** official sample, r20 + mean-Delta (`dev_v5_spa_r20_dm.yaml`): queued behind a foreign GPU job.
- [model] sweeps: TPOT guard kappa 4.5/6/7.5 x chunk 7616/12288: +-1-3% (`kappa_chunk_sweep.json`); KV pool
  +32K/+64K/+128K tokens: +0-1% / +1-3% / +2-5.5% (`pool_sweep.json`) -> neither schedule nor memory is the lever;
  attention FLOPs (SPA) and FA2 occupancy (packing) are.

## EXP-057..065 — first A100 window (RunPod A100-SXM4-80GB, community, 2026-12-08 21:00-; process mode, 24 GiB cap by gpu_memory_utilization)
GPU: A100-SXM4-80GB (the evaluator uses an A100 40GB PCIe: same SM80 / 108 SMs, lower clocks and HBM2 1.56 vs 2.0
TB/s, so absolute times here are optimistic by up to ~20%). Same vLLM v0.34.0 image digest, server as a process.
| EXP | run | config | QPS | errors | acc | worst acc ratio | worst TTFT x (warm ref) | worst TPOT x | peak device / process GiB |
|---|---|---|---|---|---|---|---|---|---|
| 057 | fix-official (official client) | production v1.0.4 + SM80 FP8 fix | 0.1082 | 0 | 0.8486 | 0.900 | 22.2 (4 viol, ttft) | 9.0 | 23.207 / 22.381 |
| 058 | v102-official | v1.0.2 | 0.1082 | 0 | 0.8480 | 0.866 | 30.1 (15 viol) | **143** | **24.201** / 23.375 |
| 059 | ref-single (BF16/BF16, uncapped, one at a time, prefix cache ON = "warm") | baseline/ref_bf16_uncapped | - | 0 | 0.8472 | - | - | - | 38.7 |
| 060 | sample-burst-fix (official books, loadgen seed 777, all 60 at t=0) | production | **0.3038** | 0 | 0.8513 | (no same-workload ref yet) | - | - | **24.180** / 23.354 |
| 061 | sample-burst-v5spa | v5_spa | 0.2945 | 0 | - | - | - | - | 24.649 (SPA failed to compile on SM80 -> dense) |
- **Arrival bound (official sample, bench.py @ ef2c45b, verified)**: last request sent at 553.976 s after start;
  QPS = ok / (max done - start) <= 60 / 553.976 = 0.10831. fix-official: last done 554.66 s -> 0.10817 (tail 0.68 s).
  This is bound 1 (arrival-limited) only. Bound 2 (FLOPs) for the burst of the same 10 books: cold prefill of
  1.20 M tokens + suffixes = 96 s at 100% of 312 TFLOP/s, 138 s at 70% -> QPS <= 0.62 / 0.44; measured 0.3038 = 49%
  of peak FLOPs over the makespan. Bound 3 (MSVT) is being measured (EXP-066.., held-out sweep).
- **Memory (EXP-060)**: under saturation the torch reservation grew ~0.9 GiB past the plan (budget 22.46 GiB,
  process 23.35 GiB) and the device-level peak (NVML used, what nvidia-smi shows) was 24.18 GiB > 24. The rate-0.1
  sample stays at 23.21. Device minus process = 0.83 GiB (context/driver, constant). -> device cap guard + v105_safe.
- **SLO (EXP-057 vs warm ref)**: the 4 TTFT violations are follow-ups that arrive while their book's cold prefill
  runs (book 5: 0.7 s after the summary; TTFT = remaining prefill) - infeasible for any system under the warm reading
  (track C F5). TPOT worst 9.0x is en_sum_blank/5/1: the BF16 single run streams 4-6 token blank answers within ~2 ms
  of the first text (TPOT 0.4 ms) although a decode step is ~10 ms; ours took 18 ms (one step) -> stream probe queued.
- v1.0.2 (the version most likely to hold our leaderboard record) has 15 SLO violations incl. TPOT 143x and a 24.2
  GiB device peak at the official rate on the A100.
- Pitfall found: the loadgen draws its own questions (seed 777) with the official ids, so burst runs must be gated
  against a same-workload single run (`ref-burstwl-single`), not ref-single (apparent "answer flips" were different
  questions).
- Kernel A/B on the A100 (online, 16 prefill attention calls): SEG-FA2 303.9 ms vs FlashInfer 525.6 ms (x1.73).
- Startup KV pool (A100, 24 GiB plan): 280K tokens (v1.0.4) -> 330K (scratch double count removed + max_logprobs 0)
  -> 351K (+ expandable segments). Larger pools need the device cap guard; validated by v105_safe burst (pending).
- Bug caught by the pod before release: 0190401 renamed the masked FP8 loader without importing it in seg_fa2.py ->
  Triton NameError at the first prefill (SEG-FA2 would silently fall back to FlashInfer). Fixed in d9d6e4a + static
  test `tests/unit/test_triton_names.py`.
- GPU busy time (NVML util, 1 Hz, run window): fix-official 46% of samples busy, mean util 43.3% (240 GPU-s of
  work for the 60 requests); v102-official 52% / 50.1% (278 GPU-s): same arrivals, **v1.0.4+fix needs 14% less
  GPU time** than v1.0.2. sample-burst-fix: 99% busy, mean util 96.9% (saturated; NVML util = any kernel running,
  not SM efficiency -> bubble bench / profiler for efficiency).

## N10 — night of 2026-12-10: bubble-driven plan (A100 80GB PCIe pod + dev GPU)

GPU labels: **pod = NVIDIA A100 80GB PCIe** (300 W, driver 595.112.07; not the evaluator's A100 40GB PCIe, not the
SXM4 pod of 12-08/09); **dev = RTX 5080 16 GB with UVA weight offload (functional only)**. Ledger of the pod session:
`results/a100pod/20261210/ledger.tsv` (every run, failed ones included). Analysis: `docs/research/bubble_1210/`.

Dev runs (functional, graph mode, `hermes:v1.2.3-rc2` image with the working tree mounted):

| run dir (results/dev-rtx5080/) | config | requests | errors | repeat identical | what it shows |
|---|---|---:|---:|---|---|
| exp056-k3i14-graph | dev_v124_k3_graph_audit | 25 | 0 | yes | K3-I14 in FULL CUDA graphs: 1,320 audited steps, 0 stale reads, 26 pages released |
| exp057-k3i14-sib-graph | dev_v124_k3_sib_graph | 25 | 0 | yes | + I-17: 27 sibling steps served 87 sibling requests, K3 release deferred 44 steps for a waiting sibling |
| exp058-k3i14-sib-i18-graph | dev_v124_k3_sib_i18_graph | 25 | 0 | yes | + I-18 flag on (no KV pressure in this workload: the idle-pacing path did not trigger) |
| exp059-exact-sib-i18-pin-pressure | dev_v125_exact_pressure | 37 | 0 | yes | exact line + I-17 + I-18 + pin under KV pressure (6 docs x 28K tokens vs a ~115K-token pool): 0 preemptions, 18 sibling steps / 45 sibling requests |
| exp060-stepprof-dev | dev_v125_exact_pressure + HERMES_STEP_PROF=30 | - | 0 | - | step profiler hook: 14 steps profiled, 0 errors (dev shares are GEMM-dominated by the weight offload; functional check of the tool only) |
| exp061-exact-bank-pressure | dev_v126_exact_bank_pressure | 37 | 0 | yes | + whole-answer sprint + I-19 banking: 1,569 banking steps, 105 spend steps, 0 preemptions, 0 controller errors; outputs identical across the repeat pass |

### N10 A100 arms (MEASURED, RunPod **NVIDIA A100 80GB PCIe**, 300 W cap, process mode, 24 GiB cap by the memory plan; 2026-12-09 23:24 - 2026-12-10 KST)

Not the evaluator's A100 40GB PCIe and not the SXM4 pod of 12-08/09: QPS on this pod is ~10-25% below the SXM4 numbers
of the same build (v1.2.2: 0.2768 on SXM4, 0.2094 here). Workload W03 = the 60 official requests in one burst.
Two references, both kept: SXM4 (`results/a100pod/20261208/{w03-ref,ref-single-cold}`) and the same-pod cold single
run (`results/a100pod/20261210/ref-single-cold`, BF16/BF16, uncapped). Thresholds unchanged. "own" peak = device peak
minus what the sampler attributes to a foreign process (the host adds 0.414 GiB for ~1.5 s every 15 minutes).
Every run of the session, failed and invalid ones included, is in `results/a100pod/20261210/ledger.tsv`.

| run | config | makespan s | saved vs base s | raw QPS | valid QPS (same-pod ref, strict gate) | valid QPS (same-pod ref, own memory) | verdict SXM4 ref / same-pod ref | mean acc | worst acc | SLO viol (SXM4 / same-pod) | worst TTFT x (SXM4 / same-pod) | worst TPOT x (same-pod) | peak GiB (device / own) | recomputed tok |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|---|---:|
| w03-v122-l1 | submission | 286.5 | +0.0 | 0.2094 | - | - | INVALID / INVALID | 1.0027 | 0.9409 | 10 / 4 | 18.653 / 16.049 | 5.5 | 23.764 / 23.764 | 171058 |
| w03-v122-next-1 | exp_v122_next | 237.1 | +49.5 | 0.2531 | 0.2531 | 0.2531 | INVALID / VALID | 1.0013 | 0.7890 | 4 / 0 | 11.08 / 9.606 | 7.092 | 23.859 / 23.859 | 2240 |
| w03-next-nooc-1 | exp_v122_next_nooc | 242.2 | +44.3 | 0.2477 | 0.2477 | 0.2477 | INVALID / VALID | 1.0003 | 0.8525 | 6 / 0 | 10.235 / 8.889 | 6.557 | 23.857 / 23.857 | 67456 |
| w03-next-i18-1 | exp_v122_next_i18 | 249.1 | +37.5 | 0.2409 | - | - | INVALID / INVALID | 0.9993 | 0.8815 | 8 / 1 | 10.178 / 8.863 | 12.047 | 24.191 / 23.808 | 1152 |
| w03-next-i18-sib-1 | exp_v122_next_i18_sib | 246.2 | +40.3 | 0.2437 | 0.2437 | 0.2437 | INVALID / VALID | 0.9999 | 0.8590 | 7 / 0 | 10.07 / 8.746 | 4.993 | 23.799 / 23.799 | 0 |
| w03-next-i18-sib-pin-1 | exp_v122_next_i18_sib_pin | 239.0 | +47.5 | 0.2510 | - | 0.2510 | INVALID / INVALID (memory: foreign blip) | 1.0020 | 0.9415 | 0 / 0 | 9.833 / 8.54 | 5.25 | 24.115 / 23.799 | 0 |
| w03-next-i18-sib-pin-c4096-1 | exp_v122_next_i18_sib_pin_c4096 | 251.6 | +35.0 | 0.2385 | 0.2385 | 0.2385 | INVALID / VALID | 1.0031 | 0.9362 | 7 / 0 | 10.226 / 8.905 | 5.5 | 23.768 / 23.768 | 0 |
| w03-k3-next-i18-sib-1 | exp_v124_k3_next_i18_sib | 252.3 | +34.2 | 0.2378 | - | 0.2378 | INVALID / INVALID (memory: foreign blip) | 1.0005 | 0.9293 | 7 / 0 | 10.31 / 8.954 | 7.092 | 24.076 / 23.803 | 0 |
| w03-k3-next-i18-sib-pin-1 | exp_v124_k3_next_i18_sib_pin | 280.4 | +6.2 | 0.2140 | - | - | INVALID / INVALID | 1.0019 | 0.9043 | 20 / 6 | 11.99 / 10.413 | 8.535 | 23.824 / 23.824 | 0 |
| w03-k3-keep32-next-i18-sib-pin-1 | exp_v124_k3_keep32_next_i18_sib_pin | 276.2 | +10.3 | 0.2172 | 0.2172 | 0.2172 | INVALID / VALID | 0.9984 | 0.8107 | 7 / 0 | 11.018 / 9.569 | 9.331 | 23.705 / 23.705 | 0 |
| w03-v124-k3-1 | v124_k3 | 245.0 | +41.5 | 0.2449 | - | - | INVALID / INVALID | 0.9821 | 0.0909 | 7 / 0 | 10.137 / 8.813 | 8.667 | 23.744 / 23.744 | 0 |
| w03-x1-1 | exp_v130_exact | 259.2 | +27.4 | 0.2315 | 0.2315 | 0.2315 | INVALID / VALID | 1.0012 | 0.9490 | 6 / 0 | 10.158 / 8.822 | 5.887 | 23.701 / 23.701 | 0 |
| w03-x3-1 | exp_v130_exact_bank | 236.3 | +50.2 | 0.2539 | - | 0.2539 | INVALID / INVALID (memory: foreign blip) | 1.0028 | 0.9144 | 0 / 0 | 9.402 / 8.184 | 5.75 | 24.191 / 23.798 | 0 |
| w03-x5-1 | exp_v130_rc_bank | 240.1 | +46.4 | 0.2499 | 0.2499 | 0.2499 | VALID / VALID | 1.0012 | 0.8715 | 0 / 0 | 9.569 / 8.311 | 6.0 | 22.768 / 22.768 | 0 |
| w03-k3-x3-1 | exp_v131_k3_bank | 221.9 | +64.6 | 0.2704 | - | 0.2704 | INVALID / INVALID (memory: foreign blip) | 1.0027 | 0.9474 | 0 / 0 | 8.919 / 7.746 | 5.5 | 24.232 / 23.851 | 0 |
| w03-x1-stepprof | exp_v130_exact.yaml | - | - | - | - | run OK: requests=60 lines=60 errors=0 qps=0.246 | - | - | - | - | - | - | - |
| w03-k3-x5-1 | exp_v131_k3_rc_bank | 225.3 | +61.2 | 0.2663 | 0.2663 | 0.2663 | VALID / VALID | 1.0022 | 0.9051 | 0 / 0 | 9.247 / 8.031 | 5.5 | 22.846 / 22.846 | 0 |
| w03-exact-r2 | exp_v130_rc_bank | 237.2 | +49.3 | 0.2529 | 0.2529 | 0.2529 | VALID / VALID | 1.0012 | 0.8994 | 0 / 0 | 9.699 / 8.423 | 6.0 | 22.766 / 22.766 | 0 |
| w03-exact-r3 | exp_v130_rc_bank | 241.7 | +44.8 | 0.2482 | 0.2482 | 0.2482 | VALID / VALID | 1.0026 | 0.9342 | 0 / 0 | 9.623 / 8.358 | 5.25 | 23.179 / 22.799 | 0 |
| w03-k3-x5-r2 | exp_v131_k3_rc_bank | 222.0 | +64.6 | 0.2703 | 0.2703 | 0.2703 | VALID / VALID | 0.9991 | 0.8643 | 0 / 0 | 9.237 / 8.022 | 5.25 | 22.789 / 22.789 | 0 |

Reading (details and the kernel-level observation: `docs/research/bubble_1210/README.md` sections 5-8):
- **Recomputation** (v1.2.2: 171,058 tokens in one burst, 94% from one self-preemption of a 208K prompt with no decode
  running): removed by I-18 in every arm that has it (0 preemption steps). Overcommit OFF is not a fix (67,456 tokens).
- **Prefix-family stall** (v1.2.2: siblings waiting 90 s / 38 s behind an unrelated long prefill, TTFT 18.65x): removed
  by I-17 + junction pin (0 SLO violations under both references from `w03-next-i18-sib-pin-1` on).
- **Whole-answer sprint**: removes the 12x short-answer TPOT case of `w03-next-i18-1`; alone it costs throughput (X1).
- **I-19 full-chunk banking** (X1 -> X3, one flag): mixed steps 713 -> 152, prefill rate in mixed steps 6,925 -> 9,827
  tok/s, makespan 259.2 -> 236.3 s. Prefill-carrying time of X5 = 143.6 s = the full-chunk cost of the workload.
- **Memory margin 1.7 GiB** (X5 = staged v1.3.0): own peak 22.77-22.80 GiB (v1.2.2: 23.76), KV pool 290,799 tokens
  (was 350,232); costs ~1.6% on W03 and one capacity stall on the official sample (below).
- **Repeat stability of X5**: 0.2499 / 0.2529 / 0.2482 (mean 0.2503, +-1%), all VALID under both references, 0 SLO
  violations, 0 recomputed tokens, min accuracy 0.8715-0.9342.
- **Chunk cap 4096**: negative (0.2385). **Overcommit off**: negative. **K3 + junction pin**: negative (0.2140).
- **K3 (NOT exact) + banking**: 0.2704 (margin 0.8) / 0.2663 and 0.2703 (margin 1.7, both VALID under both references,
  mean 0.2683): +7.2% over the exact arm at the same margin (0.2503), from decode concurrency (rows per decode-only step
  2.13-2.20 vs 1.75; prefill-only time 24.7 s vs 44.6 s; 6 requests compacted, 314 blocks released per run). The first
  run (0.2663 = +4.9% over the fastest valid exact arm, 0.2539) was below the pre-registered 5% bar for validation; the
  repeat and one held-out burst were run as research. K3 stays a research track: K3 on v1.2.2 flipped the borderline
  question en_sum_next/134/1 (ratio 0.09, run INVALID by the per-request rule) in 1 of 7 K3 runs tonight; exact int8
  runs: 0 of 22 (13 of tonight, 9 of 12-08/09). Two W03 runs of the final K3 config cannot exclude a failure of that
  frequency (P(0 of 2 | 1/7) = 73%), and at 1 in 7 the expected valid QPS (0.2683 x 6/7 = 0.230) is below the exact arm.

Official sample and held-out of the staged v1.3.0 config (same pod):

| run | QPS | gate | verdict | SLO viol | worst TTFT x | worst TPOT x | mean / min acc | peak GiB (device / own) |
|---|---:|---|---|---:|---:|---:|---|---|
| official-exact | 0.1082 (arrival-bound, max 0.1083) | cold, SXM4 ref | VALID | 0 | 3.876 | 9.778 | 1.0041 / 0.9537 | 23.160 / 22.771 |
| | | cold, same-pod ref | VALID | 0 | 3.335 | 4.571 | 1.0041 / 0.9537 | |
| | | warm, SXM4 ref (for the record) | INVALID (slo) | 13 | 30.607 | 19.75 | 1.0022 / 0.9464 | |
| | | internal thresholds, SXM4 ref | INVALID (slo: TPOT 9.778 > 8; memory: device 23.16 > 23.0 by the foreign blip) | 1 | | | | |
| | | internal thresholds, same-pod ref | INVALID (memory only: device 23.16 > 23.0 by the foreign blip, own 22.771) | 0 | | | | |
| official-v130-cold (`configs/candidates/release_v130.yaml` itself, empty Triton / vLLM / inductor caches) | 0.1082 | cold, SXM4 ref | **INVALID (slo: 1 TPOT violation, 14.75x, en_sum_blank/48/1, 5 tokens)** | 1 | 4.337 | 14.75 | 1.0027 / 0.9505 | 23.156 / 22.769 |
| | | cold, same-pod ref | VALID | 0 | 3.732 | 4.429 | 1.0027 / 0.9505 | |
| | | warm, SXM4 ref (for the record) | INVALID (slo) | 14 | 38.929 | 20.667 | 1.0009 / 0.9264 | |
| | | internal thresholds, SXM4 / same-pod ref | INVALID (slo, memory) / INVALID (memory only: device 23.156 with the foreign blip, own 22.769) | 1 / 0 | | | | |
| official-next (bundle only, margin 0.8) | 0.1082 | cold SXM4 / same-pod / warm SXM4 | memory-only INVALID (foreign blip, own 23.81) / same / INVALID 13 viol | 0 / 0 / 13 | 2.255 / 1.94 / 25.3 | 7.556 / 2.748 / 21.3 | 1.0021 / 0.9565 | 24.191 / 23.810 |
| h10-exact (54 held-out requests, burst) | 0.1758 | h10 (reference is a warm sequential run: its SLO column is not a cold gate) | INVALID (min accuracy; slo vs warm ref) | 45 | - | - | 0.9804 / **0.2** | 22.766 |
| h10-next (bundle only) | 0.1566 | h10 | INVALID (slo vs warm ref) | 47 | - | - | 0.9968 / 0.7246 | 23.842 |
| h10-k3-x5 (K3 + banking, margin 1.7; research) | 0.1895 | h10 | INVALID (min accuracy; slo vs warm ref) | 45 | - | - | 0.9997 / **0.2** | 22.768 |
| h10b1-burst (book 1 of the held-out set alone, its 6 requests in one burst; staged config) | 0.2500 | - (diagnostic) | en_sum_next/1/0 = A (correct), siblings correct | - | - | - | 6 of 6 answers as the reference | - |
| h10b1-seq (same, one request at a time) | 0.2325 | - (diagnostic) | A (correct) | - | - | - | 6 of 6 | - |
| h10b1-c4096 (same burst, 4,096-token step budget) | 0.2481 | - (diagnostic) | A (correct) | - | - | - | 6 of 6 | - |
| h10-exact-r2 (repeat of the held-out burst) | - | - | INCOMPLETE: the pod disappeared during the run (provider side, 03:56 KST) | - | - | - | - | - |

- The worst TPOT ratios of the official sample are 4-6-token answers: the client's TPOT is (time between the first
  visible text and the end) / (tokens - 1), i.e. one or two decode steps divided by 3-5. The references themselves are
  bimodal for these requests (en_sum_blank/134/0: 8.35 ms cold SXM4, 0.38 ms warm SXM4, 8.07 ms same-pod), so the
  ratio is step-quantization noise: 9.778x = our 8.8 ms (two 17.5 ms steps / 4) over a 0.93 ms reference.
- Margin 1.7 on the official sample: book 32 (73.7K tokens) arrives while book 14 (208K) decodes its summary; the pool
  is 98.5% full (4-5 free blocks) and the last 831 prompt tokens of book 32 wait 14.4 s for the summary to finish
  (summary TTFT 28.5 s vs 16.6 s in official-next; 3.3-3.9x single run, limit 10x). Capacity, not policy.
- h10 min 0.2 = en_sum_next/1/0 (A -> D), the known borderline multiple-choice question: flipped in v1.2.1, v1.2.2 and
  v1.2.2oc (4 of 4 held-out runs on 12-09) and in h10-exact / h10-k3-x5 tonight, not in h10-next. Cause (diagnostics
  above + EXP-062): the book alone gives A in a burst, one at a time and with another chunk grid, so the flip needs
  other books in flight; the first-token logits of A and D are **equal** (dev GPU, one request at a time: A -0.7099,
  D -0.7099; the same prompt again from the prefix cache: D by 0.25 = 2 BF16 steps). A tie of the model, decided by
  floating-point summation order; not a v1.3.0 code path, risk unchanged from v1.2.2.
- **EXP-062** (dev GPU RTX 5080, diagnostic only; `results/dev-rtx5080/exp062-borderline-logprob-margin`,
  `benchmarks/analysis/logprob_margin.py`, `configs/experiments/dev/dev_diag_logprobs.yaml`): first-token top-2
  margins: en_sum_next/1/0 0.000 then 0.250 the other way; en_sum_next/134/1 (official set, flipped once by K3) 0.125
  = one BF16 step; stable questions of the same books 3.0-5.75.
- Pod session end: the pod disappeared at 03:56 KST (provider side, cause not verified; consistent with an exhausted
  balance) during `h10-exact-r2`; 0 pods confirmed at 04:00 and 04:05. Pod time 4.52 h at 2.09 $/h = ~9.45 $.

### EXP-063..065 — functional stress of the candidate image under other arrival orders (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 04:23-05:21 KST)

`hermes:v1.3.0` (sha256:62987ac7..., built from cb7169f) with `configs/experiments/dev/dev_submission.yaml` (3 of 4
layers offloaded, eager, max_num_seqs 8), the 60 official requests, answers compared with the BF16 reference
(`results/a100pod/20261208/w03-ref`). No performance claim; the question is completion, errors and accuracy under
orders the pod runs did not cover.

| run | arrival / order | requests | errors | accuracy ratio mean / min | server tracebacks | prefix cache hit rate | wall |
|---|---|---:|---:|---|---:|---:|---:|
| exp063 | one burst, `--order interleave` (round-robin over the 10 books) | 60 / 60 | 0 | 1.0011 / 0.8656 (en_sum/5/0) | 0 | 82.8% | 1,234 s |
| exp064 | Poisson 0.5 /s, `--order revisit` (first halves of all books, then second halves) | 60 / 60 | 0 | 1.0009 / 0.8528 (en_sum/86/0) | 0 | 82.8% | 1,284 s |
| exp065 | held-out books, Poisson 0.3 /s | INCOMPLETE | - | - | - | - | the dev host restarted at 05:21 KST, 14 minutes into the run |

- Round-robin and revisit orders are regrouped by book (cache-aware admission + S3): the hit rate equals the
  book-major one, no request starves, no error.
- **The dev host crashed during exp065.** sysstat: MemAvailable 42-44 GB before the runs, 1.1-5.5 GB with the 8 GB swap
  100% full from 04:30 on, restart at 05:21 (no OOM-killer / Xid / panic line). The dev config keeps ~40 GB of host
  RAM (pinned offloaded weights, model page cache, host KV tier 4 GiB, shm) next to the desktop session on a 60 GB
  machine: three chained 20-minute runs were too much. Inferred from the memory record, not logged. Dev-only (the
  production config offloads no weights; its host KV tier is min(32 GiB, half of the usable memory - 16 GiB): 28 GiB
  on the pod with a 117 GB cgroup limit). The session died with the host: the 10:00 KST report was not delivered on time.
- Fresh-container start of the staged release config on the pod (probe `v130-cold`, caches removed): ready after 297 s
  (profiling-pass prewarm, then the real start), KV pool 290,799 tokens = 274 blocks, usage 15.26 GiB before the pool.
- Tiny-answer TPOT is measurement noise across hosts: the BF16 reference server (single run) on this pod is at 14.31x
  of the same server on the SXM4 pod for the 20 requests with 2-7 output tokens; v1.3.0 9.54x and 14.69x, bundle
  7.38x; against the same-pod reference 4.78x / 4.52x / 2.56x (table in `docs/research/bubble_1210/README.md` section 9).

### EXP-066..067 — where the "0.15 s decode-only step in front of a banked chunk" comes from (dev GPU RTX 5080, OBSERVATION / FUNCTIONAL ONLY, 2026-12-10 11:44-12:12 KST)

Question from the night's A100 traces (three X5 runs: 87-96 decode-only steps per run logged at 0.06-0.6 s instead of
15.7 ms, 10.3-12.5 s per burst): is `Scheduler.schedule()` slow in front of a banked full chunk, with the GPU idle?
Image `hermes:v1.3.0` with the working tree's `src/hermes` mounted, staged v1.3.0 dev config, smoke client
(`--docs 2 --doc-tokens 40000 --per-doc 6 --rate 6.0`), host KV tier 4 GiB.

| run | config | requests / errors | repeats identical | features | observation |
|---|---|---|---|---|---|
| exp066-obs-schedprof | `dev_obs_schedprof` (`HERMES_SCHED_PROF=2`: cProfile around every `schedule()`) | 13 / 0 | yes | 16 / 16 active | 495 engine steps; 2 `schedule()` calls >= 5 ms, the slowest 7.0 ms (cache-hit lookup + connector metadata). **schedule() is not the cause.** |
| exp067-obs-mainthread | `dev_obs_mainthread` (`HERMES_SCHED_PROF=1`: timers on schedule / execute_model + sample_tokens / wait for the output) | 13 / 0 | yes | 16 / 16 active | 498 step lines with the 3 new fields; `dt - (sched + launch + wait)` 0.4 ms p50, 1.1 ms p95. Decode-only step in front of a chunk: dt 0.394 s = launch of the chunk 0.392 s, wait 0.000 s. |

- Cause (vLLM v0.34.0 `EngineCore.step_with_batch_queue` + `UniProcExecutor.collective_rpc`, read in the source): the
  engine thread launches step k+1 synchronously before it waits for step k, so the trace's `dt` of step k contains the
  launch of step k+1. On the A100 traces a (decode-only + chunk) pair costs -7 +- 10 ms / +3 +- 14 ms more than a chunk
  after a chunk at equal context (regression over 102 chunk steps per run): **no idle time, an attribution error of
  the trace.** The hypothesis of a 4-5% scheduling bubble is refuted. Record: `docs/research/bubble_1210/README.md` 11.2.
- Tooling kept: `src/hermes/engine/sched_prof.py` (diagnostic flag, never in a release config; launcher guard for
  mode 2), three more fields in the `HERMES_STEP_TRACE=2` step line when it is on, `critical_path.py` `reattribute`
  (both tables). Corrected split of the staged v1.3.0 on the A100 80GB PCIe: 154 s prefill-carrying, 85 s decode-only.
- Host memory: MemAvailable 47 GB -> 9.1-10.9 GB during the runs (8 GB swap full from the first run on: the other
  project's /dev/shm pages), back to 47 GB after each. One run at a time, watchdog at 6 / 8 GB, not triggered.

### EXP-068 — the shipped v1.3.0 image in CUDA-graph mode (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 12:13-12:24 KST)

Why: EMB-SO had never run together with CUDA-graph replay in serving. A100 pod runs of 12-10: graphs, EMB-SO inactive
(source install without `csrc/`). Dev runs with the image (validate-image, EXP-063/064/066/067): EMB-SO active, eager
mode (the prefetch weight offloader cannot be captured). The evaluator runs the image with graphs and EMB-SO.

`hermes:v1.3.0` (sha256:62987ac7...) **without a source mount**, `configs/experiments/dev/dev_prod_graph_hostkv4.yaml`
(= `configs/production/submission.yaml` + dev overrides: UVA weight offload 6 GB, max_model_len 32768, max_num_seqs
16, memory cap 15.4 GiB, host KV tier 4 GiB, step trace), smoke client `--docs 4 --doc-tokens 20000 --per-doc 6
--rate 1.0` (as EXP-058).

| check | result |
|---|---|
| start (JIT prewarm pass + real start; `run_bench.sh` container: cap-drop ALL, read-only model, only the API port published) | ready; CUDA graphs captured (7 piecewise + 5 full, 0.17 GiB) |
| requested features (`feature_check.py`) | ALL_ACTIVE, 16 of 16 (EMB-SO `stream-ordered embedding gather active`, no fallback line) |
| requests / errors | 25 / 0 (+ the readiness request); 0 non-200 responses, 0 tracebacks in the server log |
| repeated prompts identical | yes |
| engine steps | 1,390 |
| GPU peak (NVML, device) | 14.45 GiB (dev cap 15.4) |
| host MemAvailable minimum | 26.8 GB (UVA offload needs less host RAM than the prefetch config) |

Functional only: UVA offload makes every latency meaningless (max TTFT 386 s), no accuracy gate (short prompts), no
A100. What it adds: the code path the evaluator runs (graph replay + stream-ordered gather + S6 + host KV tier) has
now executed end to end with the image's own code.

## F1 — forensics of the official SLO failure of v1.3.0 (no GPU: existing A100 runs re-evaluated, image audit, 2026-12-10 12:30-13:20 KST)

Trigger: organizer e-mail 12:27 KST: v1.3.0 evaluation FAILED on SLO (0 errors, accuracy PASS, about 57% of the
requests within the limits, 0.0383 req/s, not recorded). Full record: `docs/forensics/v130_official_failure/README.md`,
image audit `build0_image_audit.md`. No pod, no dev-GPU run (the dev GPU was held by another project, 8-14 GiB of 16).

| what | result | label |
|---|---|---|
| v1.3.0 source runs (A100 80GB PCIe, 12-10) against R1 cold (same pod) | sample 100% / 100%, W03 100% x3 (worst TTFT 8.31-8.42x) | MEASURED (re-evaluation) |
| the same runs against R2 warm (SXM4, 12-08; other GPU) | sample 77% / 78%, W03 17% x3 | MEASURED (re-evaluation), mixed hardware |
| violation classes vs R2, sample | 9 prefix_in_flight (unavoidable under a per-request warm reference) + 1-2 prefix_queued + 3 tiny_answer | MEASURED |
| margin: W03 pass count if the cold reference were 20 / 30 / 40% faster (same pod) | 54 / 42 / 35 of 60 | MEASURED (re-evaluation) |
| kappa relative to own decode step (15.8-16.4 ms) vs reference TPOT (13.3-14.2 ms) | 9.0-9.5 x own = 10.0-11.7x reference when pacing binds | ROOT CAUSE CONFIRMED (latent exposure; official role HYPOTHESIS) |
| preemption / recomputation in the five v1.3.0 runs | 0 steps, 0 tokens | ELIMINATED for S01 / S02 |
| cost-model error on the PCIe pod | median 0.4-0.9% | not a cause on that card |
| shipped image under a non-root uid (CPU only) | `import flashinfer`, `vllm.models.qwen3_5.nvidia.model`: PermissionError '/.cache'; with the new entrypoint: imports ok | CONFIRMED; role in the official run unlikely |
| cause of the official 57% | none of the above reproduces it | NOT DETERMINED |

Changed (all options default to v1.3.0 behaviour; production config unchanged): S7 scheduler options
(`REF_STEP_RATIO`, `READY_FIRST`, generalised `TMAX_S`, `SPRINT_GUARD`, `KAPPA_EMERG`), candidate
`configs/candidates/release_v131.yaml`, arms `exp_v131_{a1,a2,a3,k5,e8}`, `slo_eval.py`, `slo_forensics.py`,
feature check of the S7 parameters, `nonroot_imports` in validate-image, entrypoint HOME fix, internal gates 7x /
23.5 GiB, queues `q24_slo_recovery.sh` / `q25_slo_arms.sh` (+ `lib_slo.sh`). Everything of S7: NOT MEASURED on a GPU.

### EXP-069 — the v1.3.1 candidate image in CUDA-graph mode with the S7 options on (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 15:43-15:56 KST)

Why: S7 margin keeping (`configs/candidates/release_v131.yaml`) had unit tests only; no GPU had executed it (F1). The
dev GPU became free in the afternoon.

`hermes:v1.3.1-rc2` (sha256:91a9efa1..., revision label 7daac2f) **without a source mount**,
`configs/experiments/dev/dev_v131_graph.yaml` (= `dev_prod_graph_hostkv4.yaml` of EXP-068 + the eight S7 values of the
candidate: REF_STEP_RATIO 0.85, KAPPA 3.5, KAPPA_MAX 6.5, READY_FIRST 1, TMAX_S 1.0, TTFT_TARGET 4.0, EDF_FACTOR 7,
SPRINT_GUARD 1; KAPPA_EMERG off), smoke client `--docs 4 --doc-tokens 20000 --per-doc 6 --rate 1.0` (as EXP-068).
Run dir `results/dev-rtx5080/exp069-v131-graph` (`provenance.json`: git_dirty true, the dev config was not committed
yet; config hash in the server log: 1f43b5b9da631519).

| check | result |
|---|---|
| start (JIT prewarm pass + real start, `run_bench.sh` container) | ready after 171 s; CUDA graphs captured (7 piecewise + 5 full, 0.16 GiB) |
| requested features (`feature_check.py`) | ALL_ACTIVE, 24 of 24 (the 16 of EXP-068 + the 8 S7 parameters as the controller echoes them; EMB-SO `stream-ordered embedding gather active`) |
| controller line | `kappa=3.5, kappa_max=6.5, kappa_emerg=0.0, ttft_target=4.0, t_max=1.0, sprint_guard=True, ref_step_ratio=0.85, ready_first=True, edf_factor=7.0` |
| requests / errors | 25 / 0; 28 responses, all 200; 0 tracebacks and 0 ERROR lines in the server log |
| repeated prompts identical | yes |
| GPU peak (NVML) | device 14.99 GiB (dev cap 15.4), own 13.95 GiB |
| host MemAvailable minimum | 25.3 GB |

Functional only: UVA weight offload makes every latency meaningless (max TTFT 522 s, TPOT 190-221 ms), 32K context,
short prompts, no accuracy gate, no A100. What it adds: the S7 code paths (reference-relative pacing, ready-first,
step cap, sprint guard) run end to end inside the candidate image with graph replay and EMB-SO, without an error.
What it does NOT show: any SLO attainment, QPS or memory number of v1.3.1 on an A100. Those remain NOT MEASURED
(tier 1 queue `q24_slo_recovery.sh`, approved, no pod could be created: 400 no stock / 402 balance).

### EXP-070 — the v1.3.2 candidate (S8 margin parity) in CUDA-graph mode (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 19:13-19:46 KST)
Two runs of the smoke client `--docs 4 --doc-tokens 20000 --per-doc 6 --rate 1.0` (as EXP-068 / 069), images
**without a source mount**, configs mounted read-only from `configs/`:

| | a: `hermes:v1.3.2-rc1` (sha256:d4da7f59..., 60360ce), `dev_v132_fullwarm` settings (full JIT prewarm) | b: `hermes:v1.3.2-rc2` (sha256:4b648584..., 1f5a8cd), `dev_v132_graph` (= the candidate: profile prewarm as v1.3.0) |
|---|---|---|
| run dir | `results/dev-rtx5080/exp070a-v132rc1-fullwarm` | `results/dev-rtx5080/exp070-v132-graph` |
| start | ready after 292 s (profile pass 68 s, serve pass 135 s, real start) | ready after 167 s |
| requests / errors / repeats identical | 25 / 0 / yes | 25 / 0 / yes |
| requested features (`feature_check.py`) | 25 of 26: the serve prewarm was INCOMPLETE (its 40,000-word prompt got HTTP 400 at the dev config's 32K context; fixed in a3bca88: the prompt follows `max_model_len`) | ALL_ACTIVE, 25 of 25 (`kappa=3.0, kappa_max=6.0, kappa_parity=True, ref_step_ratio=0.85, ready_first=True, t_max=1.0, sprint_guard=True`) |
| kernels first used while serving | 4 names in the real start | 4 names; on-disk JIT cache 74 entries at readiness, 80 at the end (6 real compilations while serving, as in every v1.3.0 start) |
| GPU peak (NVML) / host MemAvailable minimum | - / 27 GB | device 14.94 GiB (own 13.76) / 26 GB |

Findings (functional): (1) S8 runs end to end in the image with graph replay and EMB-SO. (2) vLLM's
"JIT compilation during inference" warning fires on the first use of a kernel in the serving process, also when
Triton loads it from the on-disk cache: A100 warm starts of 2026-12-09/10 print the same three warnings as cold
starts (first long chunks 0.96 s warm / 1.90 s cold instead of ~0.56 s; one mixed step 0.12 s warm / 0.34 s cold
instead of ~0.015 s). `feature_check.py` therefore records the warning and judges the full prewarm by the growth of
the on-disk cache (`jit_cache.json`, written by `run_bench.sh`). (3) The full prewarm costs one more server start
(+121-125 s on this host) for a one-off stall of 0.1-1.3 s inside long requests: **the candidate keeps v1.3.0's
start-up path** (the one that started on the official evaluator); the full prewarm stays an arm
(`exp_v132_fullwarm`). No latency, QPS, memory or SLO conclusion follows from these runs (UVA offload, 32K
context); v1.3.2 on an A100 is NOT MEASURED.

### EXP-071 — S9 late binding (`HERMES_SLO_DEFER_S=0.1`) in CUDA-graph mode (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 19:46-19:58 KST)
`hermes:v1.3.2-rc3` (sha256:6fdd4268..., built from a8a91eb), `configs/experiments/dev/dev_v132_defer.yaml`
(= the candidate + late binding), image without a source mount, same smoke client as EXP-070
(`--docs 4 --doc-tokens 20000 --per-doc 6 --rate 1.0`). Run dir `results/dev-rtx5080/exp071-v132-defer`.

| | EXP-070b (candidate, no late binding) | EXP-071 (late binding 0.1 s) |
|---|---|---|
| requests / errors / repeats identical | 25 / 0 / yes | 25 / 0 / yes |
| requested features active | 25 of 25 | 26 of 26 (`defer=0.1` echoed by the controller) |
| ready after | 167 s | 167 s |
| controller counters | - | `defer_steps` 1,496 of 3,000 scheduler calls, no `defer_errors`, no `defer_nonempty` |
| max TTFT / max TPOT of the smoke (dev, offload: no meaning for an A100) | 537.5 s / 208 ms | 533.7 s / 211 ms |
| GPU peak (NVML device / own) | 14.94 / 13.76 GiB | 14.97 / 13.76 GiB |

What it shows: the zero-token plan path works end to end in the image (engine blocks on the step in flight, plans
again, no error, outputs of the repeated request identical). On this GPU every step is longer than 0.1 s (decode
step 0.16 s with UVA offload), so every second scheduler call was deferred: the pipeline ran at depth 1 for the whole
run and the run was not slower (the smoke's last first-token 533.7 s vs 537.5 s; one run each, no conclusion on
speed). On an A100 only steps above 0.1 s (prefill chunks) are deferred; the cost there (the next step's
main-thread work no longer overlaps the step in flight) is NOT MEASURED: arm `exp_v132_defer` of the pod queue.

### EXP-072 — the candidate with the requests round-robin over the documents (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 19:58-20:11 KST)
`hermes:v1.3.2-rc3` (sha256:6fdd4268...), `configs/experiments/dev/dev_v132_graph.yaml` (= the candidate; late binding
off although the image has the code), smoke client `--docs 4 --doc-tokens 20000 --per-doc 6 --rate 1.0 --order
interleave` (new option of `scripts/dev/graph_smoke.py`: request k of every document before request k+1 of any).
Run dir `results/dev-rtx5080/exp072-v132-interleave`.

Result: 25 / 25 requests, 0 errors, the repeated request identical, 25 of 25 requested features active, ready after
179 s, GPU peak 15.09 GiB device (own 13.83), host MemAvailable minimum 26 GB. Controller counters: `edf_reorders`
999, `ready_first_steps` 2, `sprint_steps` 48.

What it does NOT show: the returning-document path. The dev KV pool holds 147,456 tokens and the four documents are
80K, so nothing was evicted: the host tier received 1.51 GB (`GPU_to_CPU`) and gave back 0 bytes (`CPU_to_GPU`).
EXP-073 uses more document tokens than the pool holds and arrivals slow enough for a document to be evicted before
its next request arrives.

### EXP-073 — the candidate image with documents that come back later (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 20:14-20:40 KST)
`hermes:v1.3.2-rc4` (sha256:0d2fcb8b..., built from 5fd1ff7; the image bakes the candidate), config override
`configs/experiments/dev/dev_prod_graph_hostkv4.yaml` (the production config + dev offload, 32K context, host tier
4 GiB), smoke client `--docs 6 --doc-tokens 28000 --per-doc 2 --rate 0.012 --order interleave`. Run dir
`results/dev-rtx5080/exp073-v132-revisit` (provenance `mode: docker`, `config_override` recorded).

Result: 13 / 13 requests, 0 errors, the repeated request identical, 25 of 25 requested features active, ready after
165 s, GPU peak 15.39 GiB device (own 13.79), host MemAvailable minimum 26 GB, 0 preemptions.

**It still does NOT show the returning-document path, and the reason is my reading of the pool size.** The log line
`GPU KV cache size: 149,913 tokens` is not the limit: vLLM's extensible KV cache grew to 183 blocks of 1,088 tokens
(199,104 tokens, `Extended KV cache to 183 blocks`), and six 28,000-token documents need 156. Every follow-up was a
device cache hit (`prompt_tokens_cached_by_source{device}` 190,400 = 7 x 27,200; follow-up TTFT 3.7-7.4 s, one 21.5 s
behind the prefill of the last document). Host tier: 3.02 GB written (`GPU_to_CPU`), 0 bytes read back
(`CPU_to_GPU`), `external_prefix_cache_hits` 0 of 173,871 queried tokens: a copy of every document was stored, none
was needed. What is known about the restore path from the A100: it worked in the v1.2.2 runs of 2026-12-09 / 10
(`w03-v122-l1`: 3.05 GB read back, 177,344 tokens of host hits); in every v1.3.0-family A100 run the counter is 0
because the book-major workloads never evicted a document that was still needed. The scheduler policies of v1.3.x
with a document restored from the host tier: NOT EXERCISED anywhere so far. EXP-074 sizes the test by blocks
(8 x 26 blocks > 183).

### EXP-074 — second attempt at the returning-document path (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 21:18-21:40 KST)
`hermes:v1.3.2-rc5` (sha256:472398cf..., built from b0e35d5: S10 + S11 baked), config override
`configs/experiments/dev/dev_prod_graph_hostkv4.yaml`, smoke client `--docs 8 --doc-tokens 28000 --per-doc 2 --rate
0.02 --order interleave`. Run dir `results/dev-rtx5080/exp074-v132-restore`.

Result: 13 / 13 requests, 0 errors, 28 of 28 requested features active (S10 / S11 options echoed), ready after 175 s,
host MemAvailable minimum 25 GB, 0 preemptions, `edf_reorders` 306, kappa 3.09 at the end, decode reference 163.7 ms
against a fit of 167.9 ms (S10).

**It again does NOT show the returning-document path: my second sizing mistake.** The smoke client has six books
(`--docs 8` is cut to 6), so the run was EXP-073 again: 6 x 28,000 tokens = 156 blocks < the 183-block pool; every
follow-up was a device cache hit (`prompt_tokens_cached_by_source{device}` 190,400, `{host}` 0, `CPU_to_GPU` 0 bytes,
3.02 GB written to the host tier). With `max_model_len` 32,768 in the dev config six documents cannot exceed the pool
at all; the test needs a larger dev context (6 x 40,000 tokens) and ~20 min of the dev GPU. Not repeated on the dev
GPU: the time went to the speculative-decoding experiments (EXP-075), and the path is block 3 (`ilv-cand`) of the
A100 queue. The scheduler policies of v1.3.x with a document restored from the host tier: still NOT EXERCISED.

### EXP-075 — native MTP speculative decoding (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 21:40-22:35 KST)
Question (official Q&A of 2026-12-10, item 4: the model's own MTP head and prompt-derived candidates verified by the
model are allowed): does vLLM's `speculative_config {method: mtp}` run on Qwen3.5-9B, how many target forwards does
it save, what does it cost, and does it run with the HERMES kernels and controller. Client for every run:
`scripts/dev/graph_smoke.py --docs 3 --doc-tokens 12000 --per-doc 2 --rate 0.05` (per document one 400-token
summary and one 48-token answer, plus one repeat; temperature 0). The dev GPU needs weight offload, so **no time on
this page is an A100 time**; counters, pool sizes and output identity carry over, speeds do not.

| run (dir under `results/dev-rtx5080/`) | engine | requests / errors | TPOT per request | speculator counters | KV pool |
|---|---|---|---|---|---|
| `exp075-ref-nospec` | stock vLLM 0.34, BF16 / BF16, eager, no speculator | 7 / 0 | 213-226 ms | - | 340 blocks, 168,804 tokens (5.98 GiB) |
| `exp075-ref-spec-mtp` | the same + MTP k=2 | 7 / 0 | 89-112 ms | 623 drafts, 1,246 draft tokens, 770 accepted (position 0: 452 = 72.6%, position 1: 318 = 51.0%) | 262 blocks, 119,239 tokens (5.19 GiB) |
| `exp075-spec-mtp` | HERMES kernels + controller, CUDA-graph mode, source of 47bdf79 mounted over `hermes:v1.3.2-rc6`, MTP k=2 | 7 / 0 | summaries 115-118 ms; 48-token answers 1.12-1.16 s (paced at the ceiling while the next document prefilled: dev step 208 ms x 6 x 0.9) | 704 drafts, **706** draft tokens, 501 accepted (position 0: 501 = 71.2%, **position 1: 0**) | **97 blocks**, 69,097 tokens (1.85 GiB); the same config without MTP (EXP-074): 168 blocks, 137,625 tokens (2.84 GiB) |

What the runs show:

1. **Forwards saved (stock engine):** 1,393 generated tokens in 623 target forwards = **2.24 tokens per forward
   (-55% decode forwards)** on 12K-token passages; TPOT 0.42-0.52 of the run without the speculator on this GPU.
   The 1,200-token summaries of 70-208K-token books on an A100: NOT MEASURED.
2. **Outputs:** the four 48-token answers are identical in all three runs (and to the repeat); the three 400-token
   summaries differ between the stock runs with and without the speculator (`output_sha1`). Verification is greedy
   and by the model itself, but a verified step is a batched forward over 1 + k positions: other numerics, and a
   near-tie flips somewhere in 400 tokens. Not "exact": accuracy-gated like every numerics change.
3. **First start failed** (`setStorage ... storage of size 0` in `mtp.py embed_input_ids`): the draft shares the
   target's `embed_tokens`, whose GPU storage `embed_on_cpu=copy` has released. Fixed in the plugin (47bdf79): the
   draft's rows come from the same pinned host table (EMB-SO gatherer of its own; synchronous fallback), and the
   draft's CUDA graphs are off (a host gather cannot be captured).
4. **The controller cut the second draft token** (HERMES run: 706 draft tokens for 704 drafts): it budgets one token
   per decode row, vLLM's scheduler needs 1 + k and trims the drafts when the budget is short. Fixed in 552e1bd
   (`dec_budget`: 1 + `num_spec_tokens` per decode row at every budget site); rerun below.
5. **LL-DCE** switches itself off under speculation (`lldce: DISABLED (speculative decoding configured)`). The run
   was filed ALL_ACTIVE (33 / 33) because the install line is printed before the model exists: a hole in
   `feature_check.py`, closed in 9c55442 (the same directory is now MISMATCH 32 / 33; the MTP configs request LL-DCE
   off).
6. **Capacity is the price.** Per layer group the MTP block adds one attention layer (9 instead of 8: every KV page
   grows by 1/8), vLLM pads the 24 GDN state layers to 27 ("Add 3 padding layers"), every running request holds
   3 x k more state blocks (dev: 46 blocks for a 32,768-token request instead of 40), the weights take 0.45 GiB
   (model load 9.02 -> 9.47 GiB) and activations / graphs ~0.2 GiB. On the dev GPU the pool falls from 168 to 97
   blocks (-42%; the dev pool is small, so the fixed 0.65 GiB weighs more than it will on the A100).
   **MODEL for the A100 under the 24 GiB plan:** (4.62 - ~0.76 GiB) / 1.125 = ~203 blocks instead of 274. One
   262,144-token request needs 241 + 12 = 253 blocks and vLLM refuses to start when the pool cannot hold one request
   of `max_model_len`. So MTP under the cap means a context limit below the model's (a longer request = HTTP 400 =
   an error of the evaluation) or ~0.85 GiB found elsewhere. The largest request of the public sample (208.2K +
   1,200 tokens) needs 193 + 12 = 205 blocks.

Consequence: MTP is an A100 **arm**, not the candidate (`configs/experiments/a100/exp_v132_mtp2.yaml`: context
limit 212,992, margin 1.3 GiB, LL-DCE off, TPOT target on the reference line itself; `q26` block 6 starts with a
start-only capacity probe and runs the arm only if the pool it really gets holds the largest sample request).

**EXP-075, runs 4-6 (22:13-22:36 KST; the image `hermes:v1.3.2-rc8` itself, same client):**

| run | config | requests / errors | answer lengths | TPOT | speculator counters | KV pool |
|---|---|---|---|---|---|---|
| `exp075-rc8-mtp2` | rc8 as built (552e1bd: full 1 + k step budget), MTP k=2 | 7 / 0 | **4, 2, 29, 2, 27, 2, 2 tokens, all finish reason `stop`** | - | 43 drafts, 86 draft tokens, 27 accepted | 107 blocks |
| `exp075-rc8-nospec` | rc8, no speculator | 7 / 0 | 400 / 48 (all `length`) | summaries 169-172 ms, 48-token answers 197-200 ms | - | 176 blocks, 2.97 GiB |
| `exp075-fix-mtp2` | rc8 + source of 9a9bcde mounted (speculative rows -> stock kernel), MTP k=2 | 7 / 0 | 400 / 48 (all `length`) | summaries 92-104 ms, 48-token answers 80-88 ms | 614 drafts, 1,228 draft tokens, 775 accepted (position 0: 455 = 74.1%, position 1: 320 = 52.1%) = **2.27 tokens per target forward** | 113 blocks, 2.14 GiB (-36%) |

7. **Run 4 was wrong and the smoke gate did not see it** ("0 errors, repeat identical"): with both draft tokens
   scheduled, a decode row has 3 query tokens; a batch of such rows is a uniform-decode batch that replays a FULL CUDA
   graph, and it went through the SEG-FA2 split path, whose python-side lengths are those of the capture (and are
   upper bounds for speculative rows: vLLM's own note on `seq_lens_cpu_upper_bound`). Run 3 looked right only because
   the budget bug had trimmed the rows to 2 tokens (non-uniform, eager attention). Fix (9a9bcde): steps made only of
   rows with <= 1 + k query tokens take the stock kernel; in mixed steps those rows are the leading decode-like rows
   (reorder threshold 1 + k) and take the stock kernel on their sub-batch. Without a speculator every condition is
   the one it was. `hermes:v1.3.2-rc8` does not contain the fix: no speculative run may use it. The smoke client now
   reports finish reasons and `ended_before_half_max_tokens`.
8. **With the fix (run 6):** every answer runs to its limit; the three 48-token answers equal the stock engine's
   (run 5 without the speculator differs from stock on one of them: int8-KV numerics, the known near-tie class); the
   summaries differ from every other run. Dev TPOT 0.55-0.61 of run 5 for summaries (functional only: the dev GPU
   streams weights from host memory, so a saved forward saves more here than on an A100).
9. Still open for MTP as a candidate: (a) the A100 pool under the 24 GiB plan (probe `cap-mtp2` in `q26`),
   (b) speculative rows use the stock attention kernel, not the split-KV decode kernel (A100 step time NOT MEASURED),
   (c) accuracy against the BF16 reference on the official sample, (d) a context limit below 262,144.

### EXP-076 — returning documents larger than the device pool, open loop (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 22:36-23:02 KST)
Image `hermes:v1.3.2-rc8` (its own files), `configs/experiments/dev/dev_prod_graph_restore.yaml` (context limit
49,152, host KV tier 8 GiB), smoke client `--docs 6 --doc-tokens 40000 --per-doc 2 --rate 0.02 --order interleave`.
Run dir `results/dev-rtx5080/exp076-rc8-restore`. Question: does a request whose document has left the device pool
(179 blocks = 160K tokens; 6 documents = 222 blocks) get its prefix back from the host tier?

| | |
|---|---|
| requests / errors / repeat identical | 13 / 0 / yes; 33 / 33 requested features active |
| prompt tokens / served from the device cache / from the host tier | 520,271 / 274,176 (= the 7 follow-ups x 39,168) / **0** |
| host tier traffic | GPU -> host 4.22 GB in 200 stores (0.80 s); **host -> GPU 0 bytes** |
| TTFT of the follow-ups (dev, offload: no A100 meaning) | documents 0-2: 10-13 s; documents 3-5: 138-538 s |

**The run did not exercise the restore path, so it answers nothing about it.** At one request per 50 s the dev GPU
(prefill of 40K tokens ~100-160 s with UVA offload) was behind from the second request on: the follow-ups of
documents 0-2 arrived while those documents were still in the pool, and those of documents 3-5 arrived before
their own document had been prefilled (they waited for the sibling). No request ever met an evicted document.
Consequence: `scripts/dev/graph_smoke.py --sequential` (closed loop, one request at a time), EXP-078.
What is on record for the restore path on an A100 (MEASURED 2026-12-10, A100 80GB PCIe, v1.2.2 arms of the night):
`w03-v122-l1` 177,344 tokens from the host tier (3.05 GB in 0.145 s) and `w03-v122-next-1` 117,504 tokens (2.01 GB
in 0.102 s), i.e. ~20 GB/s; every v1.3.0 / v1.3.2 run since has 0 host-sourced tokens because none needed any (the
sample's order never returns to a book; the burst keeps every family on the device). The returning-books order on
an A100 is NOT MEASURED for any build.

### EXP-078 — returning documents, closed loop: host-tier restore under the v1.3.2 controller (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 23:14-23:31 KST)
Image `hermes:v1.3.2-rc8` (its own files, sha256:261a738a…), `configs/experiments/dev/dev_prod_graph_restore.yaml`
(context limit 49,152; host KV tier 6 GiB after the launcher's host-memory rule), smoke client `--docs 6 --doc-tokens
40000 --per-doc 2 --sequential --order interleave --first-max-tokens 64 --short-max-tokens 16`: one request at a
time, first all six documents, then one follow-up per document, then the first follow-up again. Device pool of this
start: "GPU KV cache size: 163,542 tokens" (server log), six documents = 235K tokens, so every follow-up meets a
document that later ones pushed out. Run dir `results/dev-rtx5080/exp078-rc8-restore-seq`.

| | |
|---|---|
| requests / errors / repeat identical | 13 / 0 / yes; 33 / 33 requested features active |
| prompt tokens / served from the device cache / from the host tier | 520,271 / 0 / **274,176** (= the 7 follow-ups x 39,168) |
| host tier traffic | GPU -> host 4.22 GB (0.83 s); **host -> GPU 4.92 GB in 0.095 s** (7 loads of 703 MB) |
| TTFT, first request of a document (dev, UVA offload: no A100 meaning) | 99.0 s (document 0), 156.4-157.8 s (documents 1-5) |
| TTFT, follow-up of an evicted document | 4.14-4.19 s (all 7) |

**What it shows:** in the candidate image, with the S7-S12 controller and the admission patches active, a request
whose document has left the device pool gets the whole prefix back from the host tier and prefills only its own
tail (4.15 s = the ~1,100 new tokens at this GPU's ~3.9 ms per token; the copy itself is 13 ms). Nothing was
recomputed. This is the mechanism the returning-books order needs; EXP-076 had not reached it.
**What it does not show:** (1) that a restored prefix gives the same answer as one that stayed on the device: the
repeat compares two restored answers. Documents 1 and 4 return the same output hash for the 16-token answer to the
same question (their 48-token answers in EXP-076 differ), which is either the same opening sentence or a wrong
prefix; the block hashes key the tier by content, and the control run EXP-079 (same prompts, follow-up directly
after the first request = device hit, then the repeat after eviction = restore) decides it. (2) Any timing on an
A100: the returning-books order on an A100 stays NOT MEASURED (session 2, `ilv-cand`).

### S13 — slack of the overload order and step cap, closed-loop simulator (CPU, **MODEL**, 2026-12-11 00:30-00:50 KST)

Not a measurement: the real controller code against simulated A100 80GB PCIe step costs, 10 seeds per cell (600
requests), reference line as measured on 12-10. Files: `results/sim/ctrl_sim/s13_slack_stepcap.txt` (17 scenarios x 6
policies; `v132` there = slack 0.05), `s13_slack_fine.txt` (slack 0-0.05).

| requests within the SLO, of 600 | rc8 (slack 0, cap 1.0 s) | slack 0, cap 1.5 s | **slack 0.03, cap 1.5 s (rc11)** | slack 0.05, cap 1.5 s (rc10) |
|---|---:|---:|---:|---:|
| burst of the 60 sample requests (T2) | 588 | 588 | **600** | 600 |
| same, if the reference were 10% / 20% faster | 540 / 447 | 540 / 442 | 540 / 442 | 540 / 442 |
| returning books 0.1 / 0.2 req/s | 598 / 597 | 600 / 600 | **600 / 600** | 600 / 600 |
| no reuse, 0.04 / 0.05 / 0.07 req/s | 598 / 592 / 562 | 598 / 593 / 562 | 598 / 594 / 564 | 598 / 594 / 563 |
| no reuse 0.07, if the reference were 10% faster | 545 | 546 | 534 | 520 |

- **Slack.** S11 moves a waiting document back when the prediction puts it past its bound. With a hard boundary one
  document (6 requests) of the burst is moved back in 2 of 10 seeds and ends at 15-16x TTFT. 0.02 is the smallest
  tested value with 600 / 600; 0.03 was taken. Its price is the last row.
- **Step cap.** 1.0 s costs 2-3 requests and more preemptions on returning books in the model. The mechanism is not
  understood; `ilv-cand` of session 2 is the first A100 run of that order.
- **The burst has no TTFT margin in any variant:** worst TTFT 9.9x of the 10x limit, and 60 of 600 requests fall out
  if the reference is 10% faster. The internal target (worst ratio <= 7x) is NOT met under saturation.

### EXP-077 — speculative decoding with the HERMES kernels, seven arms (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-10 23:35 - 12-11 00:59 KST)

Official request format, 3 documents x 20K tokens, 19 requests per arm, CUDA-graph mode, UVA weight offload (TPOT
below has no A100 meaning). Arms 1-3 = image `hermes:v1.3.2-rc9`; the `pd` / `mq` arms = the same image with the working
tree's source mounted (the code of e3c3e00). Run dirs `results/dev-rtx5080/exp077-*`.

| arm | speculative rows run on | acceptance | tokens per verification step | KV pool, blocks (GiB) | TPOT, dev ms | mean summary score |
|---|---|---:|---:|---:|---:|---:|
| nospec | - | - | 1 | 183 (3.09) | 161-202 | 0.2232 |
| ngram4 (prompt lookup, k=4) | stock kernel, LL-DCE off | 9.6% | 1.384 | 153 (2.59) | 185-220 | 0.2296 |
| ngram4pd | pseudo-rows, LL-DCE kept | 8.9% | 1.356 | 159 (2.69) | 171-197 | 0.2307 |
| ngram3mq (k=3) | multi-query kernel, LL-DCE kept | 12.3% | 1.368 | 161 (2.72) | 204-207 | 0.2305 |
| mtp2 (native MTP, k=2) | stock kernel | 64.2% | 2.284 | 113 (2.14) | 104-111 | 0.2242 |
| mtp2pd | pseudo-rows | 65.7% | 2.315 | 117 (2.23) | 107-116 | 0.2305 |
| mtp2mq | multi-query kernel | 65.7% | 2.314 | 116 (2.21) | 104-111 | 0.2299 |

Every arm: 19 / 19 requests, 0 errors, repeated request identical, no early endings. Fill-in and next-sentence scores
are equal in all arms (0.9583, 1.0). 16 of 19 outputs equal the non-speculative ones; the 3 summaries differ in every
arm: speculation is accuracy-gated, not exact (3 summaries say nothing about which text is better).

- **MTP saves ~56% of the target forwards; prompt lookup ~27%** and was not faster on this GPU. Whether either pays on
  an A100 is NOT MEASURED. The new kernels are correct (23 GPU tests) but show no dev-GPU gain over the stock path.
- **Memory** (vLLM v0.34.0 source + pools above): a speculator adds 3 x k state blocks per running request and its own
  weights / buffers. A100, session 1: 274 blocks, 247 per 262,144-token request (the "267 / 253" noted earlier was wrong).
  MODEL from the dev deltas: MTP k=2 ~198 blocks against 253 needed (cannot start at full context), prompt lookup ~250
  against 256 for k=3 (does not fit either, within the error of the estimate).
- **Decision:** no speculation in the 12-11 release; `mtp2mq` and `ngram3mq` are arms of session 2 after every
  release-deciding run.

### EXP-079 — control of EXP-078: restored prefix against device-served prefix (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-11 01:03-01:24 KST)

Image `hermes:v1.3.2-rc11` (sha256:724b3ee4...), same 6 documents x 40,000 tokens, prompts and limits as EXP-078, but the
follow-up comes directly after the document's first request (prefix still on the device); the last request repeats
the follow-up of document 0 after five other documents. Run dir `results/dev-rtx5080/exp079-rc11-restore-control`.

- 13 / 13 requests, 0 errors. Prefix tokens served: device 235,008 (6 x 39,168), host tier 39,168 (the repeat).
- **Same run:** the restored repeat equals the device-served answer. **Across runs:** all 6 device-served follow-ups
  have the output hash of the restored follow-ups of EXP-078, and the 6 first answers are equal too.
- Documents 1 and 4 also share their 16-token answer when served from the device, so the equal hashes in EXP-078 were
  not a wrong prefix.
- Limits: follow-up answers are 16 tokens long; greedy text, not logits, was compared.

### EXP-081 — multi-query decode kernel: latency, DRAM reads, L2 (dev GPU RTX 5080, one attention layer, 2026-12-11 02:41-02:45 KST)

`benchmarks/micro/pth_decode_mq_bench.py`, int8 per-token-head KV, rows of 3 query tokens (1 + k, k = 2), every row with its
own KV pages (no prefix shared between rows: the kernel shares a KV tile between the tokens of ONE request). Counters:
Nsight Compute 2026.1 in a container with the profiling capability; the host's driver setting is unchanged. Files
`results/dev-rtx5080/exp081-mq-kernel/` (`latency.json`, `ncu.csv`, `ncu.md`). **Not an A100 measurement.**

| rows x context | stock, ms | pseudo-rows, ms | **multi-query, ms** | one token per row, ms | DRAM read stock / pseudo / mq / one, MB | L2 read stock / pseudo / mq / one, MB |
|---|---:|---:|---:|---:|---|---|
| 1 x 200K | 1.602 | 1.009 | **0.560** | 0.524 | 417 / 419 / 429 / 420 | 419 / 1453 / 505 / 487 |
| 1 x 120K | 0.982 | 0.627 | **0.361** | 0.350 | 251 / 257 / 263 / 254 | 253 / 878 / 315 / 296 |
| 1 x 70K | 0.590 | 0.385 | **0.220** | 0.213 | 147 / 149 / 158 / 150 | 148 / 512 / 196 / 176 |
| 100K + 70K | 1.203 | 0.881 | **0.464** | 0.472 | 356 / 357 / 367 / 358 | 362 / 1237 / 423 / 412 |
| 4 x 40K | 3.589 | 0.826 | **0.456** | 0.428 | 333 / 336 / 346 / 337 | 338 / 1165 / 399 / 388 |

- Three query tokens cost 0.98-1.07x of one. Against the stock kernel 2.6-2.9x faster (7.9x with 4 rows), against
  pseudo-rows 1.7-1.9x.
- **DRAM reads are not lower:** every path reads the KV once from DRAM. Pseudo-rows get their second and third read from
  L2 (hit rate 71%); what the multi-query kernel removes is that L2 traffic (-65%) and the repeated decompression.
- Attention is 8 of 32 layers: end-to-end effect = w03s-mtp2mq against w03s-mtp2 (A100). The kernel runs only under
  speculation: **it is off in hermes:v1.3.2-rc11.**

### Pod session 2 — final image rc11, v1.3.0 control, native MTP at full context (RunPod A100 80GB PCIe, 2026-12-11 01:09:57-03:46 KST)

Pod o2swrwozdxq6jc, secure cloud, 2.09 $/h, EPYC 7763; about 157 min (~5.5 $); results pulled, 0 pods on the account (API, 03:46 and
03:52 KST). Image `hermes:v1.3.2-rc11` (sha256:724b3ee4..., commit 70aff86). Reference `ref-cold`: BF16, uncapped, every request
alone and cold, same pod. Run dir `results/a100pod/20261211-s2`. The plan in the manifest covers the first part; queues q34-q39
and the repeat of `mmpp-cand` were added by the operator during the session. **Not the evaluator's 40GB card.**

| Build | Workload | Raw = valid QPS | Joint SLO | Worst TTFT | Worst TPOT | Accuracy mean / min | Peak GiB |
|---|---|---:|---|---:|---:|---|---:|
| rc11 | official sample, cold start | 0.1082 | 60/60 | 3.08x | 7.75x | 0.9995 / 0.8681 | 22.746 |
| rc11 | official sample | 0.1082 | 60/60 | 3.23x | 7.25x | 1.0013 / 0.918 | 22.767 |
| rc11 | official sample | 0.1082 | 60/60 | 3.30x | 6.75x | 1.0052 / 0.9552 | 22.769 |
| rc11 | returning books, 0.1 req/s | 0.0971 | 60/60 | 8.00x | 2.96x | 1.0027 / 0.9203 | 22.785 |
| rc11 | compound bursts (Poisson with bursts of 6), mean 0.2 req/s | 0.1679 | 60/60 | 2.54x | 5.00x | 1.0052 / 0.9995 | 22.766 |
| rc11 | burst of 60 | 0.2537 | 60/60 | 8.32x | 7.75x | 1.0006 / 0.9407 | 22.746 |
| v1.3.0 | burst of 60 | 0.2404 | 60/60 | 8.71x | 5.75x | 1.0017 / 0.8145 | 22.875 |
| rc11 | 22 books without reuse | 0.0504 | 22/22 | 7.76x | 6.00x | 0.9949 / 0.8239 | 22.863 |
| v1.3.0 | 22 books without reuse | 0.0505 | 22/22 | 7.65x | 9.83x | 1.0082 / 0.8796 | 22.89 |
| rc11 + MTP (`exp_v133_mtp2full16`) | burst of 60 | 0.2577, **valid 0** | 57/60 | 8.45x | 386.9x | 1.0031 / 0.9919 | 23.77 |

- 0 errors in every completed run. `exp_v133_mtp2full` and `exp_v132_mtp2mq` did not start (one / a few KV blocks short).
- **rc11 is not faster than v1.3.0:** the raw difference of 5.5% is the output length (9,222 against 10,610 tokens). At equal length
  (MODEL) 0.252 against 0.251.
- The overload without reuse does not reproduce the official failure: v1.3.0 passes 22/22. Cause still NOT DETERMINED.
- Non-root start (uid 12345, third attempt): ready after 100 s. The first two attempts failed on the pod's set-up.
- Returning books: host KV tier served 4.652M of 7.190M prompt tokens (79% of the queries left after the device cache), 79.5 GB
  restored in 3.3 s, 21.2 GB stored in 2.0 s.
- **Native MTP, why +2-3% only:** decode-only steps 5,140 -> 2,746 (2.26 tokens per step; 63% of the drafts accepted), but
  prefill-carrying time 154.4 -> 169.4 s (attributed): the MTP layer runs over the whole prompt and LL-DCE is off. Two of the three TPOT
  violations are one 0.95 s stall, `reduce_segments` compiled while serving.
- **Kernels (one layer):** attention segment size 4K-32K = 165-178 TFLOP/s, 16K (today) 176: rejected. Multi-query decode, 3 tokens
  per row: 1.06-1.11x of one token, 4.3-5.5x faster than stock for 1-2 rows, 15.6x for 4 rows.

### EXP-080 — short answers on one clock (image `v1.3.2-diag1` = rc11 + stream trace, A100 80GB PCIe, session 2, `stream-cand` / `stream-ref`)

24 requests each. Token generation 13.8-16.1 ms (rc11) and 13.3-15.8 ms (reference); next to a running summary 16.0 against 19.0 ms.
vLLM primes the detokenizer with the whole prompt at the first token (30-99 ms, growing with the prompt), on both servers, so the
client receives most of a 5-6 token answer at once: client TPOT 0.22-0.36 ms for prompts >= 144K. Details
`docs/research/hx_1211/root_cause.md` section 4. No change of the stream path follows from this.

### EXP-083 / 084 — MTP controls on the dev GPU (RTX 5080, FUNCTIONAL ONLY, 2026-12-11)

- EXP-083 (`dev_spec_mtp_mq_trim16`): did not start, dev GPU memory held by another project's process. NOT MEASURED.
- EXP-084 (`dev_spec_mtp_mq`, control for MTP-W): 19 / 19 requests, 0 errors, repeats identical; 601 drafts, accepted 73% at the first and
  54% at the second position, 2.27 tokens per step.

### EXP-085 / 086 / 087 — MTP-W: the MTP head drafts from the end of the prompt (dev GPU RTX 5080, FUNCTIONAL ONLY, 2026-12-11 03:56-04:38 KST)

Observation (A100, session 2): native MTP halves the decode-only steps and loses 15 s of it in prefill. Workload: prompts of 70K-210K
tokens, answers of 4-1,200. Root cause: the one MTP layer attends from every prompt token to the whole prompt, and the target's
last layer must then be computed for every row. Solution: the draft layer sees a window that starts in the last 2,176 prompt
tokens and grows with the answer; its K/V live in a ring of 5 blocks per request (0.17 GiB for 16 requests, no pool memory);
draft logits over 98,304 ids + the special tokens; LL-DCE on again; speculative rows with fewer than k drafts use our decode
kernel; `kernel_warm` compiles every serving kernel before the server is ready. The target verifies every token.

Same 19 requests (3 documents x 20,000 tokens, summaries capped at 400 tokens), 0 errors, repeats identical in every run:

| run | build | accepted, 1st / 2nd draft | tokens per step | answers equal to EXP-084 | kernels compiled while serving | KV pool, tokens |
|---|---|---|---:|---|---:|---:|
| EXP-084 | MTP over the whole prompt | 73.2% / 53.9% | 2.27 | - | 2 | 81,207 |
| EXP-085 | MTP-W, source mounted | 72.3% / 48.9% | 2.21 | 19 / 19 | 2 (fixed afterwards) | 86,194 |
| EXP-086 | `hermes:v1.3.4-mtpw1` itself (sha256:a151a90f..., 64808e5) | 72.3% / 48.9% | 2.21 | 19 / 19 | **0** | 86,906 |
| EXP-087 | `hermes:v1.3.4-mtpw2` itself (sha256:9fbe7e57..., 44c30e3): draft layer only on the last 2,176 prompt tokens | 71.7% / 48.9% | 2.21 | **18 / 19** | **0** | 81,207 (less free GPU memory at start, 14.46 against 14.59 GiB) |

- The one different answer of EXP-087 (a 400-token summary, from its 153rd token: " portrayed" instead of " described") is a tie of
  the model: on the same image without speculation the three best tokens there are within 0.125 (one BF16 logit step), and
  two identical requests to that server rank them differently; its own greedy answer also leaves the older ones at this token
  (`results/dev-rtx5080/exp087-tie-probe/`). So "answers equal" is a check for gross errors here, not a proof of exactness;
  accuracy on the A100 workloads decides.
- Limits: 20K-token documents, not 200K; a 16 GB card with offloaded layers says nothing about speed. On an A100: **NOT MEASURED.**
- Effect on the A100 burst (MODEL): 0.26-0.285 req/s against 0.2537 measured for rc11. The simulator over-predicted whole-prompt MTP
  (0.263 against 0.2577 measured), so the upper end is not a promise. Decision rule of the measurement: `scripts/runpod/q40_mtpw.sh`.
- Decision: continue; release **blocked** by compliance row 4c (RULE_UNCERTAIN) and by the missing A100 run.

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

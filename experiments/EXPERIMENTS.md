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

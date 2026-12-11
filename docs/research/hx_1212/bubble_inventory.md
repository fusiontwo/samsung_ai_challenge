# Bubble inventory after the v1.3.5 result (2026-12-12)

Official: v1.3.5 = 0.045 req/s, evaluation complete, team best, rank 10; the team directly above has 0.0459. The
scenario is unpublished. Every number below is tagged A (A100 80GB PCIe pod, measured), D (dev RTX 5080, functional),
M (model / arithmetic). Nothing was measured on the 40GB evaluator card.

## 1. What the official number says (inference, not a measurement of the official run)

| Workload (ours, A) | Raw QPS | Comment |
|---|---:|---|
| Public sample (10 books x 6, Poisson 0.1/s, ~83% prompt reuse) | 0.1082 | arrival-bound (60 / 554 s) |
| T2 burst of the same 60 | 0.245-0.268 | capacity with reuse |
| T8: 22 requests, each its own 71-209K-token document, Poisson 0.1/s | 0.0499-0.052 (0.0531 from the first send) | capacity without reuse |
| Official, v1.3.5 | 0.045 | 42% of the sample's arrival bound |
| Official, v1.3.0 (failed, 57% within SLO) | 0.0383 | |

- 0.045 is far below anything a reuse-heavy run gives and sits at our no-reuse capacity scaled by ~0.85. The only
  modelled match of both official numbers is still H13 (forensics, section 3): documents that are mostly not reused,
  load near or above capacity, evaluator ~15% slower than our pod. So **the score is prefill capacity on long,
  unshared documents**; the public sample's arrival bound does not apply.
- A failed submission does not lower the banked best (the e-mail reports "팀 최고점수"). Each daily slot is a free
  attempt at a faster valid run.

## 2. Where the time goes without reuse (rc9 T8, `results/a100pod/20261211-rc9-holdout/release-no-reuse`, A)

22 requests, 2,756,743 prompt tokens, 7,072 output tokens, first send to last completion 414.2 s.

| Part | Seconds | Share | Source |
|---|---:|---:|---|
| Prefill-carrying steps | ~337 | 81% | 336.8 s on the same workload, rc11 trace (`20261211-s2/nr-cand`); rc9 release run has no step trace |
| KV-capacity wait (next document does not fit the 290,799-token pool while summaries decode) | ~40 | 10% | same trace (B03) |
| Decode-only steps | 23-25 | 6% | rc9 controller stats: 1,757 decode-only steps x 12.4-14.4 ms |
| End tail (last summary decodes alone) | 9.1 | 2% | rc9 client timestamps (405.1 -> 414.2 s) |

The stock uncapped baseline, each request alone and cold, needs 412.4 s of TTFT for the same 22 prompts (A): HERMES under
the 24 GiB cap does the no-reuse work at the baseline's sequential prefill speed and decodes 7K tokens on top. **A
team that only schedules well lands where we are; rank 1 needs prefill compute per token or less waiting on KV.**

Stock prefill time against prompt length (A, 40 cold single requests, 71K-227K tokens):
`TTFT = 7.99 s x (n / 100K) + 4.99 s x (n / 100K)^2`. The quadratic (full-attention) part is 38% of a 100K prompt
and 56% of a 200K prompt. Model: 32 layers = 24 Gated DeltaNet (linear) + 8 full attention (16 Q heads, 4 KV heads,
head_dim 256), hidden 4096, FFN 12288.

Inside the prefill-carrying GPU time (rc11 T2 trace, 1.238M unique tokens, ~152 s, A):

| Component | Seconds | Runs at | Floor at 312 TF/s (M) |
|---|---:|---|---:|
| Dense GEMM | 74.16 | 217-240 TF/s | 51.88 |
| Prefill attention (FA2, hd256) | 61.41 | 165-187 TF/s | 30.21 |
| GDN | 5.36 | 23% launch gaps at 7,616-token chunks | not counted |
| Norm / activation / merge / dequant / other | ~9.4 | | not counted |
| GPU idle | 1.24 | | |

The pod was power-capped (SM clock ~1.2 GHz): reachable peak ~280 TF/s, so ~16 s of the gap is not software.

## 3. Bubble list and what each is worth

| # | Bubble | Size (A unless tagged) | Exact remedy | State | Expected gain |
|---|---|---|---|---|---|
| 1 | Decode-only weight reads: every token of a long answer that cannot ride a prefill chunk costs a 15.86 GB weight pass (10.5 ms floor, 12.4-14.4 ms measured); the TPOT bound (10x of ~13.4 ms) forces ~9 of them per 1.1 s chunk | T2 85-96 s of 240; T8 23-25 s of 414 | more tokens per pass: the model's own MTP head (allowed, row 4), verified by the model; MTP-W keeps it inside the cap | MTP-W code is in the v1.3.5 source (off); A: T2 240.26 -> 210.99 s (-12%) on the rc11 base; **RULE_UNCERTAIN (row 4c): windowed draft + draft vocabulary 98,304**; not measured on the rc9 base | T2 -10-12%; T8 -3-6% (decode-only + tail + earlier KV release) |
| 2 | KV-capacity wait | T8 ~40 s; T2 52-58 s | (a) larger pool: own peak 22.764 GiB against 24; (b) #1 shortens the time a summary holds its KV | (a) M: +24 pages = -11 s on T2; needs an A100 peak check | T8 -3-6%, T2 -4% |
| 3 | Attention kernel below the GEMM rate | 61.4 s at 165-187 TF/s (T2); 38-56% of a long prompt | kernel work on SM80 (tile shape, GQA batching, restore + merge 2.0 s) | segment size 4K-32K tried: no gain; tile-local INT8 rejected | up to -15 s of 152 (-10% of prefill), uncertain, multi-day |
| 4 | GEMM below peak | 74.2 s at 217-240 TF/s | fused SwiGLU (D: gate_up 15.13 -> 13.91 ms, bit-identical), GEMM shapes | on `research/hx-prefill-kernels-1211`, no A100 number | -2-4% of prefill |
| 5 | Per-step fixed cost of a prefill step | ~20 ms + 0.25 ms per 1K context | already avoided by full-chunk banking; 15,232-token chunks need +1.3 GB | open | <=2.5% |
| 6 | GDN launch gaps, embedding gather, idle inside decode steps | 1-5 s each | FlashInfer GDN was faster in a micro-benchmark (1.44 vs 1.62 ms) | open | ~1-2% together |
| 7 | End tail | 9-20 s per run | #1 | open | 1-2% |
| 8 | Burst-settle hold releasing early | TTFT only (8.29x), not QPS | in-flight count from the API process | open (12-11 section 7.4) | validity margin |
| 9 | Short-answer TPOT lottery | validity only | none known that is exact and allowed | open | validity margin |

Not available: sparse / approximate prefill attention would remove most of the quadratic 38-56%, but it is not
permitted (compliance rows 13b, 23; the organizers did not answer the question about it), so it stays out of every
official candidate unless the organizers or the user say otherwise.

Already rejected with A100 numbers (do not redo): two-stream prefill + decode (-8.5%), final-row elimination + shared
KV (231.8 -> 244.8 s), native MTP over the whole prompt (prefill 154 -> 169 s), 4,096-token chunk cap (0.2385 vs
0.2510), BF16 KV (pool too small), cuBLASLt preference, tile-local INT8 attention, attention segment sizes.

## 4. Order of work

1. **Candidate A = v1.3.5 + MTP-W (k = 2)** on the rc9 base: needs the user's decision on row 4c, a rebuilt image, a
   dev functional run, then A100: T8, T2, public cold start, holdout with same-pod references (official thresholds,
   accuracy, memory, no runtime compile).
2. **Candidate B = A + larger KV pool** (margin 1.7 -> ~1.2 GiB): A100 peak must stay <= 23.5 GiB own.
3. **Fused SwiGLU** on top, if bit-identical on the A100 and faster there.
4. Attention kernel: micro-benchmark first (A100), only then serving.
Realistic total, if all hold on the A100: T2-like -20-25% makespan, T8-like -8-15%. Whether that is rank 1 is unknown:
the leaderboard shows no scores.

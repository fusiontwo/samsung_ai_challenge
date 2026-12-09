# EXP-062 — first-token logprob margin of the two borderline multiple-choice questions (dev GPU, diagnostic)

RTX 5080 16GB dev box, image `hermes:v1.3.0-pre` with `configs/experiments/dev/dev_diag_logprobs.yaml` (dev variant
of the production config: 3 of 4 layers offloaded, eager, `max_logprobs 20`). **Diagnostic only**: not a performance
number, not an A100 claim; requests sent one at a time by `benchmarks/analysis/logprob_margin.py` (own prompt,
temperature 0, 4 tokens, top-10 logprobs).

| request | prompt tokens | repeat | answer | top-2 first-token logprobs | margin |
|---|---:|---|---|---|---:|
| en_sum_next/1/0 (held-out, gold A) | 88,745 | 1st (prefix computed) | A | A -0.7099, D -0.7099 | **0.000** |
| | | 2nd (prefix from the cache) | **D** | D -0.5903, A -0.8403 | 0.250 |
| en_sum_next/1/1 (gold A) | 88,620 | 1st, 2nd | A, A | A -0.0521, C -3.3021 | 3.25 |
| en_sum_next/1/2 (gold B) | 88,661 | 1st, 2nd | B, B | B -0.1003, D -3.1003 | 3.00 |
| en_sum_next/134/1 (official set, gold D) | 71,291 | 1st | D | D -0.6703, A -0.7953 | **0.125** |
| en_sum_next/134/0 (official set, gold B) | 71,248 | 1st | B | B -0.0081, [B -5.7581 | 5.75 |

All margins are multiples of 0.125 = the spacing of BF16 values in [16, 32): the two questions that flip between runs
are ties within 0-2 BF16 steps of the final logit, the stable ones are 24-46 steps apart. The same server answered the
same prompt A and then D (second request served from the prefix cache).

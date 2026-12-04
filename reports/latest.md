# HERMES — latest report (2026-12-04)

**Headline: no A100 measurement exists, so no valid-QPS number is reported.** Everything below was measured on the
dev host (RTX 5080 16GB) with dev-only weight offload and eager mode. It shows that the mechanisms work and how they
compare relative to each other. Absolute throughput and latency are not comparable to the competition setting.

## What works (dev GPU)
- **Serving path**: OpenAI SSE API passes framing, exact max_tokens, determinism and EOS checks; prompts are used as
  given (no re-templating). EXP-001 had 0 errors over 6 official requests (book 5, 144K tokens).
- **Host embedding table**: −1.89 GiB of GPU weights (10.67 → 8.78 GiB measured on the dev config), and the KV pool
  gains the same amount. Bit-exact lookup.
- **Hybrid prefix caching**: follow-up requests reuse 143,616 of ~144.6K prompt tokens (KV + GDN checkpoint), cutting
  cached TTFT from 41 s to 0.8–0.9 s on the dev GPU.
- **S3 in-flight prefix deferral**: when prefill is shared between requests (per-step cap 2048), stock vLLM
  re-prefills whole books: 3.4× prefill work, cached fraction 0.41. With S3 the cached fraction is back to 0.825 and
  preemptions drop from 3 to 0. With stock settings S3 is a no-op (EXP-002). It has not yet shown a net TTFT/QPS win
  on the dev GPU, so it stays off by default (Fig. 2, `experiments/EXPERIMENTS.md`).

## What the measurements say about where time goes
- On the sample-like workload, 83% of prompt tokens are reusable and decode volume is small. Cost is dominated by cold
  prefills and by **head-of-line blocking**: cached short requests wait 7–38 s behind a cold prefill.
- A static prefill cap makes things worse (−34% req/s on one trace) because of duplicate prefill. The productive
  direction is a cache-aware split of the prefill budget, with S3 as the safety net (design S5).
- Output length at temperature 0 varies between runs (batch-dependent numerics, e.g. 842 vs 1200 summary tokens), so
  single-trace req/s comparisons are noisy. Scheduler A/Bs use prefill work and TTFT distributions, with ≥3 seeds
  before any QPS claim.

## New since the first report
- EXP-006: identical conditions give bit-identical outputs; ROUGE variance comes only from batch composition.
- EXP-007 (S5): short-request TTFT −30% on two seeds without extra prefill, but TPOT up to 9× single run. Not shipped.
  The TPOT of short requests decoding next to 8192-token prefill chunks is the main A100 risk, including for v1.0.1.
- v1.0.1: release-check PASS except the A100 gates; user-approved push 2026-12-05 00:00:30 KST.

## Open / blocked
| Item | State |
|---|---|
| FP8 KV accuracy vs BF16/BF16 | dev proxy on book 5: mean ratio 0.994, min 0.917 (EXP-004); summary run-to-run spread 0.07 > FP8 gap 0.031; release gate needs the A100 reference |
| B0–B5 baselines, release candidate gates, peak memory under the real 24GiB cap | BLOCKED: no A100 |
| SGLang baseline (B2) | image builds; functional start + API tests 5/5 on dev GPU (EXP-005); performance needs A100 |
| Figures | 3 of 8 |

## Needs the user
A100 access; organizer answers on MTP, UVA, the cap measurement and the host-memory limit; approval of any submission
tag (none requested yet).

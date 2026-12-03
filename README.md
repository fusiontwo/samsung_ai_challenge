# HERMES — Qwen3.5-9B serving for Samsung AI System Challenge 26/27

**H**ybrid-state **E**fficient **R**untime with **M**emory **E**lastic **S**cheduling: a vLLM-v0.34.0-based serving
system for Qwen3.5-9B (BF16 weights) on one A100 with a 24GiB GPU-memory cap. Goal: highest valid QPS
(zero errors, ROUGE-Lsum ≥95% of the BF16 baseline on average and ≥60% per request, TTFT/TPOT ≤10× single run).

> Current state: see `STATUS.md` (what is verified and on which GPU) and `NEXT_ACTIONS.md`.
> **No A100 measurements exist yet.** Everything measured so far ran on an RTX 5080 16GB dev GPU, with dev-only weight offload.

## What is different from stock vLLM
| Feature | Flag (config `hermes:`) | Why | State |
|---|---|---|---|
| Embedding table in pinned host memory, lookup on CPU + one explicit H2D copy | `embed_on_cpu: copy` | frees 1.9 GiB = +62K BF16 / +124K FP8 KV tokens under the cap; the lookup costs 3.6 ms per 8K-token prefill chunk | works (dev GPU) |
| In-flight prefix deferral with GDN junction checkpoint | `prefix_defer: true` | requests of the same 70K–210K-token document arrive while its first prefill is running; without deferral each one re-prefills the whole prefix | implemented, A/B in progress |
| 24GiB memory plan from free memory, compliance guard | always | evaluator exposes part of a 40GB A100; forbidden options are refused before start | works |
| FP8 KV cache (allowed by the rules) | `vllm_args.kv_cache_dtype` | 262,144-token context does not fit under 24GiB with BF16 KV | functional; accuracy gate pending |

## Layout
See `AGENTS.md` (layout, commands, rules for agents), `docs/` (rules, compliance matrix, model analysis, research,
troubleshooting), `configs/` (every run is a config), `benchmarks/` (official client wrapper, extended load generator,
validity gates), `figures/` (scripts + data + PDF/SVG).

## Quick start (dev host)
```bash
make setup                      # host venv (official client pins)
make model                      # pinned model download with sha256 check -> ~/models/Qwen3.5-9B
make test                       # unit + compliance tests
make build                      # docker image hermes:dev (never pushes)
# dev GPU (<24GB) needs a dev config that offloads weights:
DEV_CONFIG=experiments/dev/dev_submission.yaml scripts/validate_image.sh hermes:dev
```
On an A100: `make build && make validate-image && make bench-single && make bench-official` and compare with
`make compare CAND=... REF=... SINGLE=...`.

## Submission
`docker push ghcr.io/fusiontwo/fusiontwo1ssai:<new-tag>` **is** an official submission (1 per day). It is never done by
scripts; it requires `make release-check` to pass on an A100 result and the user's explicit approval. See AGENTS.md.

## Licenses
vLLM (Apache-2.0), official challenge client (see `third_party/official_challenge/2627/LICENSE`), Qwen3.5 weights
(Apache-2.0, not redistributed). See `licenses/`.

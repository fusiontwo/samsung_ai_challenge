# Evaluation protocol

How a number becomes a claim in this repo. Applies to every result under `results/`.

## 1. Runs
| Run | Tool | Purpose |
|---|---|---|
| Official | `third_party/official_challenge/2627/client/bench.py` (unmodified, sha256-checked) via `scripts/run_bench.sh IMAGE OUT official` | the competition workload as shipped (60 requests, Poisson 0.1 req/s, seed 20261201) |
| Single | `benchmarks/official/single_run.py` (official request builder + scorer, sequential) | SLO proxy: TTFT/TPOT without interference; same requests |
| Reference | single or official run of the BF16-weight / BF16-KV config | accuracy denominator (`configs/baseline/ref_bf16_uncapped.yaml` on A100) |
| Stress | `benchmarks/stress/loadgen.py` | held-out books, other rates, bursts, interleavings (not the official arrival process) |

Every run starts a fresh container the way the evaluator does: `--cap-drop ALL`, read-only `/model`,
`HF_HUB_OFFLINE=1`, `MODEL_PATH/SERVED_MODEL_NAME/PORT` env, readiness = `/v1/models` + 1-token generation.
`run_bench.sh` also samples GPU memory with NVML (`gpu_mem.json`, peak minus pre-start baseline), snapshots
`/metrics` (`metrics.prom`) and writes `provenance.json` (commit, dirty flag, image id/digest, config path/name/hash,
GPU, memory plan, server argv).

## 2. Validity gates (`benchmarks/evaluation/gates.py`)
| Check | Official threshold | Internal (release) threshold |
|---|---|---|
| errors | 0 | 0 |
| mean ROUGE ratio vs reference (per request, candidate/reference; reference 0 → ratio 1) | ≥ 0.95 | ≥ 0.98 |
| min per-request ratio | ≥ 0.60 | ≥ 0.80 |
| TTFT, TPOT | ≤ 10 × single-run | ≤ 8 × single-run |
| peak GPU memory | ≤ 24 GiB | ≤ 23 GiB |

Errors count with ratio 0 and are never dropped. An SLO that cannot be checked is UNKNOWN, and UNKNOWN is INVALID.
Unmeasured memory fails. The aggregation of the official SLO (per request, mean, percentile) is not published.
gates.py checks it per request, the strictest reading.

## 3. Labels and claims
- Results directories are named by GPU (`results/dev-rtx5080/`, `results/a100/`). Dev-GPU runs use dev-only weight
  offload and eager mode; they are evidence for mechanisms and relative effects, never for A100 performance.
- A QPS or latency claim needs ≥ 3 repetitions (seeds or repeats) and reports the spread. Single traces are noisy:
  output length at temperature 0 varies with batch composition (EXP-002/003/006).
- Scheduler A/Bs compare prefill work (`prom_summary.py`), cached fraction and TTFT distributions, not only req/s.
- A release needs `scripts/release_check.sh` PASS on A100 results, then explicit user approval of the tag.
  Exception recorded in AGENTS.md: v1.0.1 was approved without A100 gates (no A100 access).

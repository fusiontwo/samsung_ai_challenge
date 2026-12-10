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
| mean accuracy: mean(candidate scores) / mean(baseline scores) over the workload (not a mean of per-request ratios) | ≥ 0.95 | ≥ 0.98 |
| min per-request ratio (candidate / baseline score of the same request; baseline 0 → ratio 1) | ≥ 0.60 | ≥ 0.80 |
| TTFT, TPOT | ≤ 10 × single-run | ≤ 7 × single-run (2026-12-10; was 8) |
| SLO attainment (requests meeting both limits) | threshold not published; we require 100% | 100% |
| peak GPU memory | ≤ 24 GiB | ≤ 23.5 GiB (2026-12-10; was 23) |

**Latency references (2026-12-10, after v1.3.0 failed the official evaluation on SLO).** The official single-run
reference is not published (cold or warm prefix cache, which server, which GPU). Every candidate is therefore
evaluated with `benchmarks/evaluation/slo_eval.py` against all references of the same workload measured on the SAME
GPU: R1 BF16 cold, R2 BF16 warm (sequential run, prefix cached), R3 / R4 the candidate's own cold / warm single run.
A result is reported per reference; R2 / R4 failures are never dropped by assuming the official reference is cold.
`benchmarks/analysis/slo_forensics.py` classifies every violation (prefix_in_flight, prefix_queued, warm_delayed,
cold_queued, tiny_answer, stalled_short, paced_long). References of another GPU are not mixed in.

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

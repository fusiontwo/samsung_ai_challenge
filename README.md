# HERMES

HERMES serves Qwen3.5-9B with BF16 weights on vLLM v0.34.0 for the Samsung AI System Challenge 26/27.
The serving target is one A100 with a 24 GiB device memory cap. Valid throughput requires zero request errors,
both latency limits on every request, and accuracy within the competition thresholds.
[Competition rules](docs/competition_rules.md) · [Compliance matrix](docs/compliance_matrix.md)

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/hermes/server/` | Serving entry point, config inheritance, compliance checks, and startup warm-up |
| `src/hermes/memory/` | Startup memory limits and the offline budget model |
| `src/hermes/engine/` | vLLM plugin registration, model patches, host embeddings, and runtime tracing |
| `src/hermes/scheduler/`, `src/hermes/kernels/` | Scheduling policy and GPU kernels |
| `configs/` | Production, reference, candidate, experiment, and archived configurations |
| `benchmarks/` | Workloads, evaluation gates, trace analysis, and microbenchmarks in `micro/` |
| `docker/`, `scripts/` | Serving images, benchmark runners, RunPod scripts, and release checks |
| `tests/`, `third_party/` | Test suites and the checksum-pinned official client |
| `docs/`, `results/`, `artifacts/` | Design history, measurement records, and build validation evidence |

The experiment ledger links configurations to run evidence. The HERMES-X reports document A100 80GB PCIe
measurements and the short-response investigation. Dated status and planning snapshots are in the archive.
[Experiment ledger](experiments/EXPERIMENTS.md) · [A100 evidence](docs/research/hx_1211/break_local_optimum.md) ·
[Short-response analysis](docs/research/hx_1211/short_response_forensics.md) · [Status archive](docs/status/archive/)

## Local development

```bash
make setup
make test
make model
make build
DEV_CONFIG=experiments/dev/dev_submission.yaml make validate-image
```

The dev config uses weight offload for the 16 GB RTX 5080. Compare release results with the same workload's uncapped
BF16/BF16 reference, running requests individually with cold caches. Keep raw prompts, gold answers, and generated
outputs local. [Evaluation protocol](docs/evaluation_protocol.md)

## Submission

A new tag in `ghcr.io/fusiontwo/fusiontwo1ssai` counts as an official submission. Run `make release-check` and obtain
the user's approval for the exact tag before pushing. [Working agreement](AGENTS.md)

## Licenses

See [license notices](licenses/README.md) for vLLM, the official client, and the model weights.

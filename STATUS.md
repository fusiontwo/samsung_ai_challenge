# STATUS — 2026-12-04

**No A100 result exists. No valid-QPS claim is made.** Dev GPU: RTX 5080 16GB (needs dev-only weight offload + eager mode).
Registered submission so far: v1.0.0 placeholder (user, 2026-12-04). Next candidate tag: v1.0.1, not approved, not pushed.

| Area | State | Evidence |
|---|---|---|
| Rules, compliance matrix, official client vendored + hashed | DONE | `docs/competition_rules.md`, `docs/compliance_matrix.md`, `third_party/official_challenge/2627.SHA256SUMS` |
| Environment survey (dev host) | DONE | `artifacts/environment/yereum-PC-20261204/` |
| Model / memory analysis (weights measured, capacity model) | DONE | `docs/model_analysis.md`, `artifacts/model/weight_breakdown.json`, Fig. 1 |
| Workload analysis (official sample) | DONE | `results/workload_analysis/official_sample.json` |
| Launcher: config → vLLM argv, compliance guard, 24GiB plan | DONE, unit-tested | `src/hermes/server/launch.py`, `tests/` (25 pass) |
| Host embedding table (`embed_on_cpu: copy`) | WORKS on dev GPU | EXP-001 (0 errors, exact SSE/max_tokens/determinism API tests) |
| Hybrid prefix caching (vLLM align mode) | WORKS on dev GPU | EXP-001: 143,616 of ~144.6K tokens reused per follow-up |
| S3 in-flight prefix deferral | MECHANISM VALIDATED, no net win on dev GPU, off by default | EXP-002, EXP-003 (`experiments/EXPERIMENTS.md`) |
| FP8 KV accuracy vs BF16 KV | dev proxy PASS (mean 0.994, min 0.917, n=6, one book); A100 gate open | EXP-004 |
| Baseline images (B0 vLLM, B2 SGLang) | built; B2 functional on dev GPU (EXP-005); no perf runs | `docker/baseline_*` |
| Production image `hermes:dev` | builds; validate-image NOT RUN on A100 | `docker/hermes/` |
| A100 campaign script | READY, NOT RUN (no A100) | `scripts/a100_campaign.sh` |
| B0–B5 baselines, release gates, QPS | BLOCKED (A100) | — |
| Figures | 2 of 8 (Fig. 1 capacity wall; Fig. 2 S3 vs prefill cap, dev GPU) | `figures/` |

Dev-host notes: disk 98% full (30 GB free; SGLang image is 56 GB); wired NIC throttled, Wi-Fi proxy in use for downloads.

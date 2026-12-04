# STATUS — 2026-12-04 (evening: HERMES v2 / v1.0.2 candidate)

**No A100 result exists. No valid-QPS claim is made.** Dev GPU: RTX 5080 16GB (needs dev-only weight offload + eager mode).
Registered submission so far: v1.0.0 placeholder (user, 2026-12-04). v1.0.1 approved, then superseded before its slot; **v1.0.2 (HERMES v2) submitted 2026-12-05 02:25 KST (approved without A100 gates); registry tag, release, release job and webhook 200 verified.** 2026-12-06 slot: free, needs approval.

| Area | State | Evidence |
|---|---|---|
| Rules, compliance matrix, official client vendored + hashed | DONE | `docs/competition_rules.md`, `docs/compliance_matrix.md`, `third_party/official_challenge/2627.SHA256SUMS` |
| Environment survey (dev host) | DONE | `artifacts/environment/yereum-PC-20261204/` |
| Model / memory analysis (weights measured, capacity model) | DONE | `docs/model_analysis.md`, `artifacts/model/weight_breakdown.json`, Fig. 1 |
| Workload analysis (official sample) | DONE | `results/workload_analysis/official_sample.json` |
| Launcher: config → vLLM argv, compliance guard, 24GiB plan, host-tier sizing (cgroup) | DONE, unit-tested | `src/hermes/server/launch.py`, `tests/` (41 pass) |
| Host embedding table (`embed_on_cpu: copy`) | WORKS on dev GPU | EXP-001 (0 errors, exact SSE/max_tokens/determinism API tests) |
| Hybrid prefix caching (vLLM align mode) | WORKS on dev GPU | EXP-001: 143,616 of ~144.6K tokens reused per follow-up |
| S3 in-flight prefix deferral | MECHANISM VALIDATED; ON in v1.0.2 (needed once S6 shares the step budget) | EXP-002, EXP-003 |
| S5 ready-request reservation | folded into S6 (inside the TPOT allowance) | EXP-007, Fig. 3 |
| **S6 metric-exact SLO controller** | IMPLEMENTED, 9 unit tests; dev: 0 errors, short TTFT −20/−34 %, TPOT ≤ κ_eff (4.5×, 6.5× under TTFT pressure) | EXP-008/008b/008c/011, `docs/design/hermes_v2_design.md` |
| **A100 scheduling model** | stock vLLM worst TPOT 27–72× single run (strict reading) vs HERMES 4.3–6.5×; QPS equal at sample rate, −2–3.5 % at saturation | `benchmarks/sim/a100_sim.py`, `results/sim/`, Fig. 4 (MODEL) |
| **Host KV tier** (OffloadingConnector, private pinned buffer) | WORKS on dev: −49 % prefill, short TTFT 39.8→0.9 s on revisits, 18/18 outputs bit-identical, 0 errors with concurrent restores, works with 64 MiB /dev/shm | EXP-009/009b/011b |
| SOTA survey 2025+ | 57 entries in 4 surveys, each source opened | `docs/research/sota_2025/` |
| ROUGE variance | identical conditions bit-identical; variance only from batch composition | EXP-006 |
| FP8 KV accuracy vs BF16 KV | dev proxy PASS (mean 0.994, min 0.917, n=6, one book); A100 gate open | EXP-004 |
| Baseline images (B0 vLLM, B2 SGLang) | built; B2 functional on dev GPU (EXP-005); no perf runs | `docker/baseline_*` |
| Production image `hermes:dev` | builds; validate-image NOT RUN on A100 | `docker/hermes/` |
| A100 campaign script | READY, NOT RUN (no A100) | `scripts/a100_campaign.sh` |
| B0–B5 baselines, release gates, QPS | BLOCKED (A100) | — |
| Figures | 4 of 8 (capacity wall; S3 vs prefill cap; S5 TTFT/TPOT trade-off; Fig. 4 SLO model) | `figures/` |

Dev-host notes: disk 98% full (30 GB free; SGLang image is 56 GB); wired NIC throttled, Wi-Fi proxy in use for downloads.

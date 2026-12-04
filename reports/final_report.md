# HERMES — final report, Stage 1 engineering phase (2026-12-04)

Status legend: **PASS** done and verified · **FAIL** attempted, did not meet its goal · **BLOCKED** cannot be done without
something we do not have (named) · **NOT TESTED** built but not measured.
All measurements are from the dev host (RTX 5080 16GB, dev-only weight offload, eager mode unless stated), so they
are evidence of function and relative effects, **not A100 performance**. No valid-QPS claim is made anywhere.

## 1. Mission items
| # | Item | Status | Evidence / blocker |
|---|---|---|---|
| 1 | Competition rules pinned, compliance matrix | PASS | `docs/competition_rules.md`, `docs/compliance_matrix.md` (20 rows; MTP and UVA = UNCLEAR, kept off) |
| 2 | Official client vendored, never modified | PASS | `third_party/official_challenge/2627` @ ef2c45b + `2627.SHA256SUMS`, compliance test |
| 3 | Environment survey | PASS | `artifacts/environment/yereum-PC-20261204/` |
| 4 | Repo structure, Make targets, pinned versions/digests | PASS | `Makefile` (all 12 targets), base images pinned by digest, `requirements-dev.lock`, model revision c202236 + sha256 |
| 5 | Model analysis (8 questions) | PASS (analytic + dev), A100 parts BLOCKED | `docs/model_analysis.md` §5: Q3, Q4, Q6 analytic; Q5 measured; Q1, Q2, Q7, Q8 partly measured, A100 profile open |
| 6 | Literature matrix, novelty analysis | PASS | `docs/research/literature_matrix.md`, `novelty_analysis.md` (overlap with Strata, Marconi stated) |
| 7 | Baselines B0–B5 | BLOCKED (A100) | B0 and B2 images build; B2 serves correctly on dev GPU (EXP-005); no performance runs |
| 8 | A. Hybrid-state caching | PASS (dev) | vLLM align mode: 143,616/144.6K tokens reused per follow-up (EXP-001); S3 junction checkpoint (EXP-003) |
| 9 | B. Elastic mixed-precision KV | PARTIAL | FP8 KV in production; accuracy proxy mean 0.994, min 0.917 (EXP-004/006). Per-request *elastic* precision NOT implemented (no SM80 kernel path in v0.34 worth the risk) |
| 10 | C. Compute-or-transfer controller | NOT IMPLEMENTED | analysis only (model_analysis Q7: restore ≫ recompute for long prefixes); needs A100 host-tier measurements |
| 11 | D. SLO-aware scheduler | PARTIAL | S3 prefix deferral: removes duplicate prefill (EXP-003). S5 ready-request reservation: short-request TTFT −30% but TPOT up to 9× single run (EXP-007), so not shipped. S6 TPOT guard and A100 tuning BLOCKED (A100) |
| 12 | Host-resident embedding (memory) | PASS (dev) | −1.89 GiB GPU weights, bit-exact; graph mode verified (validate-image, v1.0.1) |
| 13 | Kernel work on measured top-3 bottlenecks | BLOCKED (A100 profile) | no A100 profile yet; dev-GPU profiles are dominated by dev-only offload and would point at the wrong kernels |
| 14 | Workload matrix + held-out data | PASS (tooling), runs partial | `loadgen.py`: held-out books, Poisson/burst/closed loop, interleave; dev runs on books 5, 32, 134 |
| 15 | Optimization loop with experiment IDs | PASS | `experiments/EXPERIMENTS.md` EXP-001…007 (variance study EXP-006), configs hashed in `provenance.json` |
| 16 | Failure IDs, troubleshooting log | PASS | `docs/troubleshooting/failures.md` FAIL-0001…0007 |
| 17 | Production Docker image | PASS (dev validation) | `docker/hermes`; v1.0.1 image: release-check PASS except the A100 gates |
| 18 | Versions v1.0.1 → v2.0.0 | PARTIAL | v1.0.1 = first real submission (approved without A100 gates); later versions wait for A100 data |
| 19 | 8 figures from real data | PARTIAL (3/8) | Fig. 1 capacity wall, Fig. 2 S3 vs prefill cap, Fig. 3 S5 TTFT/TPOT trade-off; the rest need A100 data |
| 20 | Docs: README, AGENTS, STATUS, NEXT_ACTIONS, reports | PASS | kept current |
| 21 | Submission | IN PROGRESS | v1.0.1 push scheduled 2026-12-05 00:00:30 KST (§3) |

## 2. What we learned (dev GPU, mechanisms)
1. Prefix reuse is the dominant lever: 83% of sample prompt tokens are reusable and hybrid prefix caching captures them
   for sequential reuse (cached TTFT 41 s → 0.8 s on the dev GPU).
2. Stock vLLM avoids duplicate prefill only because a cold prefill monopolises the step budget, and the price is
   head-of-line blocking: cached short requests wait 7–38 s, 20–57× their single-run TTFT. That is an SLO risk if the
   10× rule is applied per request.
3. Sharing the step budget naively (static cap) triggers duplicate prefill (3.4× work). S3 removes it completely.
   S5 reserves step budget for requests that are already cached: TTFT −30% (two seeds), but those requests then decode
   next to cold prefill chunks and TPOT rises up to 2.1 s (9× single run). **The largest A100 risk for v1.0.1 itself
   is TPOT of short requests decoding next to 8192-token prefill chunks**: on the A100 a decode-only step is ~20–30 ms
   and a mixed step an estimated 0.5–1 s. This is the first thing to measure; it decides v1.0.2 (smaller aligned
   prefill budget or S6 TPOT guard).
4. FP8 KV does not show a systematic accuracy loss at 144K context. Output variance comes only from batch
   composition: identical conditions are bit-identical (EXP-006).

## 3. Submission v1.0.1
- Image built from commit 109fba2 (`configs/production/submission.yaml`: BF16 weights, FP8 e4m3 KV, host embedding,
  prefix caching, 262,144 context, 24 GiB plan with 1 GiB margin), id `sha256:75e15090…`.
- release-check: tests PASS, git clean PASS, image-from-HEAD PASS, validate-image PASS (offline, cap-drop ALL, ro model,
  restart, no secrets/weights/data, installed code = source), graph-mode API + prefix-cache checks PASS (dev GPU).
  Performance gates BLOCKED (A100). The user approved submitting without them.
- Push: 2026-12-05 00:00:30 KST (the 12-04 slot was used by v1.0.0). Verification: registry tag, GitHub release,
  release-job run, webhook deliveries 200. Result: see §5.

## 4. User-only actions
1. A100 (or ≥24GB GPU) access → `scripts/a100_campaign.sh` produces every BLOCKED item above.
2. Organizer Q&A: MTP allowed? UVA weight access = allowed CPU offload? How is the 24GiB cap measured? Host-memory limit?
   How is the SLO aggregated (per request / mean / percentile)? Does the 60% per-request floor apply?
3. Approve every future submission tag (1/day, KST midnight reset).

## 5. Submission verification
(filled in after the push)

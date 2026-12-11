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
| 6 | Literature matrix, novelty analysis | PASS | `docs/research/literature_matrix.md` + `docs/research/sota_2025/` (57 entries, 2025+, each source opened), novelty vs SLOWeave/TaiChi in `docs/design/hermes_v2_design.md` §4 |
| 7 | Baselines B0–B5 | BLOCKED (A100) | B0 and B2 images build; B2 serves correctly on dev GPU (EXP-005); no performance runs |
| 8 | A. Hybrid-state caching | PASS (dev) | vLLM align mode: 143,616/144.6K tokens reused per follow-up (EXP-001); S3 junction checkpoint (EXP-003) |
| 9 | B. Elastic mixed-precision KV | PARTIAL | FP8 KV in production; accuracy proxy mean 0.994, min 0.917 (EXP-004/006). Per-request *elastic* precision NOT implemented (no SM80 kernel path in v0.34 worth the risk) |
| 10 | C. Compute-or-transfer controller | PASS (dev), simplified | restore is 70–300× cheaper than recompute here, so the decision is always "load": host KV tier in v1.0.2 (EXP-009/009b/011b: −49 % prefill on revisits, bit-identical outputs) |
| 11 | D. SLO-aware scheduler | PASS (dev + model), A100 tuning BLOCKED | S6 metric-exact controller (EXP-008/011/012): TPOT bounded by κ_eff, short TTFT −20/−34 %, 0 errors; A100 model: worst TPOT 27–72× → 4.3–6.5× (Fig. 4) |
| 12 | Host-resident embedding (memory) | PASS (dev) | −1.89 GiB GPU weights, bit-exact; graph mode verified (validate-image, v1.0.1) |
| 13 | Kernel work on measured top-3 bottlenecks | BLOCKED (A100 profile) | no A100 profile yet; dev-GPU profiles are dominated by dev-only offload and would point at the wrong kernels |
| 14 | Workload matrix + held-out data | PASS (tooling), runs partial | `loadgen.py`: held-out books, Poisson/burst/closed loop, interleave; dev runs on books 5, 32, 134 |
| 15 | Optimization loop with experiment IDs | PASS | `experiments/EXPERIMENTS.md` EXP-001…007 (variance study EXP-006), configs hashed in `provenance.json` |
| 16 | Failure IDs, troubleshooting log | PASS | `docs/troubleshooting/failures.md` FAIL-0001…0007 |
| 17 | Production Docker image | PASS (dev validation) | `docker/hermes`; v1.0.1 image: release-check PASS except the A100 gates |
| 18 | Versions v1.0.1 → v2.0.0 | PARTIAL | v1.0.1 release-checked, never pushed (superseded); v1.0.2 (HERMES v2) = first real submission, 12-05 slot |
| 19 | 8 figures from real data | PARTIAL (4/8) | Fig. 1 capacity wall, Fig. 2 S3 vs prefill cap, Fig. 3 S5 TTFT/TPOT trade-off, Fig. 4 SLO model (labelled MODEL); the rest need A100 data |
| 20 | Docs: README, AGENTS, STATUS, NEXT_ACTIONS, reports | PASS | kept current |
| 21 | Submission | DONE (v1.0.2, 2026-12-05) | registry tag, release, release job, webhook 200 all verified (§5); score not yet visible |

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

## 3. Submission (v1.0.1 approved, then superseded by v1.0.2 before its slot)
- Image built from commit 109fba2 (`configs/production/submission.yaml`: BF16 weights, FP8 e4m3 KV, host embedding,
  prefix caching, 262,144 context, 24 GiB plan with 1 GiB margin), id `sha256:75e15090…`.
- release-check: tests PASS, git clean PASS, image-from-HEAD PASS, validate-image PASS (offline, cap-drop ALL, ro model,
  restart, no secrets/weights/data, installed code = source), graph-mode API + prefix-cache checks PASS (dev GPU).
  Performance gates BLOCKED (A100). The user approved submitting without them.
- 2026-12-04 21:25 KST: the user moved the 2026-12-05 slot to **v1.0.2** (§6; a superset of v1.0.1). The v1.0.1 push
  was cancelled before anything was sent (`artifacts/submissions/v1.0.1/push.log`).
- v1.0.2 push: 2026-12-05 00:00:30 KST, same procedure (release-checked image id only, fresh tag, no other tag).
  Verification: registry tag, GitHub release, release-job run, webhook deliveries 200. Result: see §5.

## 4. User-only actions
1. A100 (or ≥24GB GPU) access → `scripts/a100_campaign.sh` produces every BLOCKED item above.
2. Organizer Q&A: MTP allowed? UVA weight access = allowed CPU offload? How is the 24GiB cap measured? Host-memory limit?
   How is the SLO aggregated (per request / mean / percentile)? Does the 60% per-request floor apply?
3. Approve every future submission tag (1/day, KST midnight reset).

## 5. Submission verification — v1.0.2 (2026-12-05 slot)
- Push started 2026-12-05 00:00:37 KST and finished 02:25:32 KST on the first attempt (wired link), tag
  `ghcr.io/fusiontwo/fusiontwo1ssai:v1.0.2`, digest `sha256:63f9e026…` = the release-checked image (commit 34e5eef).
- Registry: tag present (platform manifest `sha256:4061f94c…`, 46 layers).
- GitHub release `v1.0.2` published 2026-12-04T17:25:59Z (02:25:59 KST), not draft or pre-release.
- `aisc-submission.yml`: registry_package run 47386918766 **success** (the companion run skipped, as for v1.0.0).
- Release webhook deliveries: published / created / released, all **200**.
- The evaluation result arrives on the leaderboard (public from 2026-12-10 10:00 KST); no score is known yet.

## 6. HERMES v2 → v1.0.2 (2026-12-04 evening)
- Started from the scoring rule: at the sample rate QPS is arrival-bound (A100 model: 0.1082 for every valid system),
  so the ranking is decided by validity; stock vLLM's worst-request TPOT is 27–72× its single run (strict reading),
  because a running cold prefill takes the whole step budget ahead of later-admitted short requests.
- v1.0.2 = v1.0.1 serving path + S6 metric-exact SLO controller (online step model, per-request mean-TPOT credit at
  every stopping point, TTFT-pressure coupling, S5 reservation, SRPT) + S3 + cache-aware admission + 32 GiB host KV tier
  (private pinned buffer; works with docker's 64 MiB /dev/shm; sized from the cgroup).
- Dev evidence: EXP-008…012 (official client 60/60, 0 errors; TPOT ≤ κ_eff; host tier −49 % prefill on revisits with
  bit-identical outputs). Model evidence: Fig. 4. No A100 number; release gates BLOCKED as for v1.0.1.

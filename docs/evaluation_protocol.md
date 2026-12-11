# Evaluation protocol

How a number becomes a claim in this repo. Applies to every result under `results/`.

## 1. Runs
| Run | Tool | Purpose |
|---|---|---|
| Official | `third_party/official_challenge/2627/client/bench.py` (unmodified, sha256-checked) via `scripts/run_bench.sh IMAGE OUT official` | the competition workload as shipped (60 requests, Poisson 0.1 req/s, seed 20261201) |
| Single | `benchmarks/official/single_run.py` (official request builder + scorer, sequential) | SLO proxy: TTFT/TPOT without interference; same requests |
| Reference | single or official run of the BF16-weight / BF16-KV config | accuracy denominator (`configs/baseline/ref_bf16_uncapped.yaml` on A100) |
| Stress | `benchmarks/stress/loadgen.py` | the scenario suite of section 4: other arrivals, orders, books (not the official arrival process) |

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

Errors count with ratio 0 and are never dropped. An SLO that cannot be checked is UNKNOWN, and UNKNOWN is INVALID.
Unmeasured memory fails. The aggregation of the official SLO (per request, mean, percentile) is not published.
gates.py checks it per request, the strictest reading.

## 3. Latency references and reference robustness (`benchmarks/evaluation/slo_eval.py`)
The evaluator's single-run reference is not published (cold or warm prefix cache, which server, which GPU). No
reference below is the evaluator's; a candidate is reported against all of them, measured on the SAME GPU and on
the SAME requests, and a failure under R2 / R4 is never dropped by assuming a cold reference.

| Id | Reference | How it is measured |
|---|---|---|
| R1 | BF16 cold | BF16 weights + BF16 KV, prefix cache off (`ref_bf16_uncapped_cold.yaml`), one request at a time; or derived from R2 (`NAME=DIR@cold`: a follow-up's TTFT := TTFT of its book's first request) |
| R2 | BF16 warm | the same server with the prefix cache, sequential book-major run: a book's first request is cold, its follow-ups find the prefix cached |
| R3 | candidate cold | the candidate itself, as R1 (derived from R4) |
| R4 | candidate warm | the candidate itself, as R2 |

Definitions (official client): TTFT = first non-empty text chunk − send; TPOT = (stream end − first text) /
(output tokens − 1), undefined for ≤ 1 output token (then not checked); limit = 10 × the reference value of the
same request. `valid QPS` = raw QPS if every request meets both limits, there is no error and the reference
ran the same prompts (`request_set` not `different`), else 0; accuracy is reported next to it, not inside it.

- **Same requests.** The join is by id (`kind/book/n`). Another generation seed or other per-book counts give
  other questions under the same ids; `slo_eval.py` compares prompt hashes (`trace.json`) or, without them, prompt
  lengths, and reports `request_set` = same / same_length / different / unknown per reference. MEASURED on the
  existing runs: W03 (seed 777) against the official-sample single runs differs for 47 of 60 ids.
- **Sensitivity.** Every reference is also multiplied by m ∈ {1.0, 0.9, 0.8, 0.7, 0.6, 0.5} (`--sens`; m < 1 = the
  true reference is faster than ours): attainment for both metrics scaled, TTFT only, TPOT only. The report's SLO
  safety table (`| Reference | TTFT Max | TPOT Max | Joint Pass | Status |`) shows each reference at 1.0 and at
  0.8 / 0.7 / 0.6.
- **Robust margin.** The smallest m (to 0.01) at which every request still passes = worst ratio / 10, per metric.
  Internal verdicts at 7× (release gate), 6× and 5× are the m = 0.7 / 0.6 / 0.5 rows for both metrics.
- **Tiny answers.** At most 6 output tokens on either side (`--tiny-tokens`). Their TPOT is one or two engine steps
  divided by n − 1 ≤ 5, and the reference value depends on how many tokens left in one SSE chunk. MEASURED on the 20
  such requests of the official sample across three BF16 reference runs (A100 SXM4 12-08 warm and cold, A100 80GB
  PCIe 12-10 cold): the reference TPOT of one request differs by a factor of 5.9 (median) and up to 27.7; answers of
  9-16 tokens differ by at most 1.49; 7-8 tokens: NOT MEASURED (none in the sample). Rule: tiny answers stay in every
  official-rule number (attainment, valid QPS); `joint_excl_tiny_tpot` is reported next to it as the second
  reading, in which their TPOT is not checked and their TTFT still is. Which reading the evaluator applies is not
  published. `slo_forensics.py` uses the same threshold for its `tiny_answer` class.
- **Violations** are classified by `benchmarks/analysis/slo_forensics.py` (prefix_in_flight, prefix_queued,
  warm_delayed, cold_queued, tiny_answer, stalled_short, paced_long). References of another GPU are not mixed in;
  where a table has to (no same-GPU reference exists), it says so.
- **Session tables.** `slo_eval.py --schema-row` writes one JSON line per (run, reference): workload id and class,
  hardware, image digest / config, reference, offered load, TTFT / TPOT / joint pass rates, worst ratios, accuracy
  mean / min ratio, GPU peak, errors, raw and valid QPS. `benchmarks/analysis/slo_matrix.py SESSION_DIR` renders the
  result table and the safety table from the `slo_eval.json` files of a session.

## 4. Scenario suite T1-T10 (`benchmarks/stress/loadgen.py --scenario NAME`, `--list-scenarios`)
The hidden scenario is not published; none of these is claimed to be it. Class **release**: the candidate must pass
100% against every reference. Class **capacity**: saturation diagnostics; violations there characterize capacity
and are not a release failure (status `CAPACITY`, valid QPS 0). Which rate a candidate sustains is NOT MEASURED when
a preset is written, so only the public sample's request rate (0.1 req/s) is `release`; the 0.2 req/s presets and
the burst of everything are `capacity` until section 5 has shown the rate sustainable (then `--class release`).
Explicit arguments override a preset (recorded in `trace.json`; such a run is a modified preset).

References `sample`: the preset uses `--tasks official-sample`, i.e. exactly the official client's 60 tasks and ids
(MEASURED offline with the real tokenizer and dataset: 60 / 60 ids, prompt lengths and prompt hashes equal to
`bench.build_requests`), so the single-run references of the official sample (T1) apply. References `own`: the
preset has other questions or other books and needs a sequential run of its own task set:
`--scenario NAME --order official --first-kind sum --arrival closed --concurrency 1`. T5 6+6 and T9 8+8 are defined
by more questions per book than the sample has, T7 / T8 / T10 by other books.

| Tier | Preset | Class | References | loadgen arguments | Requests, last arrival | What it exercises |
|---|---|---|---|---|---|---|
| T1 | `t1-official` | release | sample | official client, unmodified (`scripts/run_bench.sh IMAGE OUT official`) | 60, 554 s | public sample, Poisson 0.1 req/s |
| T2 | `t2-burst` | capacity | sample | `--tasks official-sample --arrival burst --burst 60` | 60, 0 s | the 60 sample requests at t=0 |
| T2 | `t2-w03` | capacity | own | `--books official --arrival burst --burst 60` | 60, 0 s | W03 as measured since 12-08 (own questions, seed 777) |
| T3 | `t3-g0` | release | sample | `--tasks official-sample --arrival family --rate 0.1 --within-gap 0` | 60, 701 s | a book's 6 requests at once (in-flight siblings) |
| T3 | `t3-g5` | release | sample | `--tasks official-sample --arrival family --rate 0.1 --within-gap 5` | 60, 726 s | siblings 5 s apart: while the book's prefill is running |
| T3 | `t3-g20` | release | sample | `--tasks official-sample --arrival family --rate 0.1 --within-gap 20` | 60, 801 s | siblings 20 s apart: mostly after the prefix is cached |
| T4 | `t4-lag-r01` | release | sample | `--tasks official-sample --order lagged --lag 1 --arrival poisson --rate 0.1` | 60, 618 s | cached follow-ups arrive while the next cold book prefills |
| T4 | `t4-lag-r02` | capacity | sample | `--tasks official-sample --order lagged --lag 1 --arrival poisson --rate 0.2` | 60, 309 s | same at 0.2 req/s |
| T5 | `t5-interleave` | release | sample | `--tasks official-sample --order interleave --arrival poisson --rate 0.1` | 60, 618 s | the sample's mix (1 summary : 5 short answers) round-robin over the books |
| T5 | `t5-shortlong` | release | own | `--books official --next-per-book 6 --blank-per-book 6 --order interleave --arrival poisson --rate 0.1` | 130, 1277 s | 1,200-token summaries among 12 short answers per book |
| T6 | `t6-mmpp-r01` | release | sample | `--tasks official-sample --arrival mmpp --rate 0.1 --burst 6 --burst-prob 0.2 --burst-spread 2` | 60, 638 s | Poisson with compound bursts, mean 0.1 req/s |
| T6 | `t6-mmpp-r02` | capacity | sample | `--tasks official-sample --arrival mmpp --rate 0.2 --burst 6 --burst-prob 0.2 --burst-spread 2` | 60, 320 s | same, mean 0.2 req/s |
| T6 | `t6-onoff-r01` | release | sample | `--tasks official-sample --arrival onoff --rate-high 0.16 --rate-low 0.04 --phase-s 60` | 60, 619 s | alternating 60 s phases, mean 0.1 req/s |
| T6 | `t6-onoff-r02` | capacity | sample | `--tasks official-sample --arrival onoff --rate-high 0.32 --rate-low 0.08 --phase-s 60` | 60, 277 s | same, mean 0.2 req/s |
| T7 | `t7-revisit` | release | own | `--books ids:12,22,28,29,52,82,83,95,112,123,140,142 --order revisit --arrival poisson --rate 0.1` | 72, 753 s | 12 books come back after the others were served (eviction / host KV tier) |
| T8 | `t8-mixed` | release | own | `--books ids:12,22,28,29,52,82,83,95,112,123,140,142 --one-per-book mixed --arrival poisson --rate 0.03` | 12, 413 s | no prefix reuse: 12 cold requests, summary / next / blank in turn |
| T8 | `t8-sum` | release | own | `--books ids:12,22,28,29,52,82,83,95,112,123,140,142 --kinds en_sum --arrival poisson --rate 0.03` | 12, 413 s | no prefix reuse: 12 cold summaries |
| T8 | `t8-overload` | capacity | own | `--books ids:5,14,32,39,43,48,86,114,134,147,12,22,28,29,52,82,83,95,112,123,140,142 --one-per-book mixed --order shuffle --arrival poisson --rate 0.1` | 22, 185 s | no prefix reuse ABOVE the prefill capacity: 22 cold requests (the sample's books and T7 / T8's), one per book; cold documents queue, so the queue order decides how many keep their TTFT bound (S11); a diagnostic, never a release verdict |
| T9 | `t9-reuse` | release | own | `--books official --next-per-book 8 --blank-per-book 8 --order interleave --arrival poisson --rate 0.1` | 170, 1769 s | high reuse: 17 requests per book, round-robin over the books |
| T9 | `t9-family` | release | own | `--books official --next-per-book 8 --blank-per-book 8 --arrival family --rate 0.1 --within-gap 2` | 170, 2017 s | high reuse: a book's 17 requests 2 s apart |
| T10 | `t10-holdout` | release | own | `--books heldout:10 --seed 303 --arrival poisson --rate 0.1` | 54, 611 s | independent hold-out: never used for tuning (9 of its books fit: 54 requests) |

Request counts and last arrivals are those of the seeded traces (seed 777; T10 seed 303).
Held-out books (MEASURED offline with the model's tokenizer): 17 of the 93 books outside the official sample exceed
262,144 prompt tokens and loadgen drops their tasks, so `heldout:N` can give fewer than N books. T10 draws books
1, 19, 30, 35, 36, 50, 89, 91, 139, 145; book 145 (281,330 tokens) is dropped, which leaves 9 books and 54 requests
(as in the A100 `h10` runs). T7 / T8 use 12 fixed books that all fit, none of them in T10 or in the official sample
(85,897-200,952 tokens each, 1,557,642 in total; the 10 official books have 1,196,920).
T8's rate: every request is a cold book; the MEASURED prefill of the 10 official books is 143.6 s (v1.3.0, A100
80GB PCIe), so about 0.07 cold books/s saturate prefill alone (ESTIMATE); 0.03 is about 1.7× the sample's cold-book
rate. No preset T2-T10 has been run on an A100 with these definitions yet: every result is NOT MEASURED until the
next session (the earlier W03 runs are `t2-w03`).

Definitions (all deterministic by `--seed`; details in the docstrings of `sequence()` and `arrival_offsets()`):
- `--arrival mmpp`: compound (batch) Poisson: with probability `--burst-prob` an epoch brings `--burst` requests
  within `--burst-spread` s, otherwise one; `--rate` is the mean request rate.
- `--arrival onoff`: Poisson at `--rate-high` / `--rate-low` in alternating phases of `--phase-s` s, high first.
- `--arrival family`: the first request of each book by a Poisson process (`--book-rate`, default `--rate` / requests
  per book); the book's other requests `--within-gap` s apart (`--within-jitter exp`: exponential gaps).
- `--order lagged --lag K [--lag-chunk C]`: round r opens with the first request of book r, then book r−K, r−K−1,
  ... each send their next C follow-ups. K=1, C=2: A0 | B0 A1 A2 | C0 B1 B2 A3 A4 | D0 C1 C2 B3 B4 A5 | ...
- `--order shuffle`: seeded permutation. `--first-kind next|blank`: the cold request of a book is a short answer.
  `--one-per-book KIND|mixed`: one request per book. `--fake-tasks N --dry-run`: the arrival logic without tokenizer
  or dataset.
- Ids: `kind/book/n` counted in the generated book-major order, so an id names the same prompt under every order
  and arrival process. The arrival traces and ids of the options that existed before 2026-12-10 are unchanged
  (pinned in `tests/unit/test_loadgen_scenarios.py`).

## 5. Sustainability of an open-loop run (`benchmarks/evaluation/sustain.py RUN_DIR --ref NAME=DIR ...`)
In system N(t) = requests arrived and not done. Over the second half H of the arrival window:
backlog slope = least-squares slope of N(t); growth share = slope / arrival rate in H; completion ratio = requests
completed / arrived in H (reported). **Criterion: growth share ≤ 0.10** (the backlog absorbs at most 10% of the
arriving requests). Verdict `sustainable` only if the criterion holds AND the run is 100% joint with 0 errors
against every reference given; no reference = SLO unknown = `not_sustainable`; one burst or a closed loop =
`not_applicable`. A capacity preset becomes a release preset only at a rate with this verdict.

Power of the backlog criterion with 60 requests (MODEL: synthetic single-server queue, not a measurement of the
server): it flags 1% of the runs at 40% utilisation, 17% at 70%, 51% at 110%, 63% at 120%, 84% at 150%, 96% at
200%. It detects clear overload only; near saturation the SLO half decides and the run must be longer or repeated.
MEASURED so far: the official sample at 0.1 req/s (v1.3.0 source, A100 80GB PCIe): slope +0.0002 req/s (0.2% of
the arrival rate), at most 7 in system. On a saturated open-loop run of the server: NOT MEASURED (no such run
exists yet).

## 6. Labels and claims
- Results directories are named by GPU (`results/dev-rtx5080/`, `results/a100/`). Dev-GPU runs use dev-only weight
  offload and eager mode; they are evidence for mechanisms and relative effects, never for A100 performance.
- A QPS or latency claim needs ≥ 3 repetitions (seeds or repeats) and reports the spread. Single traces are noisy:
  output length at temperature 0 varies with batch composition (EXP-002/003/006).
- Scheduler A/Bs compare prefill work (`prom_summary.py`), cached fraction and TTFT distributions, not only req/s.
- A release needs `scripts/release_check.sh` PASS on A100 results, then explicit user approval of the tag.
  Exception recorded in AGENTS.md: v1.0.1 was approved without A100 gates (no A100 access).

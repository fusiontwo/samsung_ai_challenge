# Audit of our evaluators against the official client logic (2026-12-12)

Scope: `benchmarks/evaluation/gates.py`, `slo_eval.py`, `final_run_gate.py`, `benchmarks/stress/loadgen.py`,
`benchmarks/official/single_run.py`, compared with `third_party/official_challenge/2627/client/bench.py` (semantics:
`docs/evaluation/official_metric_semantics.md`). Line numbers are of the golden release commit `35de7ca` unless marked
"now". "False pass" = we say valid where the organizers' reading would say invalid (it happened once: v1.3.0 passed
every internal run and failed officially with about 57% of the requests within the SLO). "Optimistic" = biased
towards a false pass, "pessimistic" = towards a false fail.

## 1. What is already EXACT

`single_run.py` and `loadgen.py` measure with the client's own functions: `bench.send_request` (payload, SSE parsing,
first-text rule, `sent` / `first_token` / `done` stamps, error strings; `single_run.py:41`, `loadgen.py:449, 455`),
`aiohttp.ClientTimeout(total=3600)` (`single_run.py:34`, `loadgen.py:439`), `start` after `GET /v1/models`
(`single_run.py:39`, `loadgen.py:443`, as `bench.py:81`), the token count line (`single_run.py:24`, `loadgen.py:596`),
`sample_workloads.score`, `bench.summarize` and the `tasks.log` / `tasks.json` writers. `gates.py` and `slo_eval.py`
read the client's reported values (`tasks.json`, 0.1 ms) and per-request scores. The open-loop sender of `loadgen.py`
is the official one with other offsets. Nothing in the metric definitions differs; the differences below are in the
VALIDITY logic, which the public client does not have, and in the inputs.

## 2. Code differences, ranked by false-pass risk

| # | Where (35de7ca) | Difference from the official reading | Bias | Status |
|---|---|---|---|---|
| C1 | `gates.py:72-74, 114` | Request set = the reference's ids only. An ERROR on a candidate request the reference did not run was not counted, and such a request had no SLO or accuracy check: a run with errors or unchecked requests could be VALID. `release_check.sh:59` runs gates.py on operator-given dirs. | optimistic | FIXED `39cbf53`: every candidate error counts; extra ids fail the new `request_set` check and are SLO-unchecked |
| C2 | `gates.py:72-110` | Joined by id without prompt identity. An id names another question under another seed / per-book counts: `results/a100pod/20261208/w03-b1` against `ref-single` compares 47 of 60 different prompts (slo_eval.py warned, gates.py did not). | either way (meaningless) | FIXED `d0440aa`: different input token counts (vs the accuracy reference or the single run) fail `request_set`, ids in `other_prompt_ids` |
| C3 | `gates.py:75-79`, `slo_eval.py:290-298` | A FAILED reference request (error / no score) counted as baseline score 0: its candidate ratio became 1.0 (60% rule cannot fail) and the mean denominator shrank. Matters when the accuracy reference and the single run are separate dirs (release_check.sh). | optimistic | FIXED `90054d3`: both accuracy verdicts fail, `reference_failures` listed |
| C4 | `slo_eval.py:76-78, 100` | A reference TPOT REPORTED as 0.0 ms (short answer in one chunk) was treated as "undefined": the candidate's TPOT was never checked. The official limit is 10 x a raw value below 0.05 ms. Stored results: 42 reported TPOTs of 0.0-0.2 ms among 10,750 (one 0.0). | optimistic | FIXED `cc058cf`: compared with 0.05 ms (the lowest possible ratio); fails whenever the candidate is above 0.5 ms |
| C5 | `slo_eval.py:275` | `valid_qps` (headline of `slo_matrix.py`, `lib_slo.sh` "ALL") was computed against a reference whose `request_set` is `different`. | optimistic | FIXED `f264e77`: valid QPS 0 and internal FAIL for such a reference |
| C6 | `gates.py:97-100`, `slo_eval.py:97-101` (now `gates.py:121-124`, `slo_eval.py:107-108`) | TPOT not checked when the REFERENCE answer has <= 1 token (no reference TPOT) but the candidate's has a TPOT: counted as a pass. The official handling is unpublished; `official_like/validity.py` calls it UNDETERMINED. Exposure: 0 of 1,286 stored reference requests have <= 1 token. | optimistic | OPEN. Proposed: UNKNOWN (fails the gate), as for any check without a usable reference. Not applied: the protocol documents "not checked" and the official rule is unknown |
| C7 | `gates.py:38-41`, `slo_eval.py` (all ratios) | Ratios use the client's ROUNDED values (0.1 ms). A tiny answer's TPOT of 0.2-0.7 ms is known to +-0.05 ms, so its limit moves by 7-25%. The precision the organizers compare at is unpublished. | either way | OPEN. Mitigation available: `python -m benchmarks.evaluation.official_like evaluate CAND --ref REF` lists passes that depend on the rounding (0 on the rc9 release runs). Proposed: report it in `final_run_gate.py` |
| C8 | `slo_eval.py:84` | Ratios run over the CANDIDATE's ids: reference requests the candidate did not run are not counted (a `loadgen --limit` / `--ids` subset can show 100%). The official client always lists every request it sent. | optimistic (low) | OPEN. Proposed: count reference ids missing from the candidate as errors, as gates.py does |
| C9 | `gates.py` (whole) | gates.py does not check what KIND of reference it is given (uncapped, BF16/BF16, prefix cache off, sequential, same GPU, same requests). `final_run_gate.py:24-45` checks all of it; `release_check.sh:59` takes `REF_RESULT` / `SINGLE_RESULT` from the operator. A capped or warm or other-GPU reference changes the limits. | either way | OPEN. Proposed: release_check.sh decides with `final_run_gate.py`, or gates.py reads the reference's provenance |
| C10 | `slo_eval.py:212` | `joint_excl_tiny_tpot` / `pass_excl_tiny_tpot`: a second reading that does not check the TPOT of answers <= 6 tokens. Reported next to the official reading; no gate uses it (`final_run_gate.py:54` uses `pass`). | optimistic if read as a verdict | OPEN (labelling only) |
| C11 | `single_run.py:33-41` | The reference runs every request on ONE long-lived server, one after the other: request 0 carries any lazy warm-up (larger reference TTFT = a looser limit for that request); later requests see a warm process. The organizers' "alone and cold" may mean a fresh server per request. | either way | OPEN (unpublished definition) |
| C12 | `loadgen.py:605` | `requests.jsonl` score not rounded (official: 4 decimals, `bench.py:183`); gates.py then compares an unrounded candidate with a rounded single-run reference. Difference <= 5e-5 per score. | none in practice | OPEN. Proposed: `round(r["score"], 4)` |
| C13 | `gates.py:67-68, 101` | A CANDIDATE TPOT reported as 0.0 ms made the SLO "unchecked" -> INVALID; officially 0.0 <= any limit. | pessimistic | FIXED `b4470ab` (a reference of 0.0 stays unchecked) |
| C14 | `gates.py:101`, `slo_eval.py:95` | An EMPTY answer without error (0 tokens, no first text) has no TTFT: gates.py UNKNOWN -> INVALID, slo_eval.py counts it under `no_reference` (misleading label) and not as attained. Official: unpublished (not an error for the client). | pessimistic | OPEN |
| C15 | `slo_eval.py:110-125` | `NAME=DIR@cold` derives a follow-up's cold TTFT from its book's first request (a shorter prompt): slightly stricter than a measured cold TTFT. | pessimistic | OPEN (diagnostic reference only) |
| C16 | `gates.py:77` | Candidate errors count as score 0 in the mean (the client's own accuracy leaves them out). Any error already invalidates. | none | as intended |

Every fix has a test in `tests/unit/test_gates.py` / `tests/unit/test_slo_eval.py` that fails on `35de7ca`.

## 3. Cross-check of the three readings on stored A100 runs

Read-only, on the 24 run pairs of `results/a100pod/20261211-*` that carry a `final_gate.json` (candidate + its
same-pod cold uncapped reference; `tasks.json` / `summary.json` tracked at `research/hx-final-1211@32d6990`,
`requests.jsonl` git-ignored and read from the main checkout), after the fixes above:

```
from benchmarks.evaluation import gates, slo_eval
from benchmarks.evaluation.official_like import validity
g = gates.evaluate(gates.load_run(c), gates.load_run(r), gates.load_run(r), gates.OFFICIAL)   # memory excluded
s = slo_eval.against(gates.load_run(c), gates.load_run(r))
v = validity.evaluate(validity.load_run_dir(c), validity.load_run_dir(r))
```

Result: identical verdicts on all 24 (22 VALID, 2 INVALID: rc5-final/release-official 59/60 and
rc6-val/release-burst-shuffled 58/60), identical joint SLO attainment and identical mean accuracy ratios (4 decimals). On the rc9 release runs `official_like` gives T2 60/60 at reference x1.0
and 54/60 at x0.8 (8.29x worst TTFT), the same as the recorded `final_gate.json`. This shows that the three tools agree
with EACH OTHER on our runs; it says nothing about the organizers' reference, scenario or aggregation (section 4).

## 4. Inputs, ranked by false-pass risk (not code; see `evaluator_parity_matrix.json`)

1. **Workload.** The private scenario is unpublished and is not the public sample (v1.3.5: 0.045 req/s officially, 42%
   of the sample's arrival bound). A pass on our presets is a pass on those presets only. v1.3.0: 60/60 on our runs,
   about 57% officially.
2. **Reference speed.** Our reference is stock vLLM uncapped cold on an A100 80GB PCIe pod; the organizers' Baseline
   setup and values are unpublished. A faster official reference shrinks every limit: rc9 T2 drops to 54/60 at x0.8.
   The only guard is the internal x0.8 sensitivity check (`final_run_gate.py:54`).
3. **Client host.** The official client parses every stream on one event loop; its delay is inside TTFT / TPOT. Our
   client runs on the pod host next to the server; the organizers' host and load are unknown.
4. **Short-answer TPOT.** For answers of a few tokens the official TPOT is (end of body - first text) / (n - 1): a
   matter of chunk coalescing on both sides (reference 0.3-0.7 ms/token), plus the 0.1 ms rounding (C7).

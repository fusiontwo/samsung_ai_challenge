# Release check of hermes:v1.3.2-rc11 (sha256:724b3ee4..., built from 70aff86), 2026-12-11 04:46-04:55 KST

Dev host (RTX 5080), from a clean checkout of 70aff86: tests PASS, git clean PASS, image label = HEAD PASS,
validate-image (DEV_CONFIG dev_submission_hostkv4) PASS 9/9 -> gates BLOCKED by design (DEV_CONFIG) -> **NOT PASSED**.

A100 gates, run separately with the tools of 70aff86 on the pod results of session 2 (`results/a100pod/20261211-s2`),
hardware **A100 80GB PCIe** (not the evaluator's 40GB card), reference = same-pod uncapped BF16, every request alone and
cold (`ref-cold`), as the official Q&A of 2026-12-10 defines it:

| run | artifact check (image itself, release mode) | features | official thresholds | internal thresholds (7x, 23.5 GiB, 0.98 / 0.80) |
|---|---|---|---|---|
| img-official-1 (cold start, 277 s to ready) | OK | ALL_ACTIVE | VALID | INVALID: en_sum_blank/14/1 TPOT 7.75x > 7x |
| fin-official-2 | OK | ALL_ACTIVE | VALID | INVALID: slo (one TPOT ratio over 7x) |
| fin-official-3 | OK | ALL_ACTIVE | VALID | VALID |

The internal 7x gate fails on 2 of 3 runs, each time on one short-answer TPOT ratio; the official 10x holds in all three.
The short-answer TPOT is dominated by vLLM's detokenizer priming in the API process, the same on the reference
(docs/research/hx_1211/root_cause.md). The release check is therefore NOT cleanly passed; a push needs the user's
explicit approval with this exception stated.

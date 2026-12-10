# The 14 questions before submitting hermes:v1.3.2-rc11 (2026-12-11 05:10 KST)

Image: `hermes:v1.3.2-rc11` = sha256:724b3ee440634182eefe3cf52fa5834dd8d9e157b21258e46225dfaf288cf089, built from 70aff86
(branch `stable/v1.3.2-rc11`, on GitHub). Every A100 number is from a RunPod **A100 80GB PCIe** (session 2, pod o2swrwozdxq6jc).
The evaluator's A100 40GB PCIe card is **NOT MEASURED**. Reference = uncapped BF16 baseline on the same pod, every request alone and
cold (official definition, Q&A 2026-12-10). Release check record: `artifacts/release_check/20261211-044601-rc11/`.

| # | Question | Answer | Evidence |
|---|---|---|---|
| 1 | Which defects behind the v1.3.0 failure were actually fixed? | **Defects D1, D3, D4, D6, D7, D8 are fixed and measured; the official cause is NOT DETERMINED.** D1: the pacing target follows the reference, not the server's own step. D3/D4: ready-first ordering and a 1.5 s cap on every step. D6: the sprint guard. D7: start as a non-root user. D8: the measured artifact is the image itself. | `docs/forensics/v130_official_failure/README.md` sections 4, 10, 11; production config of 70aff86 lines 9-99; img-uid3 (uid 12345, ready after 100 s); artifact check OK on 3 sample runs |
| 2 | Is the TPOT pacing error completely fixed? | **For answers of 9 tokens or more: yes on every measured workload. For answers of 8 tokens or fewer: no.** Answers of 9+ tokens stay at or below 3.22x the reference TPOT (burst; sample <= 1.55x). Every ratio above 4x is an answer of 8 tokens or fewer, where vLLM's detokenizer priming makes the client's TPOT 0.2-0.4 ms on both servers. On those answers the worst official-client ratio is 7.75x, within the 10x limit but above the internal 7x. | `root_cause.md` section 4; split by answer length below |
| 3 | How much less does a long prefill block decode? | Step cap 1.5 s on every step (v1.3.0: unbounded without decodes). Decode-only time blocked behind KV pacing: 49.8 s on the rc11 burst against 62.2 s for v1.3.0 (same pod). The internal target of 5-6x is not reached on short answers (question 2). | `results/a100pod/20261211-s2/{w03s-cand,v130-w03s}/critical_path.txt` |
| 4 | Does the short-answer sprint harm other requests' SLO? | **Not seen in 7 rc11 runs:** joint SLO 100% in each. The guard counts the step that decodes the paused request. Not tested with many concurrent long answers near their own limit. | slo_eval of the 7 runs; production config line 17 |
| 5 | How much less sibling starvation? | **NOT MEASURED as a separate quantity.** Indirect evidence: returning books (ilv) 60/60 with 4.65M prompt tokens restored from the host tier and 0 recomputed. | ilv-cand metrics |
| 6 | How much less preemption and recomputation? | 0 preemptions and 0 recomputed tokens in all 9 runs of session 2, v1.3.0 included. On the 12-10 pod v1.2.2 had 171K recomputed tokens. rc11 removes no further work here because there is none left. | metrics.prom of each run |
| 7 | Does it pass when the reference gets faster? | **No, not reliably.** Burst passes at reference x1.0 / 0.9 / 0.8 / 0.7 / 0.6: 60 / 60 / 54 / 41 / 35 of 60. Returning books: 60 / 60 / 59 / 54 / 52. A reference about 10% faster than ours is the measured limit. | slo_eval sensitivity rows, session 2 |
| 8 | Is the SLO held under different arrival patterns? | **Yes on the 5 measured patterns** (official sample, returning books, compound bursts, burst of 60, no reuse): 100% each. **No under MODEL sustained no-reuse overload:** 90% at 0.07 req/s, not measured. | session 2 table; ctrl_sim PN |
| 9 | Was the submitted image itself validated on an A100? | **Yes, on an A100 80GB PCIe**: release-mode overlay of this image id, features ALL_ACTIVE, start-up 277 s cold / 100 s warm (limit 900 s). **Not on the 40GB card.** | artifact_check on img-official-1, fin-official-2/3 |
| 10 | Are kernel and scheduler settings identical to the measurement? | **Yes:** the runs used the image's own baked config (no override), the same image id is what would be pushed, and it is not rebuilt. | artifact_check "config v1.3.2-parity", image id 724b3ee4 |
| 11 | Is official accuracy kept? | Yes on the measured sets: mean 0.995-1.005 and min 0.824-0.955 across the 7 runs (thresholds 0.95 / 0.60). The independent held-out set was **NOT MEASURED** for rc11 (v1.3.0: min 0.2 on a model tie). | session 2 table |
| 12 | Was the fastest VALID system chosen? | **Among the measured builds, yes.** rc11 equals v1.3.0 in throughput at equal output length (0.252 / 0.251, MODEL normalisation) and has the larger SLO margin. Native MTP was not valid (57/60). MTP-W is **NOT MEASURED** on an A100 and RULE_UNCERTAIN. | `root_cause.md` section 1; EXPERIMENTS EXP-085..087 |
| 13 | What risks remain for the next official evaluation? | (a) The cause of the 57% is unknown, so its workload may contain sustained load without reuse; MODEL: rc11 90% there. (b) Short answers at 7-8x on the 80GB card, with a different margin on the 40GB card. (c) A reference faster than ours by more than ~10%. (d) Held-out accuracy not measured for rc11. (e) The internal 7x gate is open on 2 of 3 sample runs. | above |
| 14 | Was GPU money used efficiently? | Partly. Session 1: 28.3 min. Session 2: ~157 min, ~5.5 $. About 35 s were lost to a wrong queue path. The full-prompt MTP runs (~25 min) answered the throughput question negatively, and their trace found the cause. The pod was OFF during all analysis and development (0 pods at 03:52 KST). | AGENTS.md 12-10 22:30 / 12-11 04:02 |

## TPOT ratio by answer length (simple formula (e2e - TTFT) / (n - 1) against `ref-cold`; the official client's own numbers are in gates)

| run | answers of <= 8 tokens (20) | 9-64 tokens (30) | > 64 tokens (10) |
|---|---:|---:|---:|
| img-official-1 | 8.40x | 1.09x | 1.55x |
| fin-official-2 | 7.73x | 1.09x | 1.50x |
| fin-official-3 | 7.20x | 1.06x | 1.49x |
| burst (w03s-cand) | 8.27x | 1.01x | 3.22x |
| compound bursts (mmpp-cand) | 4.77x | 1.12x | 3.01x |
| returning books (ilv-cand) | 2.92x | 1.26x | 2.87x |
| v1.3.0 burst (v130-w03s) | 6.13x | 1.02x | 3.67x |

## Verdict

`release_check.sh` from 70aff86: tests, git, label, validate-image PASS; gates BLOCKED on the dev host by design. The A100 gates
are VALID under the official thresholds 3/3 and VALID under the internal thresholds 1/3. The check is **NOT cleanly passed**, so
a push needs the user's explicit approval with these exceptions stated. Nothing in this list is a YES without a measurement
behind it; the rows marked NOT MEASURED stay open.

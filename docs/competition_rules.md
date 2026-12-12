# Competition rules — pinned snapshot

Sources read on 2026-12-04 (KST). No page shows a last-updated date. If the official site and this file disagree,
**the official site wins**: re-read it before every submission.

| Source | Version pinned |
|---|---|
| https://aisystemchallenge.github.io/ (/rules, /challenge, /timeline, /submission) | read 2026-12-04, no version marker |
| https://github.com/AISystemChallenge/2627 | commit `ef2c45b33f88582ecc296211ed95f9ffb8bc8eb6` (2026-12-01), vendored unmodified in `third_party/official_challenge/2627` with sha256 sums in `2627.SHA256SUMS` |
| https://huggingface.co/Qwen/Qwen3.5-9B | revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` (lastModified 2026-03-02) |

## Hardware and isolation (evaluation server)
- 1× NVIDIA A100 40GB PCIe 4.0 x16. **GPU memory cap 24GiB including model weights.**
  How the cap is enforced is not published. The official example entrypoint sizes vLLM from
  `torch.cuda.mem_get_info()` free memory minus 1GiB, which suggests the evaluator makes only ~24GiB free at start.
- 2× AMD EPYC 7543 (32 cores each), 1,024GiB host RAM.
- No internet; only the evaluation client can connect; container runs with `--cap-drop ALL`.
- Model: Qwen3.5-9B BF16, mounted **read-only at `/model`**; must not be in the image.
- Ready = `GET /v1/models` succeeds **and** a 1-token generation succeeds.

## Interface
- Listen on `0.0.0.0:${PORT}`; `GET /v1/models` (model id = `SERVED_MODEL_NAME`), `POST /v1/completions` with `stream=true` SSE.
- Env: `MODEL_PATH=/model`, `SERVED_MODEL_NAME=submission`, `PORT=8000`.
- The client sends `{"model","prompt","max_tokens","temperature":0.0,"stream":true}`. The prompt is **already chat-templated**
  (`apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`), so the server must not template again.
- The client counts output tokens itself with the official tokenizer (`encode(output, add_special_tokens=False)`); server `usage` is ignored.
- The client records TTFT at the first SSE chunk whose `choices[0].text` is non-empty; E2E at stream end.
  TPOT = (done − first_token)/(output_tokens − 1), undefined when output_tokens ≤ 1.

## Scoring
- Accuracy: per-request ROUGE-Lsum F1 (`rouge_score` `rougeLsum`, no stemmer) vs gold.
  Baseline = A100, Qwen3.5-9B, BF16 weights, BF16 KV.
  - Mean F1 ≥ 95% of the workload's baseline mean.
  - Each request's F1 ≥ 60% of that query's baseline F1. (The ranking-eligibility list on the rules page only repeats the 95%
    condition; we treat **both** as binding.)
- SLO: TTFT and TPOT thresholds = 10× the values measured in an interference-free Single Run. Threshold values are not published.
- Ranking: among submissions with **zero errors** (HTTP error, disconnect, timeout, OOM), accuracy pass and SLO pass, highest QPS wins.
  The official client computes `req_throughput = successful_requests / (last_done − start)`.
- Results are provisional until reproducibility and compliance checks.

## Sample workload (public; the private one is different)
- 10 books from InfiniteBench `longbook_sum_eng` (dataset revision `90f0394333616266d9fe85824ceaf505093cbaa5`), ids
  5, 14, 32, 39, 43, 48, 86, 114, 134, 147.
- Per book, 6 requests, all starting with the **same** system prompt + book: 1 summary (`max_tokens=1200`),
  3 next-sentence (`max_tokens=128`), 2 fill-in-the-blank (`max_tokens=128`).
- 60 requests, Poisson arrivals at 0.1 req/s, seed 20261201; requests of one book arrive consecutively.
- The site says the sample scenarios send requests of "hundreds of thousands of tokens"; the private scenarios are undisclosed.

## Allowed
- Any serving framework; changing scheduler, memory manager, attention backend; custom CUDA/Triton kernels.
- All KV cache management: paging, prefix caching (during request processing), CPU offload, **KV quantization**, eviction,
  chunked prefill, admission control — provided the accuracy condition holds.
- CPU offload of weights and KV cache to host memory within the container memory limit.
- Open-source libraries (LMCache, FlashInfer, …) with source and license acknowledged.

## Forbidden
- Changing the model, additional training or distillation, **a separate draft/proxy model**.
- Changing weight precision (BF16 fixed): no weight quantization or pruning.
- Precomputation tied to evaluation problems: response caching, precomputed KV caches in the image, hard-coded answers.
- Ignoring or changing request parameters (prompt, max_tokens, temperature); faking streaming timing (dummy first tokens).
- Circumventing the GPU memory cap (UVM/managed memory, hiding usage in another process).
- Multiple GPUs, external nodes or networks; tampering with the evaluation client or harness or with measured values.
- Sharing code with other teams during the competition.

## Official Q&A, confirmed 2026-12-10 (relayed by the user at ~21:30 KST; the text of the answers is not in this repo)
These answers override anything below or elsewhere in the repo that says otherwise.
1. **SLO reference** = the organizers' **Baseline**, each request run **alone and cold**. The Baseline has **no 24 GiB
   GPU memory cap**. -> our reference is stock vLLM, BF16 weights / BF16 KV, uncapped, prefix cache off, one request
   at a time, on the same GPU: `configs/baseline/ref_bf16_uncapped_cold.yaml`. A reference measured under the 24 GiB
   cap is not the official one.
2. **Warm cache is not an official SLO condition.** A cache-hit follow-up is judged against its own cold single run.
3. **The SLO is judged per request** (TTFT and TPOT of each request against 10x its own reference values).
4. **Allowed: native MTP speculative decoding**, and **candidate tokens taken from the request's own prompt or output
   and verified by the designated model** (prompt lookup / n-gram). A separate draft model stays prohibited.
5. **Allowed: BF16 embedding table offloaded to the CPU.**
6. **Allowed: calibration files** made from public, general data unrelated to the evaluation data.
7. **Evaluator:** 512 GiB CPU memory, 512 GiB shm, 1 TB NVMe, NVIDIA driver 590.48.01, no GPUDirect Storage; the
   container must be ready within **15 minutes**; the **24 GiB cap applies from initialization** through the run.
8. **Accuracy metric = ROUGE-Lsum F1.** (Checked 2026-12-10: every internal client scores with the unmodified official
   `sample_workloads.score()` = `rouge_scorer.RougeScorer(["rougeLsum"], use_stemmer=False)`, F-measure, maximum
   over the references when there are several: `bench.py`, `benchmarks/official/single_run.py`,
   `benchmarks/stress/loadgen.py`; `gates.py` and `slo_eval.py` read those scores.)
9. Not explicitly allowed, therefore kept out of every official candidate: sparse / approximate attention,
   activation INT8, DFloat11-style weight compression.

## Official Q&A board, read in full 2026-12-12 18:10 KST
Source: https://aisystemchallenge.github.io/qna/ = giscus = GitHub Discussion #1 of
`AISystemChallenge/AISystemChallenge.github.io` (24 threads, read with `gh api graphql`; raw dump not kept in git).
Organizer answers come from the account `AISystemChallenge`. Cited by discussion-comment id
(`https://github.com/AISystemChallenge/AISystemChallenge.github.io/discussions/1#discussioncomment-<id>`).
The 12-08 re-audit line below ("/qna/ has no entries") was wrong: answers existed from 12-02 on (the widget had not
been read through the API then).

**New on 2026-12-12 (17:08-17:54 KST):**
| # | Question (thread) | Organizer answer | What it means for us |
|---|---|---|---|
| N1 | Buffer the first N (e.g. 4-8) generated tokens and send them as ONE SSE chunk; all real tokens, TTFT grows accordingly (20303414) | **Allowed** (20336450, 17:54) | OPEN-CHUNK (compliance row 15a, candidate v1.3.6-rc10-chunk): short answers (<= 7 tokens) arrive in one chunk, so their TPOT no longer depends on how the stream coalesces; every TPOT numerator shrinks, TTFT grows by the time of tokens 2-8 |
| N2 | Is the final (2027-01-08) QPS measured on the leaderboard scenario or a separate one? (20295524) | "Additional validity verification **based on the existing scenario**" (20336324) | Optimise for the leaderboard scenario; robustness of validity (repeatability, SLO margins) matters at the final check |
| N3 | Show each team's QPS on the leaderboard (our question, 20290764) | Each team receives **its own QPS and the QPS of the team directly above** by e-mail (20336033) | Target = the next team's e-mailed QPS; no public QPS column |
| N4 | RL for scheduling / memory management without changing the model (20280469) | "Optimisation that preserves the model's integrity is allowed" (20336168) | Learned or tuned schedulers are fine; nothing changes for the model rules |
| N5 | Image pushed as an OCI index with attestation failed "pull/digest verification"; do failed evaluations count? (20292309) | Images not pushed as in the Submission Guide are not guaranteed; **evaluations that fail by error count toward the 1/day limit** (20336202) | Keep the push path that worked for v1.3.5 (verify_pushed_identity.sh); a failed push still spends the day's slot |
| N6 | Top-N for the presentation stage / which submission counts (20288107, 20290089) | "See the stage-2 / stage-1 notices" (20335875, 20335894) | No new information here |

**Earlier answers (12-02 .. 12-10), the sources of the "relayed 2026-12-10" list above:**
- SLO per request; thresholds from the **Baseline's** single run (20071707, 20127248 items 1-2); single run **cold**
  (no prefix cache from earlier requests) (20071707 item 6); **no GPU cap** for the threshold runs (20254024).
- Native MTP of the checkpoint allowed (20071707 item 3); candidates from the request's own prompt/output verified by
  the model allowed (20127248 item 9); BF16 embedding table on CPU allowed (20127248 item 10); calibration files
  allowed (20104823).
- Container ready within 15 min (20071707 item 7); host memory / shm 512 GiB (20071707, 20127248); driver 590.48.01;
  the 24 GiB cap applies to every phase (20127248); NVMe 1 TB, container filesystem, no GDS (20276668); `--read-only` and
  non-root `--user` are NOT applied (20127862 item 1-1).
- Accuracy per request (20071707 item 5); metric ROUGE-Lsum F1 (20128178).
- Not answered / declined: arrival process and rate (20071707 item 1), how the cap is measured (item 4), short-output
  TPOT floor (20072948), activation INT8 / block-sparse prefill / mapped host memory (20199342: "no further details"),
  DFloat11-style lossless weight compression ("allowed within the Rules, but inappropriate items found in review can
  exclude a team from awards", 20278081: not a permission, kept out of candidates), `--language-model-only`
  (20308852: no answer yet; golden already uses it).

## Open questions (send to organizers via /qna before relying on these)
1. ~~Is the model's built-in MTP head allowed?~~ **Answered 2026-12-10: allowed** (Q&A item 4 above), as is
   prompt lookup. The launcher guard allows exactly these methods (`launch.check_speculative`).
2. Is the per-request 60% floor part of ranking eligibility? (We assume yes.)
3. How is the 24GiB cap measured (NVML per-process, total used, cgroup)? Does pinned host memory mapped into the GPU
   address space (zero-copy UVA, used by vLLM `--cpu-offload-gb`) count as circumvention? **Decision: we do not use UVA
   zero-copy weight access in submissions; host-side data reaches the GPU only through explicit copies.**
4. ~~Container host-memory limit~~ **Answered 2026-12-10:** 512 GiB CPU memory and 512 GiB shm (Q&A item 7).

## Timeline (KST)
- Stage 1 online: 2026-12-01 14:00 → 2027-01-02 23:59:59.
- Public leaderboard 2026-12-10 10:00 → 12-20 23:59:59; private leaderboard 12-21 → 2027-01-02.
- Stage 1 results 2027-01-08; Stage 2 offline presentations (top 8) 2027-01-17, Pyeongchang. Final = Stage-1 QPS + presentation.

## Submission
- `docker push ghcr.io/fusiontwo/fusiontwo1ssai:<new-tag>`; each **new** tag = 1 submission (also when evaluation fails).
  `latest` and `aisc-registration` never submit; re-pushing an existing tag does not resubmit.
- At most 1 per team per day, reset 00:00 KST. The team's record is its best valid QPS.
- v1.0.0 (busybox placeholder) was submitted 2026-12-04 01:57 KST and used that day's quota.
- **Never push a new tag without the user's explicit approval** (see AGENTS.md).

## Re-audit 2026-12-08 22:00 KST
- /rules/ "최종 수정일: 2026년 12월 4일 14:00 KST" (unchanged since our read). Official repo: still only commit ef2c45b
  (2026-12-01); client/bench.py and sample_workloads.py unchanged. /qna/ has no entries [WRONG: corrected 2026-12-12, see the Q&A board section].
- Not published anywhere: how the 24 GiB cap is measured; whether the single-run TTFT/TPOT reference is cold or warm
  (prefix cache) per request; the private workload's size / rate / tasks. We therefore gate against BOTH a warm
  (configs/baseline/ref_bf16_uncapped.yaml) and a cold (ref_bf16_uncapped_cold.yaml) BF16 single run.
- /challenge/: gpu-memory-utilization must be derived from memory free at startup (our launcher does).
- Metric text discrepancy: criteria say "ROUGE-L F1", README workload section and code use rougeLsum (we use the code).

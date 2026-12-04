# HERMES design (living document)

## Objective and the measured shape of the problem
- Objective: max valid QPS = completed requests / wall time, subject to zero errors, ROUGE gates and TTFT/TPOT ≤10×
  single-run, peak GPU ≤24GiB.
- Workload facts (official sample, `docs/model_analysis.md §4`): long shared prefixes (71K–209K tokens, 6 requests
  each, 83% of input tokens reusable), small decode volume. **Cost = prefill of unique prefix tokens + duplicated
  prefill + queueing**, not decode.
- Capacity facts (§3): under 24GiB, BF16 KV with on-GPU weights cannot hold the longest sample prompt.

## Architecture
```
client ─HTTP/SSE─▶ vLLM API server (unchanged OpenAI protocol, no re-templating)
                     │
                     ▼
         EngineCore: Scheduler ◀── hermes.scheduler.prefix_defer (S3)        [flag prefix_defer]
                     │             hybrid KV manager (align mode: KV blocks + GDN checkpoints)
                     ▼
         GPU worker: Qwen3.5 (nvidia impl) ◀── hermes embed_on_cpu (pinned table + ring of staging buffers) [flag embed_on_cpu]
                     │
         launcher: YAML config ─▶ compliance guard ─▶ memory plan (cap, margin, free memory) ─▶ exec vllm serve
```
All HERMES behaviour lives in a vLLM general plugin (`hermes.engine.vllm_plugin:register`) loaded in every vLLM
process; each feature is env-flagged from the config, so baseline and ablations run from the same image.

## Feature A — hybrid-state coordinated caching
- Uses vLLM align mode (KV blocks of 576/1088 tokens with a GDN checkpoint per block slot).
- Verified on the dev GPU: sequential same-book requests hit 143,616 of ~144.6K tokens (132 FP8 blocks).
- Gap: a request arriving while the shared prefix is still being prefilled has no usable GDN checkpoint → handled by S3.
  Measured (EXP-002): stock vLLM rarely hits this gap because one cold prefill fills the 8192-token step budget and
  serialises later arrivals. It becomes real as soon as prefill is shared between requests (EXP-003: per-step cap
  2048 → cached fraction 0.825 → 0.414, 3.4× prefill work); S3 restores 0.825 exactly.
- Next: checkpoint retention interval chosen by measured recompute cost; host tier (OffloadingConnector) evaluation.

## Feature B — KV precision
- Production candidate: FP8 e4m3 KV (FlashInfer backend on SM80; FA2 has no FP8).
- To evaluate on A100 against the BF16 reference: fp8, `turboquant_k8v4`, `int8_per_token_head`, and BF16 KV with
  host embedding (237K-token pool, max_model_len auto). Gate: mean ratio ≥0.98 (internal), min ≥0.80.

## Feature C — memory
- Host embedding table: −1.89 GiB GPU. Explicit copy path: per step D2H of token ids (sync) + CPU gather + async H2D
  from a ring of pinned buffers (a buffer is reused only after its copy's event completed).
- Open: allocator slack (1.41 GiB reserved vs 0.75 GiB peak activations) and non-torch growth during warmup;
  candidates `--kv-cache-memory-bytes` (deterministic) or smaller `max_num_batched_tokens`.

## Feature D — scheduling (S3 implemented and validated as a mechanism; S5–S7 planned)
- S3 in-flight prefix deferral: see `src/hermes/scheduler/prefix_defer.py` docstring for policy and safety argument.
- The real cost in the sample workload is head-of-line blocking: cached 128-token requests wait 7–38 s behind a cold
  70K–145K-token prefill (EXP-002/003). A static cap is not the answer (EXP-003). S3 makes sharing safe, so the next
  step is a **cache-aware prefill budget split** (S5): reserve part of each step for requests whose remaining
  uncached work is small, with S3 preventing duplicate cold prefills; gate on TTFT/TPOT SLO proxies.
- S5 implemented (`src/hermes/scheduler/ready_reserve.py`, EXP-007): TTFT of cached short requests −30%, no extra
  prefill work, but TPOT of requests decoding next to a cold prefill rises (max 2.1 s ≈ 9× single run on the dev GPU).
- S6 (next): TPOT guard. While any request decodes, cap prefill tokens per step so the mixed step time stays below a
  budget derived from the single-run TPOT. On the A100 this matters even for stock settings: a mixed step with an
  8192-token chunk at 100K+ context is estimated at ~0.5–1 s vs a ~20–30 ms decode-only step.

## Correctness argument for S3
Deferral changes only *when* a request is scheduled, never its tokens: prompt/max_tokens/temperature untouched;
the request is skipped for a step and re-queued at the front (vLLM `skip_request`). Setting the owner's
`shared_prefix_boundary` only adds a chunk stop at a block boundary (vLLM already does this for detected junctions);
the GDN state cached there is the exact state after that prefix. Starvation bound: `HERMES_PREFIX_DEFER_MAX_S`.

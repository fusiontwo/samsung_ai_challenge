# Compliance matrix

Every feature that can be switched on in a submission config must have a row here. Status: ALLOWED (rules say so),
ALLOWED* (allowed, accuracy must be verified), PROHIBITED, UNCLEAR (disabled until the organizers answer).
"Enforced by" names the check that fails the release when the row is violated.

| # | Technique / behaviour | Rule reference | Status | Our setting | Enforced by |
|---|---|---|---|---|---|
| 1 | BF16 weights, unchanged | "모델 weight 정밀도 변경 (BF16 고정)" prohibited | REQUIRED | `dtype=bfloat16`, no `quantization` arg | `tests/compliance/test_configs.py` (forbidden keys), `scripts/release_check.sh` |
| 2 | Weight quantization / pruning / sparsification | prohibited | PROHIBITED | never | same as 1 |
| 3 | Separate draft / proxy model, EAGLE heads from another checkpoint | prohibited | PROHIBITED | never | `speculative_config` forbidden key |
| 4 | Built-in MTP head (self-speculative) | not mentioned | UNCLEAR | **disabled** | `speculative_config` forbidden key until a written answer is in `docs/competition_rules.md` |
| 5 | KV cache quantization (FP8/INT8/…) | allowed under accuracy condition | ALLOWED* | per config; must pass accuracy gates vs BF16 reference | `benchmarks/evaluation/gates.py` |
| 5a | K3: decode-time KV block eviction for long-output requests (decode attends to the kept 1088-token blocks: first, top-scored + uniformly spread, last; dropped blocks are released) | "KV cache 관리 (paging, prefix caching, CPU offload, KV quantization, eviction 등)" allowed if the accuracy condition holds | ALLOWED* | `kv_compress` flag (v3 candidate, dev only so far); thresholds from runtime signals only (prompt length, max_tokens, attention mass) | accuracy gates vs BF16 reference; `HERMES_KVC_AUDIT` safety audit; `tests/correctness/test_kv_compress.py` |
| 6 | Prefix caching during request processing (incl. hybrid GDN-state checkpoints) | allowed | ALLOWED | on | cache is empty at start (no files mounted, no image-baked KV): `tests/compliance/test_image.py` |
| 7 | KV / state CPU offload, hierarchical cache in host DRAM | allowed within container memory | ALLOWED | per config | host RSS recorded by stress tests |
| 8 | Weight CPU offload with explicit copies (e.g. embedding table lookup on CPU) | "CPU offload (가중치 · KV cache) 허용" | ALLOWED | `embed_on_cpu` flag | accuracy + memory gates |
| 9 | Weight access via zero-copy UVA (pinned host memory mapped into GPU, e.g. vLLM `--cpu-offload-gb`) | CPU offload allowed, UVM prohibited; zero-copy UVA not named | UNCLEAR | **local dev only**, never in `configs/production` | `cpu_offload_gb` forbidden key in production configs |
| 10 | UVM / `cudaMallocManaged` / hiding memory in another process | prohibited | PROHIBITED | never | grep check in `tests/compliance/test_sources.py` |
| 11 | Peak GPU memory ≤ 24GiB including weights | hard limit | REQUIRED | target ≤ 23GiB | NVML peak sampler in benchmarks, `--memory-cap-gib` in launcher |
| 12 | Chunked prefill, scheduling, admission control (queueing, never rejecting valid requests) | allowed | ALLOWED | on | zero-error gate |
| 13 | Custom CUDA/Triton kernels, attention backend choice | allowed | ALLOWED* | per config | numerical tests in `tests/correctness` |
| 13a | SEG-FA2: FP8 KV storage, prefill attention computed in BF16 by FlashAttention-2 after per-segment dequantization, exact LSE merge (same KV values, same math; only summation order differs) | custom kernels / attention backend allowed | ALLOWED* | `seg_fa2` flag (v3 candidate); online A/B keeps FlashInfer unless SEG is >=3% faster and outputs agree | `benchmarks/kernels/seg_fa2_bench.py` (error vs fp32 reference), accuracy gates |
| 13c | LL-DCE: final-layer dead-compute elimination (layer 31 prefill attention computed only for the rows vLLM samples; the other rows' attention output is never read; KV written for all rows) | custom kernels / scheduling allowed; exact (computed rows bit-identical) | ALLOWED | `lldce` flag (v1.0.3); paused while any request needs prompt logprobs | `tests/correctness/test_last_layer_dce.py` |
| 5b | KVX (K3-exact): released KV blocks kept in pinned host memory and attended exactly on the CPU, LSE-merged with the GPU tail (explicit DMA copies only, no UVA) | KV CPU offload allowed | ALLOWED | `kv_exact` flag, OFF (A100 model: net negative at 1 socket) | `tests/correctness/test_kvx.py`, startup self-check |
| 13b | Approximate / sparse prefill attention (skipping key blocks, e.g. MInference, XAttention, page-sparse). HERMES SPA: for prefill chunks with >= 32K cached context, rows [0, c-1024) attend sink + local 4K + the key blocks that carry >= 95% of the sampled attention mass per query head; the last 1024 rows of every chunk, decode, the stored KV and weights are unchanged | not named; changes attention math (not weights, not KV storage) | UNCLEAR (GRAY) | `spa` flag: dev configs and the candidate `configs/candidates/v5_spa.yaml` only (user directive 2026-12-08: develop it); never in production without the user's explicit release approval; organizer question open | launcher guard (`spa` needs `dev_only` or `gray_ack`), `tests/compliance/test_configs.py::test_spa_gray_guard` (no SPA in production), accuracy gates vs BF16 reference, `tests/correctness/test_spa.py` |
| 14 | Changing / ignoring prompt, max_tokens, temperature, stop behaviour | prohibited | PROHIBITED | server forwards the request unchanged; no chat template re-applied | `tests/compliance/test_api.py` |
| 15 | Dummy / early tokens, fake streaming timing | prohibited | PROHIBITED | every SSE chunk carries generated text | API test asserts the concatenated stream equals the detokenized output |
| 16 | Response caching, answer hard-coding, precomputed KV in the image | prohibited | PROHIBITED | none | image layer scan (`make validate-image`) for model/data files |
| 17 | Multiple GPUs / external nodes / network | prohibited | PROHIBITED | `CUDA_VISIBLE_DEVICES` single device, offline env vars | `make validate-image` runs with `--network none` |
| 18 | Retrying failed requests to hide errors, dummy responses | spirit of zero-error rule | PROHIBITED | none | code review |
| 19 | Model in image, gold answers, tokens/credentials in image | prohibited / hygiene | PROHIBITED | none | `scripts/validate_image.sh` |
| 20 | Using evaluation-client data to tune policies | prohibited (precomputation) | PROHIBITED | policies use runtime signals only; tuning uses held-out sets | design review in `docs/design/` |

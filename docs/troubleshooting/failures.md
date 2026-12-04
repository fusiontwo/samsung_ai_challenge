# Failure log

Format: ID · where · command/config · symptom · root cause (verified?) · fix · regression check.
Environment for all entries so far: dev host yereum-PC, RTX 5080 16GB (SM120), driver 580.178.04, image
`vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd…` (+ hermes plugin), model rev c202236.

## FAIL-0001 — embed_on_cpu patch did not apply
- Config: `configs/experiments/dev/dev_submission.yaml` (commit before plugin fix).
- Symptom: plugin logged "patch installed" in the engine process, yet "Model loading took 10.67 GiB" (expected 8.78)
  and the patched `load_weights` never ran.
- Root cause (verified): vLLM 0.34 resolves `Qwen3_5ForConditionalGeneration` to the platform implementation
  `vllm.models.qwen3_5.nvidia.model`, not `vllm.model_executor.models.qwen3_5` (found by wrapping
  `DefaultModelLoader.load_weights` and printing `type(model)`).
- Fix: patch every implementation listed in `QWEN35_IMPLS`. Logging switched to stderr because vLLM reconfigures logging.
- Regression: "Model loading took 8.78 GiB", KV pool 2.80 → 4.69 GiB; API tests pass.

## FAIL-0002 — 262144-token context rejected on the dev GPU
- Symptom: `ValueError: … 4.15 GiB KV cache is needed … available 2.78/2.29 GiB`.
- Root cause (verified): 16GB device; extensible KV cache re-sizes after warmup and reserves 1.41 GiB for transient
  activations (0.75 GiB real peak) plus non-torch growth during warmup (~1.7 GiB on SM120, FlashInfer/cuBLAS workspaces).
- Fix: dev configs offload more decoder layers. **Open for A100:** measure non-torch growth and allocator slack there;
  consider `--kv-cache-memory-bytes` (deterministic sizing) or `expandable_segments` to recover the slack.

## FAIL-0003 — UVA (`--cpu-offload-gb`) prefill takes minutes per chunk
- Symptom: first 144K-token prefill made no visible progress for >8 min; `nvidia-smi dmon`: SM 100%, DRAM 1–2%,
  PCIe RX ~37–40 GB/s.
- Root cause (verified by the counters): zero-copy weights are re-read over PCIe for every GEMM tile row; with
  M=8192 tokens per chunk the traffic is many times the 8GB offloaded.
- Fix: dev configs use `--offload-backend prefetch` (explicit async H2D of whole layers). UVA weight access was already
  excluded from submissions on compliance grounds; this adds a performance reason.

## FAIL-0004 — prefetch offloader + CUDA graph capture
- Symptom: `CUDA error: capturing stream has unjoined work` during graph capture.
- Fix: dev configs set `enforce_eager: true`. Dev latency numbers are therefore not comparable to graph-mode numbers.

## FAIL-0005 — dev BF16/BF16 reference does not fit 160K tokens
- Config: `configs/experiments/dev/dev_ref_bf16.yaml` (GPU embedding, BF16 KV, max_model_len 160000).
- Symptom: `ValueError: … max seq len (160000), 5.04 GiB KV cache is needed … available KV cache memory (4.43 GiB)`
  during `finalize_extensible_kv_cache`.
- Root cause (verified): same capacity squeeze as FAIL-0002 with the 1.89 GiB embedding on GPU.
- Fix: reference uses `embed_on_cpu: copy` (bit-exact gather of the same BF16 rows; weights and KV stay BF16).
  The A100 reference (`configs/baseline/ref_bf16_uncapped.yaml`) keeps the embedding on GPU.

## FAIL-0006 — local image `hermes:dev` carried a stale plugin
- Found by: validate-image with the production config in graph mode: "Model loading took 10.67 GiB" (host embedding
  not applied); installed `vllm_plugin.py` lacks `QWEN35_IMPLS` (md5 differs from `src/`).
- Root cause (verified): the image was built before the FAIL-0001 fix; dev experiments mounted `src/` via PYTHONPATH,
  so they ran current code, but the image itself was never rebuilt. EXP-001..005 results are unaffected.
- Fix: validate-image now fails if the installed `hermes` package differs from `src/` (`plugin_matches_source`);
  release-check already requires the image revision label to equal HEAD. Image rebuilt from a clean commit.

## FAIL-0007 — validate-image data scan false positives from the base image
- Symptom: `fs_no_model_data` FAIL on `compressed_tensors/.../hadamards.safetensors` and a vLLM example `.jsonl`.
- Root cause: both ship in `vllm/vllm-openai:v0.34.0`; neither is weights nor evaluation data.
- Fix: exact-path allowlist `scripts/validate_allowlist.txt` with justification (`validate_allowlist.README`).

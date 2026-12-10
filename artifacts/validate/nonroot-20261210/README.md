# Non-root uid check (CPU only, 2026-12-10 13:10-13:18 KST)

`docker run --rm --network none --cap-drop ALL --user 12345:12345 --entrypoint bash IMAGE -c '. <(grep -v "^exec "
/opt/hermes/entrypoint.sh); python3 -c "import flashinfer, vllm.models.qwen3_5.nvidia.model, hermes.engine.vllm_plugin"'`
(the check `nonroot_imports` of `scripts/validate_image.sh`).

| image | entrypoint | result |
|---|---|---|
| `hermes:v1.3.0` (sha256:62987ac7..., the pushed image) | as shipped | FAIL: `PermissionError: [Errno 13] Permission denied: '/.cache'` |
| `hermes:v1.3.0` | new `docker/hermes/entrypoint.sh` mounted | PASS |
| `hermes:v1.3.1-rc2` (sha256:91a9efa1..., built from 7daac2f, local only) | built in | PASS (HOME=/tmp); launcher dry-run reads the production config `v1.3.0-exact` |

Not tested: a server start under a non-root uid (needs a GPU; the dev GPU was held by another project), a read-only
root filesystem. The GPU checks of `make validate-image` have NOT been run on `hermes:v1.3.1-rc2`.

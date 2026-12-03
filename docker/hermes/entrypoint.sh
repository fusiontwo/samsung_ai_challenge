#!/usr/bin/env bash
# Evaluator contract: MODEL_PATH (/model, read-only), SERVED_MODEL_NAME (submission), PORT (8000), 0.0.0.0.
set -euo pipefail
export MODEL_PATH="${MODEL_PATH:-/model}" SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-submission}" PORT="${PORT:-8000}"
# Caches must be writable even with a read-only /model and --cap-drop ALL.
export HOME="${HOME:-/tmp}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/.cache}" \
       VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-/tmp/.cache/vllm}" TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/.cache/triton}"
exec python3 -m hermes.server.launch --config "${HERMES_CONFIG}"

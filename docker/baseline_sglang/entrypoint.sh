#!/usr/bin/env bash
# SGLang baseline under the 24GiB cap: mem-fraction-static is a fraction of *total* memory, so it is computed
# from the free memory at start (same rule as the official vLLM example), capped at MEM_CAP_GIB-1GiB.
set -euo pipefail
export HOME="${HOME:-/tmp}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-/tmp/.cache}"
FRAC=$(python3 -c "
import os, torch
free, total = torch.cuda.mem_get_info()
cap = float(os.environ.get('MEM_CAP_GIB', '24')) * 2**30
print(f'{max(0.05, min(0.90, (min(free, cap) - 2**30) / total)):.3f}')")
exec python3 -m sglang.launch_server --model-path "${MODEL_PATH:-/model}" \
  --served-model-name "${SERVED_MODEL_NAME:-submission}" --host 0.0.0.0 --port "${PORT:-8000}" \
  --tp-size 1 --dtype bfloat16 --kv-cache-dtype auto --context-length "${CONTEXT_LENGTH:-262144}" \
  --mem-fraction-static "$FRAC" ${SGLANG_EXTRA_ARGS:-}

#!/usr/bin/env bash
set -euo pipefail

GPU_UTIL=$(python3 -c "
import torch
free, total = torch.cuda.mem_get_info()
print(f'{min(0.90, (free - 2**30) / total):.3f}')  # Reverse 1 GiB of GPU memory")

exec vllm serve "${MODEL_PATH:-/model}" \
  --served-model-name "${SERVED_MODEL_NAME:-submission}" \
  --host 0.0.0.0 --port "${PORT:-8000}" \
  --max-model-len 262144 \
  --gpu-memory-utilization "$GPU_UTIL"

#!/usr/bin/env bash
# Direct CUDA kernel diagnosis. The base image supplies CUDA and FA2; no checkpoint is required.
set -uo pipefail
cd /root/hermes || exit 2
OUT=${C19_OUT:?}
mkdir -p "$OUT"
if timeout 100 env PYTHONPATH=/root/hermes/src python3 benchmarks/micro/pth_prefill_stage_repeat.py \
      --json "$OUT/fa2_stages.json" > "$OUT/fa2_stages.log" 2>&1; then
  echo "LEDGER analyse fa2-stages - - OK retained per-stage comparison"
else
  echo "LEDGER analyse fa2-stages - - FAIL check fa2_stages.log"
  exit 1
fi

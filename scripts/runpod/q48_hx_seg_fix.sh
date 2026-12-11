#!/usr/bin/env bash
# Kernel-only verification of the LSE merge fix and the host-backed read path.
set -uo pipefail
cd /root/hermes || exit 2
OUT=${C19_OUT:?}
mkdir -p "$OUT"
export PYTHONPATH=/root/hermes/src
if timeout 80 python3 benchmarks/micro/pth_prefill_stage_repeat.py --json "$OUT/fa2_stages.json" \
      > "$OUT/fa2_stages.log" 2>&1; then
  echo "LEDGER analyse fa2-segments - - OK retained per-stage comparison"
else
  echo "LEDGER analyse fa2-segments - - FAIL check fa2_stages.log"
  exit 1
fi
if timeout 100 python3 benchmarks/micro/pth_prefill_staging_bench.py --shape 65280:7616 --shape 195840:7616 \
      --shape 195840:1024 --shape 195840:256 --repeats 5 --json "$OUT/host_prefill_micro.json" \
      > "$OUT/host_prefill_micro.log" 2>&1; then
  echo "LEDGER analyse host-prefill-micro - - PASS host-backed bitwise comparison"
else
  echo "LEDGER analyse host-prefill-micro - - FAIL inspect host_prefill_micro.json"
  exit 1
fi

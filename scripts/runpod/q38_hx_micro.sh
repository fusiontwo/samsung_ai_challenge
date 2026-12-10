#!/usr/bin/env bash
# Kernel benchmarks on the A100, no server running (about 3 min): prefill attention against the KV segment size, and rows
# of several query tokens on the three decode paths. Run from the pod queue between two server runs.
set -uo pipefail
cd /root/hermes
OUT=${OUT:-/root/hermes/results/a100pod/20261211-s2}; M=$OUT/micro; mkdir -p "$M"
echo "$(date +%T) == micro (kernel benchmarks, source tree)"
export PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1
nvidia-smi --query-gpu=timestamp,clocks.sm,power.draw --format=csv,noheader -lms 500 > "$M/clock_power.csv" 2>/dev/null & N=$!
timeout 240 python3 benchmarks/micro/attn_seg_bench.py --n 5 --ctx 65280 195840 --seg 16384 4096 8192 12288 24576 32768 16384 --out "$M/attn_seg.json" > "$M/attn_seg.log" 2>&1
echo "LEDGER bench attn-seg rc=$? $(grep -c '^{' "$M/attn_seg.log") rows"
for qt in 3; do   # the kernel takes at most 4 tokens per row (4 query heads per KV head, 16-row tiles)
  timeout 120 python3 benchmarks/micro/pth_decode_mq_bench.py --qt $qt --n 20 --out "$M/mq_qt$qt.json" > "$M/mq_qt$qt.log" 2>&1
  echo "LEDGER bench mq-qt$qt rc=$? $(grep -c '^{' "$M/mq_qt$qt.log") rows"
done
kill $N 2>/dev/null
echo "$(date +%T) micro done"

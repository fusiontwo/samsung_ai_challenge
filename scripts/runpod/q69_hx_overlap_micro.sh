#!/usr/bin/env bash
# q69 (2026-12-12): no model, micro benchmarks only (~10 min of GPU).
#   1. benchmarks/micro/overlap_power_bench.py: does a decode step co-run with a prefill chunk (two CUDA graphs on two
#      streams, real Qwen3.5-9B projection shapes, all 15.86 GB of weights per decode step) save time at the 300 W board
#      limit? 4 and 12 decode steps per chunk (T8 golden: 3.5 policy + 7.4 kv-paced decode-only steps per chunk),
#      decode stream high / equal priority, chunk with and without its 8 FA2 calls. Decides whether resource-aware
#      hybrid execution (concurrent decode during prefill) is worth an engine build.
#   2. benchmarks/micro/pth_decode_conv_bench.py --sweep: decode attention launch configurations x CONV 0/1 on the
#      production 520-byte record layout (decode attention = 2.70 ms of the 14.5 ms decode step on T8, q68).
OUT=/root/hermes/${C19_OUT:?}
M=$OUT/micro; mkdir -p "$M"
cd /root/hermes || exit 2
nvidia-smi -q > "$OUT/nvidia_smi_q.txt" 2>&1
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 2 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
led() { printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" "$3" >> "$OUT/ledger.tsv"; echo "LEDGER $1 $2 $3"; }
timeout 900 env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/micro/overlap_power_bench.py \
  --min-s 3 --ratios 4 12 --out "$M/overlap_power.json" > "$M/overlap_power.log" 2>&1
led overlap "$([[ -s $M/overlap_power.json ]] && echo OK || echo FAIL)" "$(grep -c '"P || D"' "$M/overlap_power.log") co-run rows"
timeout 900 env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1 python3 benchmarks/micro/pth_decode_conv_bench.py \
  --sweep --min-s 0.4 --out "$M/pth_decode_sweep.json" > "$M/pth_decode_sweep.log" 2>&1
led decode-sweep "$([[ -s $M/pth_decode_sweep.json ]] && echo OK || echo FAIL)" "$(grep -c '^{' "$M/pth_decode_sweep.log") rows"
kill "$CLK" 2>/dev/null
exit 0

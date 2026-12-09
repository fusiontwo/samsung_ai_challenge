#!/usr/bin/env bash
# Queue script (pod_chain.sh): kernel-level observation on THIS pod's GPU with no server running (plan section 30,
# items 8-9). Same tools as on the SXM4 pod of 2026-12-08 (results/a100pod/20261208/bubble_bench_a100.json), so the
# two cards can be compared piece by piece:
#   bubble_bench  per piece of one prefill step: wall vs GPU-busy time (launch bubbles), kernel count, TFLOP/s;
#                 chunk 7616 (production), 1088 and 544 (what a paced / uniform mixed step runs)
#   overlap_bench prefill chunk + decode batch in one process (interference, B09)
#   hw_ceiling    HBM bandwidth, GEMM throughput at the prefill shapes, decode GEMV weight-read bandwidth (roofline)
# An NVML clock/power/throttle sampler runs alongside (the card is power-capped under BF16 GEMM load).
source /root/hermes/scripts/runpod/lib_campaign.sh
( timeout 1500 nvidia-smi --query-gpu=timestamp,clocks.current.sm,clocks.current.memory,power.draw,temperature.gpu,temperature.memory,utilization.gpu,utilization.memory,clocks_throttle_reasons.active --format=csv -lms 500 > $OUT/hw_clock_power_kernel.csv 2>/dev/null & )
for c in 7616 1088 544; do
  if PYTHONPATH=src timeout 900 python3 benchmarks/kernels/bubble_bench.py --chunk $c --out "$OUT/bubble_bench_pcie_c$c.json" > $OUT/bubble_bench_pcie_c$c.log 2>&1
  then _l bench bubble-c$c - - OK "$OUT/bubble_bench_pcie_c$c.json"; else _l bench bubble-c$c - - FAIL "rc=$? $(tail -1 $OUT/bubble_bench_pcie_c$c.log | cut -c1-160)"; fi
done
for b in 4; do
  if timeout 600 python3 benchmarks/kernels/overlap_bench.py --batch $b --out "$OUT/overlap_bench_pcie_b$b.json" > $OUT/overlap_bench_pcie_b$b.log 2>&1
  then _l bench overlap-b$b - - OK "$(.venv/bin/python -c "import json;d=json.load(open('$OUT/overlap_bench_pcie_b$b.json'));c=d['concurrent'][0];print('Tp',round(d['prefill_alone_ms'],1),'Td',round(d['decode_graph_ms'],2),'slowdown',round(c['prefill_slowdown'],3),'steps',c['decode_steps_during_prefill'],'saved',round(c['time_saved_frac'],3))" 2>&1 | cut -c1-200)"
  else _l bench overlap-b$b - - FAIL "rc=$?"; fi
done
timeout 900 python3 benchmarks/micro/hw_ceiling.py --quick --out $OUT/hw_ceiling_pcie.json > $OUT/hw_ceiling_pcie.txt 2>&1
_l bench hw-ceiling - - "$( [[ -s $OUT/hw_ceiling_pcie.json ]] && echo OK || echo FAIL)" "$(.venv/bin/python -c "
import json; d=json.load(open('$OUT/hw_ceiling_pcie.json'))
print('hbm', d.get('hbm'), 'gemv M=1', d.get('gemv',{}).get('M=1 all decode GEMMs per forward'))" 2>&1 | cut -c1-300)"

#!/usr/bin/env bash
# q68 (2026-12-12 afternoon): decode-step anatomy on golden T8 + decode attention KV layout / conversion micro.
#   1. (rest_attach, while the model downloads) pth_decode CONV=1 bit-identity on SM80 (pytest) and
#      benchmarks/micro/pth_decode_conv_bench.py: vLLM's 520-byte int8 record vs the same values in separate aligned
#      K / V / scale arrays (a redesigned layout of equal capacity), each with I2F and with the byte-permute
#      conversion, at T8 decode shapes. Decides whether a KV layout redesign or the conversion is worth an E2E build.
#   2. golden v1.3.5 on T8 with the step profiler (exp_v135_t8_anatomy.yaml): kernels / idle / host syncs of real
#      decode-only and prefill steps. Observation run (profiled steps are slower), not a QPS number.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
source /root/hermes/scripts/runpod/lib_ab.sh
T0=$(date +%s)
QNAME=q68_hx_decode_anatomy
BASE=/root/hermes/artifacts/image_overlay/v1.3.5-rc9
CAND=$BASE
[[ -f $BASE/manifest.json ]] || { _l note "$QNAME" - - BLOCKED "bundle v1.3.5-rc9 is missing"; exit 3; }
ssh_bootstrap_aside
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 5 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
M=$OUT/micro; mkdir -p "$M"
for f in conv_test pth_decode_conv; do
  [[ -s $M/$f.log ]] && _l analyse "micro-$f" - - "$(grep -qE 'failed|Error|Traceback' "$M/$f.log" && echo FAIL || echo OK)" \
    "$(grep -E 'passed|failed' "$M/$f.log" | tail -1 | cut -c1-120) $(grep -c '^{' "$M/$f.log") rows"
done
pod_within 45 base-anatomy && arm base-anatomy "$BASE" no-ref "stress:--scenario t8-overload" 0 --warm --trace \
  --config /root/hermes/configs/experiments/a100/exp_v135_t8_anatomy.yaml
kill "$CLK" 2>/dev/null
_l note "$QNAME" - - DONE "queue finished after $(elapsed_min) min, pod age $(age) min"
exit 0

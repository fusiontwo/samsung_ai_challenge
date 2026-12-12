#!/usr/bin/env bash
# q70 (2026-12-12 afternoon): decode attention candidate A/B on T8, same pod as its golden baseline.
#   0. (rest_attach, during the model download) SM80 correctness of CONV + tiled merge (pytest) and the decode
#      attention launch sweep (tile / warps / stages / waves / page scalar / early V x CONV, merge DB x waves) at T8
#      decode shapes.
#   1. golden v1.3.5 on T8 (same pod baseline; the q67 golden run was another pod)
#   2. hermes:v1.3.6-rc4-dec + exp_v136_dec (CONV=1, merge DB 64)
#   3. same + kappa floor 4.5 (P3 pacing question)
# All with the step trace: decode-only step costs by row count are compared over thousands of steps (precise), the
# makespan of one run each is not (run-to-run noise of a single T8 run is larger than the expected 2-4 s).
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
source /root/hermes/scripts/runpod/lib_ab.sh
T0=$(date +%s)
QNAME=q70_hx_dec_ab
BASE=/root/hermes/artifacts/image_overlay/v1.3.5-rc9
CAND=/root/hermes/artifacts/image_overlay/v1.3.6-rc4-dec
for b in "$BASE" "$CAND"; do [[ -f $b/manifest.json ]] || { _l note "$QNAME" - - BLOCKED "bundle missing: $b"; exit 3; }; done
ssh_bootstrap_aside
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 5 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
M=$OUT/micro; mkdir -p "$M"
for f in dec_tests pth_decode_sweep; do
  [[ -s $M/$f.log ]] && _l analyse "micro-$f" - - "$(grep -qE ' failed|Error|Traceback' "$M/$f.log" && echo FAIL || echo OK)" \
    "$(grep -E 'passed|failed' "$M/$f.log" | tail -1 | cut -c1-120) $(grep -c '^{' "$M/$f.log") rows"
done
C=/root/hermes/configs/experiments/a100
pod_within 30 golden-t8 && arm golden-t8 "$BASE" no-ref "stress:--scenario t8-overload" 0 --warm --trace
pod_within 43 dec-t8 && arm dec-t8 "$CAND" no-ref "stress:--scenario t8-overload" 0 --warm --trace --config $C/exp_v136_dec.yaml
pod_within 56 dec-k45-t8 && arm dec-k45-t8 "$CAND" no-ref "stress:--scenario t8-overload" 0 --warm --trace --config $C/exp_v136_dec_k45.yaml
kill "$CLK" 2>/dev/null
_l note "$QNAME" - - DONE "queue finished after $(elapsed_min) min, pod age $(age) min"
exit 0

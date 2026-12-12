#!/usr/bin/env bash
# q71 (2026-12-12 afternoon): bit-exact candidate (CONV + page scalar + GDN-TRIL-ILP, hermes:v1.3.6-rc5-exact) vs golden
# on T8, same pod, interleaved order (exact, golden, exact) so drift over the pod's life does not favour one side.
#   0. (rest_attach, during the model download) SM80: GDN-TRIL bit identity (36 configs) + decode CONV tests, GDN-TRIL
#      micro at 7,616 / 6,530 tokens.
# Compared from the step traces (ab_steps.py): decode-only step p50 by rows, full-chunk p50, class time; SLO /
# accuracy offline against the 12-11 cold T8 reference (cross-pod, diagnostic).
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
source /root/hermes/scripts/runpod/lib_ab.sh
T0=$(date +%s)
QNAME=q71_hx_exact_ab
BASE=/root/hermes/artifacts/image_overlay/v1.3.5-rc9
CAND=/root/hermes/artifacts/image_overlay/v1.3.6-rc5-exact
for b in "$BASE" "$CAND"; do [[ -f $b/manifest.json ]] || { _l note "$QNAME" - - BLOCKED "bundle missing: $b"; exit 3; }; done
ssh_bootstrap_aside
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 5 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
M=$OUT/micro; mkdir -p "$M"
for f in tril_tests dec_tests gdn_tril_bench; do
  [[ -s $M/$f.log ]] && _l analyse "micro-$f" - - "$(grep -qE ' failed|Error|Traceback' "$M/$f.log" && echo FAIL || echo OK)" \
    "$(grep -E 'passed|failed' "$M/$f.log" | tail -1 | cut -c1-120) $(grep -c '^{' "$M/$f.log") rows"
done
C=/root/hermes/configs/experiments/a100
pod_within 30 exact-t8 && arm exact-t8 "$CAND" no-ref "stress:--scenario t8-overload" 0 --warm --trace --config $C/exp_v136_exact.yaml
pod_within 43 golden-t8 && arm golden-t8 "$BASE" no-ref "stress:--scenario t8-overload" 0 --warm --trace
pod_within 56 exact-t8-2 && arm exact-t8-2 "$CAND" no-ref "stress:--scenario t8-overload" 0 --warm --trace --config $C/exp_v136_exact.yaml
kill "$CLK" 2>/dev/null
_l note "$QNAME" - - DONE "queue finished after $(elapsed_min) min, pod age $(age) min"
exit 0

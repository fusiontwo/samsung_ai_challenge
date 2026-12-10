#!/usr/bin/env bash
# Queue script (behind q34; user directive of 2026-12-11 02:30 KST): same pod, same reference (ref-cold), images only.
#   1. v130-w03s:  v1.3.0 image on the saturated burst, against w03s-cand (rc11)                       (~7 min)
#   2. mmpp-cand:  final image, irregular arrivals (Poisson with compound bursts, mean 0.2 req/s)      (~7 min)
#   3. lag-cand:   final image, cached short follow-ups while the next cold book prefills, 0.2 req/s   (~7 min)
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
OLD=$IO/v1.3.0
CAND=$IO/$(cat $OUT/FINAL_BUNDLE 2>/dev/null || cat $OUT/SESSION_CANDIDATE 2>/dev/null || echo MISSING)
W3S="stress:--scenario t2-burst"
MMPP="stress:--scenario t6-mmpp-r02"
LAG="stress:--scenario t4-lag-r02"
ok_in_ledger ref-cold || { _l note q36 - - STOP "no cold reference of this pod in the ledger"; exit 3; }
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
if [[ -f $OLD/manifest.json ]] && pod_within ${LIMIT_V130_BURST:-140} v130-w03s; then
  irun v130-w03s "$OLD" "$W3S" --warm --trace
  slo v130-w03s "T2 burst of the 60 sample requests (v1.3.0)" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/v130-w03s
  shed v130-w03s
fi
if pod_within ${LIMIT_MMPP:-145} mmpp-cand; then
  irun mmpp-cand "$CAND" "$MMPP" --warm --trace
  slo mmpp-cand "T6 compound bursts, mean 0.2 rps" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/mmpp-cand
  kvsrc mmpp-cand
  shed mmpp-cand
fi
if pod_within ${LIMIT_LAG:-145} lag-cand; then
  irun lag-cand "$CAND" "$LAG" --warm --trace
  slo lag-cand "T4 cached follow-ups during cold prefills, 0.2 rps" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/lag-cand
  kvsrc lag-cand
  shed lag-cand
fi
slo_table
_l note q36 - - OK "comparison runs finished after $(elapsed_min) min, pod age $(age) min"

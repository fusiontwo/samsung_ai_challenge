#!/usr/bin/env bash
# Queue script (dropped into /root/queue during a q29 session): the FINAL artifact's own runs. The image named in
# $OUT/FINAL_BUNDLE (written by the operator when the arms are read; default = the session's candidate) is run in
# release mode only (no --config, no --trace):
#   1. if it is not the image q29 measured: COLD start + official sample (its first release-mode run), artifact
#      check, SLO verdict, kernels compiled while serving, then the saturated burst
#   2. repeats of the official sample (warm start) up to three release-mode runs of the deciding workload
# The image that is pushed is the one these runs measured; it is never rebuilt.
# ESTIMATE: 14 min for a cold start + sample, 7 min for the burst, 12 min per repeat. Marks = pod age.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
SESS=$(cat $OUT/SESSION_CANDIDATE 2>/dev/null || echo MISSING)
FIN=$(cat $OUT/FINAL_BUNDLE 2>/dev/null || echo "$SESS")
FINB=$IO/$FIN
W3S="stress:--scenario t2-burst"
[[ -f $FINB/manifest.json ]] || { _l note q31 - - STOP "final bundle missing: $FINB"; exit 3; }
ok_in_ledger ref-cold || { _l note q31 - - STOP "no cold reference of this pod in the ledger"; exit 3; }
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
IMG_ID=$(bundle_id "$FINB")
_l note q31 - - OK "pod age $(age) min; final $FIN $IMG_ID (session candidate $SESS)"
done_runs=0
if [[ $FIN != "$SESS" ]]; then
  if pod_within ${LIMIT_FIN_COLD:-142} fin-official-1; then
    irun fin-official-1 "$FINB" official
    started fin-official-1
    art fin-official-1 "$IMG_ID"
    jitstall fin-official-1
    slo fin-official-1 "T1 official sample 0.1 rps ($FIN, release mode, cold start)" $OUT/ref-cold "${REFS[@]}"
    spec fin-official-1
    ok_in_ledger fin-official-1 && done_runs=1
  fi
  if pod_within ${LIMIT_FIN_BURST:-150} fin-w03s; then
    irun fin-w03s "$FINB" "$W3S" --warm
    slo fin-w03s "T2 burst of the 60 sample requests ($FIN, release mode)" $OUT/ref-cold "${REFS[@]}"
    spec fin-w03s
  fi
else
  done_runs=1          # q29's cold run of the same image
fi
k=$((done_runs + 1))
while (( k <= 3 )); do
  pod_within ${LIMIT_REP:-146} "fin-official-$k" || break
  irun fin-official-$k "$FINB" official --warm
  art fin-official-$k "$IMG_ID"
  slo fin-official-$k "T1 official sample 0.1 rps ($FIN, release mode, warm start, run $k)" $OUT/ref-cold "${REFS[@]}"
  spec fin-official-$k
  k=$((k + 1))
done
slo_table
_l note q31 - - OK "final-artifact runs finished after $(elapsed_min) min, pod age $(age) min"

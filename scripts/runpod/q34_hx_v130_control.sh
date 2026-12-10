#!/usr/bin/env bash
# Queue script (behind q32): the image that FAILED the official evaluation (v1.3.0: ~57% within the SLO, 0.0383
# req/s) on the workload that is the only modelled match of that result (forensics H13: no prefix reuse, arrivals
# above the prefill capacity), same pod, same requests and reference as q32's nr-cand.
#   v130-nr: 22 cold requests, Poisson 0.1 req/s (~12 min)
# It can support or weaken H13; it cannot prove the evaluator's scenario (not published).
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
OLD=/root/hermes/artifacts/image_overlay/v1.3.0
NR="stress:--scenario t8-overload"
[[ -f $OLD/manifest.json ]] || { _l note q34 - - SKIPPED "no v1.3.0 bundle"; exit 0; }
ok_in_ledger nr-ref || { _l note q34 - - SKIPPED "no reference of the no-reuse set on this pod"; exit 0; }
NREFS=("R1 BF16 cold uncapped (sequential)=$OUT/nr-ref")
if pod_within ${LIMIT_V130:-138} v130-nr; then
  irun v130-nr "$OLD" "$NR" --warm
  slo v130-nr "T8 overload: 22 cold requests, Poisson 0.1 rps (v1.3.0)" $OUT/nr-ref "${NREFS[@]}"
fi
slo_table
_l note q34 - - OK "v1.3.0 control finished after $(elapsed_min) min, pod age $(age) min"

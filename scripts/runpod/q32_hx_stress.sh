#!/usr/bin/env bash
# Queue script (dropped into /root/queue during a q29 session, last): stress without prefix reuse on the session's
# candidate image (forensics H13: every request cold above the prefill capacity, the only modelled match of the
# official 57% / 0.0383 req/s). The reference of this task set is its own sequential BF16 run (one request per
# book: every request is cold by construction).
#   1. nr-ref: 22 cold requests, sequential, BF16 uncapped          (~11 min)
#   2. nr-cand: the same 22 requests, Poisson 0.1 req/s, candidate   (~12 min; S11 overload order baked)
#   3. as time allows: Poisson 0.2 req/s in the sample's order       (~8 min)
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
CAND=$IO/$(cat $OUT/FINAL_BUNDLE 2>/dev/null || cat $OUT/SESSION_CANDIDATE 2>/dev/null || echo MISSING)
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
NR="stress:--scenario t8-overload"
NRSEQ="stress:--scenario t8-overload --arrival closed --concurrency 1"
P02="stress:--tasks official-sample --arrival poisson --rate 0.2 --class capacity"
[[ -f $CAND/manifest.json ]] || { _l note q32 - - STOP "bundle missing: $CAND"; exit 3; }
_l note q32 - - OK "pod age $(age) min; image $(basename "$CAND")"
if pod_within ${LIMIT_NR:-134} nr-ref; then
  irun nr-ref "$CAND" "$NRSEQ" --warm --config "$BFC"
  if ok_in_ledger nr-ref; then
    NREFS=("R1 BF16 cold uncapped (sequential)=$OUT/nr-ref")
    refline nr-ref
    irun nr-cand "$CAND" "$NR" --warm --trace
    slo nr-cand "T8 overload: 22 cold requests, Poisson 0.1 rps" $OUT/nr-ref "${NREFS[@]}"
    cpa $OUT/nr-cand
    shed nr-cand
  fi
fi
if ok_in_ledger ref-cold && pod_within ${LIMIT_P02:-148} p02-cand; then
  irun p02-cand "$CAND" "$P02" --warm --trace
  slo p02-cand "T6p Poisson 0.2 rps, sample order" $OUT/ref-cold "R1 BF16 cold uncapped (official definition)=$OUT/ref-cold"
  cpa $OUT/p02-cand
fi
slo_table
_l note q32 - - OK "stress finished after $(elapsed_min) min, pod age $(age) min"

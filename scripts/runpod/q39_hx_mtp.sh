#!/usr/bin/env bash
# Queue script: native MTP (k=2, multi-query kernel) on the burst, the first of these configurations that starts:
#   mtp2full16   the model's full context length, 16 rows, margin 0.9 GiB (a possible release configuration)
#   mtp2ctx210   context limit 210,944 (measurement only)
# w03s-mtp2full and w03s-mtp2mq of 03:03-03:09 KST did not start (0.02 GiB / one block short).            (~7-10 min)
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
CAND=/root/hermes/artifacts/image_overlay/$(cat $OUT/SESSION_CANDIDATE 2>/dev/null || echo MISSING)
[[ -f $CAND/manifest.json ]] || { _l note q39 - - STOP "bundle missing: $CAND"; exit 3; }
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
for arm in mtp2full16 mtp2ctx210; do
  pod_within ${LIMIT_MTP:-147} "w03s-$arm" || continue
  irun w03s-$arm "$CAND" "stress:--scenario t2-burst" --warm --trace --config /root/hermes/configs/experiments/a100/exp_v133_$arm.yaml
  _l analyse "w03s-$arm-kvpool" - - "$(ok_in_ledger w03s-$arm && echo OK || echo INFEASIBLE)" "$(grep -hoE 'estimated maximum model length is [0-9]+|[0-9]+ KV cache blocks \([0-9.]+ GiB\)|[0-9.]+ GiB kept for transient' $OUT/w03s-$arm/server.log | sort -u | tr '\n' ';')"
  ok_in_ledger w03s-$arm || continue
  slo w03s-$arm "T2 burst of the 60 sample requests ($arm)" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/w03s-$arm
  spec w03s-$arm
  break
done
_l note q39 - - OK "MTP burst finished after $(elapsed_min) min, pod age $(age) min"

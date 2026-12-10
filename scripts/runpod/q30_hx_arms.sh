#!/usr/bin/env bash
# Queue script (dropped into /root/queue during a q29 session): speculative-decoding ARMS of the arm image's files
# (artifacts/image_overlay/SPEC_IMAGE; `--config` = an arm, never a release-mode run), against the session's
# same-pod cold reference. Arms = the names in artifacts/image_overlay/SPEC_ARMS (configs/experiments/a100/
# exp_v132_<arm>.yaml), written on the dev host after the dev-GPU runs. Per arm:
#   a. start-only capacity probe when the arm changes the memory plan (native MTP: +1 KV page per block, the head's
#      weights): the pool it gets under the 24 GiB plan on this card, filed; no pool for the sample's largest
#      request (209.4K tokens) = INFEASIBLE, arm not run
#   b. saturated burst of the 60 sample requests (throughput, SLO, speculator counters, time split)
#   c. official sample at the official rate (outputs and accuracy against the BF16 reference, SLO, memory)
# Order over the arms: every burst first (the throughput evidence), then the sample runs. HERMES-X section 70: the
# arm is judged end to end (forwards saved against its extra cost), not by its acceptance rate.
# ESTIMATE: probe 3 min, burst 7 min, sample 13 min per arm. Marks = pod age (approved 163 min for the session).
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
ARMB=$IO/$(cat $IO/SPEC_IMAGE 2>/dev/null || echo MISSING)
ARMS=$(cat $IO/SPEC_ARMS 2>/dev/null)
W3S="stress:--scenario t2-burst"
[[ -f $ARMB/manifest.json && -n "$ARMS" ]] || { _l note q30 - - SKIPPED "no arm bundle ($ARMB) or no arms"; exit 0; }
ok_in_ledger ref-cold || { _l note q30 - - STOP "no cold reference of this pod in the ledger"; exit 3; }
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
_l note q30 - - OK "pod age $(age) min; arm image $(basename "$ARMB") $(bundle_id "$ARMB" | cut -c1-19); arms: $ARMS"
RUN=()
for arm in $ARMS; do
  SC=$(cfg experiments/a100/exp_v132_$arm.yaml)
  [[ -f $SC ]] || { _l note "arm-$arm" - - SKIPPED "no config $SC"; continue; }
  # the speculator may be set in the config the arm extends (exp_v132_mtp2mq extends exp_v132_mtp2)
  PARENT=$(dirname "$SC")/$(awk '/^extends:/{print $2; exit}' "$SC")
  if cat "$SC" "$PARENT" 2>/dev/null | grep -q "method: *mtp"; then
    pod_within ${LIMIT_PROBE:-148} "cap-$arm" || continue
    irun cap-$arm "$ARMB" none --warm --config "$SC"
    started cap-$arm
    read -r ptok pblk < <(kvpool cap-$arm)
    if (( ptok < ${SPEC_MIN_POOL:-210000} )); then
      _l analyse "cap-$arm" - - INFEASIBLE "pool $ptok tokens ($pblk blocks) < ${SPEC_MIN_POOL:-210000}: not started, or the largest request of the sample (209.4K tokens) does not fit; arm not run"
      continue
    fi
    _l analyse "cap-$arm" - - OK "pool $ptok tokens ($pblk blocks)"
  fi
  RUN+=("$arm")
done
for arm in "${RUN[@]}"; do
  SC=$(cfg experiments/a100/exp_v132_$arm.yaml)
  pod_within ${LIMIT_ARM_BURST:-144} "w03s-$arm" || continue
  irun w03s-$arm "$ARMB" "$W3S" --warm --trace --config "$SC"
  slo w03s-$arm "T2 burst of the 60 sample requests ($arm)" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/w03s-$arm
  spec w03s-$arm
  _l analyse "w03s-$arm-kvpool" - - OK "pool: $(kvpool w03s-$arm) (tokens blocks)"
done
for arm in "${RUN[@]}"; do
  SC=$(cfg experiments/a100/exp_v132_$arm.yaml)
  pod_within ${LIMIT_ARM_OS:-139} "os-$arm" || continue
  irun os-$arm "$ARMB" official --warm --config "$SC"
  slo os-$arm "T1 official sample 0.1 rps ($arm)" $OUT/ref-cold "${REFS[@]}"
  spec os-$arm
done
slo_table
_l note q30 - - OK "arms finished after $(elapsed_min) min, pod age $(age) min"

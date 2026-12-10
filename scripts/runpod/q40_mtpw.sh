#!/usr/bin/env bash
# Queue script (pod_chain.sh): does MTP-W turn the halved decode steps into throughput? (research arm, compliance row 4c)
# The image holds the MTP-W code with every flag off in its baked config (= the rc11 configuration); the arm is --config.
#   1. w03s-mtpw   burst of 60, configs/experiments/a100/exp_v134_mtpw.yaml. Does not start or does not run its config = STOP
#                  before any further GPU time is spent.                                                        (~8 min, cold JIT)
#   2. w03s-base   the same burst with the image's own configuration (same pod, same session)                   (~6 min)
#   3. ref-cold    uncapped BF16, every request alone and cold: SLO verdict and accuracy of 1 and 2             (~21 min)
#   4. w03s-mtpw2  repeat of 1                                                                                 (~6 min)
# ESTIMATE ~46 min with set-up. Decision rule, fixed before the run: adopt for further work only if both MTP-W bursts are at 60/60,
# own peak <= 23.5 GiB, no kernel compiled while serving, and QPS at equal output tokens is >= 8% above w03s-base.
# NOT run yet: needs the user's approval of more pod time.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
IMG=$IO/$(cat $IO/MTPW 2>/dev/null || echo MISSING)
ARM=$(cfg experiments/a100/exp_v134_mtpw.yaml)
W3S="stress:--scenario t2-burst"
[[ -f $IMG/manifest.json ]] || { _l note q40 - - STOP "bundle missing: $IMG"; exit 3; }
_l note q40 - - OK "pod age $(age) min; image $(basename "$IMG") $(bundle_id "$IMG" | cut -c1-19)"

look() { cpa $OUT/$1; spec $1; jitstall $1; _l analyse "$1-kvpool" - - OK "pool: $(kvpool $1) (tokens blocks)"; }

irun w03s-mtpw "$IMG" "$W3S" --trace --config "$ARM"
started w03s-mtpw
ok_in_ledger w03s-mtpw || { _l note q40 - - STOP "MTP-W gave no valid run (w03s-mtpw.log): nothing else to measure"; exit 3; }
look w03s-mtpw

irun w03s-base "$IMG" "$W3S" --warm --trace
look w03s-base

if pod_within ${LIMIT_REF:-40} ref-cold; then
  irun ref-cold "$IMG" single --warm --config "$(cfg baseline/ref_bf16_uncapped_cold.yaml)"
  if ok_in_ledger ref-cold; then
    REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
    for r in w03s-mtpw w03s-base; do slo $r "T2 burst of the 60 sample requests ($r)" $OUT/ref-cold "${REFS[@]}"; done
  fi
fi
if ok_in_ledger ref-cold && pod_within ${LIMIT_REPEAT:-55} w03s-mtpw2; then
  irun w03s-mtpw2 "$IMG" "$W3S" --warm --trace --config "$ARM"
  look w03s-mtpw2
  slo w03s-mtpw2 "T2 burst of the 60 sample requests (w03s-mtpw2)" $OUT/ref-cold "${REFS[@]}"
fi
_l note q40 - - OK "finished after $(elapsed_min) min, pod age $(age) min"

#!/usr/bin/env bash
# Queue script (dropped into /root/queue during a q29 session, behind the core): the FALLBACK image on the two
# workloads where the candidate differs from it. hermes:v1.3.2-rc10 = rc8 + S13 (slack of the overload order, step
# cap 1.5 s; ctrl_sim, MODEL: burst 600 / 600 against 588 / 600, returning books 600 / 600 against 598 / 600); rc8 is
# the image with an A100 run of the official sample (60 / 60, session 1). Which of the two is released is decided
# by these runs, not by the model:
#   runs only if the candidate's returning-books run or its burst is NOT entirely within the SLO (or FB_FORCE=1):
#   1. fb-ilv:  returning books, release mode, fallback image   (~14 min)
#   2. fb-w03s: saturated burst, release mode, fallback image   (~8 min)
# The operator then writes $OUT/FINAL_BUNDLE (q31 measures that image's own release-mode runs).
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
SESS=$(cat $OUT/SESSION_CANDIDATE 2>/dev/null || echo MISSING)
FB=$(cat $IO/FALLBACK 2>/dev/null || echo MISSING)
FBB=$IO/$FB
ILV="stress:--scenario t5-interleave"
W3S="stress:--scenario t2-burst"
[[ -f $FBB/manifest.json ]] || { _l note q33 - - SKIPPED "no fallback bundle ($FBB)"; exit 0; }
[[ $FB != "$SESS" ]] || { _l note q33 - - SKIPPED "the session candidate is the fallback image itself"; exit 0; }
ok_in_ledger ref-cold || { _l note q33 - - STOP "no cold reference of this pod in the ledger"; exit 3; }
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
need=()
slo_all ilv-cand || need+=(ilv)
slo_all w03s-cand || need+=(w03s)
[[ ${FB_FORCE:-0} == 1 ]] && need=(ilv w03s)
if [[ ${#need[@]} -eq 0 ]]; then
  _l note q33 - - SKIPPED "candidate $SESS is entirely within the SLO on returning books and on the burst: no fallback runs"
  exit 0
fi
_l note q33 - - OK "pod age $(age) min; fallback $FB $(bundle_id "$FBB" | cut -c1-19); runs: ${need[*]}"
for w in "${need[@]}"; do
  if [[ $w == ilv ]]; then
    pod_within ${LIMIT_FB_ILV:-138} fb-ilv || continue
    irun fb-ilv "$FBB" "$ILV" --warm --trace
    slo fb-ilv "T5 interleave 0.1 rps ($FB)" $OUT/ref-cold "${REFS[@]}"
    cpa $OUT/fb-ilv
    kvsrc fb-ilv
    shed fb-ilv
  else
    pod_within ${LIMIT_FB_BURST:-144} fb-w03s || continue
    irun fb-w03s "$FBB" "$W3S" --warm --trace
    slo fb-w03s "T2 burst of the 60 sample requests ($FB)" $OUT/ref-cold "${REFS[@]}"
    cpa $OUT/fb-w03s
    shed fb-w03s
  fi
done
# Which image the final-artifact queue (q31) measures: the fallback only if it is within the SLO for MORE requests
# than the candidate, summed over the workloads both ran here; a tie keeps the candidate (it has the cold-start run
# of this session). An operator's $OUT/FINAL_BUNDLE is never overwritten.
c=0; f=0; cmp=()
for pair in "ilv-cand fb-ilv" "w03s-cand fb-w03s"; do
  set -- $pair
  [[ -f $OUT/$2/slo_eval.json ]] || continue
  a=$(slo_att "$1"); b=$(slo_att "$2"); cmp+=("$1 $a / $2 $b")
  c=$(python3 -c "print($c + $a)"); f=$(python3 -c "print($f + $b)")
done
if [[ ${#cmp[@]} -eq 0 ]]; then
  _l note q33 - - OK "no fallback run with a verdict: the candidate $SESS stays"
elif [[ -f $OUT/FINAL_BUNDLE ]]; then
  _l note q33 - - OK "FINAL_BUNDLE already set by the operator ($(cat $OUT/FINAL_BUNDLE)); ${cmp[*]}"
elif python3 -c "import sys; sys.exit(0 if $f > $c else 1)"; then
  echo "$FB" > $OUT/FINAL_BUNDLE
  _l note q33 - - FALLBACK "FINAL_BUNDLE = $FB: more requests within the SLO than $SESS (${cmp[*]})"
else
  _l note q33 - - OK "the candidate $SESS stays (${cmp[*]})"
fi
slo_table
_l note q33 - - OK "fallback runs finished after $(elapsed_min) min, pod age $(age) min"

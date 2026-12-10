#!/usr/bin/env bash
# Queue script (behind q36; user directive of 2026-12-11 02:30 KST). Diagnostics and one research arm, no release run:
#   1. stream-cand / stream-ref: where the time of a 4-6 token answer goes, on one clock: engine output, arrival in the
#      API process, detokenizer, hand-off to the stream, client receive. Candidate and uncapped BF16 Baseline, each
#      question alone (twice) and while a summary of the same book decodes. Files of the DIAG bundle.   (~4 min each)
#   2. w03s-mtp2mq: native MTP (k=2) on the burst, multi-query decode kernel (context limit 212,992)     (~8 min)
#   3. w03s-mtp2: the same arm on the stock kernel: what the kernel itself is worth end to end           (~8 min)
#   4. img-uid3: non-root start of the candidate with a cache directory that uid can write               (~3 min)
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
CAND=$IO/$(cat $OUT/SESSION_CANDIDATE 2>/dev/null || echo MISSING)
DIAG=$IO/$(cat $IO/DIAG 2>/dev/null || echo MISSING)
W3S="stress:--scenario t2-burst"
B=en_sum_blank
PROBE="streamprobe:prime=$B/14/0,$B/43/0,$B/5/0,$B/134/0;repeat=2;with=en_sum/14/0;with_ids=$B/14/0,$B/14/1,$B/14/0,$B/14/1;ids=$B/14/0,$B/14/1,$B/43/0,$B/43/1,$B/5/0,$B/5/1,$B/134/0,$B/134/1"
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
if [[ -f $DIAG/manifest.json ]]; then
  pod_within ${LIMIT_STREAM:-150} stream-cand && irun stream-cand "$DIAG" "$PROBE" --warm --config "$(cfg experiments/a100/exp_v132_streamtrace.yaml)"
  pod_within ${LIMIT_STREAM:-150} stream-ref && irun stream-ref "$DIAG" "$PROBE" --warm --config "$(cfg experiments/a100/ref_bf16_streamtrace.yaml)"
else _l note q37 - - SKIPPED "no diagnostic bundle"; fi
for arm in mtp2mq mtp2; do
  pod_within ${LIMIT_MTP:-147} "w03s-$arm" || continue
  irun w03s-$arm "$CAND" "$W3S" --warm --trace --config "$(cfg experiments/a100/exp_v132_$arm.yaml)"
  slo w03s-$arm "T2 burst of the 60 sample requests ($arm)" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/w03s-$arm
  spec w03s-$arm
  _l analyse "w03s-$arm-kvpool" - - OK "pool: $(kvpool w03s-$arm) (tokens blocks)"
done
if pod_within ${LIMIT_UID:-152} img-uid3; then
  chmod 711 /root; chmod -R a+rwX /tmp/.cache 2>/dev/null
  irun img-uid3 "$CAND" none --warm --uid 12345
  started img-uid3
  chmod 700 /root
fi
slo_table
_l note q37 - - OK "diagnostics finished after $(elapsed_min) min, pod age $(age) min"

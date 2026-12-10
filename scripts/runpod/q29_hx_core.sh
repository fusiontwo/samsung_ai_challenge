#!/usr/bin/env bash
# Queue script (pod_chain.sh), pod session 2 of 2026-12-10/11 (HERMES-X campaign): the release-deciding runs of the
# candidate IMAGE, in the order that leaves a verdict if the session is cut (session 1 was cut at 28 min with the
# reference at 25 / 60: the reference client now writes every finished request, requests.partial.jsonl).
# Every server is the image itself (image-overlay mode, lib_image.sh): its files, ENV, ENTRYPOINT and baked config.
#   1. PRIMARY image (artifacts/image_overlay/CANDIDATE), COLD start (empty JIT caches), official sample, release mode.
#      If it does not start, does not finish or does not run its own config: the FALLBACK image
#      (artifacts/image_overlay/FALLBACK, the image measured 60 / 60 in session 1) takes its place for the rest of
#      the session, with its own cold start + official sample. Neither = STOP.
#   2. THE reference on this pod: stock vLLM BF16 / BF16, NO 24 GiB cap, every request alone and COLD (the
#      organizers' definition, official Q&A 2026-12-10). Then SLO verdict, artifact check, reference line, kernels
#      compiled while serving.
#   3. returning books (round-robin over the 10 books at the sample's rate): every request needs a prefix that other
#      books pushed out of the device pool: host KV tier restore or prefill again. NEVER measured on an A100; the
#      closed-loop simulator (MODEL) puts every policy at 9.7-10.9x TTFT here, with the prefixes recomputed.
#   4. saturated burst of the 60 sample requests (the first SLO measurement under saturation of this candidate:
#      v1.3.0 paced whole answers at 10-11.7x the reference there, forensics D1)
#   5. non-root start of the image (~3 min)
# The stress runs without reuse, the alternative image and the repeats are q30 / q31 (dropped into /root/queue).
# ESTIMATE (pod age at the end of each block, queue start at age ~6 min): 1: 21, 2: 46, 3: 60, 4: 68, 5: 72 min.
# Marks: a block starts only while the pod is younger than its mark; approved for this session: 163 min.
# Nothing here is an official verdict: the evaluator's GPU, scenario and pass rule are not published.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
PRIMARY=$IO/$(cat $IO/CANDIDATE 2>/dev/null || echo MISSING)
FALLBACK=$IO/$(cat $IO/FALLBACK 2>/dev/null || echo MISSING)
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
ILV="stress:--scenario t5-interleave"
W3S="stress:--scenario t2-burst"
[[ -f $PRIMARY/manifest.json ]] || { _l note q29 - - STOP "primary bundle missing: $PRIMARY"; exit 3; }
_l note q29 - - OK "pod age $(age) min; primary $(basename "$PRIMARY") $(bundle_id "$PRIMARY" | cut -c1-19); fallback $(basename "$FALLBACK")"

# 1. the release artifact from a cold start, exactly as an evaluator container (no --config, no --trace)
CAND=$PRIMARY
irun img-official-1 "$CAND" official
started img-official-1
if ! ok_in_ledger img-official-1; then
  _l note q29 - - FALLBACK "primary image gave no valid official-sample run (img-official-1.log); fallback image takes over"
  [[ -f $FALLBACK/manifest.json && $FALLBACK != "$PRIMARY" ]] || { _l note q29 - - STOP "no fallback bundle"; exit 3; }
  CAND=$FALLBACK
  irun fb-official-1 "$CAND" official
  started fb-official-1
  ok_in_ledger fb-official-1 || { _l note q29 - - STOP "the fallback image gave no valid official-sample run either"; exit 3; }
  R1=fb-official-1
else
  R1=img-official-1
fi
# the later queue scripts of the session read the choice from here
basename "$CAND" > $OUT/SESSION_CANDIDATE; echo "$R1" > $OUT/SESSION_RUN1
IMG_ID=$(bundle_id "$CAND")
art $R1 "$IMG_ID"
jitstall $R1
_l analyse cand-kvpool - - OK "candidate pool: $(kvpool $R1) (tokens blocks)"

# 2. the reference on this pod (stock vLLM through the same launcher, uncapped, prefix cache off)
irun ref-cold "$CAND" single --warm --config "$BFC"   # --warm: keep the candidate's JIT caches for the runs after it
started ref-cold
if ! ok_in_ledger ref-cold; then
  _l note q29 - - STOP "no cold reference on this pod: nothing after it can be judged (see ref-cold.log)"
  exit 3
fi
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
refline ref-cold
slo $R1 "T1 official sample 0.1 rps (image, cold start)" $OUT/ref-cold "${REFS[@]}"

# 3. returning books
if pod_within ${LIMIT_ILV:-120} ilv-cand; then
  irun ilv-cand "$CAND" "$ILV" --warm --trace
  slo ilv-cand "T5 interleave 0.1 rps" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/ilv-cand
  kvsrc ilv-cand
  shed ilv-cand
fi

# 4. saturated burst
if pod_within ${LIMIT_BURST:-130} w03s-cand; then
  irun w03s-cand "$CAND" "$W3S" --warm --trace
  slo w03s-cand "T2 burst of the 60 sample requests" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/w03s-cand
  jitstall w03s-cand
  shed w03s-cand
fi

# 5. non-root start (the evaluator's uid is not published)
if pod_within ${LIMIT_UID:-140} img-uid; then
  irun img-uid "$CAND" none --warm --uid 12345
  started img-uid
fi
slo_table
_l note q29 - - OK "core finished after $(elapsed_min) min, pod age $(age) min, candidate $(basename "$CAND")"

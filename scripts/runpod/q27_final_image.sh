#!/usr/bin/env bash
# Queue script (pod_chain.sh): validation of THE FINAL IMAGE before a GHCR tag (the directive's final-artifact rule:
# the image that is pushed is the image that was validated; a rebuilt image is a new candidate and starts again).
# Every run is the image in release mode (image-overlay, baked-in config, no tracing, no config override):
#   1. cold start (empty JIT caches, as a fresh evaluator container) + the official sample with the official client
#   2. BF16 single-run reference on this pod (R2 warm, R1 cold derived)            -> SLO matrix of 1
#   3. start-up as a non-root uid (start + readiness + feature check only)
#   4. returning books (round-robin order at the sample's rate), no tracing
#   5. the image's own single run (R4 warm, R3 cold derived)                       -> SLO matrix of 1 and 4, all refs
#   6. a second official-sample run from a warm start (repeat of the deciding workload), if time is left
# ESTIMATE: 15 + 9 + 3 + 13 + 9 (+ 12) min = ~49 (61) min of queue + ~25 min pod setup.
# The verdict of this session feeds scripts/release_check.sh: CAND_RESULT=$OUT/fin-official-1 REF_RESULT=$OUT/fin-ref
# SINGLE_RESULT=$OUT/fin-own (benchmarks/evaluation/artifact_check.py requires release mode and the image id).
# Usage: SYNC_DIRS=artifacts/image_overlay scripts/runpod/pod_retry_multi.sh "<pod requests>" "<deadline>" q27_final_image.sh <session> <out> <cap min>
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
T0=$(date +%s)
CAND=/root/hermes/${CAND_BUNDLE:-artifacts/image_overlay/$(cat /root/hermes/artifacts/image_overlay/CANDIDATE 2>/dev/null || echo MISSING)}
BF=$(cfg baseline/ref_bf16_uncapped.yaml)
ILV="stress:--scenario t5-interleave"
[[ -f $CAND/manifest.json ]] || { _l note q27 - - STOP "bundle missing: $CAND"; exit 3; }
IMG_ID=$(python3 -I -S -c "import json; print(json.load(open('$CAND/manifest.json'))['image']['id'])")
_l note q27 - - OK "final image bundle $(basename "$CAND") $IMG_ID"
art() {   # NAME: is this result a release-mode run of the image?
  local r; r=$(.venv/bin/python benchmarks/evaluation/artifact_check.py "$OUT/$1" --image-id "$IMG_ID" --json "$OUT/$1/artifact_check.json" 2>&1)
  _l analyse "$1-artifact" - - "$([[ $? -eq 0 ]] && echo OK || echo NOT_RELEASE_ARTIFACT)" "$(echo "$r" | tr '\n' ' ' | cut -c1-300)"
}

# 1. the artifact from a cold start
irun fin-official-1 "$CAND" official
started fin-official-1; art fin-official-1
if ! ok_in_ledger fin-official-1; then
  _l note q27 - - STOP "the final image did not produce a valid official-sample run: see fin-official-1.log"
  exit 3
fi

# 2. reference on this pod
irun fin-ref "$CAND" single --warm --config "$BF"
REFS=("R2 BF16 warm=$OUT/fin-ref" "R1 BF16 cold (derived)=$OUT/fin-ref@cold")
slo fin-official-1 "T1 official sample 0.1 rps (final image, cold start)" $OUT/fin-ref "${REFS[@]}"

# 3. non-root start (the evaluator's uid is not published; docker's default is the image USER = root)
irun fin-uid "$CAND" none --warm --uid 12345
started fin-uid

# 4. returning books, release mode
if within ${LIMIT_ILV:-32} interleave; then
  irun fin-ilv "$CAND" "$ILV" --warm
  art fin-ilv
  slo fin-ilv "T5 interleave 0.1 rps (final image)" $OUT/fin-ref "${REFS[@]}"
fi

# 5. own single run: references R4 / R3 and the SLO proxy of release_check.sh
if within ${LIMIT_OWN:-46} own-single; then
  irun fin-own "$CAND" single --warm
  OWN=("R4 own warm=$OUT/fin-own" "R3 own cold (derived)=$OUT/fin-own@cold")
  for n in fin-official-1 fin-ilv; do
    [[ -f $OUT/$n/summary.json ]] && slo $n "$n (all references)" $OUT/fin-ref "${REFS[@]}" "${OWN[@]}"
  done
fi

# 6. repeat of the deciding workload
if within ${LIMIT_REP:-52} official-repeat; then
  irun fin-official-2 "$CAND" official --warm
  art fin-official-2
  slo fin-official-2 "T1 official sample 0.1 rps (final image, warm start)" $OUT/fin-ref "${REFS[@]}" ${OWN[@]+"${OWN[@]}"}
fi
slo_table
_l note q27 - - OK "queue finished after $(elapsed_min) min"

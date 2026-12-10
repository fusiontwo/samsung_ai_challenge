#!/usr/bin/env bash
# Queue script (pod_chain.sh): validation of THE FINAL IMAGE before a GHCR tag (the directive's final-artifact rule:
# the image that is pushed is the image that was validated; a rebuilt image is a new candidate and starts again).
# Every run is the image in release mode (image-overlay, baked-in config, no tracing, no config override):
#   1. cold start (empty JIT caches, as a fresh evaluator container) + the official sample with the official client
#   2. THE reference on this pod: stock vLLM, BF16 / BF16, no 24 GiB cap, every request alone and cold (prefix cache
#      off) = the organizers' definition (official Q&A relayed 2026-12-10 21:30 KST)   -> SLO matrix of 1
#   3. start-up as a non-root uid (start + readiness + feature check only)
#   4. second and third official-sample runs from a warm start (repeats of the deciding workload)
#   5. returning books (round-robin order at the sample's rate), no tracing, if time is left
# ESTIMATE: 15 + 25 + 3 + 12 + 12 (+ 13) min = ~67 (80) min of queue + ~25 min pod setup.
# The verdict of this session feeds scripts/release_check.sh: CAND_RESULT=$OUT/fin-official-1 REF_RESULT=$OUT/fin-ref
# SINGLE_RESULT=$OUT/fin-ref (the SLO limits are 10x the reference's own per-request cold values; a warm or an own
# single run is not an official condition). benchmarks/evaluation/artifact_check.py requires release mode + image id.
# Usage: SYNC_DIRS=artifacts/image_overlay scripts/runpod/pod_retry_multi.sh "<pod requests>" "<deadline>" scripts/runpod/q27_final_image.sh <session> <out> <cap min>
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
T0=$(date +%s)
CAND=/root/hermes/${CAND_BUNDLE:-artifacts/image_overlay/$(cat /root/hermes/artifacts/image_overlay/CANDIDATE 2>/dev/null || echo MISSING)}
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)      # the official definition: uncapped, per request, cold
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

# 2. the reference on this pod (uncapped BF16 baseline, every request alone and cold)
irun fin-ref "$CAND" single --warm --config "$BFC"
started fin-ref
if ! ok_in_ledger fin-ref; then
  _l note q27 - - STOP "no cold reference on this pod: the final image cannot be judged (see fin-ref.log)"
  exit 3
fi
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/fin-ref")
slo fin-official-1 "T1 official sample 0.1 rps (final image, cold start)" $OUT/fin-ref "${REFS[@]}"

# 3. non-root start (the evaluator's uid is not published; docker's default is the image USER = root)
irun fin-uid "$CAND" none --warm --uid 12345
started fin-uid

# 4. repeats of the deciding workload (the gate asks for >= 3 release-mode runs)
for k in 2 3; do
  if within ${LIMIT_REP:-$((46 + 12 * (k - 2)))} official-repeat-$k; then
    irun fin-official-$k "$CAND" official --warm
    art fin-official-$k
    slo fin-official-$k "T1 official sample 0.1 rps (final image, warm start, run $k)" $OUT/fin-ref "${REFS[@]}"
  fi
done

# 5. returning books, release mode
if within ${LIMIT_ILV:-70} interleave; then
  irun fin-ilv "$CAND" "$ILV" --warm
  art fin-ilv
  slo fin-ilv "T5 interleave 0.1 rps (final image)" $OUT/fin-ref "${REFS[@]}"
fi
slo_table
_l note q27 - - OK "queue finished after $(elapsed_min) min"

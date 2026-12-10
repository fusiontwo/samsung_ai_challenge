#!/usr/bin/env bash
# Queue script (dropped into /root/queue while q26_slo_s8.sh runs; pod_chain.sh starts it when q26 ends): the rest of
# the approved pod time in the SAME session, against the SAME same-pod cold reference ($OUT/ref-cold of q26). A second
# session would pay ~25 min of pod setup and ~25 min of reference again.
# Order = value for the release decision first:
#   1. second and third official-sample runs of the CANDIDATE image in release mode (warm start): the gate asks for
#      >= 3 release-mode runs of the deciding workload; with img-official-1 of q26 that is three.
#   2. the v1.3.0 IMAGE (the one that failed the official evaluation) on the returning-books order, release mode. The
#      candidate's run of the same workload is ilv-cand of q26. Question: does the image that scored 57% / 0.0383
#      req/s officially lose its SLO when books come back after other books (host KV tier or prefill again)? Never
#      measured for any build before this session.
#   3. the native-MTP arm with an image that contains the speculative-row routing fix (EXP-075 runs 4-6; the
#      candidate image does not, its MTP answers are wrong): ARM_BUNDLE + exp_v132_mtp2.yaml (context limit 212,992,
#      margin 1.3 GiB: a measurement of MTP, not a release configuration). Only if q26's start-only probe (cap-mtp2)
#      filed a pool that holds the largest request of the sample. Official sample at the official rate (outputs,
#      accuracy against the BF16 reference, SLO, memory, speculator counters), then the saturated burst (throughput).
# Budget: the pod's AGE decides, not this script's start (approved 192 min from pod creation for all sessions):
# a block starts only while its end stays inside ~187 min. POD_T0 = creation time of the pod (UTC), set below.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
T0=$(date +%s)
POD_T0=$(date -u -d "${POD_CREATED_UTC:-2026-12-10 13:19:22}" +%s)
age() { echo $(( ($(date +%s) - POD_T0) / 60 )); }
pod_within() { local lim=$1 what=$2 a; a=$(age)
  if (( a >= lim )); then _l note "$what" - - SKIPPED "pod age ${a} min >= ${lim} min mark (approved 192 min)"; return 1; fi
  return 0; }
CAND=/root/hermes/${CAND_BUNDLE:-artifacts/image_overlay/$(cat /root/hermes/artifacts/image_overlay/CANDIDATE 2>/dev/null || echo MISSING)}
V130=/root/hermes/${V130_BUNDLE:-artifacts/image_overlay/v1.3.0}
ARM=/root/hermes/${ARM_BUNDLE:-artifacts/image_overlay/$(cat /root/hermes/artifacts/image_overlay/SPEC_IMAGE 2>/dev/null || echo MISSING)}
ILV="stress:--scenario t5-interleave"
W3S="stress:--scenario t2-burst"
[[ -f $CAND/manifest.json ]] || { _l note q28 - - STOP "bundle missing: $CAND"; exit 3; }
if ! ok_in_ledger ref-cold; then
  _l note q28 - - STOP "no cold reference of this pod in the ledger (q26 block 2): nothing here can be judged"; exit 3
fi
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
IMG_ID=$(python3 -I -S -c "import json; print(json.load(open('$CAND/manifest.json'))['image']['id'])")
art() {   # NAME: is this result a release-mode run of the image?
  local r; r=$(.venv/bin/python benchmarks/evaluation/artifact_check.py "$OUT/$1" --image-id "$IMG_ID" --json "$OUT/$1/artifact_check.json" 2>&1)
  _l analyse "$1-artifact" - - "$([[ $? -eq 0 ]] && echo OK || echo NOT_RELEASE_ARTIFACT)" "$(echo "$r" | tr '\n' ' ' | cut -c1-300)"
}
spec() { _l analyse "$1-spec" - - OK "$(grep -hE '^vllm:spec_decode_(num_drafts|num_draft_tokens|num_accepted_tokens|num_accepted_tokens_per_pos)_total' $OUT/$1/metrics.prom 2>/dev/null | sed -E 's/engine="0",model_name="[^"]*",?//; s/^vllm:spec_decode_//' | tr '\n' ' ' | cut -c1-300) | finish: $(grep -hE '^vllm:request_success_total' $OUT/$1/metrics.prom 2>/dev/null | grep -v ' 0.0$' | sed -E 's/.*finished_reason="([a-z]+)".* ([0-9.]+)$/\1=\2/' | tr '\n' ' ')"; }
_l note q28 - - OK "follow-up in the same session: pod age $(age) min, candidate $(basename "$CAND") $IMG_ID"

# 1. repeats of the deciding workload, release mode
for k in 2 3; do
  if pod_within ${LIMIT_REP:-172} "fin-official-$k"; then
    irun fin-official-$k "$CAND" official --warm
    art fin-official-$k
    slo fin-official-$k "T1 official sample 0.1 rps (candidate image, warm start, run $k)" $OUT/ref-cold "${REFS[@]}"
  fi
done

# 2. the officially failed image on returning books, release mode
if [[ -f $V130/manifest.json ]] && pod_within ${LIMIT_ILV130:-170} ilv-v130; then
  irun ilv-v130 "$V130" "$ILV" --warm
  started ilv-v130
  slo ilv-v130 "T5 interleave 0.1 rps (v1.3.0 image, release mode)" $OUT/ref-cold "${REFS[@]}"
  _l analyse ilv-v130-kv - - OK "$(grep -c 'Preempt\|preempt' $OUT/ilv-v130/server.log) preempt lines; $(grep -hE '^vllm:(prompt_tokens_cached_by_source|prompt_tokens)_total' $OUT/ilv-v130/metrics.prom 2>/dev/null | sed -E 's/engine="0",model_name="[^"]*",?//' | tr '\n' ' ' | cut -c1-240)"
fi

# 3. native MTP, image with the routing fix
if [[ -f $ARM/manifest.json ]] && awk -F'\t' '$2=="analyse" && $3=="cap-mtp2" && $6=="OK"{f=1} END{exit !f}' "$LEDGER"; then
  SC=$(cfg experiments/a100/exp_v132_mtp2.yaml)
  if pod_within ${LIMIT_MTP:-170} os-mtp2; then
    irun os-mtp2 "$ARM" official --warm --config "$SC"
    started os-mtp2
    slo os-mtp2 "T1 official sample 0.1 rps (MTP k=2 arm, image $(basename "$ARM"))" $OUT/ref-cold "${REFS[@]}"
    spec os-mtp2
    if ok_in_ledger os-mtp2 && pod_within ${LIMIT_MTP_B:-178} w03s-mtp2; then
      irun w03s-mtp2 "$ARM" "$W3S" --warm --trace --config "$SC"
      slo w03s-mtp2 "T2 burst of the 60 sample requests (MTP k=2 arm)" $OUT/ref-cold "${REFS[@]}"
      cpa $OUT/w03s-mtp2
      spec w03s-mtp2
    fi
  fi
else
  _l note mtp-arm - - SKIPPED "no arm bundle ($ARM) or q26's capacity probe did not file cap-mtp2 OK"
fi
slo_table
_l note q28 - - OK "follow-up finished after $(elapsed_min) min, pod age $(age) min"

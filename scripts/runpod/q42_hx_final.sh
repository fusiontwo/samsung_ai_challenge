#!/usr/bin/env bash
# Release verification of one immutable candidate bundle. Candidate runs always use its baked configuration.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
CAND=$IO/$(cat "$IO/HX_FINAL" 2>/dev/null || echo MISSING)
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
[[ -f $CAND/manifest.json ]] || { _l note q42 - - BLOCKED "final image bundle is missing"; exit 3; }
ID=$(bundle_id "$CAND")

# RunPod's SSH bootstrap adds these two paths above the pinned base image. Put them aside for strict overlay checks.
aside=$(mktemp -d /tmp/hermes-ssh-bootstrap.XXXXXX)
for entry in /usr/lib/python3/dist-packages/ssh_import_id /usr/lib/python3/dist-packages/ssh_import_id-5.11.egg-info; do
  if [[ -e $entry ]]; then mv -- "$entry" "$aside/" || exit 3; fi
done
restore_ssh_bootstrap() {
  local p
  for p in "$aside"/*; do [[ ! -e $p ]] || mv -- "$p" /usr/lib/python3/dist-packages/; done
  rmdir "$aside"
}
trap restore_ssh_bootstrap EXIT

gate() {
  local name=$1 ref=$2
  shift 2
  local verdict rc=0
  verdict=$(.venv/bin/python benchmarks/evaluation/final_run_gate.py "$OUT/$name" "$OUT/$ref" +    --image-id "$ID" --json "$OUT/$name/final_gate.json" "$@") || rc=$?
  _l analyse "$name-gate" - "$ref" "$([[ $rc == 0 ]] && echo PASS || echo FAIL)" "$verdict"
  return "$rc"
}

measure() {
  local name=$1 ref=$2 client=$3
  shift 3
  irun "$name" "$CAND" "$client" "$@"
  if ! ok_in_ledger "$name"; then _l note "$name" - - FAIL "startup, feature or client failure"; return 3; fi
  art "$name" "$ID"
  jitstall "$name"
  kvsrc "$name"
  gate "$name" "$ref"
}

reference() {
  local name=$1 client=$2
  irun "$name" "$CAND" "$client" --warm --config "$BFC"
  if ! ok_in_ledger "$name"; then _l note "$name" - - BLOCKED "cold uncapped reference failed"; return 3; fi
}

# Start with empty caches and prove the public sample. The reference starts after the candidate to keep that start cold.
irun release-official "$CAND" official
ok_in_ledger release-official || exit 3
reference release-ref single || exit 3
gate release-official release-ref --cold || exit 4

measure release-burst release-ref "stress:--scenario t2-burst" --warm || exit 4
measure release-burst-repeat release-ref "stress:--scenario t2-burst" --warm || exit 4
measure release-returning release-ref "stress:--scenario t5-interleave" --warm || exit 4

NR="stress:--scenario t8-overload"
reference release-no-reuse-ref "$NR --arrival closed --concurrency 1" || exit 3
measure release-no-reuse release-no-reuse-ref "$NR" --warm || exit 4

H10="stress:--scenario t10-holdout"
reference release-holdout-ref "$H10 --arrival closed --concurrency 1" || exit 3
measure release-holdout release-holdout-ref "$H10" --warm || exit 4
_l note q42 - - PASS "six runs passed after $(elapsed_min) min on image $ID"

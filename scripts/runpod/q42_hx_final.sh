#!/usr/bin/env bash
# Release verification of one immutable candidate bundle. Candidate runs always use its baked configuration.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
CAND=$IO/${HERMES_FINAL_BUNDLE:-$(cat "$IO/HX_FINAL" 2>/dev/null || echo MISSING)}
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
  verdict=$(.venv/bin/python benchmarks/evaluation/final_run_gate.py "$OUT/$name" "$OUT/$ref" \
    --image-id "$ID" --json "$OUT/$name/final_gate.json" \
    --requests-csv "$OUT/$name/request_slo_breakdown.csv" "$@") || rc=$?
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

# Reuse the completed same-pod reference for one saturated measurement when an
# earlier latency failure prevented the regular suite from reaching the burst.
if [[ ${HERMES_FINAL_PENDING_BURST:-0} == 1 ]]; then
  ok_in_ledger release-burst && exit 0
  pod_within 95 release-burst || exit 0
  if ! .venv/bin/python - "$OUT/release-official/final_gate.json" <<'PY'
import json
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
if not path.is_file():
    sys.exit(1)
checks = json.loads(path.read_text())["checks"]
failed = {key for key, verdict in checks.items() if verdict != "PASS"}
sys.exit(0 if failed and failed <= {"slo_official", "slo_internal_7x", "sensitivity_0.8x"} else 1)
PY
  then exit 0; fi
  measure release-burst release-ref "stress:--scenario t2-burst" --warm
  exit $?
fi

# A resumed campaign uses its own cold references for every measurement on the new pod.
suite_failed=0
checked() {
  if "$@"; then return 0; fi
  suite_failed=1
  if [[ ${HERMES_FINAL_STOP_ON_FAILURE:-0} == 1 ]]; then
    _l note q42 - - STOP "required check failed: $*"
    exit 1
  fi
}
if [[ ${HERMES_FINAL_REMAINDER:-0} == 0 ]]; then
  # Start with empty caches before the BF16 reference.
  irun release-official "$CAND" official
  ok_in_ledger release-official || exit 3
  reference release-ref single || exit 3
  checked gate release-official release-ref --cold
  if [[ $(.venv/bin/python -c 'import json,sys; a=json.load(open(sys.argv[1])); print(a.get("checks", {}).get("memory_official"))' \
         "$OUT/release-official/final_gate.json") != PASS ]]; then
    _l note q42 - - STOP "official image memory gate failed or is missing"
    exit 4
  fi
  checked measure release-burst release-ref "stress:--scenario t2-burst" --warm
fi

H10="stress:--scenario t10-holdout"
checked reference release-holdout-ref "$H10 --arrival closed --concurrency 1"
if ok_in_ledger release-holdout-ref; then
  checked measure release-holdout release-holdout-ref "$H10" --warm
fi

if [[ ${HERMES_FINAL_REMAINDER:-0} == 0 ]]; then
  checked measure release-returning release-ref "stress:--scenario t5-interleave" --warm
  checked measure release-burst-repeat release-ref "stress:--scenario t2-burst" --warm
fi

# The overload candidate can run long after its last scheduled arrival. Finish
# the bounded burst and sibling evidence before starting it in a full suite.
NR="stress:--scenario t8-overload"
checked reference release-no-reuse-ref "$NR --arrival closed --concurrency 1"
if ok_in_ledger release-no-reuse-ref; then
  checked measure release-no-reuse release-no-reuse-ref "$NR" --warm
fi

if [[ ${HERMES_FINAL_REMAINDER:-0} != 0 ]]; then
  irun release-burst "$CAND" "stress:--scenario t2-burst" --warm
  if ok_in_ledger release-burst && reference release-ref single; then
    gate release-burst release-ref || suite_failed=1
  else
    suite_failed=1
  fi
  # The resumed allocation only covers the remaining priority workloads.
  _l note q42 - - BLOCKED "T5 and T2 repeat are outside this remaining budget"
  suite_failed=1
fi
_l note q42 - - "$([[ $suite_failed == 0 ]] && echo PASS || echo FAIL)" "suite finished after $(elapsed_min) min on image $ID"
exit "$suite_failed"

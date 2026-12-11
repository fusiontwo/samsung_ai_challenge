#!/usr/bin/env bash
# q61 = rc9 (hermes:v1.3.5-rc9-flush sha256:31a9730e...) on the independent hold-out (G11) and on T8 (no reuse above
# capacity), each with its same-pod cold reference. Runs only after the user's explicit approval.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
CAND=/root/hermes/artifacts/image_overlay/v1.3.5-rc9
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
[[ -f $CAND/manifest.json ]] || { _l note q61_hx_rc9_holdout - - BLOCKED "v1.3.5-rc9 bundle is missing"; exit 3; }
ID=$(bundle_id "$CAND")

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
  # hard stop only on what the official evaluation itself would fail besides latency
  if ! .venv/bin/python - "$OUT/$name/final_gate.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["checks"]
bad = [k for k in ("errors", "memory_official", "accuracy_official", "features", "artifact") if c.get(k) != "PASS"]
print("hard checks:", "PASS" if not bad else "FAIL " + ",".join(bad))
sys.exit(1 if bad else 0)
PY
  then _l note q61_hx_rc9_holdout - - STOP "$name failed a hard check (errors / memory / accuracy / features / artifact)"; exit 4; fi
  return 0
}

# candidate run; LIMIT_S > 0 bounds the client (a run cut by the bound is filed, gated later as NOT MEASURED)
cand() {
  local name=$1 ref=$2 client=$3 limit=${4:-0}
  shift 4 2>/dev/null || shift $#
  local guard=""
  if (( limit > 0 )); then
    ( sleep "$limit"
      for p in $(pgrep -f "loadgen\.py .*--out [^ ]*/${name}( |\$)" 2>/dev/null); do kill "$p" 2>/dev/null; done
      echo "client bound ${limit}s reached for $name" ) &
    guard=$!
  fi
  irun "$name" "$CAND" "$client" "$@"
  [[ -n $guard ]] && kill "$guard" 2>/dev/null
  if ! ok_in_ledger "$name"; then _l note "$name" - - FAIL "startup, feature or client failure (or client bound)"; return 3; fi
  art "$name" "$ID"
  jitstall "$name"
  kvsrc "$name"
  shed "$name"
  [[ -d $OUT/$ref ]] && ok_in_ledger "$ref" && gate "$name" "$ref"
  return 0
}

reference() {
  local name=$1 client=$2
  irun "$name" "$CAND" "$client" --warm --config "$BFC"
  if ! ok_in_ledger "$name"; then _l note "$name" - - BLOCKED "cold uncapped reference failed"; return 3; fi
}


H10="stress:--scenario t10-holdout"
if pod_within 14 release-holdout-ref && reference release-holdout-ref "$H10 --arrival closed --concurrency 1"; then
  pod_within 44 release-holdout && cand release-holdout release-holdout-ref "$H10" 900 --warm
fi
NR="stress:--scenario t8-overload"
if pod_within 54 release-no-reuse; then
  cand release-no-reuse release-no-reuse-ref "$NR" 720 --warm
  pod_within 64 release-no-reuse-ref && reference release-no-reuse-ref "$NR --arrival closed --concurrency 1" \
    && ok_in_ledger release-no-reuse && gate release-no-reuse release-no-reuse-ref
fi

_l note q61_hx_rc9_holdout - - DONE "queue finished after $(elapsed_min) min"
exit 0

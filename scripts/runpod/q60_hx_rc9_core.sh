#!/usr/bin/env bash
# q60 = rc9 (rc7 + API-FLUSH, hermes:v1.3.5-rc9-flush sha256:31a9730e..., built from 35de7ca on cand/hx-flush-1211) on the
# release core, every run judged against a reference measured on THIS pod. Runs only after the user's explicit approval.
# Order: cold start + public sample, the same-pod reference (everything after it is gated at once), the burst order
# that failed rc6 at the official threshold (T2 shuffled, seed 4242), T2, the per-book short/long mix, T5 if time.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
CAND=/root/hermes/artifacts/image_overlay/v1.3.5-rc9
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
[[ -f $CAND/manifest.json ]] || { _l note q60_hx_rc9_core - - BLOCKED "v1.3.5-rc9 bundle is missing"; exit 3; }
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
  then _l note q60_hx_rc9_core - - STOP "$name failed a hard check (errors / memory / accuracy / features / artifact)"; exit 4; fi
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


irun release-official "$CAND" official
ok_in_ledger release-official || { _l note q60 - - STOP "official run failed"; exit 3; }
art release-official "$ID"; jitstall release-official; kvsrc release-official; shed release-official
if pod_within 40 release-ref && reference release-ref single; then
  gate release-official release-ref --cold
fi
pod_within 56 release-burst-shuffled && cand release-burst-shuffled release-ref \
  "stress:--scenario t2-burst --order shuffle --seed 4242" 420 --warm
pod_within 62 release-burst && cand release-burst release-ref "stress:--scenario t2-burst" 420 --warm
pod_within 66 mix-family-next-s11 && cand mix-family-next-s11 release-ref "stress:--tasks official-sample --arrival family --book-rate 0.034 --within-gap 0 --class capacity --first-kind next --seed 11" 480 --warm
pod_within 58 release-returning && cand release-returning release-ref "stress:--scenario t5-interleave" 780 --warm

_l note q60_hx_rc9_core - - DONE "queue finished after $(elapsed_min) min"
exit 0

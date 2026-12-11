#!/usr/bin/env bash
# 2026-12-11 evening: validation of the rc7 image (rc6 + S14 burst settle, hermes:v1.3.5-rc7-settle sha256:d85bdf5a...,
# built from ee29014 on cand/hx-settle-1211) on the release workloads, every run judged against a reference measured on
# THIS pod. Runs only after the user's explicit approval of this session. Order = what decides tonight's submission
# first: cold start + public sample, the T2 burst S14 targets, then the same-pod reference that gates both. Pod age marks (minutes, lib_session.sh) keep the queue inside the
# approved time. Stop: any request error, official memory or official accuracy failure (SLO failures are recorded and
# the queue goes on: they are the measurement).
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
CAND=/root/hermes/artifacts/image_overlay/v1.3.5-rc7
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
[[ -f $CAND/manifest.json ]] || { _l note q58 - - BLOCKED "rc7 bundle is missing"; exit 3; }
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
  then _l note q58 - - STOP "$name failed a hard check (errors / memory / accuracy / features / artifact)"; exit 4; fi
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

# A. empty caches: image start-up within the evaluator's limit, public sample (S14 must not cost the sample)
irun release-official "$CAND" official
ok_in_ledger release-official || { _l note q58 - - STOP "official run failed"; exit 3; }
art release-official "$ID"; jitstall release-official; kvsrc release-official; shed release-official

# B. T2 burst (60 at t=0): the failure S14 addresses (rc6: worst TTFT 8.27x, 0.8x 54/60)
cand release-burst release-ref "stress:--scenario t2-burst" 0 --warm

# C. same-pod reference of the 60 public requests: gates A and B now, D-F below
if pod_within 70 release-ref && reference release-ref single; then
  gate release-official release-ref --cold
  ok_in_ledger release-burst && gate release-burst release-ref
fi

# D. burst in another order (T03), E. T2 repeat
pod_within 78 release-burst-shuffled && cand release-burst-shuffled release-ref \
  "stress:--scenario t2-burst --order shuffle --seed 4242" 420 --warm
pod_within 86 release-burst-repeat && cand release-burst-repeat release-ref "stress:--scenario t2-burst" 420 --warm

# F. short / long mix, public request ids (T5)
pod_within 100 release-returning && cand release-returning release-ref "stress:--scenario t5-interleave" 780 --warm

# G. no prefix reuse above capacity (T8), bound 12 min, then its reference
NR="stress:--scenario t8-overload"
if pod_within 112 release-no-reuse; then
  cand release-no-reuse release-no-reuse-ref "$NR" 720 --warm
  pod_within 122 release-no-reuse-ref && reference release-no-reuse-ref "$NR --arrival closed --concurrency 1" \
    && ok_in_ledger release-no-reuse && gate release-no-reuse release-no-reuse-ref
fi

_l note q58 - - DONE "queue finished after $(elapsed_min) min on image $ID"
exit 0

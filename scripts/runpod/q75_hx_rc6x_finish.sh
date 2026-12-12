#!/usr/bin/env bash
# q75 (2026-12-12 evening): finish the v1.3.6-rc6-exact release core that q72 stopped after the public sample (q72's
# gate call used --requests-csv, which this branch's final_run_gate.py did not have yet: tool error, no candidate failure;
# the public sample itself re-gated on the host: all 13 checks PASS). Every run is gated against a reference measured on
# THIS pod (uncapped BF16 baseline, every request alone and cold); the gate needs the same host, so the public reference
# is measured again for T2.
#   0. (rest_attach, during the model download, no model needed) attention probe round 3: exact lazy acc_o rescale
#      (fa2_lazyrs, bit identity checked against vLLM's FA2) next to the round 1-2 probes.
#   1. T8 (no reuse, above capacity: the workload that predicts the official score) + its same-pod reference.
#   2. T2 shuffled (seed 4242: the order that failed rc6 of 12-11) + the public sample's same-pod reference.
# Not in this session: holdout, T2 repeat (NOT MEASURED for this candidate).
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
source /root/hermes/scripts/runpod/lib_ab.sh
T0=$(date +%s)
QNAME=q75_hx_rc6x_finish
CAND=/root/hermes/artifacts/image_overlay/v1.3.6-rc6-exact
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
[[ -f $CAND/manifest.json ]] || { _l note "$QNAME" - - BLOCKED "bundle missing: $CAND"; exit 3; }
ssh_bootstrap_aside
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 5 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
M=$OUT/micro
[[ -s $M/attn_probe.log ]] && _l analyse micro-attn-probe - - "$([[ -s $M/attn_probe.json ]] && echo OK || echo FAIL)" \
  "$(grep -c '^== ' "$M/attn_probe.log") shapes; $(grep -m1 -o "bit-identical vs vLLM: {[^}]*}" "$M/attn_probe.log" | cut -c1-300)"
ID=$(bundle_id "$CAND")
_l note "$QNAME" - - OK "candidate $(basename "$CAND") image $ID"

gate() {
  local name=$1 ref=$2
  shift 2
  local verdict rc=0
  verdict=$(.venv/bin/python benchmarks/evaluation/final_run_gate.py "$OUT/$name" "$OUT/$ref" \
    --image-id "$ID" --json "$OUT/$name/final_gate.json" \
    --requests-csv "$OUT/$name/request_slo_breakdown.csv" "$@") || rc=$?
  _l analyse "$name-gate" - "$ref" "$([[ $rc == 0 ]] && echo PASS || echo FAIL)" "$verdict"
  if ! .venv/bin/python - "$OUT/$name/final_gate.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["checks"]
bad = [k for k in ("errors", "memory_official", "accuracy_official", "features", "artifact") if c.get(k) != "PASS"]
print("hard checks:", "PASS" if not bad else "FAIL " + ",".join(bad))
sys.exit(1 if bad else 0)
PY
  then _l note "$QNAME" - - STOP "$name failed a hard check (errors / memory / accuracy / features / artifact)"; kill "$CLK" 2>/dev/null; exit 4; fi
  return 0
}

cand() {   # name ref client bound_s [args]; the bound counts the server start (memory: pod-queue-client-bound)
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
  art "$name" "$ID"; jitstall "$name"; kvsrc "$name"; shed "$name"
  [[ -d $OUT/$ref ]] && ok_in_ledger "$ref" && gate "$name" "$ref"
  return 0
}

reference() {
  local name=$1 client=$2
  irun "$name" "$CAND" "$client" --warm --config "$BFC"
  if ! ok_in_ledger "$name"; then _l note "$name" - - BLOCKED "cold uncapped reference failed"; return 3; fi
}

NR="stress:--scenario t8-overload"
if pod_within 12 release-no-reuse; then
  cand release-no-reuse release-no-reuse-ref "$NR" 780 --warm   # never --trace in a release run (q72 / q75 error, 12-12)
  pod_within 26 release-no-reuse-ref && reference release-no-reuse-ref "$NR --arrival closed --concurrency 1" \
    && ok_in_ledger release-no-reuse && gate release-no-reuse release-no-reuse-ref
fi
pod_within 34 release-burst-shuffled && cand release-burst-shuffled release-ref \
  "stress:--scenario t2-burst --order shuffle --seed 4242" 480 --warm
if ok_in_ledger release-burst-shuffled && pod_within 40 release-ref && reference release-ref single; then
  gate release-burst-shuffled release-ref
fi
kill "$CLK" 2>/dev/null
_l note "$QNAME" - - DONE "queue finished after $(elapsed_min) min, pod age $(age) min"
exit 0

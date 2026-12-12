#!/usr/bin/env bash
# q72 (2026-12-12 evening): v1.3.6-rc6 release core on ONE A100 pod, every run gated against a reference measured on
# THIS pod (uncapped BF16 baseline, every request alone and cold).
#   0. (rest_attach, during the model download, no model needed) SM80: HX-PV2 bit identity vs unmodified FA2 2.7.4 (a100
#      tile, pytest), HX micro vs vLLM FA2 at the SEG-FA2 shapes (bit identity + time + clock), GDN-TRIL tests + micro.
#   1. candidate choice (scripts/runpod/hx_decide.py): rc6-hx if HX-PV2 is bit-identical to vLLM FA2 on every shape and
#      >= 3 % faster on the T8-weighted attention time, else rc6-exact (CONV + page scalar only). Both are images whose
#      production config is the candidate (no runtime config).
#   2. release core, release-deciding runs first: public sample cold start (official client), its same-pod reference,
#      T2 shuffled (seed 4242: the order that failed rc6 of 12-11), T8 + its same-pod reference.
# Holdout and T2 repeat are NOT in this session (budget); they stay NOT MEASURED for this candidate.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
source /root/hermes/scripts/runpod/lib_ab.sh
T0=$(date +%s)
QNAME=q72_hx_rc6_release
HXB=/root/hermes/artifacts/image_overlay/v1.3.6-rc6-hx
EXB=/root/hermes/artifacts/image_overlay/v1.3.6-rc6-exact
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
for b in "$HXB" "$EXB"; do [[ -f $b/manifest.json ]] || { _l note "$QNAME" - - BLOCKED "bundle missing: $b"; exit 3; }; done
ssh_bootstrap_aside
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 5 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
M=$OUT/micro; mkdir -p "$M"
for f in hx_tests hx_attn tril_tests gdn_tril_bench; do
  [[ -s $M/$f.log ]] && _l analyse "micro-$f" - - "$(grep -qE ' failed|Error|Traceback' "$M/$f.log" && echo FAIL || echo OK)" \
    "$(grep -E 'passed|failed' "$M/$f.log" | tail -1 | cut -c1-120) $(case $f in hx_attn) echo "$(grep -c 'bit hx=vllm' "$M/$f.log") shapes";; gdn_tril_bench) echo "$(grep -c '"bit_identical": true' "$M/$f.log") of $(grep -c '"bit_identical"' "$M/$f.log") configs bit-identical";; esac)"
done
if [[ -s $M/hx_attn.json ]] && grep -q " passed" "$M/hx_tests.log" 2>/dev/null && ! grep -q " failed" "$M/hx_tests.log" \
   && python3 scripts/runpod/hx_decide.py "$M/hx_attn.json" > "$M/hx_decision.json"; then
  CAND=$HXB
else
  CAND=$EXB
fi
_l note "$QNAME" - - OK "candidate $(basename "$CAND"): $(cat "$M/hx_decision.json" 2>/dev/null | cut -c1-400)"
ID=$(bundle_id "$CAND")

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

pod_within 16 release-official || { _l note "$QNAME" - - STOP "late start"; kill "$CLK"; exit 3; }
irun release-official "$CAND" official
ok_in_ledger release-official || { _l note "$QNAME" - - STOP "official run failed"; kill "$CLK"; exit 3; }
art release-official "$ID"; jitstall release-official; kvsrc release-official; shed release-official
if pod_within 32 release-ref && reference release-ref single; then
  gate release-official release-ref --cold
fi
pod_within 54 release-burst-shuffled && cand release-burst-shuffled release-ref \
  "stress:--scenario t2-burst --order shuffle --seed 4242" 480 --warm
NR="stress:--scenario t8-overload"
if pod_within 62 release-no-reuse; then
  cand release-no-reuse release-no-reuse-ref "$NR" 780 --warm   # never --trace in a release run (q72 / q75 error, 12-12)
  pod_within 72 release-no-reuse-ref && reference release-no-reuse-ref "$NR --arrival closed --concurrency 1" \
    && ok_in_ledger release-no-reuse && gate release-no-reuse release-no-reuse-ref
fi
kill "$CLK" 2>/dev/null
_l note "$QNAME" - - DONE "queue finished after $(elapsed_min) min, pod age $(age) min"
exit 0

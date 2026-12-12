#!/usr/bin/env bash
# q81 (2026-12-12 night; needs the user's GPU approval): release validation of v1.3.7-rc12-gl = rc11-workspace +
# GDN-LIFETIME package A (HERMES_GDN_LIFETIME=1: GDN prefill intermediates released after their last reader, exact;
# MODEL -352 MiB of transient peak, ~20 KV blocks). Every gate uses a reference measured on THIS pod.
# The same-pod A/B against rc11 runs right after the T8 reference, so the throughput verdict arrives first.
#   1. T8 rc12 (first server start = cold Triton cache) + its same-pod reference
#   2. rc11 on T8 (same pod): measured difference rc12 vs rc11, KV blocks of both builds
#   3. public sample rc12 with the official client + its same-pod reference
#   4. T2 shuffled rc12 (seed 4242), gated against the public reference
# Never --trace in a release run.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
source /root/hermes/scripts/runpod/lib_ab.sh
T0=$(date +%s)
QNAME=q81_hx_rc12gl_val
CAND=/root/hermes/artifacts/image_overlay/v1.3.7-rc12-gl
GOLD=/root/hermes/artifacts/image_overlay/v1.3.6-rc11-ws
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
for b in "$CAND" "$GOLD"; do
  [[ -f $b/manifest.json ]] || { _l note "$QNAME" - - BLOCKED "bundle missing: $b"; exit 3; }
done
ssh_bootstrap_aside
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 5 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
ID=$(bundle_id "$CAND")
GID=$(bundle_id "$GOLD")
_l note "$QNAME" - - OK "candidate $(basename "$CAND") image $ID; A/B arm $(basename "$GOLD") image $GID; gpu $(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"

gate() {
  local name=$1 ref=$2 id=$3
  shift 3
  local verdict rc=0
  verdict=$(.venv/bin/python benchmarks/evaluation/final_run_gate.py "$OUT/$name" "$OUT/$ref" \
    --image-id "$id" --json "$OUT/$name/final_gate.json" \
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

run_bundle() {   # name bundle id ref client bound_s [args]; the bound counts the server start (memory: pod-queue-client-bound)
  local name=$1 bundle=$2 id=$3 ref=$4 client=$5 limit=${6:-0}
  shift 6 2>/dev/null || shift $#
  local guard=""
  if (( limit > 0 )); then
    ( sleep "$limit"
      for p in $(pgrep -f "loadgen\.py .*--out [^ ]*/${name}( |\$)" 2>/dev/null); do kill "$p" 2>/dev/null; done
      echo "client bound ${limit}s reached for $name" ) &
    guard=$!
  fi
  irun "$name" "$bundle" "$client" "$@"
  [[ -n $guard ]] && kill "$guard" 2>/dev/null
  if ! ok_in_ledger "$name"; then _l note "$name" - - FAIL "startup, feature or client failure (or client bound)"; return 3; fi
  art "$name" "$id"; jitstall "$name"; kvsrc "$name"; shed "$name"; spec "$name"
  [[ -d $OUT/$ref ]] && ok_in_ledger "$ref" && gate "$name" "$ref" "$id"
  return 0
}

reference() {
  local name=$1 client=$2
  irun "$name" "$CAND" "$client" --warm --config "$BFC"
  if ! ok_in_ledger "$name"; then _l note "$name" - - BLOCKED "cold uncapped reference failed"; return 3; fi
}

NR="stress:--scenario t8-overload"
# 1. T8: the first server start of this pod (cold Triton cache: the JIT prewarm path of the image is exercised)
if pod_within 24 release-no-reuse; then
  run_bundle release-no-reuse "$CAND" "$ID" release-no-reuse-ref "$NR" 960
  pod_within 40 release-no-reuse-ref && reference release-no-reuse-ref "$NR --arrival closed --concurrency 1" \
    && ok_in_ledger release-no-reuse && gate release-no-reuse release-no-reuse-ref "$ID" --cold
fi
# 2. rc11 on T8, same pod (A/B for the measured difference; not a release gate of rc12)
pod_within 40 rc11-no-reuse && run_bundle rc11-no-reuse "$GOLD" "$GID" release-no-reuse-ref "$NR" 780 --warm
# 3. public sample, official client, + same-pod reference (cold gate)
if pod_within 54 release-official; then
  irun release-official "$CAND" official --warm
  if ok_in_ledger release-official; then
    art release-official "$ID"; jitstall release-official; kvsrc release-official; shed release-official; spec release-official
    if pod_within 68 release-ref && reference release-ref single; then
      gate release-official release-ref "$ID"
    fi
  else
    _l note release-official - - FAIL "official run failed"
  fi
fi
# 4. T2 shuffled (seed 4242), gated against the public reference of this pod
pod_within 84 release-burst-shuffled && run_bundle release-burst-shuffled "$CAND" "$ID" release-ref \
  "stress:--scenario t2-burst --order shuffle --seed 4242" 480 --warm
# KV pool of both builds from their own server logs (vLLM's post-warm-up sizing line)
for r in release-no-reuse rc11-no-reuse; do
  [[ -f $OUT/$r/server.log ]] && _l analyse "$r-kvpool" - - OK "$(grep -h 'Memory after warmup' "$OUT/$r/server.log" | tail -1 | sed 's/.*Memory after warmup: //' | cut -c1-300)"
done
kill "$CLK" 2>/dev/null
_l note "$QNAME" - - DONE "queue finished after $(elapsed_min) min, pod age $(age) min"
exit 0

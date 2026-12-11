#!/usr/bin/env bash
# Full T2 critical-path attribution first. Only run structural Prefill comparisons after it.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
CAND=$IO/$(cat "$IO/HX_EXACT" 2>/dev/null || echo MISSING)
MTPW=$IO/$(cat "$IO/MTPW" 2>/dev/null || echo MISSING)
RC11=$IO/v1.3.2-rc11
W3S="stress:--scenario t2-burst"
[[ -f $CAND/manifest.json ]] || { _l note q41 - - STOP "bundle missing: $CAND"; exit 3; }

timeline() {
  local name=$1 bundle=$2 config=$3 dir=$OUT/$1 trace
  rm -rf /tmp/hermes-t2-timeline
  mkdir -p /tmp/hermes-t2-timeline
  irun "$name" "$bundle" "timeline:--scenario t2-burst" --warm --trace --config "$(cfg "$config")"
  if ok_in_ledger "$name"; then
    cpa "$dir"
    for trace in /tmp/hermes-t2-timeline/*.pt.trace.json*; do
      [[ -f "$trace" ]] || continue
      if timeout 180 .venv/bin/python benchmarks/analysis/t2_timeline.py "$trace" \
        --out "$dir/gpu_timeline.json" >> "$dir/timeline.err" 2>&1; then
        _l analyse "$name-kernels" - - OK "$(du -h "$trace" | cut -f1) full trace summarized"
        return 0
      fi
    done
  fi
  _l analyse "$name-kernels" - - FAIL "check timeline.err and server.log"
  return 1
}

if ! timeline mtpw-timeline "$MTPW" experiments/a100/exp_v135_t2_mtpw_timeline.yaml; then
  timeline t2-timeline "$CAND" experiments/a100/exp_v135_t2_timeline.yaml
fi
if [[ ! -s "$OUT/mtpw-timeline/gpu_timeline.json" && ! -s "$OUT/t2-timeline/gpu_timeline.json" ]]; then
  if pod_within 24 kernel-fallback; then
    irun kernel-fallback "$CAND" "$W3S" --warm --trace --config "$(cfg experiments/a100/exp_v135_profile.yaml)"
    .venv/bin/python benchmarks/analysis/stepprof_report.py "$OUT/kernel-fallback" \
      > "$OUT/kernel-fallback/kernel_breakdown.md" 2> "$OUT/kernel-fallback/kernel_breakdown.err"
  fi
fi

if pod_within 32 burst-control; then
  irun burst-control "$RC11" "$W3S" --warm --trace
  if ok_in_ledger burst-control; then cpa "$OUT/burst-control"; fi
fi
if ok_in_ledger burst-control && pod_within 39 burst-exact; then
  irun burst-exact "$CAND" "$W3S" --warm --trace --config "$(cfg experiments/a100/exp_v135_exact_rows.yaml)"
  if ok_in_ledger burst-exact; then cpa "$OUT/burst-exact"; jitstall burst-exact; fi
fi
if [[ ! -s "$OUT/t2-timeline/gpu_timeline.json" ]] && pod_within 35 t2-timeline; then
  timeline t2-timeline "$CAND" experiments/a100/exp_v135_t2_timeline.yaml
fi
if pod_within 43 stream-timing; then
  Q=en_sum_blank/14/1
  PROBE="streamprobe:prime=$Q;repeat=1;with=en_sum/14/0;with_ids=$Q;ids=$Q"
  irun stream-timing "$CAND" "$PROBE" --warm --config "$(cfg experiments/a100/exp_v132_streamtrace.yaml)"
  .venv/bin/python benchmarks/analysis/stream_report.py "$OUT/stream-timing" > "$OUT/stream-timing/stream_ms.md" 2>&1
fi
_l note q41 - - OK "research queue finished after $(elapsed_min) min"

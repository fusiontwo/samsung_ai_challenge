#!/usr/bin/env bash
# Research A/B on a single pod. Profiled timings are diagnostics. Reference-bound release results use q42.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
IO=/root/hermes/artifacts/image_overlay
CAND=$IO/$(cat "$IO/HX_EXACT" 2>/dev/null || echo MISSING)
RC11=$IO/v1.3.2-rc11
W3S="stress:--scenario t2-burst"
ILV="stress:--scenario t5-interleave --rate 0.2 --limit 30"
[[ -f $CAND/manifest.json ]] || { _l note q41 - - STOP "bundle missing: $CAND"; exit 3; }

mkdir -p "$OUT/micro"
micro() {
  local script=$1 name=$2
  shift 2
  timeout 150 python3 "$script" "$@" --out "$OUT/micro/$name.json" > "$OUT/micro/$name.log" 2>&1
  local rc=$?
  _l analyse "$name" - - "$([[ $rc == 0 ]] && echo OK || echo FAIL)" "$(tail -1 "$OUT/micro/$name.log" | cut -c1-350)"
}
micro benchmarks/micro/pth_decode_mq_bench.py prefix-decode --shared-prefix --n 18
micro benchmarks/micro/attn_seg_bench.py prefill-backends --seg 16384 --ctx 65280 195840 --chunk 7616 --n 4 \
  --backend fa2 torch-flash torch-cudnn
micro benchmarks/micro/hw_ceiling.py hardware-ceiling --quick
if timeout 90 python3 -m pytest -q tests/correctness/test_gdn_mtp_rollback.py > "$OUT/micro/gdn-rollback.log" 2>&1; then
  _l analyse gdn-rollback - - OK "$(tail -1 "$OUT/micro/gdn-rollback.log")"
else
  _l analyse gdn-rollback - - FAIL "$(tail -1 "$OUT/micro/gdn-rollback.log")"
fi

irun burst-control "$RC11" "$W3S" --warm --trace
ok_in_ledger burst-control || { _l note q41 - - STOP "burst control failed"; exit 3; }
cpa "$OUT/burst-control"
irun burst-exact "$CAND" "$W3S" --warm --trace --config "$(cfg experiments/a100/exp_v135_exact_rows.yaml)"
if ok_in_ledger burst-exact; then
  cpa "$OUT/burst-exact"
  jitstall burst-exact
  kvsrc burst-exact
fi
if ok_in_ledger burst-exact && pod_within 23 burst-exact-kv; then
  irun burst-exact-kv "$CAND" "$W3S" --warm --trace --config "$(cfg experiments/a100/exp_v135_exact_kv.yaml)"
  if ok_in_ledger burst-exact-kv; then
    cpa "$OUT/burst-exact-kv"
    jitstall burst-exact-kv
    kvsrc burst-exact-kv
  fi
fi
if pod_within 31 kernel-profile; then
  irun kernel-profile "$CAND" "stress:--scenario t2-burst --limit 24" --warm +    --config "$(cfg experiments/a100/exp_v135_profile.yaml)"
  .venv/bin/python benchmarks/analysis/stepprof_report.py "$OUT/kernel-profile" +    > "$OUT/kernel-profile/kernel_breakdown.md" 2> "$OUT/kernel-profile/kernel_breakdown.err"
fi
if pod_within 34 stream-timing; then
  Q=en_sum_blank/14/1
  PROBE="streamprobe:prime=$Q;repeat=1;with=en_sum/14/0;with_ids=$Q;ids=$Q"
  irun stream-timing "$CAND" "$PROBE" --warm --config "$(cfg experiments/a100/exp_v132_streamtrace.yaml)"
  .venv/bin/python benchmarks/analysis/stream_report.py "$OUT/stream-timing" > "$OUT/stream-timing/stream_ms.md" 2>&1
fi
if pod_within 39 host-cache-ab; then
  irun host-on "$RC11" "$ILV" --warm --trace
  ok_in_ledger host-on || { _l note q41 - - STOP "host-cache control failed"; exit 3; }
  kvsrc host-on
  cpa "$OUT/host-on"
  if pod_within 46 host-off; then
    irun host-off "$RC11" "$ILV" --warm --trace --config "$(cfg experiments/a100/exp_v135_host_off.yaml)"
    if ok_in_ledger host-off; then kvsrc host-off; cpa "$OUT/host-off"; fi
  fi
fi
_l note q41 - - OK "research queue finished after $(elapsed_min) min"

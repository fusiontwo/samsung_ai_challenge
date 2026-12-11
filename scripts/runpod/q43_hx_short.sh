#!/usr/bin/env bash
# Isolate the observed short-output failure and screen exact host-backed prefill.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh

IO=/root/hermes/artifacts/image_overlay
CAND=$IO/$(cat "$IO/HX_FINAL")
Q=en_sum_blank/134/1
RUN="streamprobe:prime=$Q;repeat=5;with=en_sum/134/0;with_ids=$Q;ids=$Q"
REF="streamprobe:repeat=5;ids=$Q"

# The base image's entrypoint adds SSH helpers to site packages. Strict overlay
# checks handle the same two provider files as the final verification queue.
aside=$(mktemp -d /tmp/hermes-ssh-bootstrap.XXXXXX)
for helper in /usr/lib/python3/dist-packages/ssh_import_id /usr/lib/python3/dist-packages/ssh_import_id-5.11.egg-info; do
  if [[ -e $helper ]]; then mv -- "$helper" "$aside/" || exit 3; fi
done
restore_ssh_bootstrap() {
  local helper
  for helper in "$aside"/*; do [[ ! -e $helper ]] || mv -- "$helper" /usr/lib/python3/dist-packages/; done
  rmdir "$aside"
}
trap restore_ssh_bootstrap EXIT

compare_probe() {
  local name=$1 client=$2 config=$3
  irun "$name" "$CAND" "$client" --warm --config "$(cfg "experiments/a100/$config")"
  if ! ok_in_ledger "$name" || [[ ! -s $OUT/$name/stream_probe.json ]]; then
    _l note "$name" - - FAIL "stream probe did not complete"
    return 1
  fi
  local -a runs=("$OUT/$name")
  if [[ $name != short-reference && -s $OUT/short-reference/stream_probe.json ]]; then
    runs+=("$OUT/short-reference")
  fi
  .venv/bin/python benchmarks/analysis/stream_report.py "${runs[@]}" > "$OUT/$name/stream_ms.md" || return 1
  jitstall "$name"
  _l analyse "$name" - - OK "stream timeline computed"
}

pod_within 10 short-reference && compare_probe short-reference "$REF" exp_v135_short_reference.yaml
pod_within 19 short-control && compare_probe short-control "$RUN" exp_v135_short_control.yaml
pod_within 27 short-lookup && compare_probe short-lookup "$RUN" exp_v135_short_lookup.yaml

if pod_within 33 host-prefill-micro; then
  # The server has exited and released its allocations before this kernel benchmark.
  export PYTHONPATH=/root/hermes/src
  env MODEL_PATH=/root/models/Qwen3.5-9B python3 benchmarks/micro/pth_prefill_staging_bench.py \
    --repeats 5 --json "$OUT/host_prefill_micro.json" > "$OUT/host_prefill_micro.log" 2>&1
  if [[ -s $OUT/host_prefill_micro.json ]]; then
    _l analyse host-prefill-micro - - OK "INT8 staging latency, byte counts and exactness"
  else
    _l analyse host-prefill-micro - - FAIL "check host_prefill_micro.log"
  fi
fi

#!/usr/bin/env bash
# Use a short remaining allocation for the mixed workload after both first gates pass.
[[ -f /root/hermes/.rc6-holdout-budget-skip ]] || exit 0
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh

BUNDLE=/root/hermes/artifacts/image_overlay/v1.3.5-rc6
ID=$(bundle_id "$BUNDLE")
if ! .venv/bin/python - "$OUT" "$ID" <<'PY'
import json
import sys
from pathlib import Path

root, expected = Path(sys.argv[1]), sys.argv[2]
try:
    reports = [json.loads((root / run / 'final_gate.json').read_text())
               for run in ('release-official', 'release-burst')]
except (OSError, ValueError):
    raise SystemExit(1)
raise SystemExit(not all(r['image'] == expected and r['verdict'] == 'PASS' for r in reports))
PY
then exit 0; fi

pod_within 49 release-returning || exit 0
aside=$(mktemp -d /tmp/hermes-ssh-bootstrap.XXXXXX)
for entry in /usr/lib/python3/dist-packages/ssh_import_id /usr/lib/python3/dist-packages/ssh_import_id-5.11.egg-info; do
  [[ ! -e $entry ]] || mv -- "$entry" "$aside/" || exit 3
done
restore_ssh() {
  for entry in "$aside"/*; do [[ ! -e $entry ]] || mv -- "$entry" /usr/lib/python3/dist-packages/; done
  rmdir "$aside"
}
trap restore_ssh EXIT

measure() {
  local name=$1 workload=$2 verdict rc=0
  irun "$name" "$BUNDLE" "stress:--scenario $workload" --warm || return 3
  art "$name" "$ID"
  jitstall "$name"
  verdict=$(.venv/bin/python benchmarks/evaluation/final_run_gate.py "$OUT/$name" "$OUT/release-ref" \
    --image-id "$ID" --json "$OUT/$name/final_gate.json" \
    --requests-csv "$OUT/$name/request_slo_breakdown.csv") || rc=$?
  _l analyse "$name-gate" - release-ref "$([[ $rc == 0 ]] && echo PASS || echo FAIL)" "$verdict"
  return "$rc"
}

measure release-returning t5-interleave || exit $?
if pod_within 52 release-burst-repeat; then
  measure release-burst-repeat t2-burst
fi

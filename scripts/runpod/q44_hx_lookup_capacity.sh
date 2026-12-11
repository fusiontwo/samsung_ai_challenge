#!/usr/bin/env bash
# Check full-context prompt lookup after shrinking its captured graph pool.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh

IO=/root/hermes/artifacts/image_overlay
CAND=$IO/${HERMES_LOOKUP_BUNDLE:-v1.3.5-rc3}
Q=en_sum_blank/134/1
PROBE="streamprobe:prime=$Q;repeat=5;with=en_sum/134/0;with_ids=$Q;ids=$Q"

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

pod_within 9 short-lookup-small || exit 2
irun short-lookup-small "$CAND" "$PROBE" --config "$(cfg experiments/a100/exp_v135_short_control.yaml)"
ok_in_ledger short-lookup-small || exit 1
jitstall short-lookup-small
.venv/bin/python benchmarks/analysis/stream_report.py "$OUT/short-lookup-small" \
  > "$OUT/short-lookup-small/stream_ms.md"

# 4 ms/token is the 0.8x sensitivity threshold for the original 0.5 ms/token
# proxy. This screening check precedes an independent release gate run.
if verdict=$(.venv/bin/python - "$OUT/short-lookup-small" <<'PY'
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
rows = json.loads((run / "stream_probe.json").read_text())
jit = json.loads((run / "jit_cache.json").read_text())
peak = json.loads((run / "gpu_mem.json").read_text())["peak_device_used_GiB"]
complete = len(rows) == 7 and all(r["first_text_ms"] is not None and r["client_output_tokens"] == 4 for r in rows)
worst = max(((r["done_ms"] - r["first_text_ms"]) / 3 for r in rows), default=float("inf")) if complete else None
safe = complete and worst <= 4.0 and jit["at_ready"] == jit["at_end"] and peak <= 23.5
print(json.dumps({"complete": complete, "worst_tpot_ms": worst, "peak_gib": peak, "jit": jit,
                  "status": "PASS" if safe else "FAIL"}))
raise SystemExit(0 if safe else 1)
PY
); then
  _l analyse lookup-screen - - PASS "$verdict"
else
  _l analyse lookup-screen - - FAIL "$verdict"
  exit 1
fi

if [[ ${HERMES_LOOKUP_SCREEN_ONLY:-0} != 1 ]] && pod_within 15 burst-lookup; then
  irun burst-lookup "$CAND" "stress:--scenario t2-burst" --warm
fi

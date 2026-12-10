#!/usr/bin/env bash
# Queue script: non-root start of the session's candidate image (uid 12345), second attempt. In q29 the test stopped
# before the server was started: the model lives below /root (mode 0700 on the pod), which the evaluator's /model
# mount does not. /root gets the search bit for others while the test runs, nothing else changes.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
CAND=/root/hermes/artifacts/image_overlay/$(cat $OUT/SESSION_CANDIDATE 2>/dev/null || echo MISSING)
[[ -f $CAND/manifest.json ]] || { _l note q35 - - STOP "bundle missing: $CAND"; exit 3; }
if pod_within ${LIMIT_UID:-140} img-uid2; then
  chmod 711 /root
  irun img-uid2 "$CAND" none --warm --uid 12345
  started img-uid2
  chmod 700 /root
fi
_l note q35 - - OK "non-root start finished after $(elapsed_min) min, pod age $(age) min"

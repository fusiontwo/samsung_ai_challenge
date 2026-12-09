#!/usr/bin/env bash
# Budget guard that does not depend on this session or on pod_watch.sh: at DEADLINE, terminate ONE pod (by id) and
# log the account's pod count. pod_retry_campaign.sh starts it detached (setsid nohup) right after the campaign starts,
# with a deadline after the watcher's hard cap, so it only acts when the watcher died (session ended, crash). It never
# touches another pod: a later campaign's pod has a different id. Terminating a pod that is already gone is harmless.
# Usage: pod_deadman.sh POD_ID DEADLINE_EPOCH LOGFILE
set -uo pipefail
P=$1 DL=$2 LOG=$3
[[ "$P" =~ ^[a-z0-9]+$ ]] || { echo "$(date '+%F %T') deadman: bad pod id" >> "$LOG"; exit 2; }
echo "$(date '+%F %T') deadman armed for pod $P, fires at $(date -d "@$DL" '+%F %T') (pid $$)" >> "$LOG"
while (( $(date +%s) < DL )); do sleep 30; done        # wall clock: fires at once after a suspend/resume
K=$(tr -d '\r\n ' < ~/.runpod/api_key)
code=$(curl -s -m 60 -o /dev/null -w '%{http_code}' -X POST "https://api.runpod.io/v2/pods/$P/action" \
  -H "Authorization: Bearer $K" -H 'Content-Type: application/json' -d '{"action":"terminate"}')
n=$(curl -s -m 30 https://api.runpod.io/v2/pods -H "Authorization: Bearer $K" \
  | python3 -c "import json,sys;print(len(json.load(sys.stdin).get('pods',[])))" 2>/dev/null)
echo "$(date '+%F %T') deadman fired for pod $P: terminate HTTP $code; account pods now ${n:-unknown}" >> "$LOG"

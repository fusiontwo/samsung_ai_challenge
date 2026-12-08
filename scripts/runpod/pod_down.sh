#!/usr/bin/env bash
# Pull results from the pod and TERMINATE it (budget rule: the pod is on only while measuring). Verifies via the API.
# Usage: scripts/runpod/pod_down.sh [REMOTE_RESULTS_DIR]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
K=$(tr -d '\r\n ' < ~/.runpod/api_key); P=$(cat ~/.runpod/current_pod_id)
R="${1:-results/a100pod}"
PULL=OK
rsync -az -e "ssh -F $HOME/.runpod/ssh_config" "a100:/root/hermes/$R/" "$ROOT/$R/" && echo "results pulled to $R" \
  || { PULL=FAILED; echo "ERROR: results rsync failed (terminating anyway: budget rule)"; }
for f in campaign.log campaign2.log campaign3.log; do
  scp -q -F ~/.runpod/ssh_config "a100:/root/$f" "$ROOT/$R/$f" || echo "ERROR: could not copy /root/$f"
done
echo "pull status: $PULL"
curl -s -m 60 -X POST "https://api.runpod.io/v2/pods/$P/action" -H "Authorization: Bearer $K" \
  -H 'Content-Type: application/json' -d '{"action":"terminate"}' > /dev/null
for _ in $(seq 1 20); do
  n=$(curl -s -m 30 https://api.runpod.io/v2/pods -H "Authorization: Bearer $K" | python3 -c "import json,sys;print(len(json.load(sys.stdin).get('pods',[])))")
  [[ "$n" == 0 ]] && { echo "pod $P terminated (account has 0 pods)"; exit 0; }
  sleep 5
done
echo "WARNING: pod $P still listed"; exit 1

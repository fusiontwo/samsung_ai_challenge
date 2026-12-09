#!/usr/bin/env bash
# Budget-safe launcher for one A100 measurement window: retry creating the pod (RunPod charges nothing when creation
# fails: no instances / balance too low) every RETRY_S until UNTIL; once a pod is up and has the model, start the
# campaign on it and hand over to pod_watch.sh (pull after every ledger line; terminate at "<name> done", the hard cap
# or 10 min without SSH). Any failure after creation terminates the pod (pod_down.sh verifies 0 pods).
# Usage: pod_retry_campaign.sh REQ.json "YYYY-mm-dd HH:MM" CAMPAIGN_SCRIPT NAME OUT_DIR HARD_CAP_MIN
#   e.g. pod_retry_campaign.sh ~/.runpod/podreq_a100_community.json "2026-12-09 21:00" \
#          scripts/runpod/pod_campaign19.sh campaign19 results/a100pod/20261209-c19 150
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
REQ=$1 UNTIL=$(date -d "$2" +%s) SCRIPT=$3 NAME=$4 OUTD=$5 CAP=$6 RETRY_S=${RETRY_S:-300}
TRY=$(mktemp)
while :; do
  scripts/runpod/pod_up.sh "$REQ" > "$TRY" 2>&1; rc=$?
  if grep -q "^create failed" "$TRY"; then                       # no pod was created
    echo "$(date '+%F %T') $(head -c 200 "$TRY" | tr '\n' ' ')"
    (( $(date +%s) >= UNTIL )) && { echo "$(date +%T) gave up (no pod created)"; exit 3; }
    sleep "$RETRY_S"; continue
  fi
  cat "$TRY"
  if (( rc == 2 )); then echo "$(date +%T) pod_up terminated an unreachable pod; retrying"; sleep 120; continue; fi
  if (( rc != 0 )); then echo "$(date +%T) setup failed after creation: pod_down"; scripts/runpod/pod_down.sh "$OUTD"; exit 4; fi
  break
done
if ! ssh -F ~/.runpod/ssh_config a100 'grep -q "exit 0" /root/fetch_model.done && test -f /root/models/Qwen3.5-9B/config.json'; then
  echo "$(date +%T) model fetch failed on the pod: pod_down"; scripts/runpod/pod_down.sh "$OUTD"; exit 5
fi
ssh -F ~/.runpod/ssh_config a100 "cd /root/hermes && (C19_OUT=$OUTD nohup $SCRIPT > /root/$NAME.log 2>&1 &)"
echo "$(date '+%F %T') $NAME started on the pod (out $OUTD, hard cap $CAP min)"
exec scripts/runpod/pod_watch.sh "$NAME" "/root/$NAME.log" "$OUTD" "$CAP"

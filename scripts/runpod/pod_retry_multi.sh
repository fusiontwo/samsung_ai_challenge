#!/usr/bin/env bash
# pod_retry_campaign.sh for several pod requests (stock is scarce: community / secure, SXM4 / PCIe A100 80GB): cycle the
# request files until one creates a pod (failed creations cost nothing), then run the campaign as a chained session
# (pod_chain.sh: more campaign scripts can be queued in /root/queue while it runs) under pod_watch.sh. Budget guards
# as in pod_retry_campaign.sh (deadman at creation + CAP + 90 min; any failure after creation terminates the pod).
# Usage: [SYNC_DIRS="dir ..."] pod_retry_multi.sh "REQ1.json REQ2.json ..." "YYYY-mm-dd HH:MM" CAMPAIGN_SCRIPT SESSION_NAME OUT_DIR HARD_CAP_MIN
# A 402 answer (balance below the rent minimum) ends the loop at once (exit 6): only the user can top up.
# Exit 8 = refused before any request: no campaign manifest, or one that does not match (see below).
# DEADMAN_AT_MIN: the last-resort termination, minutes after pod creation (default CAP + 90). A session that must
# stay inside an approved number of pod minutes sets it to that number and CAP a few minutes below it.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
REQS=($1); UNTIL=$(date -d "$2" +%s) SCRIPT=$3 NAME=$4 OUTD=$5 CAP=$6 RETRY_S=${RETRY_S:-120}
# CAMPAIGN_MANIFEST: the session's manifest (scripts/runpod/campaign_manifest.py write). No pod is requested without
# one that matches the tree, this first queue, this cap and this deadman (ALLOW_NO_MANIFEST=1 only for tool tests).
if [[ -n "${CAMPAIGN_MANIFEST:-}" ]]; then
  "$ROOT/.venv/bin/python" scripts/runpod/campaign_manifest.py check "$CAMPAIGN_MANIFEST" --first-queue "$SCRIPT" \
    --cap "$CAP" --deadman "${DEADMAN_AT_MIN:-$(( CAP + 90 ))}" || { echo "$(date +%T) REFUSED: manifest check failed. No pod requested."; exit 8; }
  mkdir -p "$OUTD" && cp "$CAMPAIGN_MANIFEST" "$OUTD/campaign_manifest.json"
elif [[ "${ALLOW_NO_MANIFEST:-0}" != 1 ]]; then
  echo "$(date +%T) REFUSED: no CAMPAIGN_MANIFEST. No pod requested."; exit 8
fi
TRY=$(mktemp); i=0
declare -A BAN    # request file -> epoch until which it is skipped (its pod came up with an unreachable SSH port)
while :; do
  REQ=${REQS[$(( i % ${#REQS[@]} ))]}; i=$(( i + 1 ))
  if (( ${BAN[$REQ]:-0} > $(date +%s) )); then
    (( i % ${#REQS[@]} == 0 )) && sleep "$RETRY_S"
    (( $(date +%s) >= UNTIL )) && { echo "$(date +%T) gave up (no pod created)"; exit 3; }
    continue
  fi
  SSH_TRIES=${SSH_TRIES:-18} SSH_TIMEOUT=${SSH_TIMEOUT:-5} DEADMAN_MIN=${DEADMAN_AT_MIN:-$(( CAP + 90 ))} scripts/runpod/pod_up.sh "$REQ" > "$TRY" 2>&1; rc=$?
  if grep -q "^create failed" "$TRY"; then
    echo "$(date '+%F %T') $(basename "$REQ"): $(head -c 160 "$TRY" | tr '\n' ' ')"
    # 402 = the account balance is below the rent minimum: only the user can top up, retrying cannot succeed, and a
    # cheaper pod on a nearly empty balance dies mid-queue (2026-12-10 03:56 KST). Stop at the first one.
    if grep -qiE '"status": *402|balance is too low|insufficient' "$TRY"; then
      echo "$(date +%T) STOP: balance too low to rent a pod (402). No pod created, nothing spent."; exit 6
    fi
    (( $(date +%s) >= UNTIL )) && { echo "$(date +%T) gave up (no pod created)"; exit 3; }
    (( i % ${#REQS[@]} == 0 )) && sleep "$RETRY_S" || sleep 5
    continue
  fi
  cat "$TRY"
  if (( rc == 2 )); then
    BAN[$REQ]=$(( $(date +%s) + ${BAN_MIN:-45} * 60 ))
    echo "$(date +%T) pod_up terminated an unreachable pod; $(basename "$REQ") skipped for ${BAN_MIN:-45} min"; sleep 20; continue
  fi
  if (( rc != 0 )); then echo "$(date +%T) setup failed after creation: pod_down"; scripts/runpod/pod_down.sh "$OUTD"; exit 4; fi
  echo "$(date '+%F %T') pod created with $(basename "$REQ")"
  break
done
if ! ssh -F ~/.runpod/ssh_config a100 'grep -q "exit 0" /root/fetch_model.done && test -f /root/models/Qwen3.5-9B/config.json'; then
  echo "$(date +%T) model fetch failed on the pod: pod_down"; scripts/runpod/pod_down.sh "$OUTD"; exit 5
fi
# SYNC_DIRS: local directories that pod_up.sh's source sync leaves out (artifacts/, results/) but this session needs
# on the pod at the same relative path, e.g. the image-overlay bundles (artifacts/image_overlay). A session that
# cannot get them must not start: its release-deciding runs would not be runs of the image.
for d in ${SYNC_DIRS:-}; do
  if ! { ssh -F ~/.runpod/ssh_config a100 "mkdir -p /root/hermes/$d" \
         && rsync -az -e "ssh -F $HOME/.runpod/ssh_config" "$d/" "a100:/root/hermes/$d/"; }; then
    echo "$(date +%T) could not sync $d to the pod: pod_down"; scripts/runpod/pod_down.sh "$OUTD"; exit 7
  fi
  echo "$(date +%T) synced $d ($(du -sh "$d" | cut -f1))"
done
# QUEUE_AFTER: queue scripts (names under scripts/runpod) that follow the first one, in this order: wrappers are put
# into /root/queue before the chain starts, so the session needs no upload while it runs (the operator can still
# remove or add one: pod_chain.sh takes them in name order).
qn=10
for q in ${QUEUE_AFTER:-}; do
  [[ -f scripts/runpod/$q ]] || { echo "$(date +%T) QUEUE_AFTER: no scripts/runpod/$q: pod_down"; scripts/runpod/pod_down.sh "$OUTD"; exit 7; }
  ssh -F ~/.runpod/ssh_config a100 "mkdir -p /root/queue && printf '#!/usr/bin/env bash\\nbash /root/hermes/scripts/runpod/$q\\n' > /root/queue/${qn}_$q" \
    || { echo "$(date +%T) could not queue $q: pod_down"; scripts/runpod/pod_down.sh "$OUTD"; exit 7; }
  qn=$(( qn + 10 ))
done
[[ -n "${QUEUE_AFTER:-}" ]] && echo "$(date +%T) queued behind $SCRIPT: ${QUEUE_AFTER}"
ssh -F ~/.runpod/ssh_config a100 "cd /root/hermes && (C19_OUT=$OUTD nohup scripts/runpod/pod_chain.sh $NAME $SCRIPT > /root/$NAME.log 2>&1 &)"
echo "$(date '+%F %T') session $NAME started on the pod (first $SCRIPT, out $OUTD, hard cap $CAP min)"
exec scripts/runpod/pod_watch.sh "$NAME" "/root/$NAME.log" "$OUTD" "$CAP"

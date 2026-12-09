#!/usr/bin/env bash
# Runs ON THE POD: one measurement session = a first campaign script, then every script dropped into /root/queue/
# (name order) while the session runs. Prints "<NAME> done" only when the queue is empty, so the local watcher
# (pod_watch.sh NAME ...) keeps the pod exactly as long as prepared measurements exist (budget rule) without paying
# the ~30 min pod setup again for each campaign. Usage: pod_chain.sh NAME FIRST_SCRIPT
set -uo pipefail
cd /root/hermes
NAME=$1; FIRST=$2
mkdir -p /root/queue /root/queue_done
echo "$(date +%T) chain $NAME: $FIRST"
bash "$FIRST"
while :; do
  n=$(ls /root/queue/*.sh 2>/dev/null | sort | head -1)
  [[ -z "$n" ]] && { sleep 20; n=$(ls /root/queue/*.sh 2>/dev/null | sort | head -1); }   # grace for an upload in flight
  [[ -z "$n" ]] && break
  mv "$n" /root/queue_done/; n=/root/queue_done/$(basename "$n")
  echo "$(date +%T) chain $NAME: $n"
  bash "$n"
done
echo "$(date +%T) $NAME done"

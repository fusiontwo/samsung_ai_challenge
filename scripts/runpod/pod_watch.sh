#!/usr/bin/env bash
# Local watcher for a running pod campaign (budget rule: pod on only while measuring; window 5 lost a pod mid-run).
# Every 60 s: pull the campaign's result dir when its ledger grew; when the campaign log prints "<NAME> done", or the
# hard cap is reached, or SSH has failed for 10 min, run pod_down.sh (pull + terminate + verify 0 pods).
# Usage: scripts/runpod/pod_watch.sh CAMPAIGN_NAME REMOTE_LOG REMOTE_OUT_DIR HARD_CAP_MIN
#   e.g. scripts/runpod/pod_watch.sh campaign19 /root/campaign19.log results/a100pod/20261210 95
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
NAME=$1 LOG=$2 OUTD=$3 CAP=$4
SSH=(ssh -F "$HOME/.runpod/ssh_config" -o ConnectTimeout=15 a100)
t0=$(date +%s); last=0; fails=0
mkdir -p "$OUTD"
pull() { rsync -az -e "ssh -F $HOME/.runpod/ssh_config -o ConnectTimeout=15" "a100:/root/hermes/$OUTD/" "$OUTD/" 2>/dev/null
         scp -q -F "$HOME/.runpod/ssh_config" "a100:$LOG" "$OUTD/$(basename "$LOG")" 2>/dev/null; }
while true; do
  el=$(( ($(date +%s) - t0) / 60 ))
  n=$("${SSH[@]}" "wc -l < /root/hermes/$OUTD/ledger.tsv 2>/dev/null || echo 0" 2>/dev/null)
  if [[ -z "$n" ]]; then
    fails=$((fails + 1)); echo "$(date +%T) ssh failed ($fails)"
    if (( fails >= 10 )); then echo "$(date +%T) ssh down 10 min: pod_down"; scripts/runpod/pod_down.sh "$OUTD"; exit 2; fi
  else
    fails=0
    if (( n != last )); then pull; echo "$(date +%T) ledger $n lines (+$((n - last))), pulled; $(tail -1 "$OUTD/ledger.tsv" | cut -f2-7 | cut -c1-200)"; last=$n; fi
    if "${SSH[@]}" "grep -q '$NAME done' $LOG" 2>/dev/null; then
      echo "$(date +%T) $NAME done after ${el} min: pod_down"; pull; scripts/runpod/pod_down.sh "$OUTD"; exit 0; fi
  fi
  if (( el >= CAP )); then echo "$(date +%T) hard cap ${CAP} min: pod_down"; pull; scripts/runpod/pod_down.sh "$OUTD"; exit 1; fi
  sleep 60
done

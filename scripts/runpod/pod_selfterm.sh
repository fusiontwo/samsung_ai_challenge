#!/usr/bin/env bash
# Pod-side budget guard (runs ON the pod; best effort: scripts/runpod/pod_deadman.sh on the dev host is the primary
# guard): after DELAY_S, the pod terminates itself with runpodctl or the REST API, using the pod-scoped id/key RunPod
# injects into the container (RUNPOD_POD_ID, RUNPOD_API_KEY; read from PID 1's environment because SSH sessions may
# not carry them). Covers the case where the dev host itself is down. Logs what it found, never the key.
# Usage (started by pod_up.sh): nohup scripts/runpod/pod_selfterm.sh DELAY_S > /root/selfterm.log 2>&1 &
set -u
D=$1
envf() { tr '\0' '\n' < /proc/1/environ 2>/dev/null | sed -n "s/^$1=//p" | head -1; }
POD=${RUNPOD_POD_ID:-$(envf RUNPOD_POD_ID)}
KEY=${RUNPOD_API_KEY:-$(envf RUNPOD_API_KEY)}
has() { [ -n "$1" ] && echo present || echo absent; }
CTL=$(command -v runpodctl || true)
echo "$(date -u +%FT%TZ) selfterm armed: fires in ${D}s; pod id $(has "$POD"), pod key $(has "$KEY"), runpodctl $(has "$CTL")"
sleep "$D"
echo "$(date -u +%FT%TZ) selfterm firing"
if [ -n "$CTL" ] && [ -n "$POD" ]; then
  runpodctl remove pod "$POD" || runpodctl pod delete "$POD"
fi
if [ -n "$POD" ] && [ -n "$KEY" ]; then     # still alive here: REST fallback
  curl -s -m 60 -o /dev/null -w 'terminate HTTP %{http_code}\n' -X POST "https://api.runpod.io/v2/pods/$POD/action" \
    -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' -d '{"action":"terminate"}'
fi

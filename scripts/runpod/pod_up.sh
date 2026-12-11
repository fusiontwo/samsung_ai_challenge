#!/usr/bin/env bash
# Create the A100 pod (RunPod, $REQ = pod request JSON incl. the public key), wait for SSH, write ~/.runpod/ssh_config,
# set it up for campaigns (repo, model at the pinned revision, hermes install, client venv, dataset, BF16 references).
# The API key is read from ~/.runpod/api_key and never printed. Usage: scripts/runpod/pod_up.sh REQ.json
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
REQ=$1; K=$(tr -d '\r\n ' < ~/.runpod/api_key)
if [[ "$REQ" == "--attach" ]]; then P=$(cat ~/.runpod/current_pod_id); echo "{\"id\": \"$P\"}" > /tmp/pod_up_create.json; else
curl -s -m 60 -X POST https://api.runpod.io/v2/pods -H "Authorization: Bearer $K" -H 'Content-Type: application/json' \
  -d @"$REQ" > /tmp/pod_up_create.json; fi
P=$(python3 -c "import json;print(json.load(open('/tmp/pod_up_create.json')).get('id',''))")
[[ -n "$P" ]] || { echo "create failed: $(head -c 300 /tmp/pod_up_create.json)"; exit 1; }
echo "$P" > ~/.runpod/current_pod_id; echo "$(date +%T) pod $P created ($(python3 -c "import json;d=json.load(open('/tmp/pod_up_create.json'));print(d.get('gpu',{}).get('id'), d.get('costPerHr', d.get('cost')))"))"
if [[ -n "${DEADMAN_MIN:-}" && "$REQ" != "--attach" ]]; then
  # budget guard independent of this session and of pod_watch.sh: terminates THIS pod id at creation + DEADMAN_MIN
  setsid nohup scripts/runpod/pod_deadman.sh "$P" $(( $(date +%s) + DEADMAN_MIN * 60 )) "$HOME/.runpod/deadman.log" \
    > /dev/null 2>&1 < /dev/null &
  echo "$(date +%T) deadman armed: pod $P is terminated at the latest $DEADMAN_MIN min after creation"
fi
for i in $(seq 1 90); do
  read -r IP PORT < <(curl -s -m 30 https://api.runpod.io/v2/pods/$P -H "Authorization: Bearer $K" | python3 -c "
import json,sys; d=json.load(sys.stdin)
pm = [x for x in ((d.get('runtime') or {}).get('ports') or []) if x.get('private') == 22 and x.get('type') == 'tcp']
print(*((pm[0]['ip'], pm[0]['public']) if pm else ('-', '-')))")
  [[ "$IP" != "-" && "$PORT" != "-" && -n "$IP" ]] && break; sleep 10
done
[[ "$IP" != "-" ]] || { echo "no public ip/port after 15 min"; exit 1; }
cat > ~/.runpod/ssh_config <<CFG
Host a100
  HostName $IP
  Port $PORT
  User root
  IdentityFile ~/.runpod/pod_key
  IdentitiesOnly yes
  StrictHostKeyChecking accept-new
  UserKnownHostsFile ~/.runpod/known_hosts
  ServerAliveInterval 30
CFG
ok=0
# SSH_TRIES x (SSH_TIMEOUT + 10 s): default 36 x 20 s = 12 min (2026-12-09 23:10 KST: a SECURE pod whose public port
# never answered cost 12 min); pod_retry_multi.sh passes a shorter wait and bans that request for a while
for i in $(seq 1 ${SSH_TRIES:-36}); do ssh -F ~/.runpod/ssh_config -o ConnectTimeout=${SSH_TIMEOUT:-10} a100 true 2>/dev/null && { ok=1; break; }; sleep 10; done
if [[ $ok != 1 ]]; then
  curl -s -m 30 https://api.runpod.io/v2/pods/$P -H "Authorization: Bearer $K" | python3 -c "
import json,sys; d=json.load(sys.stdin); print('unreachable pod:', {k: d.get(k) for k in ('status','machine','runtime','lastStatusChange','dataCenterId','uptimeSeconds')})" 2>/dev/null | cut -c1-600
  # public port unreachable from here (seen 2026-12-09 on a SECURE pod): do not pay for a pod we cannot use
  curl -s -m 60 -X POST "https://api.runpod.io/v2/pods/$P/action" -H "Authorization: Bearer $K" \
    -H 'Content-Type: application/json' -d '{"action":"terminate"}' > /dev/null
  echo "$(date +%T) ssh unreachable at $IP:$PORT after 6 min: pod $P terminated"; exit 2
fi
echo "$(date +%T) ssh ok ($IP:$PORT)"
rsync -az -e "ssh -F $HOME/.runpod/ssh_config" --exclude .venv --exclude '/.claude/' --exclude 'results/' --exclude 'artifacts/' \
  --exclude '__pycache__' --exclude .git ./ a100:/root/hermes/ || exit 1
if [[ -n "${DEADMAN_MIN:-}" && "$REQ" != "--attach" ]]; then   # pod-side guard, 15 min after the host-side deadline
  ssh -F ~/.runpod/ssh_config a100 "cd /root/hermes && (nohup scripts/runpod/pod_selfterm.sh $(( DEADMAN_MIN * 60 + 900 )) > /root/selfterm.log 2>&1 < /dev/null &)"
  sleep 2; echo "$(date +%T) $(ssh -F ~/.runpod/ssh_config a100 'head -1 /root/selfterm.log' 2>/dev/null)"
fi
R=results/a100pod/20261208
ssh -F ~/.runpod/ssh_config a100 "mkdir -p /root/hermes/$R"
for d in ref-single ref-single-cold w03-ref h10-ref; do
  rsync -az -e "ssh -F $HOME/.runpod/ssh_config" "$R/$d" a100:/root/hermes/$R/ || exit 1
done
rsync -az -e "ssh -F $HOME/.runpod/ssh_config" $R/ledger.tsv a100:/root/hermes/$R/
ssh -F ~/.runpod/ssh_config a100 'cd /root/hermes && rm -f /root/fetch_model.done; ( (scripts/fetch_model.sh /root/models/Qwen3.5-9B > /root/fetch_model.log 2>&1; echo "exit $?" > /root/fetch_model.done) &)
  python3 -m pip install -q --no-deps --no-build-isolation --root-user-action=ignore /root/hermes 2>&1 | tail -1
  python3 -m venv .venv && .venv/bin/pip install -q -r requirements-dev.txt 2>&1 | tail -1
  .venv/bin/python -c "
from huggingface_hub import hf_hub_download
print(hf_hub_download(\"xinrongzhang2022/InfiniteBench\", \"longbook_sum_eng.jsonl\", repo_type=\"dataset\", revision=\"90f0394333616266d9fe85824ceaf505093cbaa5\"))" 2>&1 | tail -1
  while [ ! -f /root/fetch_model.done ]; do sleep 5; done; cat /root/fetch_model.done; tail -2 /root/fetch_model.log; du -sh /root/models/Qwen3.5-9B'
echo "$(date +%T) pod ready"

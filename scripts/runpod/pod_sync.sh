#!/usr/bin/env bash
# Push the current working tree to the running pod between runs (source, configs, scripts; never results/artifacts)
# and record which commit the pod now measures in /root/hermes/.commit (HEAD + number of uncommitted paths).
# The campaign's blocks re-install the package (`pip install --no-deps`) before their own runs, so nothing here
# touches the GPU or a running server's already-imported modules. Usage: scripts/runpod/pod_sync.sh
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
rsync -az -e "ssh -F $HOME/.runpod/ssh_config" --exclude .venv --exclude 'results/' --exclude 'artifacts/' \
  --exclude '__pycache__' --exclude .git ./ a100:/root/hermes/ || exit 1
C="$(git rev-parse HEAD) dirty=$(git status --porcelain | grep -vc '^?? results/')"
ssh -F ~/.runpod/ssh_config a100 "echo '$C $(date -u +%FT%TZ)' >> /root/hermes/.commit; tail -1 /root/hermes/.commit"

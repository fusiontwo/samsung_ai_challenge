#!/usr/bin/env bash
# Pod window 1, part 3: offered-load sweep (MSVT) of the production config and the integrated candidate.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208/sweep_heldout12
scripts/runpod/pod_sweep.sh production/submission.yaml prod "$OUT" 0.1 0.2 0.4 0.8
if grep -q "STATUS ready" results/a100pod/20261208/probe_v105_all.log 2>/dev/null || \
   grep -q "Application startup complete\|STATUS ready" results/a100pod/20261208/probe_v105_all.log 2>/dev/null; then
  scripts/runpod/pod_sweep.sh candidates/v105_all.yaml v105all "$OUT" 0.2 0.4 0.8
fi
echo "$(date +%T) campaign3 done"

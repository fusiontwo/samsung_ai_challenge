#!/usr/bin/env bash
# Pod window 4 (2026-12-09): held-out accuracy (10 unseen books, seed 303) of v1.2.1 (production), v1.2.2 (LL-DCE only)
# and a 2nd draw of v1.2.2oc (h10-v122oc: en_sum_next/1/0 flipped A -> D, ratio 0.2)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261209
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
source scripts/runpod/lib_ledger.sh
R0=results/a100pod/20261208
H="stress:--books heldout:10 --seed 303 --arrival burst --burst 60"
run h10-v121 $OUT/h10-v121 archive/v1.2.1_submission.yaml "$H"; gate $OUT/h10-v121 $R0/h10-ref h10
run h10-v122 $OUT/h10-v122 candidates/v122_lldce.yaml "$H"; gate $OUT/h10-v122 $R0/h10-ref h10
run h10-v122oc-2 $OUT/h10-v122oc-2 candidates/v122oc.yaml "$H"; gate $OUT/h10-v122oc-2 $R0/h10-ref h10
echo "$(date +%T) campaign15 done"

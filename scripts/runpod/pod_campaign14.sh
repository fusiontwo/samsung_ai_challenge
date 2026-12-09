#!/usr/bin/env bash
# Pod window 3, part 3: KV-pressure kappa (I-15) on v1.2.2oc: W03 + official sample
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261209
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
R0=results/a100pod/20261208
W3="stress:--books official --arrival burst --burst 60"
st() { .venv/bin/python benchmarks/evaluation/steptrace.py $1 2>&1 | tail -6 > $1/steptrace.txt; cat $1/steptrace.txt; }
run w03-v122oc-kvk4 $OUT/w03-v122oc-kvk4 experiments/a100/exp_v122oc_kvk4.yaml "$W3"
gate $OUT/w03-v122oc-kvk4 $R0/w03-ref w03cold $R0/ref-single-cold; st $OUT/w03-v122oc-kvk4
run v122oc-kvk4-official $OUT/v122oc-kvk4-official experiments/a100/exp_v122oc_kvk4.yaml official
gate $OUT/v122oc-kvk4-official $R0/ref-single-cold cold-official
echo "$(date +%T) campaign14 done"

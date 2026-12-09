#!/usr/bin/env bash
# Pod window 3, part 2: S6 kappa vs KV release (v1.2.2oc), held-out accuracy of v1.2.2oc
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261209
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
R0=results/a100pod/20261208
W3="stress:--books official --arrival burst --burst 60"
H="--books heldout:10 --seed 303"
st() { .venv/bin/python benchmarks/evaluation/steptrace.py $1 2>&1 | tail -6 > $1/steptrace.txt; cat $1/steptrace.txt; }
for k in 6 4; do
  run w03-v122oc-k$k $OUT/w03-v122oc-k$k experiments/a100/exp_v122oc_k$k.yaml "$W3"
  gate $OUT/w03-v122oc-k$k $R0/w03-ref w03cold $R0/ref-single-cold; st $OUT/w03-v122oc-k$k
done
run h10-v122oc $OUT/h10-v122oc candidates/v122oc.yaml "stress:$H --arrival burst --burst 60"
gate $OUT/h10-v122oc $R0/h10-ref h10
echo "$(date +%T) campaign13 done"

#!/usr/bin/env bash
# Pod window 3 (2026-12-09 day): v1.2.2 (LL-DCE on I-14) and v1.2.2oc (+ overcommit admission) vs v1.2.1
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261209; mkdir -p $OUT
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
R0=results/a100pod/20261208
W3="stress:--books official --arrival burst --burst 60"
H="--books heldout:10 --seed 303"
pth() { grep -h "pth_seg\|lldce" $1/server.log | grep -v "check " | tail -4 | cut -c1-250 > $1/pth_seg.txt
  _l analyse $(basename $1)-pth - - OK "$(grep -c 'pth_seg: check' $1/server.log) checks, $(grep -c DISABLED $1/server.log) disabled; $(grep -o "stats.*" $1/pth_seg.txt | tail -1 | cut -c1-200)"; }
st() { .venv/bin/python benchmarks/evaluation/steptrace.py $1 2>&1 | tail -6 > $1/steptrace.txt; cat $1/steptrace.txt; }
for c in "v122_lldce|v122" "v122oc|v122oc"; do
  cfg=candidates/${c%%|*}.yaml; n=${c#*|}
  run w03-$n $OUT/w03-$n $cfg "$W3"; pth $OUT/w03-$n
  gate $OUT/w03-$n $R0/w03-ref w03cold $R0/ref-single-cold; st $OUT/w03-$n
done
for n in v122 v122oc; do
  cfg=candidates/$( [[ $n == v122 ]] && echo v122_lldce || echo v122oc ).yaml
  run $n-official $OUT/$n-official $cfg official; pth $OUT/$n-official
  gate $OUT/$n-official $R0/ref-single-cold cold-official; st $OUT/$n-official
done
echo "$(date +%T) campaign12 done"

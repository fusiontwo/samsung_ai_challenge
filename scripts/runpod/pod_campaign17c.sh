#!/usr/bin/env bash
# Pod window 5, part c: junction pin (I-16) on top of v1.2.2, two W03 draws (the sibling stall of w03-v122-dec2 is
# timing dependent). Reinstalls hermes from the synced tree first (the pod runs the installed package); the first
# start also exercises the per-build JIT prewarm marker (non-empty cache, no marker -> prewarm).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261209
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
R0=results/a100pod/20261208
W3="stress:--books official --arrival burst --burst 60"
python3 -m pip install -q --no-deps --no-build-isolation --root-user-action=ignore /root/hermes 2>&1 | tail -1
python3 -c "import hermes.scheduler.prefix_defer as p; print('pin code', hasattr(p, 'pin_hit'))"
for k in 1 2; do
  run w03-v122-pin-$k $OUT/w03-v122-pin-$k experiments/a100/exp_v122_pin.yaml "$W3"
  gate $OUT/w03-v122-pin-$k $R0/w03-ref w03cold $R0/ref-single-cold
  .venv/bin/python benchmarks/evaluation/steptrace.py $OUT/w03-v122-pin-$k 2>&1 | tail -6 > $OUT/w03-v122-pin-$k/steptrace.txt
  grep -E "junction pin on|pin released|pin timeout|jit prewarm" $OUT/w03-v122-pin-$k/server.log > $OUT/w03-v122-pin-$k/pins.txt
  _l analyse w03-v122-pin-$k - - OK "pins $(grep -c 'pin released' $OUT/w03-v122-pin-$k/pins.txt) short $(grep -c SHORT $OUT/w03-v122-pin-$k/pins.txt) timeout $(grep -c 'pin timeout' $OUT/w03-v122-pin-$k/pins.txt)"
done
echo "$(date +%T) campaign17c done"

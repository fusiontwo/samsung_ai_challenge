#!/usr/bin/env bash
# Pod window 2, part 3: I-14 with the scale-view fix (v120 runs fell back to the stock Triton path at the first real
# prefill), TPOT/stream study on v1.0.5, fresh-container startup probes
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
if pip install -q --no-deps --no-build-isolation --force-reinstall --root-user-action=ignore /root/hermes > $OUT/pip_install_c9.log 2>&1
then _l setup pip-install-c9 - - OK; else _l setup pip-install-c9 - - FAIL "$(tail -1 $OUT/pip_install_c9.log)"; exit 1; fi
W3="stress:--books official --arrival burst --burst 60"
H="--books heldout:10 --seed 303"
pth() { grep -h "pth_seg" $1/server.log | grep -v "check " | tail -3 | cut -c1-250 > $1/pth_seg.txt
  _l analyse $(basename $1)-pth - - OK "$(grep -c 'pth_seg: check' $1/server.log) checks, max $(grep -o 'rel_l2 [0-9.e-]*' $1/server.log | sort -k2 -g | tail -1), $(grep -c DISABLED $1/server.log) disabled; $(tail -1 $1/pth_seg.txt | grep -o "stats.*" | cut -c1-150)"; }
run w03-v120b $OUT/w03-v120b candidates/v120_i14.yaml "$W3"; pth $OUT/w03-v120b
gate $OUT/w03-v120b $OUT/w03-ref w03; gate $OUT/w03-v120b $OUT/w03-ref w03cold $OUT/ref-single-cold
.venv/bin/python benchmarks/evaluation/steptrace.py $OUT/w03-v120b 2>&1 | tail -6
run v120b-official $OUT/v120b-official candidates/v120_i14.yaml official; pth $OUT/v120b-official
gate $OUT/v120b-official $OUT/ref-single warm-official; gate $OUT/v120b-official $OUT/ref-single-cold cold-official
HERMES_STREAM_TRACE=1 run v105st-official $OUT/v105st-official production/submission.yaml official
gate $OUT/v105st-official $OUT/ref-single-cold cold-official
run h10-v120b $OUT/h10-v120b candidates/v120_i14.yaml "stress:$H --arrival burst --burst 60"; pth $OUT/h10-v120b
gate $OUT/h10-v120b $OUT/h10-ref h10
HERMES_STREAM_TRACE=1 run v105ka5-official $OUT/v105ka5-official experiments/a100/exp_v105_ka5.yaml official
gate $OUT/v105ka5-official $OUT/ref-single-cold cold-official
.venv/bin/python benchmarks/evaluation/memtrace.py $OUT/w03-v120b $OUT/v120b-official $OUT/h10-v120b 2>&1
scripts/runpod/pod_campaign8.sh
echo "$(date +%T) campaign9 done"

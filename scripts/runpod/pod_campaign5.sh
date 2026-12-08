#!/usr/bin/env bash
# Pod window 1, part 5 (2026-12-09 ~03:20 KST): memory headroom for the 12-09 release (v1.0.5 at margin 0.8)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
if pip install -q --no-deps --no-build-isolation --force-reinstall /root/hermes > $OUT/pip_install_c5.log 2>&1
then _l setup pip-install-c5 - - OK; else _l setup pip-install-c5 - - FAIL "$(tail -1 $OUT/pip_install_c5.log)"; exit 1; fi
W3="stress:--books official --arrival burst --burst 60"
H="--books heldout:10 --seed 303"
run h10-v105m8 $OUT/h10-v105m8 candidates/v105m8.yaml "stress:$H --arrival burst --burst 60"
gate $OUT/h10-v105m8 $OUT/h10-ref h10
run v105m8-official $OUT/v105m8-official candidates/v105m8.yaml official
gate $OUT/v105m8-official $OUT/ref-single warm-official; gate $OUT/v105m8-official $OUT/ref-single-cold cold-official
run w03-v105m8 $OUT/w03-v105m8 candidates/v105m8.yaml "$W3"
gate $OUT/w03-v105m8 $OUT/w03-ref w03; gate $OUT/w03-v105m8 $OUT/w03-ref w03cold $OUT/ref-single-cold
.venv/bin/python benchmarks/evaluation/memtrace.py $OUT/h10-v105m8 $OUT/v105m8-official $OUT/w03-v105m8 2>&1
B10="single:--ids en_sum/5/0,en_sum/14/0,en_sum/32/0,en_sum/39/0,en_sum/43/0,en_sum/48/0,en_sum/86/0,en_sum/114/0,en_sum/134/0,en_sum/147/0"
run pf-gdntune $OUT/pf-gdntune experiments/a100/exp_gdntune.yaml "$B10"
run pf-v105m8 $OUT/pf-v105m8 candidates/v105m8.yaml "$B10"
.venv/bin/python benchmarks/evaluation/prefill_fit.py --all $OUT/pf-v105m8 $OUT/pf-gdntune $OUT/ref-single-cold
echo "$(date +%T) campaign5 done"

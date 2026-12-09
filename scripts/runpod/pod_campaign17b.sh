#!/usr/bin/env bash
# Pod window 5, part b: re-run of the v1.2.2 W03 reproducibility run. The first attempt (campaign17 step 2) did not
# start: the kernel tests/bench had put 307 unrelated entries into the Triton cache, so the launcher's "empty JIT
# cache" check skipped the prewarm and the engine compiled inside the memory profiling pass (+2.2 GiB non-torch ->
# 3.61 GiB KV < 4.16 GiB needed for 262144). The cache now holds the server's kernels.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261209
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
R0=results/a100pod/20261208
W3="stress:--books official --arrival burst --burst 60"
mv $OUT/w03-v122-r2 $OUT/w03-v122-r2-nostart 2>/dev/null
run w03-v122-r2 $OUT/w03-v122-r2 production/submission.yaml "$W3"
gate $OUT/w03-v122-r2 $R0/w03-ref w03cold $R0/ref-single-cold
.venv/bin/python benchmarks/evaluation/steptrace.py $OUT/w03-v122-r2 2>&1 | tail -6 > $OUT/w03-v122-r2/steptrace.txt
echo "$(date +%T) campaign17b done"

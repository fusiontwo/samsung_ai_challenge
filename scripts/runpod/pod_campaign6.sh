#!/usr/bin/env bash
# Pod window 1, part 6 (2026-12-09 ~03:45 KST): the exact v1.0.5 release config (production/submission.yaml:
# margin 0.8 + HTTP keep-alive 75 s) on the official client and the held-out burst
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
if pip install -q --no-deps --no-build-isolation --force-reinstall /root/hermes > $OUT/pip_install_c6.log 2>&1
then _l setup pip-install-c6 - - OK "$(python3 -c 'import hermes.server.launch as l; print(l.feature_env(l.load_config("configs/production/submission.yaml"))["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"])')"
else _l setup pip-install-c6 - - FAIL "$(tail -1 $OUT/pip_install_c6.log)"; exit 1; fi
H="--books heldout:10 --seed 303"
run v105rc-official $OUT/v105rc-official production/submission.yaml official
gate $OUT/v105rc-official $OUT/ref-single warm-official; gate $OUT/v105rc-official $OUT/ref-single-cold cold-official
run h10-v105rc $OUT/h10-v105rc production/submission.yaml "stress:$H --arrival burst --burst 60"
gate $OUT/h10-v105rc $OUT/h10-ref h10
.venv/bin/python benchmarks/evaluation/memtrace.py $OUT/v105rc-official $OUT/h10-v105rc 2>&1
echo "$(date +%T) campaign6 done"

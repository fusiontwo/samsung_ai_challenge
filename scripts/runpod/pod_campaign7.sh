#!/usr/bin/env bash
# Pod window 2 (2026-12-09): I-14 = int8 per-token-head KV + SEG-FA2 prefill rows + 64-segment decode (v1.2.0 cand.)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
_l setup pod-window-2 - - OK "$(nvidia-smi --query-gpu=name --format=csv,noheader)"
W3="stress:--books official --arrival burst --burst 60"
H="--books heldout:10 --seed 303"
run w03-v120 $OUT/w03-v120 candidates/v120_i14.yaml "$W3"
grep -h "pth_seg" $OUT/w03-v120/server.log | sort | uniq -c | sort -rn | head -30 > $OUT/w03-v120/pth_seg.txt
_l analyse w03-v120-pth - - OK "$(grep -c 'check ' $OUT/w03-v120/pth_seg.txt) check lines, $(grep -c DISABLED $OUT/w03-v120/pth_seg.txt) disabled"
gate $OUT/w03-v120 $OUT/w03-ref w03; gate $OUT/w03-v120 $OUT/w03-ref w03cold $OUT/ref-single-cold
.venv/bin/python benchmarks/evaluation/steptrace.py $OUT/w03-v120 2>&1 | tail -6
run v120-official $OUT/v120-official candidates/v120_i14.yaml official
gate $OUT/v120-official $OUT/ref-single warm-official; gate $OUT/v120-official $OUT/ref-single-cold cold-official
run h10-v120 $OUT/h10-v120 candidates/v120_i14.yaml "stress:$H --arrival burst --burst 60"
gate $OUT/h10-v120 $OUT/h10-ref h10
# TPOT jitter study on the v1.0.5 release config: official sample with server-side stream trace, keep-alive 75 / 5
HERMES_STREAM_TRACE=1 run v105st-official $OUT/v105st-official production/submission.yaml official
gate $OUT/v105st-official $OUT/ref-single-cold cold-official
HERMES_STREAM_TRACE=1 run v105ka5-official $OUT/v105ka5-official experiments/a100/exp_v105_ka5.yaml official
gate $OUT/v105ka5-official $OUT/ref-single-cold cold-official
run w03-v120s16 $OUT/w03-v120s16 experiments/a100/exp_v120_s16.yaml "$W3"
gate $OUT/w03-v120s16 $OUT/w03-ref w03cold $OUT/ref-single-cold
.venv/bin/python benchmarks/evaluation/steptrace.py $OUT/w03-v120s16 2>&1 | tail -6
.venv/bin/python benchmarks/evaluation/memtrace.py $OUT/w03-v120 $OUT/v120-official $OUT/h10-v120 2>&1
echo "$(date +%T) campaign7 done"

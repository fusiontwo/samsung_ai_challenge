#!/usr/bin/env bash
# Pod window 2, part 5: v1.2.1 with alignment hints in the int8 reads (decode + SEG-FA2 gather): microbench, W03, official
# the official sample with the best launch config
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
if pip install -q --no-deps --no-build-isolation --force-reinstall --root-user-action=ignore /root/hermes > $OUT/pip_install_c11.log 2>&1
then _l setup pip-install-c11 - - OK; else _l setup pip-install-c11 - - FAIL "$(tail -1 $OUT/pip_install_c11.log)"; exit 1; fi
if python3 benchmarks/micro/pth_decode_bench.py --out $OUT/pth_decode_best_b.env > $OUT/pth_decode_bench_b.txt 2>&1; then
  _l micro pth-decode-aligned - - OK "$(tail -1 $OUT/pth_decode_bench_b.txt | cut -c1-200)"
  set -a; source $OUT/pth_decode_best_b.env; set +a
else _l micro pth-decode-aligned - - FAIL "$(tail -1 $OUT/pth_decode_bench_b.txt | cut -c1-200)"; fi
cat $OUT/pth_decode_bench_b.txt
W3="stress:--books official --arrival burst --burst 60"
pth() { grep -h "pth_seg" $1/server.log | grep -v "check " | tail -3 | cut -c1-250 > $1/pth_seg.txt
  _l analyse $(basename $1)-pth - - OK "$(grep -c 'pth_seg: check' $1/server.log) checks, max $(grep -o 'rel_l2 [0-9.e-]*' $1/server.log | sort -k2 -g | tail -1), $(grep -c DISABLED $1/server.log) disabled; $(tail -1 $1/pth_seg.txt | grep -o "stats.*" | cut -c1-150)"; }
run w03-v121b $OUT/w03-v121b candidates/v121_i14dec.yaml "$W3"; pth $OUT/w03-v121b
gate $OUT/w03-v121b $OUT/w03-ref w03; gate $OUT/w03-v121b $OUT/w03-ref w03cold $OUT/ref-single-cold
.venv/bin/python benchmarks/evaluation/steptrace.py $OUT/w03-v121b 2>&1 | tail -6
run v121b-official $OUT/v121b-official candidates/v121_i14dec.yaml official; pth $OUT/v121b-official
gate $OUT/v121b-official $OUT/ref-single warm-official; gate $OUT/v121b-official $OUT/ref-single-cold cold-official
.venv/bin/python benchmarks/evaluation/steptrace.py $OUT/v121b-official 2>&1 | tail -6
echo "$(date +%T) campaign11 done"

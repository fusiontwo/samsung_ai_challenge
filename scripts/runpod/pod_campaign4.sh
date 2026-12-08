#!/usr/bin/env bash
# Pod window 1, part 4 (2026-12-09 ~02:40 KST): release decision for the 12-09 slot first.
#  1. v1.1.0b (v1.0.8 + static FP8 K scale 0.045: W03 cold accuracy clean, 134/1 fixed) on the official client
#  2. K/V magnitude over all W03 books (BF16 KV, running max): headroom of the 0.045 scale (e4m3 range 20.2)
#  3. held-out robustness (10 unseen books, seed 303): BF16 reference, v1.1.0b, v1.0.8 -> accuracy flips + gates
#  4. leftovers of campaign3 (kernel bubble bench, I-05 overlap bench, prefill decomposition, ablations)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=1
source scripts/runpod/lib_ledger.sh
if pip install -q --no-deps --no-build-isolation --force-reinstall /root/hermes > $OUT/pip_install_c4.log 2>&1
then _l setup pip-install-c4 - - OK "$(python3 -c 'import hermes.engine.vllm_plugin as m; print(hasattr(m, "_fq_maxstats"))')"
else _l setup pip-install-c4 - - FAIL "$(tail -1 $OUT/pip_install_c4.log)"; exit 1; fi
W3="stress:--books official --arrival burst --burst 60"
H="--books heldout:10 --seed 303"

run v110b-official $OUT/v110b-official candidates/v110b_kscale.yaml official
gate $OUT/v110b-official $OUT/ref-single warm-official; gate $OUT/v110b-official $OUT/ref-single-cold cold-official

run fq-kmax $OUT/fq-kmax experiments/a100/fq_kmax.yaml "stress:--books official --arrival closed --concurrency 1"
grep -h "fq max" $OUT/fq-kmax/server.log > $OUT/fq_kmax.txt; _l analyse fq-kmax - - OK "$(wc -l < $OUT/fq_kmax.txt) lines"

run h10-ref $OUT/h10-ref baseline/ref_bf16_uncapped.yaml "stress:$H --arrival closed --concurrency 1"
run h10-v110b $OUT/h10-v110b candidates/v110b_kscale.yaml "stress:$H --arrival burst --burst 60"
gate $OUT/h10-v110b $OUT/h10-ref h10
run h10-v108 $OUT/h10-v108 candidates/v108_sprint32.yaml "stress:$H --arrival burst --burst 60"
gate $OUT/h10-v108 $OUT/h10-ref h10
.venv/bin/python benchmarks/evaluation/flips.py $OUT/h10-ref $OUT/h10-v108 $OUT/h10-v110b 2>&1

echo "$(date +%T) == kernel bubble bench (A100)"
if PYTHONPATH=src timeout 900 python3 benchmarks/kernels/bubble_bench.py --out "$OUT/bubble_bench_a100.json" > $OUT/bubble_bench.log 2>&1
then _l bench bubble - - OK "$OUT/bubble_bench_a100.json"; else _l bench bubble - - FAIL "rc=$?"; fi
for b in 4 16; do
  if timeout 600 python3 benchmarks/kernels/overlap_bench.py --batch $b --out "$OUT/overlap_bench_b$b.json" > $OUT/overlap_bench_b$b.log 2>&1
  then _l bench overlap-b$b - - OK "$(python3 -c "import json;d=json.load(open('$OUT/overlap_bench_b$b.json'));c=d['concurrent'][0];print('Tp',round(d['prefill_alone_ms'],1),'Td',round(d['decode_graph_ms'],2),'slowdown',round(c['prefill_slowdown'],3),'steps',c['decode_steps_during_prefill'],'saved',round(c['time_saved_frac'],3))")"
  else _l bench overlap-b$b - - FAIL "rc=$?"; fi
done
B10="single:--ids en_sum/5/0,en_sum/14/0,en_sum/32/0,en_sum/39/0,en_sum/43/0,en_sum/48/0,en_sum/86/0,en_sum/114/0,en_sum/134/0,en_sum/147/0"
run pf-v110b $OUT/pf-v110b candidates/v110b_kscale.yaml "$B10"
run pf-gdntune $OUT/pf-gdntune experiments/a100/exp_gdntune.yaml "$B10"
.venv/bin/python benchmarks/evaluation/prefill_fit.py --all $OUT/pf-v110b $OUT/pf-gdntune $OUT/ref-single-cold
run w03-noseg $OUT/w03-noseg experiments/a100/abl_noseg.yaml "$W3"
gate $OUT/w03-noseg $OUT/w03-ref w03cold $OUT/ref-single-cold
echo "$(date +%T) campaign4 done"

#!/usr/bin/env bash
# Pod window 1, part 3 (priority order). Every run/gate result goes to the ledger (scripts/runpod/lib_ledger.sh);
# nothing is skipped on file existence, nothing is ignored.
#  1. v1.0.5-safe: startup probe, W03 burst, official client
#  2. W03 (official books, 60 requests at t=0, loadgen seed 777) same-workload BF16 single-run reference
#  3. W03 ablation + baselines: stock vLLM (B1), no SEG-FA2, SEG-FA2 only, no K3, production, v1.0.5-all, v1.0.5-safe
#  4. SSE stream probe, A100 kernel bench
#  5. MSVT search (held-out 12 books): production, v1.0.5-safe, stock vLLM
#  6. MSVT search, cold no-reuse (20 held-out books, 1 question each): production, v1.0.5-safe
#  7. closed-loop concurrency 2/4/8 (production), B1 on the official client
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5     # memory timeline in every server.log (read-only instrumentation)
export HERMES_STEP_TRACE=1      # per-step prefill/decode tokens + wall time (benchmarks/evaluation/steptrace.py)
source scripts/runpod/lib_ledger.sh
# the pod's hermes package is a regular (non-editable) install: reinstall from the synced tree first
if pip install -q --no-deps --no-build-isolation --force-reinstall /root/hermes > $OUT/pip_install_c3.log 2>&1
then _l setup pip-install - - OK "$(python3 -c 'import hermes.engine.vllm_plugin as m; print(hasattr(m, "_patch_step_trace"))')"
else _l setup pip-install - - FAIL "$(tail -1 $OUT/pip_install_c3.log)"; exit 1; fi
W3="stress:--books official --arrival burst --burst 60"

# 1. same high-load workload (W03), comparison first: reference, stock vLLM, previous record, latest, candidates
run w03-ref $OUT/w03-ref baseline/ref_bf16_uncapped.yaml "stress:--books official --arrival closed --concurrency 1"
run w03-b1 $OUT/w03-b1 baseline/b1_vllm_bf16.yaml "$W3"
run w03-v102 $OUT/w03-v102 archive/v1.0.2_submission.yaml "$W3"
run w03-prod $OUT/w03-prod production/submission.yaml "$W3"
run w03-v105guard $OUT/w03-v105guard candidates/v105_guard.yaml "$W3"
run w03-v105safe $OUT/w03-v105safe candidates/v105_safe.yaml "$W3"
for c in w03-b1 w03-v102 w03-prod w03-v105guard w03-v105safe sample-burst-v105all; do
  [[ -d $OUT/$c ]] && gate $OUT/$c $OUT/w03-ref w03
  # cold reading (single-run = no prefix cache): official-question cold single run as SLO reference (same ids and
  # documents, prompt lengths within the question length; TPOT reference approximate) -> tag w03cold
  [[ -d $OUT/$c ]] && gate $OUT/$c $OUT/w03-ref w03cold $OUT/ref-single-cold
done
.venv/bin/python benchmarks/evaluation/headline.py $OUT
# 1a. biggest measured bottleneck (saturated W03: 197 s vs 131 s at single-request prefill speed): TPOT-protection
#     decode-only steps. Two independent fixes: kappa 8 (internal 8x target) and uniform stall-free mixing.
run w03-k8 $OUT/w03-k8 experiments/a100/exp_k8.yaml "$W3"
run w03-uni8 $OUT/w03-uni8 experiments/a100/exp_uni8.yaml "$W3"
for c in w03-k8 w03-uni8; do gate $OUT/$c $OUT/w03-ref w03; gate $OUT/$c $OUT/w03-ref w03cold $OUT/ref-single-cold; done
.venv/bin/python benchmarks/evaluation/steptrace.py $OUT/w03-prod $OUT/w03-k8 $OUT/w03-uni8 $OUT/w03-v105guard $OUT/w03-b1
run k8-official $OUT/k8-official experiments/a100/exp_k8.yaml official
gate $OUT/k8-official $OUT/ref-single warm-official; gate $OUT/k8-official $OUT/ref-single-cold cold-official
# short-answer TPOT mechanism (biggest SLO violator under burst): SSE chunk timing, moved early
P=en_sum/32/0,en_sum_next/32/0,en_sum_next/32/1,en_sum_blank/32/0,en_sum_blank/32/1,en_sum_next/32/2
run streamprobe-ref $OUT/streamprobe-ref baseline/ref_bf16_uncapped.yaml "streamprobe:$P"
run streamprobe-prod $OUT/streamprobe-prod production/submission.yaml "streamprobe:$P"
# I-12 short-tail sprint: k8 + sprint on W03, then the combined v1.0.6 candidate (mem + k8 + sprint) on W03 + official
run w03-sprint $OUT/w03-sprint experiments/a100/exp_sprint.yaml "$W3"
gate $OUT/w03-sprint $OUT/w03-ref w03; gate $OUT/w03-sprint $OUT/w03-ref w03cold $OUT/ref-single-cold
run streamprobe-sprint $OUT/streamprobe-sprint experiments/a100/exp_sprint.yaml "streamprobe:$P"
run w03-v106 $OUT/w03-v106 candidates/v106_sprint.yaml "$W3"
gate $OUT/w03-v106 $OUT/w03-ref w03; gate $OUT/w03-v106 $OUT/w03-ref w03cold $OUT/ref-single-cold
run v106-official $OUT/v106-official candidates/v106_sprint.yaml official
gate $OUT/v106-official $OUT/ref-single warm-official; gate $OUT/v106-official $OUT/ref-single-cold cold-official
# I-13 overcommit admission + prefill pacing (k8 base), then v1.0.7 = v1.0.6 + overcommit
run w03-oc $OUT/w03-oc experiments/a100/exp_oc.yaml "$W3"
gate $OUT/w03-oc $OUT/w03-ref w03; gate $OUT/w03-oc $OUT/w03-ref w03cold $OUT/ref-single-cold
run w03-v107 $OUT/w03-v107 candidates/v107_oc.yaml "$W3"
gate $OUT/w03-v107 $OUT/w03-ref w03; gate $OUT/w03-v107 $OUT/w03-ref w03cold $OUT/ref-single-cold
# release candidates on the S6 fit fix (trimmed refit + 40 ms decode cap; pod reinstalled 15:00Z): v1.0.6 again (no
# overcommit) and both on the official sample -> the 2026-12-09 submission choice
run w03-v106b $OUT/w03-v106b candidates/v106_sprint.yaml "$W3"
gate $OUT/w03-v106b $OUT/w03-ref w03; gate $OUT/w03-v106b $OUT/w03-ref w03cold $OUT/ref-single-cold
run v106b-official $OUT/v106b-official candidates/v106_sprint.yaml official
gate $OUT/v106b-official $OUT/ref-single warm-official; gate $OUT/v106b-official $OUT/ref-single-cold cold-official
# v107-official dropped: I-13 discarded (w03-v107 0.247 vs v106 0.3314)
run w03-v108 $OUT/w03-v108 candidates/v108_sprint32.yaml "$W3"
gate $OUT/w03-v108 $OUT/w03-ref w03; gate $OUT/w03-v108 $OUT/w03-ref w03cold $OUT/ref-single-cold
run v108-official $OUT/v108-official candidates/v108_sprint32.yaml official
gate $OUT/v108-official $OUT/ref-single warm-official; gate $OUT/v108-official $OUT/ref-single-cold cold-official
.venv/bin/python benchmarks/evaluation/steptrace.py $OUT/w03-k8 $OUT/w03-sprint $OUT/w03-oc $OUT/w03-v106 $OUT/w03-v107 2>&1
# P0 accuracy: FP8 KV flips en_sum_next/134/1 (W03) in every FP8 system, BF16 KV does not -> per-token-head scaled
# 8-bit KV formats (vLLM v0.34 built-ins) on W03: accuracy, throughput, memory in one run each
# memory-exact candidate (expandable segments + driver reservation counted, no torch-limit guard)
# v105mem runs dropped: memory fix validated inside v1.0.6/v1.0.8 (23.83-23.91 GiB on W03 and official)
# I-11 first: v1.0.8 fails W03 only on en_sum_next/134/1 (FP8 KV flip)
run w03-skip31 $OUT/w03-skip31 experiments/a100/exp_skip31.yaml "$W3"
gate $OUT/w03-skip31 $OUT/w03-ref w03cold $OUT/ref-single-cold
run w03-v109 $OUT/w03-v109 candidates/v109_skip31.yaml "$W3"
gate $OUT/w03-v109 $OUT/w03-ref w03; gate $OUT/w03-v109 $OUT/w03-ref w03cold $OUT/ref-single-cold
run v109-official $OUT/v109-official candidates/v109_skip31.yaml official
gate $OUT/v109-official $OUT/ref-single warm-official; gate $OUT/v109-official $OUT/ref-single-cold cold-official
run w03-skip3_31 $OUT/w03-skip3_31 experiments/a100/exp_skip3_31.yaml "$W3"
run w03-kvi8 $OUT/w03-kvi8 experiments/a100/exp_kvi8.yaml "$W3"
run w03-kvtq $OUT/w03-kvtq experiments/a100/exp_kvtq.yaml "$W3"
for c in w03-kvi8 w03-kvtq w03-skip31 w03-skip3_31; do gate $OUT/$c $OUT/w03-ref w03; gate $OUT/$c $OUT/w03-ref w03cold $OUT/ref-single-cold; done
.venv/bin/python benchmarks/evaluation/flips.py $OUT/w03-ref $OUT/w03-prod $OUT/w03-kvi8 $OUT/w03-kvtq $OUT/w03-skip31 $OUT/w03-skip3_31 $OUT/w03-b1 2>&1 | tail -20
# KV-precision sensitivity (research emulation on the BF16 cache, book 134 of W03, same questions): which part flips
FQ="stress:--books official --arrival closed --concurrency 1 --id-prefix /134/"
for m in kv_fp8 k_fp8 v_fp8 kv_int8tok kv_fp8tok kv_fp8_L31 kv_fp8_L3 kv_fp8_Lmid; do run fq-$m $OUT/fq-$m experiments/a100/fq_$m.yaml "$FQ"; done
.venv/bin/python benchmarks/evaluation/flips.py --common $OUT/w03-ref $OUT/fq-kv_fp8 $OUT/fq-k_fp8 $OUT/fq-v_fp8 $OUT/fq-kv_int8tok $OUT/fq-kv_fp8tok $OUT/fq-kv_fp8_L31 $OUT/fq-kv_fp8_L3 $OUT/fq-kv_fp8_Lmid 2>&1
# 1b. A100 kernel profile of production: one held-out book (~130K tokens) prefill + short answer
run prof-prod $OUT/prof-prod experiments/a100/prof_prod.yaml "profile:--books heldout:1 --seed 5 --kinds en_sum_next --next-per-book 1 --blank-per-book 0 --arrival closed --concurrency 1"
if .venv/bin/python benchmarks/evaluation/bubble_trace.py $OUT/prof-prod/prof --json $OUT/prof-prod/bubble.json > $OUT/prof-prod/bubble.txt 2>&1
then _l analyse prof-prod - - OK bubble.txt; else _l analyse prof-prod - - FAIL "$(tail -1 $OUT/prof-prod/bubble.txt)"; fi
# FP8 flip root cause: K of layer 3 with scale 1 (fq runs above); per-tensor scale enough? + K/V magnitude stats
for m in k_fp8pt k_fp8_L3stats; do run fq-$m $OUT/fq-$m experiments/a100/fq_$m.yaml "$FQ"; done
grep -h "fq stats" $OUT/fq-k_fp8pt/server.log | head -16 > $OUT/fq_stats.txt; _l analyse fq-stats - - OK "$(wc -l < $OUT/fq_stats.txt) lines"
.venv/bin/python benchmarks/evaluation/flips.py --common $OUT/w03-ref $OUT/fq-k_fp8pt $OUT/fq-k_fp8_L3stats 2>&1
# static FP8 K scales in the real system (v1.0.8 + K scale), W03 accuracy + speed; official for the better one later
run w03-v110a $OUT/w03-v110a candidates/v110a_kscale.yaml "$W3"
gate $OUT/w03-v110a $OUT/w03-ref w03; gate $OUT/w03-v110a $OUT/w03-ref w03cold $OUT/ref-single-cold
run w03-v110b $OUT/w03-v110b candidates/v110b_kscale.yaml "$W3"
gate $OUT/w03-v110b $OUT/w03-ref w03; gate $OUT/w03-v110b $OUT/w03-ref w03cold $OUT/ref-single-cold
.venv/bin/python benchmarks/evaluation/flips.py $OUT/w03-ref $OUT/w03-v108 $OUT/w03-v110a $OUT/w03-v110b 2>&1
echo "$(date +%T) == kernel bubble bench (A100)"
if PYTHONPATH=src timeout 900 python3 benchmarks/kernels/bubble_bench.py --out "$OUT/bubble_bench_a100.json" > $OUT/bubble_bench.log 2>&1
then _l bench bubble - - OK "$OUT/bubble_bench_a100.json"; else _l bench bubble - - FAIL "rc=$?"; fi
# Idea I-05 feasibility: decode step on a second stream concurrent with a prefill chunk (same weights)
for b in 4 16; do
  if timeout 600 python3 benchmarks/kernels/overlap_bench.py --batch $b --out "$OUT/overlap_bench_b$b.json" > $OUT/overlap_bench_b$b.log 2>&1
  then _l bench overlap-b$b - - OK "$(python3 -c "import json;d=json.load(open('$OUT/overlap_bench_b$b.json'));c=d['concurrent'][0];print('Tp',round(d['prefill_alone_ms'],1),'Td',round(d['decode_graph_ms'],2),'slowdown',round(c['prefill_slowdown'],3),'steps',c['decode_steps_during_prefill'],'saved',round(c['time_saved_frac'],3))")"
  else _l bench overlap-b$b - - FAIL "rc=$?"; fi
done
# 1c. clean prefill decomposition: the 10 cold book summaries one at a time (benchmarks/evaluation/prefill_fit.py)
B10="single:--ids en_sum/5/0,en_sum/14/0,en_sum/32/0,en_sum/39/0,en_sum/43/0,en_sum/48/0,en_sum/86/0,en_sum/114/0,en_sum/134/0,en_sum/147/0"
run pf-prod $OUT/pf-prod production/submission.yaml "$B10"
run pf-noseg $OUT/pf-noseg experiments/a100/abl_noseg.yaml "$B10"
run pf-v105all $OUT/pf-v105all candidates/v105_all.yaml "$B10"
run pf-nohost $OUT/pf-nohost experiments/a100/abl_nohost.yaml "$B10"
run pf-gdntune $OUT/pf-gdntune experiments/a100/exp_gdntune.yaml "$B10"
.venv/bin/python benchmarks/evaluation/prefill_fit.py --all $OUT/pf-prod $OUT/pf-noseg $OUT/pf-v105all $OUT/pf-nohost $OUT/pf-gdntune $OUT/ref-single-cold
# 2. ablations on the same workload
run w03-noseg $OUT/w03-noseg experiments/a100/abl_noseg.yaml "$W3"
run w03-segonly $OUT/w03-segonly experiments/a100/abl_seg_only.yaml "$W3"
run w03-nokvc $OUT/w03-nokvc experiments/a100/abl_nokvc.yaml "$W3"
# 3. submission candidate on the official client
run v105safe-official $OUT/v105safe-official candidates/v105_safe.yaml official
gate $OUT/v105safe-official $OUT/ref-single warm-official
[[ -f $OUT/ref-single-cold/summary.json ]] && gate $OUT/v105safe-official $OUT/ref-single-cold cold-official
run v105guard-official $OUT/v105guard-official candidates/v105_guard.yaml official
gate $OUT/v105guard-official $OUT/ref-single warm-official
[[ -f $OUT/ref-single-cold/summary.json ]] && gate $OUT/v105guard-official $OUT/ref-single-cold cold-official
for c in w03-noseg w03-segonly w03-nokvc sample-burst-fix; do
  [[ -d $OUT/$c ]] && gate $OUT/$c $OUT/w03-ref w03
done
.venv/bin/python benchmarks/evaluation/flips.py $OUT/w03-ref $OUT/w03-prod $OUT/w03-v105safe $OUT/w03-nokvc $OUT/w03-b1 2>&1


S=$OUT/msvt_heldout12
scripts/runpod/pod_msvt.sh production/submission.yaml prod "$S"
scripts/runpod/pod_msvt.sh candidates/v105_safe.yaml v105safe "$S"
scripts/runpod/pod_msvt.sh baseline/b1_vllm_bf16.yaml b1 "$S"
scripts/runpod/pod_msvt.sh archive/v1.0.2_submission.yaml v102 "$S"

C=$OUT/msvt_cold20
SWEEP_WORKLOAD="--books heldout:20 --seed 202 --kinds en_sum_next --next-per-book 1 --blank-per-book 0" \
  scripts/runpod/pod_msvt.sh production/submission.yaml prod "$C"
SWEEP_WORKLOAD="--books heldout:20 --seed 202 --kinds en_sum_next --next-per-book 1 --blank-per-book 0" \
  scripts/runpod/pod_msvt.sh candidates/v105_safe.yaml v105safe "$C"

for c in 2 4 8; do
  run msvt_heldout12/prod-c$c $S/prod-c$c production/submission.yaml "stress:--books heldout:12 --seed 101 --order official --arrival closed --concurrency $c"
  gate $S/prod-c$c $S/ref-cold cold; gate $S/prod-c$c $S/ref-warm warm
done
run b1-official $OUT/b1-official baseline/b1_vllm_bf16.yaml official
gate $OUT/b1-official $OUT/ref-single warm-official
.venv/bin/python benchmarks/evaluation/memtrace.py $OUT/w03-* $OUT/v105safe-official $S/*/ $C/*/ 2>&1 | grep -v "no memtrace"
echo "$(date +%T) campaign3 done"

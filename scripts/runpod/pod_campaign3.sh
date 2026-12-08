#!/usr/bin/env bash
# Pod window 1, part 3: (a) v1.0.5-safe submission candidate: startup probe, saturation burst, official client;
# (b) offered-load sweep (MSVT) of production and v1.0.5-safe on 12 held-out books.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208
export HERMES_MEM_TRACE_S=0.5     # memory timeline in every server.log of this campaign (read-only instrumentation)
run() { local name=$1 cfg=$2 client=$3
  [[ -f "$OUT/$name/summary.json" ]] && { echo "skip $name"; return; }
  echo "$(date +%T) == $name ($cfg, $client)"
  scripts/runpod/pod_bench.sh "$cfg" "$OUT/$name" "$client" > "$OUT/$name.log" 2>&1 || echo "FAILED $name"; }
echo "$(date +%T) == probe v105_safe"
/root/startup_probe.sh candidates/v105_safe.yaml "$OUT/probe_v105_safe.log" | grep -E "STATUS|after warmup|KV cache size|device cap|allocator|Error" | cut -c1-330
run sample-burst-v105safe candidates/v105_safe.yaml "stress:--books official --arrival burst --burst 60"
run v105safe-official candidates/v105_safe.yaml official
for c in v105safe-official; do for ref in ref-single ref-single-cold; do
  [[ -d "$OUT/$ref" ]] && .venv/bin/python benchmarks/evaluation/gates.py "$OUT/$c" --ref "$OUT/ref-single" \
    --single "$OUT/$ref" --out "$OUT/$c/gates_$ref.json" > /dev/null 2>&1
done; done
# SSE chunk timing of short answers (TPOT of blank answers: BF16 single-run spans ~2 ms)
P=en_sum/32/0,en_sum_next/32/0,en_sum_next/32/1,en_sum_blank/32/0,en_sum_blank/32/1,en_sum_next/32/2
run streamprobe-ref baseline/ref_bf16_uncapped.yaml "streamprobe:$P"
run streamprobe-prod production/submission.yaml "streamprobe:$P"
# Same-workload reference for the burst runs (the loadgen draws its own questions, seed 777; ids match the official
# client's but the questions do not, so burst runs must not be gated against ref-single).
run ref-burstwl-single baseline/ref_bf16_uncapped.yaml "stress:--books official --arrival closed --concurrency 1"
for c in sample-burst-fix sample-burst-v5spa sample-burst-v105all sample-burst-v105safe; do
  [[ -d "$OUT/$c" ]] && .venv/bin/python benchmarks/evaluation/gates.py "$OUT/$c" --ref "$OUT/ref-burstwl-single" \
    --single "$OUT/ref-burstwl-single" --out "$OUT/$c/gates_burstwl.json" > /dev/null 2>&1
done
python3 benchmarks/evaluation/flips.py $OUT/ref-burstwl-single $OUT/sample-burst-fix $OUT/sample-burst-v105all \
  $OUT/sample-burst-v105safe
python3 benchmarks/evaluation/flips.py $OUT/ref-single $OUT/fix-official $OUT/v105all-official $OUT/v105safe-official
python3 - <<'PY'
import json, os
for c in ["fix-official", "v102-official", "v105all-official", "v105safe-official", "sample-burst-fix",
          "sample-burst-v105all", "sample-burst-v105safe"]:
    for ref in ["ref-single", "ref-single-cold", "burstwl"]:
        p = f"results/a100pod/20261208/{c}/gates_{ref}.json"
        if os.path.exists(p):
            d = json.load(open(p))
            print("GATE", c, ref, d["verdict"], d["checks"], "qps", d["req_throughput"], "mean", d["mean_ratio"],
                  "min", d["min_ratio"], "peak", d["peak_gpu_GiB"], "ttft_x", d.get("worst_ttft_ratio"),
                  "tpot_x", d.get("worst_tpot_ratio"), "viol", len(d["slo"]["violations"]))
PY
echo "$(date +%T) == kernel bubble bench (A100)"
PYTHONPATH=src timeout 900 python3 benchmarks/kernels/bubble_bench.py --out "$OUT/bubble_bench_a100.json" 2>&1 | tail -25 | cut -c1-200
S=$OUT/sweep_heldout12
scripts/runpod/pod_sweep.sh production/submission.yaml prod "$S" 0.1 0.2 0.4 0.8
scripts/runpod/pod_sweep.sh candidates/v105_safe.yaml v105safe "$S" 0.2 0.4 0.8
# closed-loop concurrency sweep (production, held-out 12 books)
for c in 2 4 8; do
  run "$S/prod-c$c" production/submission.yaml "stress:--books heldout:12 --seed 101 --order official --arrival closed --concurrency $c"
  for ref in warm cold; do .venv/bin/python benchmarks/evaluation/gates.py "$S/prod-c$c" --ref "$S/ref-$ref" \
    --single "$S/ref-$ref" --out "$S/prod-c$c/gates_$ref.json" > /dev/null 2>&1 || true; done
done
# official team example lineage: stock vLLM, BF16 KV, under the 24 GiB cap (B1), official client
run b1-official baseline/b1_vllm_bf16.yaml official
.venv/bin/python benchmarks/evaluation/gates.py $OUT/b1-official --ref $OUT/ref-single --single $OUT/ref-single \
  --out $OUT/b1-official/gates_ref-single.json > /dev/null 2>&1 || true
.venv/bin/python benchmarks/evaluation/memtrace.py $OUT/*/ $S/*/ 2>/dev/null | grep -v "no memtrace"
# W04/W06: cold documents, no prefix reuse (one short question per held-out book): prefill-bound
C=$OUT/sweep_cold20
export SWEEP_WORKLOAD="--books heldout:20 --seed 202 --kinds en_sum_next --next-per-book 1 --blank-per-book 0"
scripts/runpod/pod_sweep.sh production/submission.yaml prod "$C" 0.05 0.1
scripts/runpod/pod_sweep.sh candidates/v105_safe.yaml v105safe "$C" 0.05 0.1
unset SWEEP_WORKLOAD
echo "$(date +%T) campaign3 done"

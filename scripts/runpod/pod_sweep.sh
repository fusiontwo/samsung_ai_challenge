#!/usr/bin/env bash
# Offered-load sweep for the Maximum Sustainable Valid Throughput (MSVT) on the A100 pod (research harness, not the
# official client). One workload = held-out books (never the official 10), official task generator.
# Usage: scripts/runpod/pod_sweep.sh CONFIG TAG OUT [rates...]
#   refs (BF16/BF16 uncapped, closed loop concurrency 1 = single run of the same requests): warm + cold, once per OUT.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
CFG="$1"; TAG="$2"; OUT="$3"; shift 3
RATES=("${@:-0.1 0.2 0.4 0.8}"); [[ $# -eq 0 ]] && RATES=(0.1 0.2 0.4 0.8)
W="${SWEEP_WORKLOAD:---books heldout:12 --seed 101 --order official}"
mkdir -p "$OUT"
run() { local name=$1 cfg=$2 client=$3
  [[ -f "$OUT/$name/summary.json" ]] && { echo "skip $name"; return; }
  echo "$(date +%T) == $name ($cfg, $client)"
  scripts/runpod/pod_bench.sh "$cfg" "$OUT/$name" "$client" > "$OUT/$name.log" 2>&1 || echo "FAILED $name"; }
run ref-warm baseline/ref_bf16_uncapped.yaml "stress:$W --arrival closed --concurrency 1"
run ref-cold baseline/ref_bf16_uncapped_cold.yaml "stress:$W --arrival closed --concurrency 1"
for r in "${RATES[@]}"; do
  n="$TAG-r$r"
  run "$n" "$CFG" "stress:$W --arrival poisson --rate $r"
  for ref in warm cold; do
    .venv/bin/python benchmarks/evaluation/gates.py "$OUT/$n" --ref "$OUT/ref-$ref" --single "$OUT/ref-$ref" \
      --out "$OUT/$n/gates_$ref.json" > /dev/null 2>&1 || true
  done
done
run "$TAG-burst" "$CFG" "stress:$W --arrival burst --burst 200"
for ref in warm cold; do .venv/bin/python benchmarks/evaluation/gates.py "$OUT/$TAG-burst" --ref "$OUT/ref-$ref" \
  --single "$OUT/ref-$ref" --out "$OUT/$TAG-burst/gates_$ref.json" > /dev/null 2>&1 || true; done
.venv/bin/python benchmarks/evaluation/sweep_table.py "$OUT" | tee "$OUT/sweep_$TAG.md"

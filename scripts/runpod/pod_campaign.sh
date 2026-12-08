#!/usr/bin/env bash
# A100 pod campaign (RunPod, process mode), core set only (budget rule: pod on for measurement only). Resumable.
# Usage on the pod: scripts/runpod/pod_campaign.sh [OUT]
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT="${1:-results/a100pod/$(date +%Y%m%d)}"; mkdir -p "$OUT"
run() {  # run <name> <config under configs/> <client>
  local name=$1 cfg=$2 client=$3
  if [[ -f "$OUT/$name/summary.json" ]]; then echo "skip $name"; return; fi
  echo "$(date +%T) == $name ($cfg, $client)"
  scripts/runpod/pod_bench.sh "$cfg" "$OUT/$name" "$client" > "$OUT/$name.log" 2>&1 || echo "FAILED $name"
  echo "$(date +%T) end $name"
}
gate() {
  .venv/bin/python benchmarks/evaluation/gates.py "$OUT/$1" --ref "$OUT/ref-single" --single "$OUT/$2" \
    --out "$OUT/$1/gates.json" > "$OUT/$1/gates.log" 2>&1; echo "GATE $1: $(tail -c 600 "$OUT/$1/gates.log" | tr '\n' ' ')"
}
# 1. headline: current code (v1.0.4 + SM80 FP8 fix) under the official client, 24 GiB cap
run fix-official production/submission.yaml official
# 2. v1.0.2 (the submission that starts on SM80 as shipped) for the A/B
run v102-official archive/v1.0.2_submission.yaml official
# 3. BF16/BF16 reference single run (accuracy reference + SLO proxy) + gates
run ref-single baseline/ref_bf16_uncapped.yaml single
gate fix-official ref-single
gate v102-official ref-single
# 4. saturated: official books as one burst, fixed code vs SPA candidate (GRAY, measurement only)
S="stress:--books official --arrival burst --burst 60"
run sample-burst-fix production/submission.yaml "$S"
run sample-burst-v5spa candidates/v5_spa.yaml "$S"
echo "$(date +%T) campaign done: $OUT"

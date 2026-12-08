#!/usr/bin/env bash
# One-shot A100 campaign: everything the release decision needs, in dependency order, resumable (skips finished
# result dirs). Run on the A100 host from the repo root:  scripts/a100_campaign.sh [OUT_ROOT]
# Needs: docker + nvidia toolkit, the model at $MODEL_DIR, `make setup` done. Never pushes anything.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
OUT="${1:-results/a100/$(date +%Y%m%d)}"; mkdir -p "$OUT"
export MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen3.5-9B}"
IMAGE="${IMAGE:-hermes:dev}"
gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
[[ "$gpu" == *A100* ]] || { echo "not an A100 ($gpu); refusing to label results as A100"; exit 2; }

make doctor >/dev/null || true
make build IMAGE="$IMAGE"
CFG_MOUNT="-v $ROOT/configs:/opt/hermes/configs-dev:ro"
run() {  # run <name> <config under configs/> <client>
  local name=$1 cfg=$2 client=$3
  if [[ -f "$OUT/$name/summary.json" ]]; then echo "skip $name (done)"; return; fi
  echo "== $name ($cfg, $client)"
  EXTRA_DOCKER_ARGS="$CFG_MOUNT" HERMES_CONFIG="/opt/hermes/configs-dev/$cfg" \
    scripts/run_bench.sh "$IMAGE" "$OUT/$name" "$client" || echo "FAILED $name (kept for analysis)"
}
gate() {  # gate <cand> <single>
  .venv/bin/python benchmarks/evaluation/gates.py "$OUT/$1" --ref "$OUT/ref-single" --single "$OUT/$2" \
    --out "$OUT/$1/gates.json" | python3 -c "import json,sys;d=json.load(sys.stdin);print('$1', d['verdict'], d['req_throughput'], d['mean_ratio'], d['min_ratio'], d['peak_gpu_GiB'], d['slo']['status'])"
}

# 1. image validation (production config, offline, cap-drop, ro model)
[[ -f "$OUT/validate.ok" ]] || { scripts/validate_image.sh "$IMAGE" "$MODEL_DIR" | tee "$OUT/validate.txt" && touch "$OUT/validate.ok"; }
# 2. accuracy reference + SLO proxy: BF16/BF16 single run without the cap (reference only)
run ref-single baseline/ref_bf16_uncapped.yaml single
# 3. B0 (official example as shipped) and B1 (BF16/BF16 under the cap) - expected to fail on >175K-token prompts
if [[ ! -f "$OUT/b0-official/summary.json" ]]; then
  docker build -q -t hermes-baseline:b0-vllm docker/baseline_vllm >/dev/null
  scripts/run_bench.sh hermes-baseline:b0-vllm "$OUT/b0-official" official || echo "B0 failed (see $OUT/b0-official/server.log)"
fi
run b1-official baseline/b1_vllm_bf16.yaml official
# 4. candidates under the cap: single run (their own SLO view) + official client
run cand-single production/submission.yaml single
run cand-official production/submission.yaml official
run cand-bf16-official candidates/bf16kv_cpuembed.yaml official
run cand-defer-official candidates/fp8kv_cpuembed_defer.yaml official
run cand-gpuembed-official candidates/fp8kv_gpuembed.yaml official   # ablation: embed_on_cpu
run cand-lptdefer-official candidates/fp8kv_cpuembed_lpt_defer.yaml official
# 5. held-out generalisation and load sweep for the best candidate
for rate in 0.1 0.2 0.4; do run "cand-defer-heldout-r$rate" candidates/fp8kv_cpuembed_defer.yaml "stress:--books heldout:10 --rate $rate"; done
# 5b. v5 SPA candidate (GRAY, compliance row 13b; never released without the user's approval): official + single run,
# then the hard held-out scenarios with and without SPA (docs/design/hermes_v5_spa.md section 5)
run cand-v5spa-single candidates/v5_spa.yaml single
run cand-v5spa-official candidates/v5_spa.yaml official
for w in "long:--books heldout:12 --seed 41 --arrival burst --burst 72 --order interleave --kinds en_sum,en_sum_next,en_sum_blank" \
         "rate1:--books heldout:20 --seed 42 --rate 1.0" "cold:--books heldout:30 --seed 43 --arrival burst --burst 30 --next-per-book 1 --blank-per-book 0 --kinds en_sum_next"; do
  n=${w%%:*}; a=${w#*:}
  run "hard-$n-v103" production/submission.yaml "stress:$a"
  run "hard-$n-v5spa" candidates/v5_spa.yaml "stress:$a"
done
# 6. gates (reference single run gives the SLO proxy; stress runs are gated on errors/memory only)
for c in b1-official cand-official cand-bf16-official cand-defer-official cand-gpuembed-official cand-lptdefer-official cand-v5spa-official; do
  [[ -f "$OUT/$c/summary.json" ]] && gate "$c" ref-single || echo "$c missing"
done
.venv/bin/python benchmarks/evaluation/prom_summary.py "$OUT"/*/ 2>/dev/null | tee "$OUT/engine_metrics.jsonl" || true
echo "campaign done: $OUT"

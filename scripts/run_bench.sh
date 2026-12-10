#!/usr/bin/env bash
# Start a serving image the way the evaluator does, wait for readiness (/v1/models + 1-token generation),
# run a client against it while sampling NVML, then stop the server and keep its log.
#
# Usage: scripts/run_bench.sh IMAGE OUT_DIR [client]   (client: official | single[:<args>] | stress:<args...> | smoke:<args...> | profile:<loadgen args>)
# Env:   MODEL_DIR (host model dir, mounted read-only at /model), HERMES_CONFIG (path inside image, optional),
#        GPU_DEVICE (default 0), STARTUP_TIMEOUT (s, default 1800), EXTRA_DOCKER_ARGS, BENCH_PY,
#        IPC_ARGS (default --ipc=host; set to "" to get docker's default 64 MiB /dev/shm like an unknown evaluator)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="$1"; OUT="$2"; CLIENT="${3:-official}"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen3.5-9B}"
PY="${BENCH_PY:-$ROOT/.venv/bin/python}"
PORT_HOST="${PORT_HOST:-18000}"
mkdir -p "$OUT"
# the dataset is read from the local HF cache; never block on a network revision check during a run
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
NAME="hermes-bench-$$"

base_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${GPU_DEVICE:-0}")
cfg_env=(); [[ -n "${HERMES_CONFIG:-}" ]] && cfg_env=(-e "HERMES_CONFIG=$HERMES_CONFIG")

# Evaluator-like isolation: one GPU, read-only model, no capabilities, no network except the published port.
docker run -d --name "$NAME" --gpus "device=${GPU_DEVICE:-0}" --cap-drop ALL --security-opt no-new-privileges \
  ${IPC_ARGS---ipc=host} -p "127.0.0.1:${PORT_HOST}:8000" \
  -v "$MODEL_DIR:/model:ro" -e MODEL_PATH=/model -e SERVED_MODEL_NAME=submission -e PORT=8000 \
  "${cfg_env[@]}" ${EXTRA_DOCKER_ARGS:-} "$IMAGE" > "$OUT/container_id"

cleanup() {
  curl -s "http://127.0.0.1:${PORT_HOST}/metrics" > "$OUT/metrics.prom" 2>/dev/null || true
  [[ -n "${SAMPLER_PID:-}" ]] && kill -TERM "$SAMPLER_PID" 2>/dev/null && wait "$SAMPLER_PID" 2>/dev/null || true
  docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
  docker rm -f "$NAME" >/dev/null 2>&1 || true
  # config fidelity (needs the server log, so it runs here): a requested feature that did not report itself active
  # = this run is not a measurement of its config (features_active.json, warnings.txt)
  local fc_rc=0
  "${PY:-python3}" "$ROOT/benchmarks/evaluation/feature_check.py" "$OUT" || fc_rc=$?
  if [[ $fc_rc -eq 1 ]]; then echo "FEATURE MISMATCH (features_active.json)" >> "$OUT/warnings.txt"; fi
}
trap cleanup EXIT

"$PY" "$ROOT/benchmarks/evaluation/nvml_sampler.py" --out "$OUT" --baseline-used-mib "$base_used" \
  --device "${GPU_DEVICE:-0}" > "$OUT/nvml.log" 2>&1 &
SAMPLER_PID=$!

t0=$(date +%s)
"$PY" "$ROOT/benchmarks/evaluation/wait_ready.py" "http://127.0.0.1:${PORT_HOST}" --timeout "${STARTUP_TIMEOUT:-1800}" \
  --container "$NAME" | tee "$OUT/ready.json"
echo "startup_s=$(( $(date +%s) - t0 ))" >> "$OUT/ready.json"
# Entries of the on-disk JIT cache at readiness and after the client: growth = kernels really compiled while serving
# (vLLM's jit_monitor warning also fires on a cache load, so it cannot tell). Read by feature_check.py.
jit_n() { docker exec "$NAME" sh -c 'ls -1A "${TRITON_CACHE_DIR:-/tmp/.cache/triton}" 2>/dev/null | wc -l' 2>/dev/null || echo null; }
JIT_READY=$(jit_n)

case "$CLIENT" in
  official)
    # Official client, unmodified, executed from the vendored copy.
    "$PY" "$ROOT/third_party/official_challenge/2627/client/bench.py" --base-url "http://127.0.0.1:${PORT_HOST}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" 2>&1 | tee "$OUT/client.log" ;;
  single|single:*)
    SARGS=""; [[ "$CLIENT" == single:* ]] && SARGS="${CLIENT#single:}"
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/official/single_run.py" --base-url "http://127.0.0.1:${PORT_HOST}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" $SARGS 2>&1 | tee "$OUT/client.log" ;;
  stress:*)
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/stress/loadgen.py" --base-url "http://127.0.0.1:${PORT_HOST}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" ${CLIENT#stress:} 2>&1 | tee "$OUT/client.log" ;;
  profile:*)
    # dev observation: torch profiler of the engine (config must set vllm_args.profiler_config with
    # torch_profiler_dir=/prof and EXTRA_DOCKER_ARGS must mount a writable dir there) around a loadgen run
    curl -s -X POST "http://127.0.0.1:${PORT_HOST}/start_profile" > /dev/null
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/stress/loadgen.py" --base-url "http://127.0.0.1:${PORT_HOST}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" ${CLIENT#profile:} 2>&1 | tee "$OUT/client.log"
    curl -s -X POST "http://127.0.0.1:${PORT_HOST}/stop_profile" > /dev/null ;;
  smoke:*)
    # shellcheck disable=SC2086
    "$PY" "$ROOT/scripts/dev/graph_smoke.py" --url "http://127.0.0.1:${PORT_HOST}" --tokenizer "$MODEL_DIR" \
      --out "$OUT" ${CLIENT#smoke:} 2>&1 | tee "$OUT/client.log" ;;
  *) echo "unknown client $CLIENT"; exit 2 ;;
esac

echo "{\"dir\": \"/tmp/.cache/triton\", \"at_ready\": ${JIT_READY:-null}, \"at_end\": $(jit_n)}" > "$OUT/jit_cache.json"
# provenance.py reads the launcher's lines (config, features, memory plan) from server.log: snapshot it first (the
# final log is written by cleanup; until 2026-12-10 these fields were empty in every docker run)
docker logs "$NAME" > "$OUT/server.log" 2>&1 || true
"$PY" "$ROOT/scripts/provenance.py" --out "$OUT" --image "$IMAGE" --client "$CLIENT" --model-dir "$MODEL_DIR" \
  --mode docker --config-override "${HERMES_CONFIG:-}"

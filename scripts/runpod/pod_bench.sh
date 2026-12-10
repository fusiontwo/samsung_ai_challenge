#!/usr/bin/env bash
# scripts/run_bench.sh for a RunPod pod (no docker inside a pod): the pod runs the same base image as
# docker/hermes/Dockerfile (vllm/vllm-openai:v0.34.0, same digest) with src/ pip-installed the same way, so the server
# is started as a process (python3 -m hermes.server.launch) instead of a container. No cap-drop / read-only isolation:
# performance and accuracy only. Results must be labelled with the pod GPU (see gpu_mem.json / provenance).
# Usage: scripts/runpod/pod_bench.sh CONFIG(under configs/) OUT_DIR [client]   (clients as in run_bench.sh)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
CFG="$1"; OUT="$2"; CLIENT="${3:-official}"
MODEL_DIR="${MODEL_DIR:-/root/models/Qwen3.5-9B}"
PY="$ROOT/.venv/bin/python"; PORT_HOST="${PORT_HOST:-18000}"
mkdir -p "$OUT"
# A release image laid over this filesystem (image_overlay_apply.sh) makes this a run of neither the source nor the
# image: refuse (lib_campaign.sh removes the overlay when it is sourced; image runs go through pod_image_bench.sh).
if [[ -f /opt/hermes/OVERLAY_IMAGE_ID ]]; then
  echo "POD BENCH FAIL an image overlay is applied ($(cat /opt/hermes/OVERLAY_IMAGE_ID | cut -c1-19)): run scripts/runpod/image_overlay_apply.sh --remove and reinstall the source" | tee -a "$OUT/warnings.txt" >&2
  exit 5
fi
base_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
export MODEL_PATH="$MODEL_DIR" SERVED_MODEL_NAME=submission PORT="$PORT_HOST" HERMES_CONFIG="$ROOT/configs/$CFG"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
# SERVER_PREFIX: optional profiler wrapper (e.g. nsys profile ... ), word-split on purpose
# shellcheck disable=SC2086
setsid ${SERVER_PREFIX:-} python3 -m hermes.server.launch --config "$HERMES_CONFIG" > "$OUT/server.log" 2>&1 &
SRV=$!
echo "$SRV" > "$OUT/server_pid"
cleanup() {
  curl -s "http://127.0.0.1:${PORT_HOST}/metrics" > "$OUT/metrics.prom" 2>/dev/null \
    || echo "WARN metrics scrape failed (server already down?)" >> "$OUT/warnings.txt"
  # process teardown: failures here only mean the process is already gone
  [[ -n "${SAMPLER_PID:-}" ]] && kill -TERM "$SAMPLER_PID" 2>/dev/null && wait "$SAMPLER_PID" 2>/dev/null || true
  kill -TERM -- "-$SRV" 2>/dev/null || true
  for _ in $(seq 1 60); do kill -0 "$SRV" 2>/dev/null || break; sleep 1; done
  kill -KILL -- "-$SRV" 2>/dev/null || true
  for _ in $(seq 1 60); do [[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 2000 ]] && break; sleep 2; done
}
trap cleanup EXIT
"$PY" "$ROOT/benchmarks/evaluation/nvml_sampler.py" --out "$OUT" --baseline-used-mib "$base_used" --device 0 \
  > "$OUT/nvml.log" 2>&1 &
SAMPLER_PID=$!
t0=$(date +%s)
"$PY" "$ROOT/benchmarks/evaluation/wait_ready.py" "http://127.0.0.1:${PORT_HOST}" --timeout "${STARTUP_TIMEOUT:-1800}" \
  > "$OUT/ready.json" &
WR=$!
while kill -0 "$WR" 2>/dev/null; do
  kill -0 "$SRV" 2>/dev/null || { kill "$WR" 2>/dev/null; echo '{"ready": false, "reason": "server exited"}' > "$OUT/ready.json"; exit 3; }
  sleep 3
done
wait "$WR" || exit 3
echo "startup_s=$(( $(date +%s) - t0 ))" >> "$OUT/ready.json"
case "$CLIENT" in
  official)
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
    # torch profiler window around one loadgen run (config sets profiler_config); trace copied into $OUT/prof
    curl -sf -X POST "http://127.0.0.1:${PORT_HOST}/start_profile" > /dev/null || { echo "start_profile failed"; exit 5; }
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/stress/loadgen.py" --base-url "http://127.0.0.1:${PORT_HOST}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" ${CLIENT#profile:} 2>&1 | tee "$OUT/client.log"
    curl -sf -X POST "http://127.0.0.1:${PORT_HOST}/stop_profile" > /dev/null || { echo "stop_profile failed"; exit 5; }
    sleep 20; mkdir -p "$OUT/prof"; mv /root/hermes/results/a100pod/prof_trace/* "$OUT/prof/" || exit 5 ;;
  nsyswin:*)
    # Nsight Systems window inside a loadgen run: nsyswin:<start_s>:<dur_s>:<loadgen args>. The CUDA profiler range
    # (config profiler_config.profiler cuda; SERVER_PREFIX = nsys --capture-range=cudaProfilerApi) opens <start_s>
    # after the run starts and closes <dur_s> later: real mixed / decode-only steps under load. Profiled run: its
    # QPS / latencies are not results (summary kept as summary_profiled.json).
    W="${CLIENT#nsyswin:}"; WS="${W%%:*}"; W="${W#*:}"; WD="${W%%:*}"; LARGS="${W#*:}"
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/stress/loadgen.py" --base-url "http://127.0.0.1:${PORT_HOST}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" $LARGS > "$OUT/client.log" 2>&1 &
    LG=$!
    sleep "$WS"; curl -sf -X POST "http://127.0.0.1:${PORT_HOST}/start_profile" > /dev/null || echo "start_profile failed" >> "$OUT/warnings.txt"
    echo "window_start_epoch=$(date +%s.%N)" > "$OUT/nsys_window.txt"
    sleep "$WD"; curl -sf -X POST "http://127.0.0.1:${PORT_HOST}/stop_profile" > /dev/null || echo "stop_profile failed" >> "$OUT/warnings.txt"
    echo "window_end_epoch=$(date +%s.%N)" >> "$OUT/nsys_window.txt"
    wait "$LG"; sleep 45
    [[ -f "$OUT/summary.json" ]] && mv "$OUT/summary.json" "$OUT/summary_profiled.json"
    echo '{"overall": {"note": "nsys window inside a loadgen run (profiled: not a result)"}}' > "$OUT/summary.json" ;;
  streamprobe:*)
    "$PY" "$ROOT/benchmarks/official/stream_probe.py" --base-url "http://127.0.0.1:${PORT_HOST}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" --ids "${CLIENT#streamprobe:}" 2>&1 | tee "$OUT/client.log"
    [[ -s "$OUT/stream_probe.json" ]] && echo '{"overall": {"note": "stream probe"}}' > "$OUT/summary.json" ;;
  micro|micro:*)
    # controlled microbenchmarks (benchmarks/micro/decode_scaling.py): cases after "micro:" (default set if none)
    MARGS=""; [[ "$CLIENT" == micro:* ]] && MARGS="--cases ${CLIENT#micro:}"
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/micro/decode_scaling.py" --base "http://127.0.0.1:${PORT_HOST}" --out "$OUT/micro.json" \
      --server-log "$OUT/server.log" $MARGS 2>&1 | tee "$OUT/client.log"
    [[ -s "$OUT/micro.json" ]] && echo '{"overall": {"note": "micro"}}' > "$OUT/summary.json" ;;
  nsysmicro:*)
    # CUDA profiler range (config: profiler_config.profiler cuda) around a micro run; SERVER_PREFIX = nsys profile
    # --capture-range=cudaProfilerApi; the report is written when the range ends
    curl -sf -X POST "http://127.0.0.1:${PORT_HOST}/start_profile" > /dev/null || { echo "start_profile failed"; exit 5; }
    "$PY" "$ROOT/benchmarks/micro/decode_scaling.py" --base "http://127.0.0.1:${PORT_HOST}" --out "$OUT/micro.json" \
      --server-log "$OUT/server.log" --cases "${CLIENT#nsysmicro:}" 2>&1 | tee "$OUT/client.log"
    curl -sf -X POST "http://127.0.0.1:${PORT_HOST}/stop_profile" > /dev/null || echo "stop_profile failed" >> "$OUT/warnings.txt"
    sleep 45
    [[ -s "$OUT/micro.json" ]] && echo '{"overall": {"note": "nsys micro"}}' > "$OUT/summary.json" ;;
  *) echo "unknown client $CLIENT"; exit 2 ;;
esac
"$PY" "$ROOT/scripts/provenance.py" --out "$OUT" --client "$CLIENT" --model-dir "$MODEL_DIR" \
  || { echo "ERROR provenance.json not written" >> "$OUT/warnings.txt"; exit 4; }
# config fidelity (stdlib only): a requested feature that is not active = not a measurement of this config. The run
# stays on disk; lib_ledger.sh `run` files it as MISMATCH instead of OK.
fc_rc=0; python3 "$ROOT/benchmarks/evaluation/feature_check.py" "$OUT" || fc_rc=$?
if [[ $fc_rc -eq 1 ]]; then echo "FEATURE MISMATCH (features_active.json)" >> "$OUT/warnings.txt"; fi
python3 - "$OUT" "$CFG" <<'PY'
import json, subprocess, sys
o = sys.argv[1]
info = {"host": "runpod", "config": sys.argv[2], "base_image": "vllm/vllm-openai:v0.34.0@sha256:cf5b2fdd...",
        "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip(),
        "note": "process mode (no container isolation); A100-80GB is a proxy for the evaluator's A100 40GB PCIe"}
json.dump(info, open(o + "/pod.json", "w"), indent=1)
PY

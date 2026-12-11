#!/usr/bin/env bash
# pod_bench.sh for the RELEASE ARTIFACT: start the server on a pod exactly as a container of the image would, then
# run the same clients and leave the same output files (lib_ledger.sh, feature_check.py, slo_eval.py, gates.py work
# unchanged on OUT_DIR).
#
# Why: pod_bench.sh starts a pip source install with a repo config and the campaign shell's environment (tracing
# variables included). The shipped combination (image files + image ENV + image ENTRYPOINT + the config inside the
# image + all features + CUDA graphs on an A100) had never been executed before v1.3.0 failed (defect D8).
#
# Usage: scripts/runpod/pod_image_bench.sh [options] DIR OUT_DIR [client]
#   DIR      bundle of scripts/release/image_manifest.py, already applied with image_overlay_apply.sh
#   client   official (default) | single[:args] | stress:<loadgen args> | streamprobe:<ids> | micro[:cases]
#            | timeline:<loadgen args> (requires a profiler config, diagnostics only)
#            | none (start + readiness + feature check only: the start-up / fidelity probe)
# Options:
#   --warm          keep the JIT caches of the previous start (default: cold = fresh-container cache state)
#   --uid N         run the server under uid N (setpriv; HOME as docker would set it: passwd home or /)
#   --config PATH   ARM, not the release configuration: HERMES_CONFIG=PATH (absolute, on the pod) instead of the
#                   image's baked-in config; everything else unchanged; provenance mode "image-overlay-arm"
#   --trace         add ONLY HERMES_STEP_TRACE=2 and HERMES_SCHED_PROF=1 (diagnostics for critical_path.py /
#                   slo_forensics.py); never for a release-deciding run
#   --nsys PATH     wrap a timeline run in Nsight Systems; capture is bounded by vLLM's CUDA profiler endpoints
#   --stream-clock  install the same passive timestamp hooks in either image (streamprobe diagnostics only)
#   --stream-gpu-clock  also place CUDA events around small forward and sampling steps
# Environment (of this script, not of the server): MODEL_DIR (default /root/models/Qwen3.5-9B).
#
# The server gets, from `env -i`: the image ENV (manifest.json) + what docker adds (HOME, HOSTNAME) + the evaluator's
# MODEL_PATH=/model SERVED_MODEL_NAME=submission PORT=8000. Nothing of the calling shell (no RUNPOD_*, no HERMES_*
# tracing, no tokens); cwd = image WorkingDir; argv = image Entrypoint + Cmd; stdin = /dev/null.
# Exit: 0 run complete (feature mismatch is reported in warnings.txt like pod_bench.sh), 2 usage, 3 not ready within
# 900 s or server died, 4 provenance, 6 the server wrote into /model, 1 any other refusal.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
STARTUP_LIMIT_S=900   # the evaluator waits 15 minutes for readiness

usage() { sed -n '10,21p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
WARM=0; TRACE=0; STREAM_CLOCK=0; STREAM_GPU_CLOCK=0; SRV_UID=0; CONFIG=""; NSYS=""; POS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --warm) WARM=1 ;;
    --trace) TRACE=1 ;;
    --stream-clock) STREAM_CLOCK=1 ;;
    --stream-gpu-clock) STREAM_CLOCK=1; STREAM_GPU_CLOCK=1 ;;
    --uid) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; SRV_UID="$2"; shift ;;
    --config) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; CONFIG="$2"; shift ;;
    --nsys) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; NSYS="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "IMAGE BENCH FAIL unknown option $1" >&2; usage >&2; exit 2 ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[[ ${#POS[@]} -ge 2 && ${#POS[@]} -le 3 ]] || { usage >&2; exit 2; }
DIR="${POS[0]}"; OUT="${POS[1]}"; CLIENT="${POS[2]:-official}"
[[ -f "$DIR/manifest.json" ]] || { echo "IMAGE BENCH FAIL no bundle at '$DIR'" >&2; exit 2; }
[[ "$SRV_UID" =~ ^[0-9]+$ ]] || { echo "IMAGE BENCH FAIL --uid needs a number" >&2; exit 2; }
if [[ -n "$CONFIG" ]]; then
  [[ "$CONFIG" == /* && -f "$CONFIG" ]] || { echo "IMAGE BENCH FAIL --config needs an absolute path of an existing file: $CONFIG" >&2; exit 2; }
fi
case "$CLIENT" in
  official|single|single:*|stress:*|streamprobe:*|micro|micro:*|none) ;;
  timeline:*) [[ -n "$CONFIG" && $TRACE -eq 1 ]] || { usage >&2; exit 2; } ;;
  *) echo "IMAGE BENCH FAIL unknown client $CLIENT" >&2; exit 2 ;;
esac
if [[ $STREAM_CLOCK -eq 1 && "$CLIENT" != streamprobe:* ]]; then
  echo "IMAGE BENCH FAIL --stream-clock requires a diagnostic streamprobe client" >&2
  exit 2
fi
if [[ -n "$NSYS" && ( "$CLIENT" != timeline:* || "$NSYS" != /* || ! -x "$NSYS" ) ]]; then
  echo "IMAGE BENCH FAIL --nsys requires a timeline client and an absolute executable path" >&2
  exit 2
fi
DIR="$(cd "$DIR" && pwd)"
latest_reference_start="$(dirname "$OUT")/latest_reference_start_epoch"
if [[ "$(basename "$OUT")" == release-ref && -r "$latest_reference_start" ]]; then
  read -r last_start < "$latest_reference_start"
  if [[ ! "$last_start" =~ ^[0-9]+$ ]] || (( $(date +%s) > last_start )); then
    echo "IMAGE BENCH FAIL full cold reference cannot finish within the reserved GPU window" >&2
    exit 7
  fi
fi
mkdir -p "$OUT" || exit 2
OUT="$(cd "$OUT" && pwd)"
MODEL_DIR="${MODEL_DIR:-/root/models/Qwen3.5-9B}"
PY="$ROOT/.venv/bin/python"
LIB="$ROOT/scripts/release/image_overlay.py"
# Helper python: stdlib only, no site-packages. The pod's system python imports a CUDA package from a .pth file at
# every start; a helper that did that during a run would show up in the NVML memory peak.
ovl() { python3 -I -S "$LIB" "$@"; }
fail() { echo "IMAGE BENCH FAIL $1" | tee -a "$OUT/warnings.txt" >&2; exit "${2:-1}"; }

[[ "$(id -u)" -eq 0 ]] || fail "must run as root (pod shell); the server uid is chosen with --uid"
[[ -x "$PY" ]] || fail "$PY missing (clients, sampler and readiness probe run from the repo venv)"
[[ -f "$MODEL_DIR/config.json" ]] || fail "model directory $MODEL_DIR has no config.json (set MODEL_DIR)"
# A second server would share the GPU with this run: every number of it would be void.
if pgrep -f '[h]ermes\.server\.launch|[v]llm serve' > /dev/null 2>&1; then fail "another server process is running"; fi
PORT=8000
if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then fail "port $PORT (the evaluator's) is already in use"; fi

# 1. the files: the live filesystem must be this bundle's image right now (read-only check of every file)
VERIFY_LINE="$(ovl verify "$DIR" 2> "$OUT/overlay_verify.err")" || { cat "$OUT/overlay_verify.err" >&2; fail "overlay not applied or modified since: run scripts/runpod/image_overlay_apply.sh $DIR"; }
echo "$VERIFY_LINE"

# 2. the environment and the command, from the image config only
ENV_ARGS=(--out "$OUT" --uid "$SRV_UID" --hostname "$(hostname)")
[[ -n "$CONFIG" ]] && ENV_ARGS+=(--config "$CONFIG")
[[ $TRACE -eq 1 ]] && ENV_ARGS+=(--trace)
WORKDIR="$(ovl env "$DIR" "${ENV_ARGS[@]}")" || fail "could not build the image environment (see the message above)"
mapfile -d '' ENVV < "$OUT/image_env.0"
mapfile -d '' CMDV < "$OUT/image_cmd.0"
rm -f "$OUT/image_env.0" "$OUT/image_cmd.0"
[[ ${#ENVV[@]} -gt 0 && ${#CMDV[@]} -gt 0 ]] || fail "empty image environment or command"
if [[ $STREAM_CLOCK -eq 1 ]]; then
  ENVV+=("HERMES_STREAM_CLOCK=1" "PYTHONPATH=$ROOT/benchmarks/diagnostics/stream_clock")
fi
if [[ $STREAM_GPU_CLOCK -eq 1 ]]; then ENVV+=("HERMES_STREAM_GPU_CLOCK=1"); fi
SRV_HOME="$(printf '%s\n' "${ENVV[@]}" | sed -n 's/^HOME=//p' | head -1)"
if [[ -n "$CONFIG" ]]; then echo "ARM: config override $CONFIG (not the release configuration)"; fi
[[ $TRACE -eq 1 ]] && echo "TRACE: HERMES_STEP_TRACE=2 HERMES_SCHED_PROF=1 added (diagnostic run)"
if [[ -n "$NSYS" ]]; then
  CMDV=("$NSYS" profile -t cuda,nvtx,osrt --sample=none --cpuctxsw=none --cuda-graph-trace=node
        --capture-range=cudaProfilerApi --capture-range-end=stop -f true -o "$OUT/serving" "${CMDV[@]}")
fi

# 3. /model as the evaluator provides it: read-only bind mount when the pod allows mounts, else a symlink with the
#    write bits cleared for the duration of the run
MODEL_REAL="$(readlink -f "$MODEL_DIR")"
MODEL_MOUNTED=0; MODEL_LINKED=0; MODEL_LOCKED=0; MODEL_RO=""
if [[ -L /model ]]; then
  rm -f /model   # a link of an earlier run (possibly to another directory)
fi
if [[ -d /model && "$(readlink -f /model)" != "$MODEL_REAL" ]]; then
  if [[ -z "$(ls -A /model 2>/dev/null)" ]]; then rmdir /model; else fail "/model exists and is not $MODEL_DIR"; fi
fi
if [[ ! -e /model ]]; then
  if mkdir /model 2>/dev/null && mount --bind "$MODEL_REAL" /model 2>/dev/null; then
    if mount -o remount,ro,bind /model 2>/dev/null; then
      MODEL_MOUNTED=1; MODEL_RO="read-only bind mount"
    else
      umount /model 2>/dev/null; rmdir /model 2>/dev/null
    fi
  else
    rmdir /model 2>/dev/null
  fi
  if [[ $MODEL_MOUNTED -eq 0 ]]; then
    ln -s "$MODEL_REAL" /model || fail "cannot create /model"
    MODEL_LINKED=1
  fi
fi
if [[ $MODEL_MOUNTED -eq 0 ]]; then
  ovl model-lock "$MODEL_REAL" "$OUT/model_modes.json" > /dev/null || fail "could not clear the write bits of $MODEL_REAL"
  MODEL_LOCKED=1
  if [[ "$SRV_UID" -eq 0 ]]; then MODEL_RO="not enforceable as root"
  else MODEL_RO="write bits cleared (enforced for uid $SRV_UID)"; fi
fi
echo "model_ro: $MODEL_RO"
ovl model-snapshot "$MODEL_REAL" > "$OUT/model_before.json" || fail "could not list $MODEL_REAL"

restore_model() {
  if [[ $MODEL_LOCKED -eq 1 ]]; then ovl model-unlock "$OUT/model_modes.json" > /dev/null && MODEL_LOCKED=0; fi
  if [[ $MODEL_MOUNTED -eq 1 ]]; then umount /model 2>/dev/null && rmdir /model 2>/dev/null; MODEL_MOUNTED=0; fi
  if [[ $MODEL_LINKED -eq 1 ]]; then rm -f /model; MODEL_LINKED=0; fi
}
SRV=""; SAMPLER_PID=""
cleanup() {
  if [[ -n "$SRV" ]]; then
    curl -s --max-time 20 "http://127.0.0.1:${PORT}/metrics" > "$OUT/metrics.prom" 2>/dev/null \
      || echo "WARN metrics scrape failed (server already down?)" >> "$OUT/warnings.txt"
  fi
  # process teardown: failures here only mean the process is already gone
  if [[ -n "$SAMPLER_PID" ]]; then kill -TERM "$SAMPLER_PID" 2>/dev/null && wait "$SAMPLER_PID" 2>/dev/null; fi
  if [[ -n "$SRV" ]]; then
    kill -TERM -- "-$SRV" 2>/dev/null
    for _ in $(seq 1 60); do kill -0 "$SRV" 2>/dev/null || break; sleep 1; done
    kill -KILL -- "-$SRV" 2>/dev/null
    for _ in $(seq 1 60); do [[ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)" -lt 2000 ]] && break; sleep 2; done
  fi
  restore_model
}
trap cleanup EXIT

# 4. the server uid must be able to read the model (on a pod it usually lives below /root, mode 0700)
RUNAS=(); RUNAS_DESC="root"
if [[ "$SRV_UID" -ne 0 ]]; then
  if command -v setpriv > /dev/null 2>&1; then
    RUNAS=("$(command -v setpriv)" --reuid "$SRV_UID" --regid "$SRV_UID" --clear-groups); RUNAS_DESC="setpriv"
  else
    # no setpriv in this root filesystem: same effect with the interpreter (su would need a passwd entry)
    RUNAS=(/usr/bin/python3 -I -S -c 'import os,sys; os.setgroups([]); os.setgid(int(sys.argv[1])); os.setuid(int(sys.argv[1])); os.execvp(sys.argv[2], sys.argv[2:])' "$SRV_UID"); RUNAS_DESC="python-setuid"
  fi
  "${RUNAS[@]}" test -r /model/config.json \
    || fail "uid $SRV_UID cannot read /model/config.json (model below a 0700 directory?): put the model where uid $SRV_UID can read it"
fi

# 5. cache state of a fresh container: the entrypoint points the caches at /tmp/.cache; the driver's PTX cache and
#    Triton's default cache live in HOME and survive an earlier source-install run on a pod
COLD_REMOVED=()
if [[ $WARM -eq 0 ]]; then
  for p in /tmp/.cache /tmp/torchinductor_root /tmp/.nv /tmp/.triton /tmp/.config \
           "${SRV_HOME%/}/.nv" "${SRV_HOME%/}/.triton" "${SRV_HOME%/}/.cache/vllm" "${SRV_HOME%/}/.cache/flashinfer" \
           "${SRV_HOME%/}/.cache/torch/kernels"; do
    if [[ -e "$p" ]]; then rm -rf "$p" && COLD_REMOVED+=("$p"); fi
  done
  echo "caches: cold (removed ${#COLD_REMOVED[@]}: ${COLD_REMOVED[*]:-none})"
else
  echo "caches: warm (kept)"
fi

# 6. start: image WorkingDir, image Entrypoint + Cmd, env -i with the image environment, stdin closed, own session
#    (the cleanup signals the whole process group, as `docker stop` ends the whole container)
base_used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0)
[[ -d "$WORKDIR" ]] || fail "image WorkingDir $WORKDIR does not exist on this filesystem"
t0=$(date +%s.%N)
( cd "$WORKDIR" && exec setsid env -i "${ENVV[@]}" ${RUNAS[@]+"${RUNAS[@]}"} "${CMDV[@]}" ) > "$OUT/server.log" 2>&1 < /dev/null &
SRV=$!
echo "$SRV" > "$OUT/server_pid"
"$PY" "$ROOT/benchmarks/evaluation/nvml_sampler.py" --out "$OUT" --baseline-used-mib "$base_used" --device 0 \
  > "$OUT/nvml.log" 2>&1 &
SAMPLER_PID=$!
"$PY" "$ROOT/benchmarks/evaluation/wait_ready.py" "http://127.0.0.1:${PORT}" --timeout "$STARTUP_LIMIT_S" \
  > "$OUT/ready.json" &
WR=$!
while kill -0 "$WR" 2>/dev/null; do
  if ! kill -0 "$SRV" 2>/dev/null; then
    kill "$WR" 2>/dev/null
    echo '{"ready": false, "reason": "server exited"}' > "$OUT/ready.json"
    echo "STARTUP FAIL server exited before readiness (tail of server.log):"; tail -5 "$OUT/server.log"
    exit 3
  fi
  sleep 3
done
if ! wait "$WR"; then echo "STARTUP FAIL not ready within ${STARTUP_LIMIT_S} s (evaluator limit): $(cat "$OUT/ready.json")"; exit 3; fi
startup_s=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN { printf "%d", b - a + 0.999 }')
echo "startup_s=$startup_s" >> "$OUT/ready.json"
echo "startup_s=$startup_s"
if [[ "$startup_s" -gt "$STARTUP_LIMIT_S" ]]; then echo "STARTUP FAIL startup_s=$startup_s > ${STARTUP_LIMIT_S} (evaluator limit)"; exit 3; fi

# JIT cache growth while serving (jit_cache.json, read by benchmarks/evaluation/feature_check.py; run_bench.sh writes
# the same file): entries of the server's Triton cache directory right after readiness and right after the client.
# vLLM's "JIT compilation during inference" warning also fires on a disk-cache load, so only the entry count tells
# whether a kernel was really compiled while serving. The directory is the one the image's entrypoint resolves:
# TRITON_CACHE_DIR of the image ENV, else /tmp/.cache/triton. null = the directory cannot be read.
JIT_DIR="$(printf '%s\n' "${ENVV[@]}" | sed -n 's/^TRITON_CACHE_DIR=//p' | head -1)"; JIT_DIR="${JIT_DIR:-/tmp/.cache/triton}"
jit_n() { if [[ -d "$JIT_DIR" && -r "$JIT_DIR" ]]; then ls -1A "$JIT_DIR" 2>/dev/null | wc -l; else echo null; fi; }
JIT_READY="$(jit_n)"

# 7. clients: as pod_bench.sh (same programs, same arguments, same output files)
case "$CLIENT" in
  official)
    "$PY" "$ROOT/third_party/official_challenge/2627/client/bench.py" --base-url "http://127.0.0.1:${PORT}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" 2>&1 | tee "$OUT/client.log" ;;
  single|single:*)
    SARGS=""; [[ "$CLIENT" == single:* ]] && SARGS="${CLIENT#single:}"
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/official/single_run.py" --base-url "http://127.0.0.1:${PORT}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" $SARGS 2>&1 | tee "$OUT/client.log" ;;
  stress:*)
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/stress/loadgen.py" --base-url "http://127.0.0.1:${PORT}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" ${CLIENT#stress:} 2>&1 | tee "$OUT/client.log" ;;
  timeline:*)
    # Profile from before the unchanged loadgen starts to after its final response.
    curl -fsS --max-time 45 -X POST "http://127.0.0.1:${PORT}/start_profile" || fail "start_profile failed"
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/stress/loadgen.py" --base-url "http://127.0.0.1:${PORT}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" ${CLIENT#timeline:} 2>&1 | tee "$OUT/client.log"
    status=$?
    curl -fsS --max-time 315 -X POST "http://127.0.0.1:${PORT}/stop_profile" || fail "stop_profile failed"
    [[ $status -eq 0 && -s "$OUT/summary.json" ]] || fail "timeline loadgen failed"
    mv "$OUT/summary.json" "$OUT/summary_profiled.json"
    echo '{"overall":{"note":"full T2 timeline, diagnostic only"}}' > "$OUT/summary.json"
    ;;
  streamprobe:*)
    "$PY" "$ROOT/benchmarks/official/stream_probe.py" --base-url "http://127.0.0.1:${PORT}" \
      --tokenizer "$MODEL_DIR" --out "$OUT" --ids "${CLIENT#streamprobe:}" 2>&1 | tee "$OUT/client.log"
    [[ -s "$OUT/stream_probe.json" ]] && echo '{"overall": {"note": "stream probe"}}' > "$OUT/summary.json" ;;
  micro|micro:*)
    MARGS=""; [[ "$CLIENT" == micro:* ]] && MARGS="--cases ${CLIENT#micro:}"
    # shellcheck disable=SC2086
    "$PY" "$ROOT/benchmarks/micro/decode_scaling.py" --base "http://127.0.0.1:${PORT}" --out "$OUT/micro.json" \
      --server-log "$OUT/server.log" $MARGS 2>&1 | tee "$OUT/client.log"
    [[ -s "$OUT/micro.json" ]] && echo '{"overall": {"note": "micro"}}' > "$OUT/summary.json" ;;
  none)
    echo '{"overall": {"note": "start-up probe of the release artifact (no client)"}}' > "$OUT/summary.json" ;;
esac
# right after the client, while the server is still up (the cleanup trap stops it at exit)
JIT_END="$(jit_n)"
printf '{"dir": "%s", "at_ready": %s, "at_end": %s}\n' "$JIT_DIR" "$JIT_READY" "$JIT_END" > "$OUT/jit_cache.json"

# 8. did the server write into /model? (a read-only mount would have refused it; a pod can only detect it)
ovl model-snapshot "$MODEL_REAL" > "$OUT/model_after.json" || fail "could not list $MODEL_REAL"
MODEL_UNCHANGED=true
if ! cmp -s "$OUT/model_before.json" "$OUT/model_after.json"; then MODEL_UNCHANGED=false; fi

# 9. provenance: the existing fields (scripts/provenance.py reads server.log), then the artifact's identity
"$PY" "$ROOT/scripts/provenance.py" --out "$OUT" --client "$CLIENT" --model-dir "$MODEL_DIR" > /dev/null \
  || { echo "ERROR provenance.json not written" >> "$OUT/warnings.txt"; exit 4; }
EXTRA="$(python3 -I -S -c 'import json, sys
a = sys.argv
print(json.dumps({"startup_s": int(a[1]), "model_ro": a[2], "model_dir_unchanged": a[3] == "true", "runas": a[4],
                  "port": int(a[5]), "cold_removed": [x for x in a[6].split("\n") if x], "model_path": "/model"}))' \
  "$startup_s" "$MODEL_RO" "$MODEL_UNCHANGED" "$RUNAS_DESC" "$PORT" "$(printf '%s\n' ${COLD_REMOVED[@]+"${COLD_REMOVED[@]}"})")" \
  || { echo "ERROR provenance extras" >> "$OUT/warnings.txt"; exit 4; }
PROV_ARGS=(--out "$OUT" --verify-line "$VERIFY_LINE" --uid "$SRV_UID" --extra "$EXTRA")
[[ -n "$CONFIG" ]] && PROV_ARGS+=(--config "$CONFIG")
[[ $TRACE -eq 1 || $STREAM_CLOCK -eq 1 ]] && PROV_ARGS+=(--trace)
[[ $WARM -eq 1 ]] && PROV_ARGS+=(--warm)
ovl provenance "$DIR" "${PROV_ARGS[@]}"; prc=$?
if [[ $prc -eq 5 ]]; then echo "CONFIG MISMATCH: server.log names another config than the one passed (provenance.json config_path_logged)" >> "$OUT/warnings.txt"
elif [[ $prc -ne 0 ]]; then echo "ERROR image provenance not written" >> "$OUT/warnings.txt"; exit 4; fi

# 10. config fidelity, exactly as pod_bench.sh: a requested feature that is not active = not a measurement of this
#     config. The run stays on disk; the ledger files it as MISMATCH instead of OK.
fc_rc=0; python3 -I -S "$ROOT/benchmarks/evaluation/feature_check.py" "$OUT" || fc_rc=$?
if [[ $fc_rc -eq 1 ]]; then echo "FEATURE MISMATCH (features_active.json)" >> "$OUT/warnings.txt"; fi
python3 -I -S - "$OUT" "$DIR" "${CONFIG:-}" <<'PY'
import json, subprocess, sys
o, d, cfg = sys.argv[1:4]
man = json.load(open(d + "/manifest.json"))
info = {"host": "runpod", "config": cfg or "image:" + dict(kv.partition("=")[::2] for kv in man["config"]["Env"]).get("HERMES_CONFIG", "?"),
        "base_image": man["base"]["ref"] + "@" + man["base"]["id"], "image": man["image"]["ref"], "image_id": man["image"]["id"],
        "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip(),
        "note": "image-overlay mode: the image's own layers on the pod's base filesystem, image ENV / ENTRYPOINT, "
                "process without container isolation (no cap-drop, no read-only mount, no cgroup limit, no PID 1); "
                "an A100 80GB is a proxy for the evaluator's A100 40GB PCIe"}
json.dump(info, open(o + "/pod.json", "w"), indent=1)
PY

if [[ "$MODEL_UNCHANGED" != true ]]; then
  echo "MODEL DIR CHANGED during the run (model_before.json / model_after.json)" | tee -a "$OUT/warnings.txt"
  exit 6
fi
MODE="image-overlay"; [[ -n "$CONFIG" ]] && MODE="image-overlay-arm"
echo "IMAGE BENCH DONE mode=$MODE image=$(echo "$VERIFY_LINE" | sed -n 's/.*image=\([^ ]*\).*/\1/p') client=$CLIENT startup_s=$startup_s jit_cache=${JIT_READY}->${JIT_END} features=$(sed -n 's/.*"verdict": *"\([^"]*\)".*/\1/p' "$OUT/features_active.json" 2>/dev/null | head -1)(rc=$fc_rc) out=$OUT"

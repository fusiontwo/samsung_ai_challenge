#!/usr/bin/env bash
# DEV ONLY (RTX 5080, functional): GDN-LIFETIME off (a) vs on (b), plugin source of this tree via PYTHONPATH, FLA path forced.
# image and config. Records vLLM's post-warm-up sizing line (KV blocks, transient peak, torch reserve growth), the
# container's GPU memory peak (NVML, per process) and the outputs of a long prompt (several context segments) and a
# short one. Not an A100 number: weights are offloaded (prefetch) and the engine runs eager.
set -uo pipefail
IMG=${1:?image}; OUT=${2:?out dir}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
MODEL_DIR="${MODEL_DIR:-$HOME/models/Qwen3.5-9B}"
mkdir -p "$OUT"
PORT=18012
python3 - "$OUT/long_prompt.json" <<'EOF'
import json, sys
words = ("the river carried silt past the old mill while engineers measured flow rates and argued about the "
         "dam; ").split()
text = " ".join(words[i % len(words)] + (str(i // 997) if i % 997 == 0 else "") for i in range(30000))
json.dump({"model": "submission", "prompt": text + "\nSummarize the passage in one sentence:", "max_tokens": 24,
           "temperature": 0}, open(sys.argv[1], "w"))
EOF
ARMS=(${ARMS:-a b})
for arm in "${ARMS[@]}"; do
  name="hermes-glmem-$arm-$$"
  docker run -d --name "$name" --gpus device=0 --cap-drop ALL --security-opt no-new-privileges --ipc=host \
    -p "127.0.0.1:$PORT:8000" -v "$MODEL_DIR:/model:ro" -v "$ROOT/configs:/opt/hermes/configs:ro" -v "$ROOT/src:/w/src:ro" -e PYTHONPATH=/w/src \
    -e MODEL_PATH=/model -e SERVED_MODEL_NAME=submission -e PORT=8000 \
    -e HERMES_CONFIG=/opt/hermes/configs/experiments/dev/dev_gl_$arm.yaml "$IMG" > "$OUT/$arm.cid"
  peak=0; t0=$(date +%s); ready=0
  while [ $(( $(date +%s) - t0 )) -lt 1200 ]; do
    pid_mem=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | cat \
      | while IFS=', ' read -r pid mem; do
        c=$(cat /proc/$pid/cgroup 2>/dev/null | grep -c "$(cat "$OUT/$arm.cid" | cut -c1-12)"); [ "$c" -gt 0 ] && echo "$mem"; done | sort -n | tail -1)
    [ -n "$pid_mem" ] && [ "$pid_mem" -gt "$peak" ] && peak=$pid_mem
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then ready=1; break; fi
    docker ps -q --filter "name=$name" | grep -q . || break
    sleep 2
  done
  echo "arm $arm ready=$ready startup_s=$(( $(date +%s) - t0 )) startup_peak_MiB=$peak" | tee -a "$OUT/summary.txt"
  if [ $ready = 1 ]; then
    for i in 1 2; do
      curl -s -m 600 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
        -d @"$OUT/long_prompt.json" > "$OUT/$arm.long$i.json" &
      cp=$!
      while kill -0 $cp 2>/dev/null; do
        m=$(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits | while IFS=', ' read -r pid mem; do
          c=$(cat /proc/$pid/cgroup 2>/dev/null | grep -c "$(cut -c1-12 "$OUT/$arm.cid")"); [ "$c" -gt 0 ] && echo "$mem"; done | sort -n | tail -1)
        [ -n "$m" ] && [ "$m" -gt "$peak" ] && peak=$m
        sleep 0.5
      done
    done
    curl -s -m 120 "http://127.0.0.1:$PORT/v1/completions" -H 'Content-Type: application/json' \
      -d '{"model":"submission","prompt":"The capital of France is","max_tokens":8,"temperature":0}' > "$OUT/$arm.short.json"
    echo "arm $arm serving_peak_MiB=$peak" | tee -a "$OUT/summary.txt"
  fi
  docker logs "$name" > "$OUT/$arm.server.log" 2>&1
  docker stop -t 20 "$name" >/dev/null 2>&1; docker rm "$name" >/dev/null 2>&1
  grep -E "Memory after warmup|Available KV cache memory|GPU KV cache size|transient SEG-FA2|gdn_lifetime|GDN prefill backend|kernel_warm:|peak acti" \
    "$OUT/$arm.server.log" | sed "s/^/$arm: /" | cut -c1-400 | tee -a "$OUT/summary.txt"
done
python3 - "$OUT" "${ARMS[0]}" "${ARMS[1]}" <<'EOF' | tee -a "$OUT/summary.txt"
import json, sys, pathlib
o = pathlib.Path(sys.argv[1])
def text(p):
    try:
        return [c["text"] for c in json.load(open(p))["choices"]]
    except Exception as e:
        return [f"ERR {e}"]
for k in ("long1", "long2", "short"):
    a, b = text(o / f"{sys.argv[2]}.{k}.json"), text(o / f"{sys.argv[3]}.{k}.json")
    print(k, "identical" if a == b else "DIFFERENT", repr(a[0][:80]), "|", repr(b[0][:80]))
EOF

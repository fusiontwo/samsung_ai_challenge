#!/usr/bin/env bash
# startup_probe.sh CONFIG LOG : start the server, wait until ready or dead, print memory lines, stop.
cd /root/hermes
export MODEL_PATH=/root/models/Qwen3.5-9B SERVED_MODEL_NAME=submission PORT=18000 HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
for e in "${@:3}"; do export "$e"; done
setsid python3 -m hermes.server.launch --config "configs/$1" > "$2" 2>&1 &
S=$!
st=dead
for i in $(seq 1 200); do
  kill -0 $S 2>/dev/null || break
  if curl -sf -m 2 http://127.0.0.1:18000/v1/models >/dev/null; then st=ready; break; fi
  sleep 3
done
echo "STATUS $st after $((i*3))s"
grep -E "memory plan|Model loading took|Available KV cache|Actual usage|Memory after warmup|seg_fa2|ValueError: To serve|GPU KV cache size|Maximum concurrency" "$2" | cut -c1-420
nvidia-smi --query-gpu=memory.used --format=csv,noheader
kill -TERM -- -$S 2>/dev/null; sleep 8; kill -KILL -- -$S 2>/dev/null; true

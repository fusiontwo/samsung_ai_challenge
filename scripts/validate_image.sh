#!/usr/bin/env bash
# Image hygiene + evaluator-like startup. Usage: scripts/validate_image.sh IMAGE [MODEL_DIR]
# Env: DEV_CONFIG=<path under configs/> runs that config (mounted read-only) instead of the image's production one,
#      needed on GPUs with <24GiB. Writes artifacts/validate/<image>-<ts>/report.json; exit 1 on any FAIL.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="$1"; MODEL_DIR="${2:-$HOME/models/Qwen3.5-9B}"
OUT="$ROOT/artifacts/validate/$(echo "$IMAGE" | tr '/:' '__')-$(date +%Y%m%d-%H%M%S)"; mkdir -p "$OUT"
declare -A R
pass() { R[$1]=PASS; echo "PASS $1 ${2:-}"; }
fail() { R[$1]=FAIL; echo "FAIL $1 ${2:-}"; }

# 1. history / layers: what we add on top of the base must be small and contain no weights or data
docker history --no-trunc --format '{{.Size}}\t{{.CreatedBy}}' "$IMAGE" > "$OUT/history.txt"
docker image inspect "$IMAGE" > "$OUT/inspect.json"
grep -qiE 'hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|github_pat_|password=|token=' "$OUT/history.txt" "$OUT/inspect.json" \
  && fail history_secrets || pass history_secrets

docker run --rm --network none --entrypoint bash "$IMAGE" -c '
  find / -xdev \( -path /proc -o -path /sys -o -path /dev \) -prune -o -type f \( -name "*.safetensors" -o -name "*.gguf" \
     -o -name "pytorch_model*.bin" -o -name "longbook*" -o -name "*.jsonl" -o -name ".netrc" -o -name ".git-credentials" \
     -o -path "*/huggingface/token" -o -name "requests.jsonl" \) -print 2>/dev/null
  echo "--- hermes files"; find /opt/hermes -type f | head -100
  echo "--- hf cache"; ls -la /root/.cache/huggingface 2>/dev/null | head' > "$OUT/fs_scan.txt" 2>&1
sed -n '1,/^--- hermes files/p' "$OUT/fs_scan.txt" | grep -v '^---' | grep -vE '/dist-packages/.*(tests?|testdata|examples?)/' \
  | grep -vxF -f "$ROOT/scripts/validate_allowlist.txt" > "$OUT/suspicious.txt"
if [[ -s "$OUT/suspicious.txt" ]]; then fail fs_no_model_data "$(wc -l < "$OUT/suspicious.txt") suspicious files (see suspicious.txt)"
else pass fs_no_model_data; fi
docker run --rm --network none --entrypoint python3 "$IMAGE" -c \
  "from importlib.metadata import entry_points as e; assert any(p.name=='hermes' for p in e(group='vllm.general_plugins'))" \
  && pass plugin_entry_point || fail plugin_entry_point
img_sum=$(docker run --rm --network none --entrypoint bash "$IMAGE" -c \
  'cd "$(python3 -c "import hermes,os;print(os.path.dirname(hermes.__file__))")" && find . -name "*.py" -not -path "*__pycache__*" | LC_ALL=C sort | xargs sha256sum' 2>/dev/null)
src_sum=$(cd "$ROOT/src/hermes" && find . -name "*.py" -not -path "*__pycache__*" | LC_ALL=C sort | xargs sha256sum)
[[ "$img_sum" == "$src_sum" ]] && pass plugin_matches_source || fail plugin_matches_source "installed hermes package differs from src/ (stale image?)"

# 1b. non-root uid without a passwd entry (Docker sets HOME=/): with the entrypoint's environment the modules the
#     server needs must import (image audit 2026-12-10: v1.3.0 failed here with PermissionError '/.cache'). CPU only.
docker run --rm --network none --cap-drop ALL --user 12345:12345 --entrypoint bash "$IMAGE" -c '
  set -e; . <(grep -v "^exec " /opt/hermes/entrypoint.sh)
  python3 -c "import flashinfer, vllm.models.qwen3_5.nvidia.model, hermes.engine.vllm_plugin; print(\"nonroot imports ok\")"' \
  > "$OUT/nonroot.txt" 2>&1
grep -q "nonroot imports ok" "$OUT/nonroot.txt" && pass nonroot_imports "HOME replaced when not writable" \
  || fail nonroot_imports "$(tail -1 "$OUT/nonroot.txt" | cut -c1-160)"

# 2. offline startup: no network at all, cap-drop ALL, read-only model, readiness probed from inside
NAME="hermes-validate-$$"
cfg=(); [[ -n "${DEV_CONFIG:-}" ]] && cfg=(-v "$ROOT/configs:/opt/hermes/configs-dev:ro" -e "HERMES_CONFIG=/opt/hermes/configs-dev/$DEV_CONFIG")
docker run -d --name "$NAME" --network none --gpus device="${GPU_DEVICE:-0}" --cap-drop ALL --security-opt no-new-privileges \
  --ipc=host -v "$MODEL_DIR:/model:ro" -e MODEL_PATH=/model -e SERVED_MODEL_NAME=submission -e PORT=8000 "${cfg[@]}" "$IMAGE" >/dev/null
t0=$(date +%s); ready=0
PROBE='
import json,sys,urllib.request
ids=[m["id"] for m in json.load(urllib.request.urlopen("http://127.0.0.1:8000/v1/models",timeout=5))["data"]]
assert ids==["submission"], ids
req=urllib.request.Request("http://127.0.0.1:8000/v1/completions",data=json.dumps({"model":"submission","prompt":"Hello","max_tokens":1,"temperature":0.0,"stream":True}).encode(),headers={"Content-Type":"application/json"})
body=urllib.request.urlopen(req,timeout=120).read().decode()
assert "data: [DONE]" in body and "\"text\"" in body, body[:300]
print("ok")'
while (( $(date +%s) - t0 < ${STARTUP_TIMEOUT:-1800} )); do
  [[ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null)" == true ]] || break
  if docker exec "$NAME" python3 -c "$PROBE" >/dev/null 2>&1; then ready=1; break; fi
  sleep 3
done
startup=$(( $(date +%s) - t0 ))
docker logs "$NAME" > "$OUT/server.log" 2>&1
(( ready )) && pass offline_startup "${startup}s (network none, cap-drop ALL, /model ro)" || fail offline_startup "after ${startup}s"
grep -qiE "Traceback|CUDA out of memory|OutOfMemoryError" "$OUT/server.log" && fail clean_startup_log || pass clean_startup_log
grep -q "\[hermes\] memory plan" "$OUT/server.log" && pass memory_plan_logged || fail memory_plan_logged
# restart: a second start of the same container must also become ready (no state left in the image)
if (( ready )); then
  docker restart -t 30 "$NAME" >/dev/null; t1=$(date +%s); ready2=0
  while (( $(date +%s) - t1 < ${STARTUP_TIMEOUT:-1800} )); do
    if docker exec "$NAME" python3 -c "$PROBE" >/dev/null 2>&1; then ready2=1; break; fi; sleep 3
  done
  (( ready2 )) && pass restart "$(( $(date +%s) - t1 ))s" || fail restart
fi
docker rm -f "$NAME" >/dev/null 2>&1

python3 - "$OUT" <<EOF
import json, sys
r = {$(for k in "${!R[@]}"; do printf '"%s": "%s", ' "$k" "${R[$k]}"; done)}
r["image"] = "$IMAGE"; r["image_id"] = "$(docker image inspect -f '{{.Id}}' "$IMAGE")"
json.dump(r, open(sys.argv[1] + "/report.json", "w"), indent=1)
print(json.dumps(r, indent=1))
EOF
for v in "${R[@]}"; do [[ "$v" == PASS ]] || exit 1; done

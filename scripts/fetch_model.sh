#!/usr/bin/env bash
# Download Qwen/Qwen3.5-9B at a pinned revision into $MODEL_DIR and verify sha256 of LFS files.
# Usage: scripts/fetch_model.sh [MODEL_DIR] ; env NET_IFACE=wlp9s0 binds curl to an interface.
set -euo pipefail
MODEL_DIR="${1:-$HOME/models/Qwen3.5-9B}"
REV="${QWEN_REV:-c202236235762e1c871ad0ccb60c8ee5ba337b9a}"
IFACE_ARGS=(); [[ -n "${NET_IFACE:-}" ]] && IFACE_ARGS=(--interface "$NET_IFACE")
mkdir -p "$MODEL_DIR"; cd "$MODEL_DIR"
echo "$REV" > REVISION
manifest_tmp=$(mktemp .manifest.XXXXXX)
trap 'rm -f -- "$manifest_tmp"' EXIT
curl "${IFACE_ARGS[@]}" --fail --silent --show-error --retry 4 --retry-delay 2 --max-time 20 \
  "https://huggingface.co/api/models/Qwen/Qwen3.5-9B/tree/$REV" | python3 -c '
import json,sys
for f in json.load(sys.stdin):
    print(f["path"], f["size"], (f.get("lfs") or {}).get("oid", "-"))' > "$manifest_tmp"
test -s "$manifest_tmp"
mv -- "$manifest_tmp" MANIFEST.txt

fetch() {
  local path="$1" size="$2" oid="$3"
  if [[ -f "$path" && "$(stat -c %s "$path")" == "$size" ]]; then echo "have $path"; else
    curl "${IFACE_ARGS[@]}" -sfL --retry 10 --retry-delay 5 -C - -o "$path" \
      "https://huggingface.co/Qwen/Qwen3.5-9B/resolve/$REV/$path"
    echo "got  $path"
  fi
  if [[ "$oid" != "-" ]]; then
    echo "$oid  $path" | sha256sum -c --quiet - || { echo "SHA MISMATCH $path"; return 1; }
  fi
}
# small files first, then the 4 shards in parallel
while read -r p s o; do [[ "$p" == *.safetensors ]] || fetch "$p" "$s" "$o"; done < MANIFEST.txt
pids=()
while read -r p s o; do fetch "$p" "$s" "$o" & pids+=($!); done < <(grep '\.safetensors ' MANIFEST.txt)
for pid in "${pids[@]}"; do wait "$pid"; done
python3 - <<'EOF'
import json, os
m = [l.split() for l in open("MANIFEST.txt")]
bad = [p for p, s, _ in m if not os.path.exists(p) or os.path.getsize(p) != int(s)]
if bad:
    raise SystemExit(f"MODEL INCOMPLETE: {bad}")
print("MODEL OK")
EOF

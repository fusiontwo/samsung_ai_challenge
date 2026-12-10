#!/usr/bin/env bash
# After a push that the user approved: is the tag in the registry the very image that was validated?
# READ-ONLY against the registry. This script never pushes, tags, logs in or pulls layers: the only registry
# commands are `docker buildx imagetools inspect` (or `docker manifest inspect` as a fallback), which fetch manifests.
#
# Usage: scripts/release/verify_pushed_identity.sh IMAGE_ID TAG [BUNDLE_DIR]
#        scripts/release/verify_pushed_identity.sh IMAGE_ID TAG BUNDLE_DIR --served DIR     (offline: saved documents)
#   IMAGE_ID    the local image id that was release-checked (sha256:...; = OCI index digest for our builds)
#   TAG         the tag that was pushed to $REPO (default ghcr.io/fusiontwo/fusiontwo1ssai)
#   BUNDLE_DIR  image_manifest.py bundle of the validated artifact (default artifacts/image_overlay/TAG)
#   --served    compare against documents saved earlier instead of asking the registry: DIR/index.json (raw index of
#               the tag), DIR/manifest.json (raw linux/amd64 manifest), optional DIR/image.json, DIR/digest.txt
# A private package needs the user's own registry login, done by the user beforehand (this script never logs in).
# Output: PASS / FAIL / SKIP per item, last line "IDENTITY PASS|FAIL ...". Exit 0 only when nothing failed.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
REPO="${REPO:-ghcr.io/fusiontwo/fusiontwo1ssai}"
usage() { sed -n '6,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
SERVED=""; POS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --served) [[ $# -ge 2 ]] || { usage >&2; exit 2; }; SERVED="$2"; shift ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "unknown option $1" >&2; usage >&2; exit 2 ;;
    *) POS+=("$1") ;;
  esac
  shift
done
[[ ${#POS[@]} -ge 2 && ${#POS[@]} -le 3 ]] || { usage >&2; exit 2; }
IMAGE_ID="${POS[0]}"; TAG="${POS[1]}"; BUNDLE="${POS[2]:-$ROOT/artifacts/image_overlay/$TAG}"
[[ "$IMAGE_ID" == sha256:* ]] || IMAGE_ID="sha256:$IMAGE_ID"
[[ -f "$BUNDLE/manifest.json" ]] || { echo "FAIL  no bundle of the validated artifact at $BUNDLE (scripts/release/image_manifest.py)"; echo "IDENTITY FAIL items=1 failed=1"; exit 1; }
REF="$REPO:$TAG"
WORK="$(mktemp -d)"; trap 'rm -rf "$WORK"' EXIT

# local facts (docker daemon only, no network). Absent image = the comparison of local values is skipped, not passed.
docker image inspect "$IMAGE_ID" > "$WORK/local.json" 2> /dev/null || rm -f "$WORK/local.json"

if [[ -z "$SERVED" ]]; then
  SERVED="$WORK/served"; mkdir -p "$SERVED"
  echo "# asking the registry (read-only): $REF"
  if docker buildx imagetools inspect --raw "$REF" > "$SERVED/index.json" 2> "$WORK/err.txt"; then
    # the digest the registry reports for the tag (first "Digest:" line of the human-readable form)
    docker buildx imagetools inspect "$REF" 2> /dev/null | sed -n 's/^Digest:[[:space:]]*//p' | head -1 > "$SERVED/digest.txt"
    AMD64="$(python3 -I -c 'import json,sys
d=json.load(open(sys.argv[1]))
print(next((m["digest"] for m in d.get("manifests", []) if (m.get("platform") or {}).get("os")=="linux" and (m.get("platform") or {}).get("architecture")=="amd64"), ""))' "$SERVED/index.json" 2> /dev/null)"
    if [[ -n "$AMD64" ]]; then
      docker buildx imagetools inspect --raw "$REPO@$AMD64" > "$SERVED/manifest.json" 2>> "$WORK/err.txt" || rm -f "$SERVED/manifest.json"
    fi
    docker buildx imagetools inspect "$REF" --format '{{json .Image}}' > "$SERVED/image.json" 2>> "$WORK/err.txt" || rm -f "$SERVED/image.json"
  elif docker manifest inspect "$REF" > "$SERVED/index.json" 2>> "$WORK/err.txt"; then
    # fallback without buildx: `docker manifest inspect` re-serialises the document, so its bytes do not hash to the
    # registry digest; the digests INSIDE it are still compared
    echo "# buildx not usable, fell back to docker manifest inspect (index bytes re-serialised: the index-digest item will FAIL; compare the listed digests)"
    AMD64="$(python3 -I -c 'import json,sys
d=json.load(open(sys.argv[1]))
print(next((m["digest"] for m in d.get("manifests", []) if (m.get("platform") or {}).get("os")=="linux" and (m.get("platform") or {}).get("architecture")=="amd64"), ""))' "$SERVED/index.json" 2> /dev/null)"
    [[ -n "$AMD64" ]] && { docker manifest inspect "$REPO@$AMD64" > "$SERVED/manifest.json" 2>> "$WORK/err.txt" || rm -f "$SERVED/manifest.json"; }
  else
    echo "FAIL  registry did not answer for $REF: $(tail -1 "$WORK/err.txt" | cut -c1-200)"
    echo "      (private package and not authenticated? log in to ghcr.io yourself in your own terminal; this script never does)"
    echo "IDENTITY FAIL items=1 failed=1 image=$IMAGE_ID tag=$TAG"
    exit 1
  fi
else
  echo "# offline: documents from $SERVED (the registry was not asked)"
fi

ARGS=(--image-id "$IMAGE_ID" --tag "$TAG" --bundle "$BUNDLE" --served "$SERVED")
[[ -f "$WORK/local.json" ]] && ARGS+=(--local-inspect "$WORK/local.json")
python3 -I "$ROOT/scripts/release/verify_pushed_identity.py" "${ARGS[@]}"

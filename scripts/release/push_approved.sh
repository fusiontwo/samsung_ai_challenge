#!/usr/bin/env bash
# push_approved.sh LOCAL_IMAGE TAG BUNDLE_DIR
# Official submission push. Run ONLY after the user explicitly approved this exact image and tag (AGENTS.md rule).
# Tags LOCAL_IMAGE as ghcr.io/fusiontwo/fusiontwo1ssai:TAG, pushes, then verifies the registry identity
# (verify_pushed_identity.sh). Logs to artifacts/submissions/TAG/push.log. Never logs in; the user's own GHCR login is used.
set -uo pipefail
[[ $# -eq 3 ]] || { sed -n 2,5p "$0"; exit 2; }
IMG="$1"; TAG="$2"; BUNDLE="$3"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
REPO=ghcr.io/fusiontwo/fusiontwo1ssai
LOG="artifacts/submissions/$TAG/push.log"; mkdir -p "$(dirname "$LOG")"
ID=$(docker image inspect -f '{{.Id}}' "$IMG") || { echo "no local image $IMG"; exit 1; }
REV=$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMG")
[[ -f "$BUNDLE/manifest.json" ]] && grep -q "$ID" "$BUNDLE/manifest.json" || { echo "bundle $BUNDLE does not name $ID"; exit 1; }
if timeout 40 docker buildx imagetools inspect "$REPO:$TAG" >/dev/null 2>&1; then echo "$REPO:$TAG already exists; refusing"; exit 1; fi
ts() { TZ=Asia/Seoul date '+%Y-%m-%d %H:%M:%S KST'; }
{
  echo "$(ts) push start: image $ID ($IMG, label $REV) -> $REPO:$TAG"
  docker tag "$IMG" "$REPO:$TAG" && docker push "$REPO:$TAG"; rc=$?
  echo "exit $rc"; echo "$(ts) push end"
  [[ $rc -eq 0 ]] || exit $rc
  scripts/release/verify_pushed_identity.sh "$ID" "$TAG" "$BUNDLE"; v=$?
  echo "$(ts) verify exit $v"
  exit $v
} 2>&1 | tee -a "$LOG"
exit "${PIPESTATUS[0]}"

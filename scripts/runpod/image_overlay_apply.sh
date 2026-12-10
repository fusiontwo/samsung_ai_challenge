#!/usr/bin/env bash
# Lay the release image's own layers over this root filesystem and prove the result (pod side; also runs inside any
# container of the base image).
#
# Why: a RunPod pod is a container of the image's BASE and cannot run docker. Until 2026-12-10 pod runs pip-installed
# the source instead, which is not the artifact we submit (EMB-SO silently inactive in 28 runs; defect D8 in
# docs/forensics/v130_official_failure/README.md). The image's own layers are ~3 MB: base + own layers = the image.
#
# Usage: scripts/runpod/image_overlay_apply.sh DIR [--allow-site-drift] [--quiet]
#   DIR = bundle written on the dev host by scripts/release/image_manifest.py (manifest.json, layers/, files.sha256)
#        scripts/runpod/image_overlay_apply.sh --remove [--quiet]
#   take the applied image away again (back to the base): REQUIRED before a source-install run (pod_bench.sh) on the
#   same pod, which would otherwise be served by the image's package and /opt/hermes/lib; prints OVERLAY REMOVED ...
#
# What it does, in this order (nothing is modified before the refusals):
#   1. refuses a bundle whose layer tars are not the image's (sha256 != diff_id) and a root filesystem that is not the
#      expected base: python version, the complete vLLM package, every .pth and dist-info RECORD of the base, the
#      listing of both python module directories (--allow-site-drift records extra/missing entries instead)
#   2. removes what a previously applied image put there and this image lacks (exact A -> B -> A switching); refuses
#      when the previous image changed a base file that this image does not provide (cannot be restored)
#   3. extracts the own layers in order with OCI whiteout / opaque-directory handling, modes, owners, mtimes
#   4. deletes everything inside the image-defined trees (/opt/hermes, the hermes package, its dist-info) that the
#      image does not have, and the leftovers of an earlier `pip install /root/hermes` (other dist-info, editable
#      hooks, the files their RECORD lists)
#   5. verifies EVERY entry of files.sha256 plus types, modes, owners, link targets, deletions; any mismatch = exit 1
#   6. writes /opt/hermes/OVERLAY_IMAGE_ID and prints one line: OVERLAY OK image=<id> files=<n>
# Idempotent: a second run rewrites the same files and ends with the same line.
# Exit: 0 ok, 1 refused / verification failed, 2 usage.
set -uo pipefail

usage() { sed -n '9,13p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }
DIR=""; ARGS=(); REMOVE=0
for a in "$@"; do
  case "$a" in
    --allow-site-drift|--quiet) ARGS+=("$a") ;;
    --remove) REMOVE=1 ;;
    -h|--help) usage; exit 0 ;;
    --*) echo "OVERLAY FAIL unknown option $a" >&2; usage >&2; exit 2 ;;
    *) [[ -z "$DIR" ]] || { echo "OVERLAY FAIL more than one DIR" >&2; exit 2; }; DIR="$a" ;;
  esac
done
if [[ $REMOVE -eq 0 ]]; then
  [[ -n "$DIR" && -f "$DIR/manifest.json" ]] || { echo "OVERLAY FAIL no bundle at '${DIR}' (manifest.json missing)" >&2; usage >&2; exit 2; }
  DIR="$(cd "$DIR" && pwd)"
fi

# Owners are part of the image (root:root) and the targets are below /usr and /opt: only root can reproduce them.
[[ "$(id -u)" -eq 0 ]] || { echo "OVERLAY FAIL must run as root (writes below /, preserves owners)" >&2; exit 2; }

# Replacing the package under a running server would leave a process that mixes two builds. The brackets keep
# pgrep from matching this script's own command line.
if [[ "${OVERLAY_FORCE:-0}" != "1" ]] && pgrep -f '[h]ermes\.server\.launch|[v]llm serve' > /dev/null 2>&1; then
  echo "OVERLAY FAIL a server process is running (hermes.server.launch / vllm serve): stop it first" >&2; exit 1
fi

# The library: the repo checkout when this script runs from one (newest code), else the copy inside the bundle.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIB=""
for cand in "$HERE/../release/image_overlay.py" "$HERE/image_overlay.py" ${DIR:+"$DIR/tools/image_overlay.py"}; do
  if [[ -f "$cand" ]]; then LIB="$cand"; break; fi
done
[[ -n "$LIB" ]] || { echo "OVERLAY FAIL image_overlay.py not found (repo scripts/release/ or DIR/tools/)" >&2; exit 2; }

# -I -S: stdlib only. The system python of the base imports a CUDA package from a .pth file at every start, and
# this run rewrites site-packages itself.
if [[ $REMOVE -eq 1 ]]; then
  QUIET=(); [[ " ${ARGS[*]-} " == *" --quiet "* ]] && QUIET=(--quiet)
  python3 -I -S "$LIB" remove ${QUIET[@]+"${QUIET[@]}"}
else
  python3 -I -S "$LIB" apply "$DIR" ${ARGS[@]+"${ARGS[@]}"}
fi

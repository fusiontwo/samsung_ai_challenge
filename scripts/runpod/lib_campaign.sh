# Shared setup for queued pod campaigns (sourced by scripts dropped into /root/queue, see pod_chain.sh): same OUT /
# LEDGER / references / helpers as pod_campaign19.sh, so every queued run lands in the session's ledger and is pulled
# by the watcher. Provides run / gate / _l (lib_ledger.sh), cpa, w03, k3stats, and installs the source on disk.
set -uo pipefail
cd /root/hermes
OUT=${C19_OUT:-results/a100pod/$(TZ=Asia/Seoul date +%Y%m%d)}
mkdir -p $OUT
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=2
source scripts/runpod/lib_ledger.sh
R0=results/a100pod/20261208
W3="stress:--books official --arrival burst --burst 60"
H10="stress:--books heldout:10 --seed 303 --arrival burst --burst 60"
cpa() { .venv/bin/python benchmarks/analysis/critical_path.py "$1" --out "$1/critical_path" > "$1/critical_path.txt" 2>&1
       .venv/bin/python benchmarks/evaluation/steptrace.py "$1" 2>&1 | tail -6 > "$1/steptrace.txt"
       _l analyse "$(basename "$1")" - - OK "$(sed -n '/^| [a-z]/p' "$1/critical_path/critical_path.md" | head -8 | awk -F'|' '{printf "%s %ss; ", $2, $4}' | cut -c1-400)"; }
k3stats() {   # run name
  grep -E "kvc:" $OUT/$1/server.log > $OUT/$1/kvc.txt 2>/dev/null
  _l analyse $1-kvc - - OK "compacted $(grep -c ' keeps ' $OUT/$1/kvc.txt) freed $(grep -c 'kvc: freed' $OUT/$1/kvc.txt) disabled $(grep -c DISABLED $OUT/$1/kvc.txt) preempted $(grep -c 'kvc: preempted' $OUT/$1/kvc.txt) | $(grep 'kvc: stats' $OUT/$1/kvc.txt | tail -1 | sed 's/.*kvc: stats //' | cut -c1-260)"
}
w03() {   # name config
  run $1 $OUT/$1 $2 "$W3"
  gate $OUT/$1 $R0/w03-ref w03cold $R0/ref-single-cold
  cpa $OUT/$1
  k3stats $1
}
# A release image laid over this filesystem (lib_image.sh) is taken off before the source install: a source run on
# top of it would keep the image's /opt/hermes/lib/*.so and be neither the image nor the source.
if [[ -f /opt/hermes/OVERLAY_IMAGE_ID ]]; then
  scripts/runpod/image_overlay_apply.sh --remove --quiet || echo "WARN overlay not removed before the source install"
fi
python3 -m pip install -q --no-deps --no-build-isolation --root-user-action=ignore /root/hermes 2>&1 | tail -1
_l note src - - OK "$(basename "$0"): $(tail -1 /root/hermes/.commit 2>/dev/null)"

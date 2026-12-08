#!/usr/bin/env bash
# Maximum Sustainable Valid Throughput search (research harness; official client untouched).
# Usage: LEDGER=... scripts/runpod/pod_msvt.sh CONFIG TAG DIR
#   workload: $SWEEP_WORKLOAD (loadgen args, default 12 held-out books). References (same workload, BF16/BF16,
#   uncapped, one request at a time): ref-warm (prefix cache on) and ref-cold (off), once per DIR.
#   Offered rates double from 0.2 to 6.4 rps (0.1 = official sample rate, arrival-bound, measured by the official client) (open-loop Poisson). A rate counts only if SUSTAINED
#   (benchmarks/evaluation/sustain.py: gates VALID under the cold reading, achieved >= 0.95 x offered, no backlog growth
#   of the sojourn time, stable sojourn); the search stops at the first rate that is not, then bisects once.
#   Result line: MSVT <tag> = highest offered rate that is VALID (cold), with its achieved QPS; NOT FOUND if none.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
CFG="$1"; TAG="$2"; DIR="$3"
W="${SWEEP_WORKLOAD:---books heldout:12 --seed 101 --order official}"
mkdir -p "$DIR"; B=$(basename "$DIR")
source scripts/runpod/lib_ledger.sh
run "$B/ref-warm" "$DIR/ref-warm" baseline/ref_bf16_uncapped.yaml "stress:$W --arrival closed --concurrency 1"
run "$B/ref-cold" "$DIR/ref-cold" baseline/ref_bf16_uncapped_cold.yaml "stress:$W --arrival closed --concurrency 1"
[[ -f "$DIR/ref-cold/summary.json" ]] || { _l msvt "$TAG" "$CFG" - ABORT "no cold reference"; exit 1; }
verdict() {   # -> "VALID|INVALID achieved SUSTAINED|..." using benchmarks/evaluation/sustain.py on the cold gates
  local out; out=$(python3 benchmarks/evaluation/sustain.py "$1" "$2" "$1/gates_cold.json")
  local st q; read -r st q _ <<< "$out"
  echo "$([[ $st == SUSTAINED ]] && echo VALID || echo INVALID) $q $st"
  _l sustain "$(basename "$1")" "$2" "$st" CHECKED "$out"
}
best_rate=""; best_q=""; prev=""; sat=""
for r in ${MSVT_RATES:-0.2 0.4 0.8 1.6 3.2 6.4}; do
  n="$TAG-r$r"
  run "$B/$n" "$DIR/$n" "$CFG" "stress:$W --arrival poisson --rate $r"
  gate "$DIR/$n" "$DIR/ref-cold" cold; gate "$DIR/$n" "$DIR/ref-warm" warm
  read -r v q s <<< "$(verdict "$DIR/$n" "$r")"
  _l msvt-step "$TAG" "$r" "$v" "$s" "achieved=$q"
  if [[ "$v" == VALID ]]; then best_rate=$r; best_q=$q; fi
  if [[ "$v" != VALID ]]; then sat=$r; break; fi
  prev=$r
done
if [[ -n "$sat" && -n "$prev" ]]; then
  m=$(python3 -c "print(round(($prev*$sat)**0.5, 3))"); n="$TAG-r$m"
  run "$B/$n" "$DIR/$n" "$CFG" "stress:$W --arrival poisson --rate $m"
  gate "$DIR/$n" "$DIR/ref-cold" cold; gate "$DIR/$n" "$DIR/ref-warm" warm
  read -r v q s <<< "$(verdict "$DIR/$n" "$m")"
  _l msvt-step "$TAG" "$m" "$v" "$s" "achieved=$q"
  if [[ "$v" == VALID ]] && python3 -c "import sys; sys.exit(not ($m > ${best_rate:-0}))"; then best_rate=$m; best_q=$q; fi
fi
_l msvt "$TAG" "$CFG" "${best_rate:-NONE}" "${best_q:-NOT_FOUND}" "saturation_at=${sat:-not reached by 6.4}"

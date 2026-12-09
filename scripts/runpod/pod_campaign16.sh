#!/usr/bin/env bash
# Bisection of the held-out flip (en_sum_next/1/0 A -> D, en_sum_next/50/2 D -> C) on books 1 and 50 only
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261209
export LEDGER=$OUT/ledger.tsv
source scripts/runpod/lib_ledger.sh
B="stress:--books heldout:10 --seed 303 --id-prefix /1/,/50/ --arrival burst --burst 60"
first() { .venv/bin/python - "$1" <<'PY'
import json,sys
r={json.loads(l)['id']:json.loads(l)['output'][:2] for l in open(sys.argv[1]+'/requests.jsonl')}
print(' '.join(f"{k}={v}" for k,v in sorted(r.items()) if 'sum/' not in k))
PY
}
for c in "archive/v1.2.1_submission.yaml|b2-v121" "experiments/a100/exp_v121_nodec.yaml|b2-v121nodec"; do
  cfg=${c%%|*}; n=${c#*|}
  run $n $OUT/$n $cfg "$B"
  _l analyse $n-first - - OK "$(first $OUT/$n) tail1=$(grep -c '1-token chunk' $OUT/$n/server.log)"
done
echo "$(date +%T) campaign16 done"

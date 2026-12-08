#!/usr/bin/env bash
# Pod window 2, part 2: why does v1.2.0 (I-14) report 2.46 GiB more non-torch memory than v1.0.5? startup probes
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261208; mkdir -p $OUT/probes
export LEDGER=$OUT/ledger.tsv
source scripts/runpod/lib_ledger.sh
# fresh-container startup: empty Triton / torch-inductor caches (w03-v120, first start on the pod: consumed 17.47 GiB,
# could not fit a 262K request; v120-official, second start: 15.26 GiB)
cold() { rm -rf /root/.triton /root/.cache/vllm /tmp/torchinductor_root 2>/dev/null; }
for c in "candidates/v120_i14.yaml|v120" "production/submission.yaml|prod"; do
  cfg=${c%%|*}; n=${c#*|}
  for k in cold warm; do
    [[ $k == cold ]] && cold
    r=$(scripts/runpod/startup_probe.sh $cfg $OUT/probes/${n}_$k.log 2>&1); echo "$r" > $OUT/probes/${n}_$k.txt
    _l probe $n-$k - - "$(echo "$r" | grep -o 'STATUS [a-z]*')" "$(echo "$r" | grep -o 'Actual usage is [0-9.]* GiB\|Available KV cache memory: [0-9.]* GiB' | tr '\n' ' ')"
  done
done
for n in noseg nochk noexp s16; do
  r=$(scripts/runpod/startup_probe.sh experiments/a100/probe_i14_$n.yaml $OUT/probes/i14_$n.log 2>&1)
  echo "$r" > $OUT/probes/i14_$n.txt
  _l probe i14-$n - - "$(echo "$r" | grep -o 'STATUS [a-z]*')" "$(echo "$r" | grep -o 'Actual usage is [0-9.]* GiB\|Available KV cache memory: [0-9.]* GiB' | tr '\n' ' ')"
done
echo "$(date +%T) campaign8 done"

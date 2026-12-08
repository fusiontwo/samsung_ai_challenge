#!/usr/bin/env bash
# Pod window 1, part 2 (2026-12-08): candidates from research tracks A/B + cold reference. Resumable.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT="${1:-results/a100pod/20261208}"; mkdir -p "$OUT"
run() { local name=$1 cfg=$2 client=$3
  if [[ -f "$OUT/$name/summary.json" ]]; then echo "skip $name"; return; fi
  echo "$(date +%T) == $name ($cfg, $client)"
  scripts/runpod/pod_bench.sh "$cfg" "$OUT/$name" "$client" > "$OUT/$name.log" 2>&1 || echo "FAILED $name"
  echo "$(date +%T) end $name"; }
gate() { local c=$1 ref=$2 tag=$3
  .venv/bin/python benchmarks/evaluation/gates.py "$OUT/$c" --ref "$OUT/$ref" --single "$OUT/$ref" \
    --out "$OUT/$c/gates_$tag.json" > /dev/null 2>&1
  python3 - "$OUT/$c/gates_$tag.json" "$c" "$tag" <<'PY'
import json, sys
d = json.load(open(sys.argv[1])); s = d.get("slo") or {}
print("GATE", sys.argv[2], sys.argv[3], d.get("verdict"), "checks", d.get("checks"), "viol", len(s.get("violations", [])))
PY
}
echo "$(date +%T) == GDN FlashInfer SM80 correctness"
PYTHONPATH=src timeout 900 python3 -m pytest -q -p no:warnings tests/correctness/test_gdn_fi_sm80.py tests/correctness/test_fp8util.py 2>&1 | tail -3
for c in production/submission.yaml candidates/v105_mem.yaml candidates/v105_gdn.yaml candidates/v105_all.yaml; do
  n=$(basename $c .yaml); echo "$(date +%T) == probe $n"; /root/startup_probe.sh "$c" "$OUT/probe_$n.log" | grep -E "STATUS|Actual usage|after warmup|KV cache size|GDN|allocator|ValueError" | cut -c1-330
done
run ref-single-cold baseline/ref_bf16_uncapped_cold.yaml single
for c in fix-official v102-official; do gate $c ref-single warm; gate $c ref-single-cold cold; done
run v105all-official candidates/v105_all.yaml official
gate v105all-official ref-single warm; gate v105all-official ref-single-cold cold
run sample-burst-v105all candidates/v105_all.yaml "stress:--books official --arrival burst --burst 60"
echo "$(date +%T) campaign2 done"

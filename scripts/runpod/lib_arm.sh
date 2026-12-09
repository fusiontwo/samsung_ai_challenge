# Shared by the queue scripts (source after lib_campaign.sh): one W03 arm with both gates and the bubble analyses.
arm() {    # run name, config
  w03 $1 $2
  gate $OUT/$1 $R0/w03-ref w03cold-pcie $OUT/ref-single-cold
  .venv/bin/python benchmarks/analysis/preempt_forensics.py $OUT/$1 --json $OUT/$1/preempt.json > $OUT/$1/preempt.txt 2>&1
  _l analyse $1-preempt - - OK "$(tail -1 $OUT/$1/preempt.txt | cut -c1-200)"
  _l analyse $1-slo - - OK "$(grep -E 'slo: kappa' $OUT/$1/server.log | tail -1 | grep -oE "'(sib_[a-z_]+|oc_[a-z_]+|sprint_steps|victim_[a-z_]+)': [0-9]+" | tr '\n' ' ' | cut -c1-300) | errors $(grep -cE '(sibling (step|reserve)|overcommit (pacing|credit)) error' $OUT/$1/server.log)"
  _l analyse $1-mem - - OK "$(.venv/bin/python -c "
import json; g=json.load(open('$OUT/$1/gpu_mem.json'))
print('peak', g['peak_device_used_GiB'], 'own (excl foreign)', g.get('peak_device_used_excl_foreign_GiB'), 'foreign', g.get('foreign_events'))" 2>&1 | cut -c1-200)"
}
reinstall() {   # the source may have been re-synced: install what is on disk, record it
  python3 -m pip install -q --no-deps --no-build-isolation --root-user-action=ignore /root/hermes 2>&1 | tail -1
  _l note $1-src - - OK "$(tail -1 /root/hermes/.commit 2>/dev/null) slo $(md5sum src/hermes/scheduler/slo_controller.py | cut -c1-12)"
}
gate_internal() {   # result dir, reference, single-run reference, tag: gates.py --internal (peak <= 23 GiB, mean >= 0.98, min >= 0.80, latency <= 8x)
  local c=$1 ref=$2 single=$3 tag=$4
  .venv/bin/python benchmarks/evaluation/gates.py "$c" --ref "$ref" --single "$single" --internal --out "$c/gates_$tag.json" > "$c/gates_$tag.log" 2>&1
  local v; v=$(.venv/bin/python -c "
import json; d=json.load(open('$c/gates_$tag.json'))
print(d['verdict'], 'failed=' + (','.join(k for k, x in d['checks'].items() if not x) or 'none'), 'qps', d['req_throughput'],
      'mean', d['mean_ratio'], 'min', d['min_ratio'], 'viol', len(d['slo']['violations']), 'ttft_x', d.get('worst_ttft_ratio'),
      'tpot_x', d.get('worst_tpot_ratio'), 'peak', d['peak_gpu_GiB'])" 2>&1 | tail -1)
  _l gate "$(basename "$c")" "$tag" "$(echo "$v" | cut -d' ' -f1)" GATED "$v"
}

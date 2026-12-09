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

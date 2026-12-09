# Block K-B (sourced by pod_block_k3.sh after the same-pod reference): incremental build-up on the bundle
# (exp_v122_next = Build 1), one change per arm, same pod, same workload (W03 = burst of the 60 official requests):
#   nooc      overcommit OFF                         (ablation B: no recomputation, less concurrency)
#   i18       + I-18 pacing without a running decode (Build 2: the 160K-token self-preemption)
#   i18-sib   + I-17 sibling reserve / sibling step  (Build 3: prefix-family admission)
#   ...-pin   + I-16 junction pin                     (Build 3b: the junction state page cannot be evicted)
#   ...-c4096 prefill chunk cap 4096                  (Build 4: step workspace -> KV pages, exact)
#   k3-...    + K3-I14 decode-time KV block selection (Build 7, NOT exact, compliance row 5a)
#   k3        K3-I14 alone on v1.2.2 (independent evaluation)
# the source may have been re-synced since the campaign started (scripts/runpod/pod_sync.sh): install what is on disk
python3 -m pip install -q --no-deps --no-build-isolation --root-user-action=ignore /root/hermes 2>&1 | tail -1
_l note k3-src - - OK "$(tail -1 /root/hermes/.commit 2>/dev/null) kv_compress $(md5sum src/hermes/engine/kv_compress.py | cut -c1-12) slo $(md5sum src/hermes/scheduler/slo_controller.py | cut -c1-12)"
k3stats() {   # run name
  grep -E "kvc:" $OUT/$1/server.log > $OUT/$1/kvc.txt 2>/dev/null
  _l analyse $1-kvc - - OK "compacted $(grep -c ' keeps ' $OUT/$1/kvc.txt) freed $(grep -c 'kvc: freed' $OUT/$1/kvc.txt) disabled $(grep -c DISABLED $OUT/$1/kvc.txt) preempted $(grep -c 'kvc: preempted' $OUT/$1/kvc.txt) | $(grep 'kvc: stats' $OUT/$1/kvc.txt | tail -1 | sed 's/.*kvc: stats //' | cut -c1-260)"
}
arm() {       # run name, config: W03 + both gates (SXM4 reference / same-pod reference) + bubble analyses
  w03 $1 $2
  gate $OUT/$1 $R0/w03-ref w03cold-pcie $OUT/ref-single-cold
  .venv/bin/python benchmarks/analysis/preempt_forensics.py $OUT/$1 --json $OUT/$1/preempt.json > $OUT/$1/preempt.txt 2>&1
  _l analyse $1-preempt - - OK "$(tail -1 $OUT/$1/preempt.txt | cut -c1-200)"
  _l analyse $1-slo - - OK "$(grep -E 'slo: kappa' $OUT/$1/server.log | tail -1 | grep -oE "'(sib_[a-z_]+|oc_[a-z_]+)': [0-9]+" | tr '\n' ' ' | cut -c1-300) | errors $(grep -cE '(sibling (step|reserve)|overcommit (pacing|credit)) error' $OUT/$1/server.log)"
}
arm w03-next-nooc-1 experiments/a100/exp_v122_next_nooc.yaml
arm w03-next-i18-1 experiments/a100/exp_v122_next_i18.yaml
arm w03-next-i18-sib-1 experiments/a100/exp_v122_next_i18_sib.yaml
arm w03-next-i18-sib-pin-1 experiments/a100/exp_v122_next_i18_sib_pin.yaml
arm w03-next-i18-sib-pin-c4096-1 experiments/a100/exp_v122_next_i18_sib_pin_c4096.yaml
arm w03-k3-next-i18-sib-1 experiments/a100/exp_v124_k3_next_i18_sib.yaml; k3stats w03-k3-next-i18-sib-1
arm w03-k3-next-i18-sib-pin-1 experiments/a100/exp_v124_k3_next_i18_sib_pin.yaml; k3stats w03-k3-next-i18-sib-pin-1
arm w03-k3-keep32-next-i18-sib-pin-1 experiments/a100/exp_v124_k3_keep32_next_i18_sib_pin.yaml; k3stats w03-k3-keep32-next-i18-sib-pin-1
arm w03-v124-k3-1 candidates/v124_k3.yaml;                                 k3stats w03-v124-k3-1

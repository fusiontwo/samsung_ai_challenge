#!/usr/bin/env bash
# Queue script (pod_chain.sh, after the arms): validation of the night's candidates, chosen from the ledger by the
# fixed rule of scripts/runpod/lib_pick.py (no hand picking):
#   exact candidate = best exact arm: valid against the same-pod reference (a memory failure counts only if it is
#                     our own memory), then robust own peak, then fewest SLO violations under both references, then QPS
#   K3 candidate    = best K3 arm by the same rule, validated only if it is valid and >= 5% faster than the fastest
#                     valid exact arm
# Per candidate: W03 repeat x2, the official sample (cold gate against both references, warm gate for the record) and
# the held-out burst (accuracy). Everything lands in the session's ledger; failed runs stay in it.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_arm.sh
reinstall q20
declare -A CFG=(
  [w03-v122-next-1]=experiments/a100/exp_v122_next.yaml
  [w03-next-nooc-1]=experiments/a100/exp_v122_next_nooc.yaml
  [w03-next-i18-1]=experiments/a100/exp_v122_next_i18.yaml
  [w03-next-i18-sib-1]=experiments/a100/exp_v122_next_i18_sib.yaml
  [w03-next-i18-sib-pin-1]=experiments/a100/exp_v122_next_i18_sib_pin.yaml
  [w03-next-i18-sib-pin-c4096-1]=experiments/a100/exp_v122_next_i18_sib_pin_c4096.yaml
  [w03-x1-1]=experiments/a100/exp_v130_exact.yaml
  [w03-x3-1]=experiments/a100/exp_v130_exact_bank.yaml
  [w03-x5-1]=$(cat $OUT/x5_config.txt 2>/dev/null || echo experiments/a100/exp_v130_rc.yaml)
  [w03-k3-next-i18-sib-1]=experiments/a100/exp_v124_k3_next_i18_sib.yaml
  [w03-k3-next-i18-sib-pin-1]=experiments/a100/exp_v124_k3_next_i18_sib_pin.yaml
  [w03-k3-keep32-next-i18-sib-pin-1]=experiments/a100/exp_v124_k3_keep32_next_i18_sib_pin.yaml
  [w03-v124-k3-1]=candidates/v124_k3.yaml
  [w03-k3-x3-1]=experiments/a100/exp_v131_k3_bank.yaml
  [w03-k3-x5-1]=experiments/a100/exp_v131_k3_rc_bank.yaml
)
EXACT="w03-v122-next-1 w03-next-nooc-1 w03-next-i18-1 w03-next-i18-sib-1 w03-next-i18-sib-pin-1 w03-next-i18-sib-pin-c4096-1 w03-x1-1 w03-x3-1 w03-x5-1"
K3ARMS="w03-k3-next-i18-sib-1 w03-k3-next-i18-sib-pin-1 w03-k3-keep32-next-i18-sib-pin-1 w03-v124-k3-1 w03-k3-x3-1 w03-k3-x5-1"
validate() {   # tag, config: two W03 repeats + official sample + held-out
  local t=$1 c=$2
  arm w03-$t-r2 $c
  run official-$t $OUT/official-$t $c official
  gate $OUT/official-$t $R0/ref-single-cold cold-official
  gate $OUT/official-$t $OUT/ref-single-cold cold-official-pcie
  gate $OUT/official-$t $R0/ref-single warm-official
  gate_internal $OUT/official-$t $R0/ref-single-cold $R0/ref-single-cold internal-official
  gate_internal $OUT/official-$t $OUT/ref-single-cold $OUT/ref-single-cold internal-official-pcie
  cpa $OUT/official-$t
  _l analyse official-$t-mem - - OK "$(.venv/bin/python -c "
import json; g=json.load(open('$OUT/official-$t/gpu_mem.json'))
print('peak', g['peak_device_used_GiB'], 'own (excl foreign)', g.get('peak_device_used_excl_foreign_GiB'), 'foreign', g.get('foreign_events'))" 2>&1 | cut -c1-200)"
  run h10-$t $OUT/h10-$t $c "$H10"
  gate $OUT/h10-$t $R0/h10-ref h10
  arm w03-$t-r3 $c
}
# K3 + banking at the release memory margin (1.7 GiB), measured before the picks so the fixed rule can choose it
arm w03-k3-x5-1 experiments/a100/exp_v131_k3_rc_bank.yaml; k3stats w03-k3-x5-1
read -r EX EXQ EXV <<<"$(.venv/bin/python scripts/runpod/lib_pick.py $OUT $EXACT 2>$OUT/q20_pick_exact.txt)"
read -r K3 K3Q K3V <<<"$(.venv/bin/python scripts/runpod/lib_pick.py $OUT $K3ARMS 2>$OUT/q20_pick_k3.txt)"
read -r FX FXQ FXV <<<"$(.venv/bin/python scripts/runpod/lib_pick.py --by-qps $OUT $EXACT 2>/dev/null)"   # fastest valid exact arm
_l note q20-pick - - OK "exact=$EX qps=$EXQ $EXV | fastest exact=$FX qps=$FXQ $FXV | k3=$K3 qps=$K3Q $K3V"
if [[ -n "$EX" && -n "${CFG[$EX]:-}" ]]; then
  validate exact ${CFG[$EX]}
fi
if [[ -n "$K3" && "$K3V" == VALID* ]] && .venv/bin/python -c "import sys; sys.exit(0 if float('$K3Q') >= 1.05 * float('$FXQ' or 0) else 1)"; then
  validate k3 ${CFG[$K3]}; k3stats w03-k3-r2; k3stats w03-k3-r3; k3stats official-k3; k3stats h10-k3
else
  _l note q20-k3 - - OK "K3 candidate not validated (verdict $K3V, qps $K3Q vs fastest exact $FXQ)"
fi

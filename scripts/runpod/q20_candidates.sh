#!/usr/bin/env bash
# Queue script (pod_chain.sh, after campaign 19 block K): validation of the night's candidates, chosen from the
# ledger by a fixed rule (no hand picking):
#   exact candidate = the exact arm (bundle +- I-18 / I-17 / pin, overcommit off) that is VALID against the same-pod
#                     reference with the highest QPS; if none is VALID, the one with the fewest SLO violations.
#   K3 candidate    = the K3 arm, only if it is VALID (same-pod reference) and >= 5% faster than the exact candidate.
# Per candidate: W03 repeat x2, the official sample (cold gate against both references, warm gate for the record) and
# the held-out burst (accuracy). Everything lands in the session's ledger; failed runs stay in it.
source /root/hermes/scripts/runpod/lib_campaign.sh
declare -A CFG=(
  [w03-v122-next-1]=experiments/a100/exp_v122_next.yaml
  [w03-next-nooc-1]=experiments/a100/exp_v122_next_nooc.yaml
  [w03-next-i18-1]=experiments/a100/exp_v122_next_i18.yaml
  [w03-next-i18-sib-1]=experiments/a100/exp_v122_next_i18_sib.yaml
  [w03-next-i18-sib-pin-1]=experiments/a100/exp_v122_next_i18_sib_pin.yaml
  [w03-next-i18-sib-pin-c4096-1]=experiments/a100/exp_v122_next_i18_sib_pin_c4096.yaml
  [w03-k3-next-i18-sib-1]=experiments/a100/exp_v124_k3_next_i18_sib.yaml
  [w03-k3-next-i18-sib-pin-1]=experiments/a100/exp_v124_k3_next_i18_sib_pin.yaml
  [w03-k3-keep32-next-i18-sib-pin-1]=experiments/a100/exp_v124_k3_keep32_next_i18_sib_pin.yaml
  [w03-v124-k3-1]=candidates/v124_k3.yaml
)
pick() {   # tag, names... -> "name qps verdict" of the best arm (VALID first, then fewest violations, then QPS)
  local tag=$1; shift
  python3 - "$LEDGER" "$tag" "$@" <<'PY'
import re, sys
ledger, tag, names = sys.argv[1], sys.argv[2], sys.argv[3:]
best = None
for line in open(ledger):
    f = line.rstrip("\n").split("\t")
    if len(f) < 7 or f[1] != "gate" or f[2] not in names or f[3] != tag or f[5] != "GATED":
        continue
    m = re.search(r"qps ([0-9.]+) .* viol (\d+)", f[6])
    if not m:
        continue
    key = (f[4] == "VALID", -int(m.group(2)), float(m.group(1)))
    if best is None or key > best[0]:
        best = (key, f[2], m.group(1), f[4])
print(*best[1:] if best else ("", "0", "NONE"))
PY
}
arm() {    # run name, config
  w03 $1 $2
  gate $OUT/$1 $R0/w03-ref w03cold-pcie $OUT/ref-single-cold
  .venv/bin/python benchmarks/analysis/preempt_forensics.py $OUT/$1 --json $OUT/$1/preempt.json > $OUT/$1/preempt.txt 2>&1
  _l analyse $1-preempt - - OK "$(tail -1 $OUT/$1/preempt.txt | cut -c1-200)"
  _l analyse $1-slo - - OK "$(grep -E 'slo: kappa' $OUT/$1/server.log | tail -1 | grep -oE "'(sib_[a-z_]+|oc_[a-z_]+)': [0-9]+" | tr '\n' ' ' | cut -c1-300) | errors $(grep -cE '(sibling (step|reserve)|overcommit (pacing|credit)) error' $OUT/$1/server.log)"
}
validate() {   # tag, config: official sample + held-out + two W03 repeats
  local t=$1 c=$2
  arm w03-$t-r2 $c
  run official-$t $OUT/official-$t $c official
  gate $OUT/official-$t $R0/ref-single-cold cold-official
  gate $OUT/official-$t $OUT/ref-single-cold cold-official-pcie
  gate $OUT/official-$t $R0/ref-single warm-official
  cpa $OUT/official-$t
  run h10-$t $OUT/h10-$t $c "$H10"
  gate $OUT/h10-$t $R0/h10-ref h10
  arm w03-$t-r3 $c
}
read -r EX EXQ EXV <<<"$(pick w03cold-pcie w03-v122-next-1 w03-next-nooc-1 w03-next-i18-1 w03-next-i18-sib-1 w03-next-i18-sib-pin-1 w03-next-i18-sib-pin-c4096-1)"
read -r K3 K3Q K3V <<<"$(pick w03cold-pcie w03-k3-next-i18-sib-1 w03-k3-next-i18-sib-pin-1 w03-k3-keep32-next-i18-sib-pin-1 w03-v124-k3-1)"
_l note q20-pick - - OK "exact=$EX qps=$EXQ $EXV | k3=$K3 qps=$K3Q $K3V"
if [[ -n "$EX" ]]; then
  validate exact ${CFG[$EX]}
fi
if [[ -n "$K3" && "$K3V" == VALID ]] && python3 -c "import sys; sys.exit(0 if float('$K3Q') >= 1.05 * float('$EXQ' or 0) else 1)"; then
  validate k3 ${CFG[$K3]}; k3stats w03-k3-r2; k3stats w03-k3-r3; k3stats official-k3; k3stats h10-k3
else
  _l note q20-k3 - - OK "K3 candidate not validated (verdict $K3V, qps $K3Q vs exact $EXQ)"
fi

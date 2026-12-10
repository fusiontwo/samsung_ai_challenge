#!/usr/bin/env bash
# Queue script (pod_chain.sh), tier 1 of the SLO recovery session (user directive of 2026-12-10 after v1.3.0 failed
# the official evaluation on SLO: ~57% attainment, 0.0383 req/s). Release-deciding measurements first (a pod can
# vanish mid-queue). Everything is evaluated against four latency references measured on THIS pod:
#   R1 BF16 cold, R2 BF16 warm (sequential), R3 / R4 the candidate's own cold (derived) / warm single run.
#   0. fidelity probe of the candidate from a cold JIT cache: feature_check must say ALL_ACTIVE incl. the S7
#      parameters, otherwise STOP (nothing is measured on an install that does not run the config)
#   1. references for the official sample's requests: R2, R4 (v1.3.1), R4 of v1.3.0, then R1 (prefix cache off)
#   2. S01 official sample (official client, 0.1 req/s): v1.3.1 x2, v1.3.0 x1
#   3. references for the load generator's request set (official books, seed 777): BF16 sequential, v1.3.1 sequential
#   4. S03 sustained Poisson 0.2 and 0.4 req/s: v1.3.1 and v1.3.0
#   5. S02 W03 burst: v1.3.1 x2, v1.3.0 x1, arm e8 (overload stage) x1; Poisson 0.4 with e8
# ESTIMATE: ~2.9 h of queue + ~0.3 h pod setup = ~3.2 h on an A100 (~6.7 $ at 2.09 $/h). Tier 2 (low rate, ablation arms, held-out): q25_slo_arms.sh.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_arm.sh
source /root/hermes/scripts/runpod/lib_slo.sh
reinstall q24
NEW=candidates/release_v131.yaml
OLD=candidates/release_v130.yaml
BF=baseline/ref_bf16_uncapped.yaml
BFC=baseline/ref_bf16_uncapped_cold.yaml
SEQ="stress:--books official --arrival closed --concurrency 1"
cold() { rm -rf /root/.triton /root/.cache/vllm /tmp/torchinductor_root 2>/dev/null; }
mkdir -p $OUT/probes

# 0. fidelity probe
cold
r=$(scripts/runpod/startup_probe.sh $NEW $OUT/probes/q24_fidelity.log 2>&1); echo "$r" > $OUT/probes/q24_fidelity.txt
fc=$(python3 benchmarks/evaluation/feature_check.py $OUT/probes/q24_fidelity.log --strict --no-write 2>&1); fc_rc=$?
_l probe q24-fidelity $NEW - "$(echo "$r" | grep -o 'STATUS [a-z]* after [0-9]*s')" "$(echo "$fc" | tr '\n' ' ' | cut -c1-300)"
if [[ $fc_rc -ne 0 ]] || ! echo "$r" | grep -q 'STATUS ready'; then
  _l note q24 - - STOP "the install does not run the candidate config (or did not start): no measurement taken"
  exit 3
fi

# 1. references, official sample requests (same pod)
run ref-warm-pod      $OUT/ref-warm       $BF  single
run own-warm-v131     $OUT/own-warm-v131  $NEW single
run own-warm-v130     $OUT/own-warm-v130  $OLD single
REFS=("R2 BF16 warm=$OUT/ref-warm" "R1 BF16 cold (derived)=$OUT/ref-warm@cold"
      "R4 own warm=$OUT/own-warm-v131" "R3 own cold (derived)=$OUT/own-warm-v131@cold")
# the candidate's single run against the BF16 one: how much tighter would an own-reference be?
slo own-warm-v131 "single run (sequential)" $OUT/ref-warm "R2 BF16 warm=$OUT/ref-warm"
slo own-warm-v130 "single run (sequential)" $OUT/ref-warm "R2 BF16 warm=$OUT/ref-warm"

# 2. S01 official sample
for i in 1 2; do
  run official-v131-$i $OUT/official-v131-$i $NEW official
  slo official-v131-$i "S01 official sample 0.1 rps" $OUT/ref-warm "${REFS[@]}"
  cpa $OUT/official-v131-$i
done
run official-v130-1 $OUT/official-v130-1 $OLD official
slo official-v130-1 "S01 official sample 0.1 rps" $OUT/ref-warm "${REFS[@]}"
cpa $OUT/official-v130-1

# 1b. the true cold BF16 reference (prefix cache off; ~20 min), then S01 again against it
run ref-cold-pod $OUT/ref-cold $BFC single
REFS+=("R1 BF16 cold=$OUT/ref-cold")
for n in official-v131-1 official-v131-2 official-v130-1; do slo $n "S01 official sample 0.1 rps" $OUT/ref-warm "${REFS[@]}"; done

# 3. references for the load generator's request set (official books, seed 777; book-major sequential)
run seq-bf16 $OUT/seq-bf16 $BF  "$SEQ"
run seq-v131 $OUT/seq-v131 $NEW "$SEQ"
LREFS=("R2 BF16 warm=$OUT/seq-bf16" "R1 BF16 cold (derived)=$OUT/seq-bf16@cold"
       "R4 own warm=$OUT/seq-v131" "R3 own cold (derived)=$OUT/seq-v131@cold")

# 4. S03 sustained Poisson
for rate in 0.2 0.4; do
  for v in v131:$NEW v130:$OLD; do
    n=poisson$rate-${v%%:*}
    run $n $OUT/$n ${v#*:} "stress:--books official --arrival poisson --rate $rate"
    slo $n "S03 Poisson $rate rps" $OUT/seq-bf16 "${LREFS[@]}"
    cpa $OUT/$n
  done
done

# 5. S02 W03 burst (saturated): the candidate, v1.3.0, and the candidate with the overload stage (arm e8)
E8=experiments/a100/exp_v131_e8.yaml
for n in w03-v131-1:$NEW w03-v130-1:$OLD w03-e8-1:$E8 w03-v131-2:$NEW; do
  w03 ${n%%:*} ${n#*:}
  slo ${n%%:*} "S02 W03 burst" $OUT/seq-bf16 "${LREFS[@]}"
done
run poisson0.4-e8 $OUT/poisson0.4-e8 $E8 "stress:--books official --arrival poisson --rate 0.4"
slo poisson0.4-e8 "S03 Poisson 0.4 rps" $OUT/seq-bf16 "${LREFS[@]}"

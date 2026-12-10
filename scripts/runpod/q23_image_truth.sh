#!/usr/bin/env bash
# Queue script (pod_chain.sh), FIRST block of the next A100 session: measure the build the submitted image runs.
# The staged v1.3.0 config (configs/candidates/release_v130.yaml) with EVERY requested feature active has not been
# measured on an A100: on 2026-12-10 the pod's source install ran all 28 runs without EMB-SO
# (docs/research/bubble_1210/README.md 11.1). Release-deciding runs first (a pod can vanish mid-queue).
#   0. fidelity probe: one start of the release config from a cold cache; feature_check must say ALL_ACTIVE,
#      otherwise STOP: nothing is measured on an install that does not run the config
#   1. W03 burst x2 (gates: SXM4 reference of 12-08, same-pod reference when present, internal thresholds)
#   2. same-pod BF16 single-run reference (cold), then the gates of step 1 against it
#   3. official sample from a cold cache (official client pacing), gated as in q21
#   4. W03 with the engine main-thread timers (HERMES_SCHED_PROF=1: three timers per step, step lines get
#      sched / launch / wait): OBSERVATION of the launch and wait time per step, filed separately from step 1
#   5. held-out burst (accuracy)
# Every run passes through lib_ledger.sh `run`: a run with an inactive requested feature is filed as MISMATCH.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_arm.sh
reinstall q23
REL=candidates/release_v130.yaml
cold() { rm -rf /root/.triton /root/.cache/vllm /tmp/torchinductor_root 2>/dev/null; }
mkdir -p $OUT/probes

# 0. fidelity probe
cold
r=$(scripts/runpod/startup_probe.sh $REL $OUT/probes/q23_fidelity.log 2>&1); echo "$r" > $OUT/probes/q23_fidelity.txt
fc=$(python3 benchmarks/evaluation/feature_check.py $OUT/probes/q23_fidelity.log --strict --no-write 2>&1); fc_rc=$?
_l probe q23-fidelity $REL - "$(echo "$r" | grep -o 'STATUS [a-z]* after [0-9]*s')" "$(echo "$fc" | tr '\n' ' ' | cut -c1-300)"
if [[ $fc_rc -ne 0 ]] || ! echo "$r" | grep -q 'STATUS ready'; then
  _l note q23 - - STOP "the install does not run the release config (or did not start): no measurement taken"
  exit 3
fi

# 1. W03 x2 (arm = run + gate vs SXM4 reference + same-pod gate when the reference exists + preempt / slo / memory lines)
for i in 1 2; do
  arm w03-v130-full-$i $REL
  gate_internal $OUT/w03-v130-full-$i $R0/w03-ref $R0/ref-single-cold internal
done

# 2. same-pod reference, then the same-pod gates of step 1
run ref-single-cold-pod $OUT/ref-single-cold baseline/ref_bf16_uncapped_cold.yaml single
for i in 1 2; do
  gate $OUT/w03-v130-full-$i $R0/w03-ref w03cold-pod $OUT/ref-single-cold
  gate_internal $OUT/w03-v130-full-$i $R0/w03-ref $OUT/ref-single-cold internal-pod
done

# 3. official sample, cold cache
cold
t=v130-full-cold
run official-$t $OUT/official-$t $REL official
gate $OUT/official-$t $R0/ref-single-cold cold-official
gate $OUT/official-$t $OUT/ref-single-cold cold-official-pod
gate $OUT/official-$t $R0/ref-single warm-official
gate_internal $OUT/official-$t $R0/ref-single-cold $R0/ref-single-cold internal-official
cpa $OUT/official-$t

# 4. observation: main-thread timers on a W03 burst (not a gate number; compare its makespan with step 1 to see
#    the timers' own cost)
export HERMES_SCHED_PROF=1
w03 w03-v130-full-timers $REL
unset HERMES_SCHED_PROF
_l analyse w03-v130-full-timers-attr - - OK "$(grep -m1 '^Attribution' $OUT/w03-v130-full-timers/critical_path/critical_path.md | cut -c1-300)"

# 5. held-out burst (accuracy)
run h10-v130-full $OUT/h10-v130-full $REL "$H10"
gate $OUT/h10-v130-full $R0/h10-ref h10

#!/usr/bin/env bash
# Queue script (pod_chain.sh, after block K and the kernel block): the integrated exact candidate and one
# kernel-level observation run of the real engine.
#   x1  = bundle + I-18 + I-17 + I-16 pin + whole-answer sprint            (experiments/a100/exp_v130_exact.yaml)
#   x2  = x1 with memory margin 1.1 GiB (peak under the cap even with the host's 0.414 GiB foreign blip)
#   x3  = x1 + I-19 full-chunk banking (decode-only steps until the TPOT allowance covers a whole chunk)
#   x4  = x3 with memory margin 1.1 GiB
#   k3-x3 = K3-I14 (NOT exact) + the scheduling of x3 (experiments/a100/exp_v131_k3_bank.yaml)
#   x1-stepprof = x1 with HERMES_STEP_PROF: torch-profiler view of ~60 real steps (busy vs idle GPU time per step
#         class, top kernels). OBSERVATION ONLY: profiled steps are slower, the run is not gated.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_arm.sh
reinstall q19b
arm w03-x1-1 experiments/a100/exp_v130_exact.yaml
arm w03-x3-1 experiments/a100/exp_v130_exact_bank.yaml
arm w03-x4-1 experiments/a100/exp_v130_exact_bank_m11.yaml
arm w03-x2-1 experiments/a100/exp_v130_exact_m11.yaml
arm w03-k3-x3-1 experiments/a100/exp_v131_k3_bank.yaml; k3stats w03-k3-x3-1
( export HERMES_STEP_PROF=60 HERMES_STEP_PROF_EVERY=30
  run w03-x1-stepprof $OUT/w03-x1-stepprof experiments/a100/exp_v130_exact.yaml "$W3" )
grep -h "stepprof " $OUT/w03-x1-stepprof/server.log | sed 's/^.*stepprof //' > $OUT/w03-x1-stepprof/stepprof.jsonl 2>/dev/null
_l analyse w03-x1-stepprof - - OK "observation run (profiler on, not gated): $(grep -c '^{' $OUT/w03-x1-stepprof/stepprof.jsonl) steps profiled"

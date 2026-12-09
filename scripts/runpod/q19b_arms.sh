#!/usr/bin/env bash
# Queue script (pod_chain.sh, after block K and the kernel block): the integrated exact candidate and one
# kernel-level observation run of the real engine.
#   x1  = bundle + I-18 + I-17 + I-16 pin + whole-answer sprint            (experiments/a100/exp_v130_exact.yaml)
#   x3  = x1 + I-19 full-chunk banking (decode-only steps until the TPOT allowance covers a whole chunk)
#   x5  = the better of x1 / x3 with memory margin 1.7 GiB: own peak <= 23.0 GiB (internal gate) and under the cap
#         even with the host's 0.414 GiB foreign blip                (exp_v130_rc.yaml / exp_v130_rc_bank.yaml)
#   k3-x3 = K3-I14 (NOT exact) + the scheduling of x3 (experiments/a100/exp_v131_k3_bank.yaml)
#   x1-stepprof = x1 with HERMES_STEP_PROF: torch-profiler view of ~60 real steps (busy vs idle GPU time per step
#         class, top kernels). OBSERVATION ONLY: profiled steps are slower, the run is not gated.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_arm.sh
reinstall q19b
arm w03-x1-1 experiments/a100/exp_v130_exact.yaml
arm w03-x3-1 experiments/a100/exp_v130_exact_bank.yaml
# x5 = release candidate: the better of x1 / x3 (rule of lib_pick.py --by-qps) with memory margin 1.7 GiB
read -r B BQ BV <<<"$(.venv/bin/python scripts/runpod/lib_pick.py --by-qps $OUT w03-x1-1 w03-x3-1 2>/dev/null)"
if [[ "$B" == w03-x3-1 ]]; then X5=experiments/a100/exp_v130_rc_bank.yaml; else X5=experiments/a100/exp_v130_rc.yaml; fi
echo "$X5" > $OUT/x5_config.txt
_l note q19b-x5 - - OK "base=$B qps=$BQ $BV -> $X5"
arm w03-x5-1 $X5
arm w03-k3-x3-1 experiments/a100/exp_v131_k3_bank.yaml; k3stats w03-k3-x3-1
( export HERMES_STEP_PROF=60 HERMES_STEP_PROF_EVERY=30
  run w03-x1-stepprof $OUT/w03-x1-stepprof experiments/a100/exp_v130_exact.yaml "$W3" )
grep -h "stepprof " $OUT/w03-x1-stepprof/server.log | sed 's/^.*stepprof //' > $OUT/w03-x1-stepprof/stepprof.jsonl 2>/dev/null
_l analyse w03-x1-stepprof - - OK "observation run (profiler on, not gated): $(grep -c '^{' $OUT/w03-x1-stepprof/stepprof.jsonl) steps profiled"

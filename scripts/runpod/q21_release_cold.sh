#!/usr/bin/env bash
# Queue script (pod_chain.sh, after q20): release-safety checks of the STAGED RELEASE CONFIG FILE itself
# (configs/candidates/release_v130.yaml) as a fresh container would see it, then research repeats of the K3 arm.
#   1. fresh-container start: empty Triton / vLLM / inductor caches -> JIT prewarm + real start must come up and fit
#      a 262,144-token request (the failure mode of every image before v1.2.1)
#   2. the official sample from that fresh state (official client pacing), gated against both cold references, the
#      warm reference (for the record) and the internal thresholds
#   3. K3 + banking at the release margin (NOT exact, research): one W03 repeat and the held-out burst (accuracy)
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_arm.sh
reinstall q21
REL=candidates/release_v130.yaml
cold() { rm -rf /root/.triton /root/.cache/vllm /tmp/torchinductor_root 2>/dev/null; }
mkdir -p $OUT/probes
cold
r=$(scripts/runpod/startup_probe.sh $REL $OUT/probes/v130_cold.log 2>&1); echo "$r" > $OUT/probes/v130_cold.txt
_l probe v130-cold - - "$(echo "$r" | grep -o 'STATUS [a-z]* after [0-9]*s')" "$(echo "$r" | grep -o 'Actual usage is [0-9.]* GiB\|Available KV cache memory: [0-9.]* GiB\|GPU KV cache size: [0-9,]* tokens\|jit prewarm: done in [0-9]* s (rc [a-z0-9-]*)' | tr '\n' ' ' | cut -c1-300)"
cold
t=v130-cold
run official-$t $OUT/official-$t $REL official
gate $OUT/official-$t $R0/ref-single-cold cold-official
gate $OUT/official-$t $OUT/ref-single-cold cold-official-pcie
gate $OUT/official-$t $R0/ref-single warm-official
gate_internal $OUT/official-$t $R0/ref-single-cold $R0/ref-single-cold internal-official
gate_internal $OUT/official-$t $OUT/ref-single-cold $OUT/ref-single-cold internal-official-pcie
cpa $OUT/official-$t
_l analyse official-$t-mem - - OK "$(.venv/bin/python -c "
import json; g=json.load(open('$OUT/official-$t/gpu_mem.json'))
print('peak', g['peak_device_used_GiB'], 'own (excl foreign)', g.get('peak_device_used_excl_foreign_GiB'), 'foreign', g.get('foreign_events'))" 2>&1 | cut -c1-200)"
_l analyse official-$t-jit - - OK "$(grep -o 'jit prewarm: [a-z ,0-9().]*' $OUT/official-$t/server.log | head -3 | tr '\n' ';' | cut -c1-240)"
# research: K3 at the release margin (NOT exact; not a submission candidate)
K3C=experiments/a100/exp_v131_k3_rc_bank.yaml
arm w03-k3-x5-r2 $K3C; k3stats w03-k3-x5-r2
run h10-k3-x5 $OUT/h10-k3-x5 $K3C "$H10"
gate $OUT/h10-k3-x5 $R0/h10-ref h10
k3stats h10-k3-x5

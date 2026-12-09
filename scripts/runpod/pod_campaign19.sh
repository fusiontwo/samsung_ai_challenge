#!/usr/bin/env bash
# Next A100 window (campaign 19, supersedes 18; ordered by value so a lost pod still leaves the decisive runs):
#   0 manifest   1 W03 pin (I-16) #1   2 W03 pin + EASY backfill #1   3 W03 v1.2.2 with step trace v2 (baseline #3,
#   blocked-step reasons)   4-5 pin #2, pin+EASY #2   6 hardware ceilings   7 micro P01-P05, P08   8 official sample
#   with the better arm   9 pin #3, pin+EASY #3   10 Nsight Systems over a micro run (if nsys installs)
# Causal A/B for the sibling stall (profiling/reports/bottleneck_root_causes.md RCR-6): v1.2.2 x3 (2 on record +
# step 3), pin x3, pin+EASY x3, all with step trace v2; failures stay in the record.
# Every step leaves a LEDGER line; the local watcher pulls results after every line (window 5 lost a pod mid-run).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=${C19_OUT:-results/a100pod/$(TZ=Asia/Seoul date +%Y%m%d)}
mkdir -p $OUT
export LEDGER=$OUT/ledger.tsv
export HERMES_MEM_TRACE_S=0.5
export HERMES_STEP_TRACE=2
source scripts/runpod/lib_ledger.sh
R0=results/a100pod/20261208
W3="stress:--books official --arrival burst --burst 60"
cpa() { .venv/bin/python benchmarks/analysis/critical_path.py "$1" --out "$1/critical_path" > "$1/critical_path.txt" 2>&1
       .venv/bin/python benchmarks/evaluation/steptrace.py "$1" 2>&1 | tail -6 > "$1/steptrace.txt"
       _l analyse "$(basename "$1")" - - OK "$(sed -n '/^| [a-z]/p' "$1/critical_path/critical_path.md" | head -8 | awk -F'|' '{printf "%s %ss; ", $2, $4}' | cut -c1-400)"; }
python3 -m pip install -q --no-deps --no-build-isolation --root-user-action=ignore /root/hermes 2>&1 | tail -1
python3 -c "import hermes.engine.vllm_plugin as p; print('trace v2', hasattr(p, '_step_trace_ext'))"

w03() {   # name config
  run $1 $OUT/$1 $2 "$W3"
  gate $OUT/$1 $R0/w03-ref w03cold $R0/ref-single-cold
  cpa $OUT/$1
  grep -E "junction pin on|pin released|pin timeout|pins waiting|backfill|jit prewarm" $OUT/$1/server.log > $OUT/$1/pins.txt 2>/dev/null
  _l analyse $1-pins - - OK "pins $(grep -c 'pin released' $OUT/$1/pins.txt) short $(grep -c SHORT $OUT/$1/pins.txt) timeout $(grep -c 'pin timeout' $OUT/$1/pins.txt)"
}
# 0. manifest (software + hardware facts of this pod)
{ date -u; uname -a; head -3 /etc/os-release; nvidia-smi; nvidia-smi -q | grep -E "Product Name|Bus Id|Link|Max|Current|Power Limit|ECC|MIG|Clocks|Persistence" | head -60
  nvidia-smi topo -m; lscpu; nproc; cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max 2>/dev/null; free -g; numactl -H 2>/dev/null
  python3 -c "import torch, triton, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), 'triton', triton.__version__, 'vllm', vllm.__version__)"
  python3 -m pip list 2>/dev/null | grep -iE "flash|torch|triton|vllm|nvidia-cublas|nvidia-cuda|cutlass|xformers"
  git -C /root/hermes log -1 --format=%H 2>/dev/null; cat /root/hermes/.commit 2>/dev/null; } > $OUT/manifest_c19.txt 2>&1
_l manifest c19 - - OK "$(nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit --format=csv,noheader)"

# 1-2. the two fixes for the sibling stall, first repeat each
w03 w03-v122-pin-1 experiments/a100/exp_v122_pin.yaml
w03 w03-v122-pineasy-1 experiments/a100/exp_v122_pin_easy.yaml
# 3. v1.2.2 baseline #3 with the v2 step trace (blocked-step reasons)
w03 w03-v122-l1 production/submission.yaml
# 4-5. second repeats
w03 w03-v122-pin-2 experiments/a100/exp_v122_pin.yaml
w03 w03-v122-pineasy-2 experiments/a100/exp_v122_pin_easy.yaml

# 6. hardware ceilings
timeout 900 python3 benchmarks/micro/hw_ceiling.py --out $OUT/hw_ceiling.json > $OUT/hw_ceiling.txt 2>&1
_l bench hw-ceiling - - "$( [[ -s $OUT/hw_ceiling.json ]] && echo OK || echo FAIL)" "$(python3 -c "
import json; d=json.load(open('$OUT/hw_ceiling.json'))
print('hbm', d.get('hbm'), 'gemv M=1', d.get('gemv',{}).get('M=1 all decode GEMMs per forward'), 'M=4', d.get('gemv',{}).get('M=4 all decode GEMMs per forward'))" 2>&1 | cut -c1-300)"

# 7. controlled micro (P01 cold prefill, P02 warm, P03/P04 decode scaling, P05 shared prefix, P08 reload)
run micro-v122 $OUT/micro-v122 production/submission.yaml micro
_l analyse micro-v122 - - OK "$(python3 -c "
import json; d=json.load(open('$OUT/micro-v122/micro.json'))
print('; '.join('%s ttft %s dec %s' % (c['case'], (c['ttft_s'] or ['-'])[0], (c.get('engine') or {}).get('decode_step_ms_p50') if isinstance(c.get('engine'), dict) else '-') for c in d['cases']))" 2>&1 | cut -c1-700)"

# 8. official sample (validity on the evaluator's workload) with pin+EASY (pin alone if pin+EASY failed to start)
CFG8=experiments/a100/exp_v122_pin_easy.yaml
grep -q "run	w03-v122-pineasy-1	.*	FAIL" $LEDGER && CFG8=experiments/a100/exp_v122_pin.yaml
run official-c19 $OUT/official-c19 $CFG8 official
gate $OUT/official-c19 $R0/ref-single-cold cold-official

# 9. third repeats
w03 w03-v122-pin-3 experiments/a100/exp_v122_pin.yaml
w03 w03-v122-pineasy-3 experiments/a100/exp_v122_pin_easy.yaml

# 10. Nsight Systems over a micro run (Level 2), only if nsys can be installed in time
NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)
if [[ -z "$NSYS" ]]; then
  timeout 300 bash -c 'apt-get update -qq >/dev/null 2>&1; P=$(apt-cache search --names-only "^nsight-systems" | awk "{print \$1}" | sort -V | tail -1); echo "candidate: $P"; [ -n "$P" ] && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$P" >/dev/null 2>&1; echo "rc $?"' > $OUT/nsys_install.txt 2>&1
  NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)
fi
if [[ -n "$NSYS" ]]; then
  mkdir -p $OUT/nsys-v122
  export SERVER_PREFIX="$NSYS profile -t cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -f true -o /root/hermes/$OUT/nsys-v122/timeline"
  run nsys-v122 $OUT/nsys-v122 experiments/a100/prof_nsys_v122.yaml "nsysmicro:cold:131072x1,cold:32768x4"
  unset SERVER_PREFIX
  ls -la $OUT/nsys-v122/ > $OUT/nsys-v122/files.txt 2>&1
  if [[ -f $OUT/nsys-v122/timeline.nsys-rep ]]; then
    timeout 600 "$NSYS" stats -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum -f csv -o $OUT/nsys-v122/stats $OUT/nsys-v122/timeline.nsys-rep > $OUT/nsys-v122/stats.log 2>&1
    timeout 600 "$NSYS" export -t sqlite -o $OUT/nsys-v122/timeline.sqlite $OUT/nsys-v122/timeline.nsys-rep > $OUT/nsys-v122/export.log 2>&1
    _l analyse nsys-v122 - - OK "$(ls -s $OUT/nsys-v122 | tr '\n' ' ' | cut -c1-300)"
  else
    _l analyse nsys-v122 - - FAIL "no report: $(tail -3 $OUT/nsys-v122/server.log | tr '\n' ' ' | cut -c1-300)"
  fi
else
  _l bench nsys - - NOT_AVAILABLE "$(tail -2 $OUT/nsys_install.txt | tr '\n' ' ')"
fi
echo "$(date +%T) campaign19 done"

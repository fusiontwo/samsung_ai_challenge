#!/usr/bin/env bash
# Pod window 6 (2026-12-09 evening): full-stack profiling plan, Level 0-2, on v1.2.2 + the candidates of the
# bottlenecks found in the window-5 data (docs/research/hermes_next_r1.md, profiling/reports/baseline_profile.md):
#   0 environment manifest              1 hardware ceilings (HBM, PCIe, decode GEMV, prefill GEMM)
#   2 W03 v1.2.2 with step trace v2 (blocked-step reasons, request lifecycle: Level 1)
#   3 W03 junction pin x2 (validity: sibling stall)      4 controlled micro P01-P05, P08 (decode batch scaling)
#   5 W03 v1.2.3 candidate (pin + split-KV launch config)  6 Nsight Systems over a micro run (if nsys installs)
# Every step leaves a LEDGER line; the local watcher pulls results after every line (window 5 lost a pod mid-run).
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$ROOT"
OUT=results/a100pod/20261209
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

# 0. manifest (software + hardware facts of this pod)
{ date -u; uname -a; head -3 /etc/os-release; nvidia-smi; nvidia-smi -q | grep -E "Product Name|Bus Id|Link|Max|Current|Power Limit|ECC|MIG|Clocks|Persistence" | head -60
  nvidia-smi topo -m; lscpu; nproc; cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max 2>/dev/null; free -g; numactl -H 2>/dev/null
  python3 -c "import torch, triton, vllm; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cudnn', torch.backends.cudnn.version(), 'triton', triton.__version__, 'vllm', vllm.__version__)"
  python3 -m pip list 2>/dev/null | grep -iE "flash|torch|triton|vllm|nvidia-cublas|nvidia-cuda|cutlass|xformers"
  git -C /root/hermes log -1 --format=%H 2>/dev/null; cat /root/hermes/.commit 2>/dev/null; } > $OUT/manifest_w6.txt 2>&1
_l manifest w6 - - OK "$(nvidia-smi --query-gpu=name,driver_version,clocks.max.sm,clocks.max.mem,power.limit --format=csv,noheader)"

# 1. hardware ceilings
timeout 900 python3 benchmarks/micro/hw_ceiling.py --out $OUT/hw_ceiling.json > $OUT/hw_ceiling.txt 2>&1
_l bench hw-ceiling - - "$( [[ -s $OUT/hw_ceiling.json ]] && echo OK || echo FAIL)" "$(python3 -c "
import json; d=json.load(open('$OUT/hw_ceiling.json'))
print('hbm', d.get('hbm'), 'gemv M=1', d.get('gemv',{}).get('M=1 all decode GEMMs per forward'), 'M=4', d.get('gemv',{}).get('M=4 all decode GEMMs per forward'))" 2>&1 | cut -c1-300)"

# 2. W03 v1.2.2 with Level-1 trace (blocked-step reasons, request lifecycle)
run w03-v122-l1 $OUT/w03-v122-l1 production/submission.yaml "$W3"
gate $OUT/w03-v122-l1 $R0/w03-ref w03cold $R0/ref-single-cold
cpa $OUT/w03-v122-l1

# 3. junction pin x2
for k in 1 2; do
  run w03-v122-pin-$k $OUT/w03-v122-pin-$k experiments/a100/exp_v122_pin.yaml "$W3"
  gate $OUT/w03-v122-pin-$k $R0/w03-ref w03cold $R0/ref-single-cold
  cpa $OUT/w03-v122-pin-$k
  grep -E "junction pin on|pin released|pin timeout|jit prewarm" $OUT/w03-v122-pin-$k/server.log > $OUT/w03-v122-pin-$k/pins.txt
  _l analyse w03-v122-pin-$k-pins - - OK "pins $(grep -c 'pin released' $OUT/w03-v122-pin-$k/pins.txt) short $(grep -c SHORT $OUT/w03-v122-pin-$k/pins.txt) timeout $(grep -c 'pin timeout' $OUT/w03-v122-pin-$k/pins.txt)"
done

# 4. controlled micro (P01 cold prefill, P02 warm, P03/P04 decode scaling, P05 shared prefix, P08 reload)
run micro-v122 $OUT/micro-v122 production/submission.yaml micro
_l analyse micro-v122 - - OK "$(python3 -c "
import json; d=json.load(open('$OUT/micro-v122/micro.json'))
print('; '.join('%s ttft %s dec %s' % (c['case'], (c['ttft_s'] or ['-'])[0], (c.get('engine') or {}).get('decode_step_ms_p50') if isinstance(c.get('engine'), dict) else '-') for c in d['cases']))" 2>&1 | cut -c1-700)"

# 5. v1.2.3 candidate (pin + split-KV launch config)
run w03-v122-cand-1 $OUT/w03-v122-cand-1 experiments/a100/exp_v122_cand.yaml "$W3"
gate $OUT/w03-v122-cand-1 $R0/w03-ref w03cold $R0/ref-single-cold
cpa $OUT/w03-v122-cand-1

# 6. Nsight Systems over a micro run (Level 2), only if nsys can be installed in time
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
echo "$(date +%T) campaign18 done"

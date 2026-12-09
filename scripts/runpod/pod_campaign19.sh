#!/usr/bin/env bash
# Next A100 window (campaign 19, supersedes 18; ordered by value so a lost pod still leaves the decisive runs):
#   0 manifest   T SM80 kernel tests of the bundle   T2 CPU path (pod CPU)   R release gates of candidate v1.2.3 first: W03 v1.2.2 baseline #3 (same-pod control, step trace v2),
#   bundle W03, bundle official sample + held-out h10   1 W03 pin (I-16) #1   2 W03 pin + EASY backfill #1
#   4-5 pin #2, pin+EASY #2   6 official sample + held-out h10 with the better arm   7 pin #3, pin+EASY #3
#   7b FE-TOK official + W03   7c EMB-SO W03   8 hardware ceilings   9 micro P01-P05, P08   10 Nsight Systems: a 10 s
#   window inside a W03 run + a micro run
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

# T. SM80 checks of the bundle's kernels before any measurement (no server running yet; this CUDA context exits before
#    the first NVML-sampled run): GDN-BV8 bit identity on the A100 itself (stock BV 32 vs the live BV 8 branch) and
#    EMB-SO exactness / failure handling. A FAIL is recorded and blocks a release of the bundle; block R still runs.
if PYTHONPATH=src timeout 900 python3 -m pytest -q -p no:cacheprovider -rs tests/correctness/test_gdn_bv8.py \
     tests/correctness/test_emb_so.py > $OUT/test_bundle_sm80.txt 2>&1
then _l test bundle-sm80 - - OK "$(tail -1 $OUT/test_bundle_sm80.txt | cut -c1-200)"
else _l test bundle-sm80 - - FAIL "$(tail -1 $OUT/test_bundle_sm80.txt | cut -c1-200)"; fi

# T2. per-prompt CPU path of the official sample's last request on THIS pod's CPU (RCR-8; CPU only, ~1 min, before any
#     NVML-sampled run): HF tokenizer vs FE-TOK (ids checked), JSON/pydantic/numpy/msgpack/block hashes/DecodeStream.
#     The prompts file holds raw prompts: it stays in /root/tmp (never under results/, never pulled).
mkdir -p /root/tmp
if MODEL_DIR=/root/models/Qwen3.5-9B timeout 600 .venv/bin/python benchmarks/analysis/dump_official_prompts.py \
     /root/tmp/prompts.jsonl > $OUT/dump_prompts.txt 2>&1 && \
   MODEL_DIR=/root/models/Qwen3.5-9B PROMPTS=/root/tmp/prompts.jsonl timeout 600 python3 -I \
     benchmarks/analysis/request_cpu_path.py > $OUT/request_cpu_path_pod.txt 2>&1
then _l bench cpu-path-pod - - OK "$(grep -E '^cpus|HF tokenizer|FE-TOK' $OUT/request_cpu_path_pod.txt | tr '\n' ' ' | cut -c1-240)"
else _l bench cpu-path-pod - - FAIL "$(tail -1 $OUT/dump_prompts.txt) $(tail -1 $OUT/request_cpu_path_pod.txt 2>/dev/null | cut -c1-160)"; fi

# R. release gates of candidate v1.2.3 = v1.2.2 + FE-TOK + EMB-SO + GDN-BV8 (all exact) FIRST: they decide the next
#    official submission. v1.2.2 W03 baseline #3 on the same pod (control; v2 step trace: blocked-step reasons), then
#    the bundle's W03, official sample cold gate (evaluator's workload) and held-out books (accuracy on documents never
#    used for tuning).
w03 w03-v122-l1 production/submission.yaml
w03 w03-v122-next-1 experiments/a100/exp_v122_next.yaml
_l analyse next - - OK "$(grep -hE 'EMB-SO|GDN-BV8|fe_tok' $OUT/w03-v122-next-1/server.log | head -3 | tr '\n' ' ' | cut -c1-240)"
for d in w03-v122-l1 w03-v122-next-1; do   # decode-step model of the control and the bundle (same pod): fixed part
  .venv/bin/python benchmarks/analysis/decode_step_model.py $OUT/$d/critical_path > $OUT/$d/decode_step_model.txt 2>&1
  _l analyse $d-decode - - OK "$(tail -3 $OUT/$d/decode_step_model.txt | tr '\n' ' ' | cut -c1-240)"
done
if [ -s $OUT/w03-v122-next-1/summary.json ]; then
  run official-next $OUT/official-next experiments/a100/exp_v122_next.yaml official
  gate $OUT/official-next $R0/ref-single-cold cold-official
  run h10-next $OUT/h10-next experiments/a100/exp_v122_next.yaml "stress:--books heldout:10 --seed 303 --arrival burst --burst 60"
  gate $OUT/h10-next $R0/h10-ref h10
else
  _l skip official-next - - SKIP "bundle W03 did not finish"
fi

# K. K3-I14 block (2026-12-10 night): sourced, so a newer copy rsynced before this point is the one that runs
[[ -f scripts/runpod/pod_block_k3.sh ]] && source scripts/runpod/pod_block_k3.sh

# 1-2. the two fixes for the sibling stall, first repeat each
w03 w03-v122-pin-1 experiments/a100/exp_v122_pin.yaml
w03 w03-v122-pineasy-1 experiments/a100/exp_v122_pin_easy.yaml
# 4-5. second repeats
w03 w03-v122-pin-2 experiments/a100/exp_v122_pin.yaml
w03 w03-v122-pineasy-2 experiments/a100/exp_v122_pin_easy.yaml

# 6. official sample (validity on the evaluator's workload) with the arm that has more VALID W03 gates so far
# (tie: higher mean QPS; pin alone if neither has a gate)
CFG8=$(python3 - "$LEDGER" <<'PY'
import sys, collections
v, q = collections.Counter(), collections.defaultdict(list)
for line in open(sys.argv[1]):
    f = line.rstrip("\n").split("\t")
    if len(f) > 6 and f[1] == "gate" and f[3] == "w03cold" and f[2].startswith("w03-v122-pin"):
        arm = "pineasy" if "pineasy" in f[2] else "pin"
        v[arm] += f[4] == "VALID"
        w = f[6].split()
        if "qps" in w: q[arm].append(float(w[w.index("qps") + 1]))
score = lambda a: (v[a], sum(q[a]) / len(q[a]) if q[a] else 0.0)
print("experiments/a100/exp_v122_pin_easy.yaml" if score("pineasy") > score("pin") else "experiments/a100/exp_v122_pin.yaml")
PY
)
_l note official-arm - - OK "$CFG8"
run official-c19 $OUT/official-c19 $CFG8 official
gate $OUT/official-c19 $R0/ref-single-cold cold-official
# held-out books (accuracy on documents never used for tuning; SLO there is against a burst reference: informative only)
run h10-c19 $OUT/h10-c19 $CFG8 "stress:--books heldout:10 --seed 303 --arrival burst --burst 60"
gate $OUT/h10-c19 $R0/h10-ref h10

# 7. third repeats
w03 w03-v122-pin-3 experiments/a100/exp_v122_pin.yaml
w03 w03-v122-pineasy-3 experiments/a100/exp_v122_pin_easy.yaml

# 7b. FE-TOK (exact parallel tokenization + 4 renderer workers): official sample (last-request latency in the
#     arrival-bound regime; the server log has the [hermes] req lines for the send -> arrival -> schedule split) and one
#     W03 run (validity / QPS must not drop; the calibrated sim predicts no change)
run official-fetok $OUT/official-fetok experiments/a100/exp_v122_fetok.yaml official
gate $OUT/official-fetok $R0/ref-single-cold cold-official
_l analyse official-fetok - - OK "$(grep -h 'fe_tok' $OUT/official-fetok/server.log | head -2 | tr '\n' ' ' | cut -c1-200)"
w03 w03-v122-fetok-1 experiments/a100/exp_v122_fetok.yaml
# 7c. EMB-SO (stream-ordered CPU embedding gather, exact): W03 throughput arm + its decode step model
w03 w03-v122-embso-1 experiments/a100/exp_v122_embso.yaml
_l analyse embso - - OK "$(grep -h 'EMB-SO' $OUT/w03-v122-embso-1/server.log | head -2 | tr '\n' ' ' | cut -c1-200)"
.venv/bin/python benchmarks/analysis/decode_step_model.py $OUT/w03-v122-embso-1/critical_path > $OUT/w03-v122-embso-1/decode_step_model.txt 2>&1
_l analyse embso-decode - - OK "$(tail -3 $OUT/w03-v122-embso-1/decode_step_model.txt | tr '\n' ' ' | cut -c1-240)"
# (7d/7e, the bundle and its release gates, run first: block R above)

# 8. hardware ceilings
timeout 900 python3 benchmarks/micro/hw_ceiling.py --out $OUT/hw_ceiling.json > $OUT/hw_ceiling.txt 2>&1
_l bench hw-ceiling - - "$( [[ -s $OUT/hw_ceiling.json ]] && echo OK || echo FAIL)" "$(python3 -c "
import json; d=json.load(open('$OUT/hw_ceiling.json'))
print('hbm', d.get('hbm'), 'gemv M=1', d.get('gemv',{}).get('M=1 all decode GEMMs per forward'), 'M=4', d.get('gemv',{}).get('M=4 all decode GEMMs per forward'))" 2>&1 | cut -c1-300)"

# 8b. split-KV decode kernel variants incl. short contexts (dec2's fixed-cost penalty) and waves 8 with the
#     memory-pipeline options; JSON kept this time (window 5 lost it)
PYTHONPATH=src timeout 1800 python3 benchmarks/micro/pth_decode_bench2.py --out $OUT/pth_decode_bench2.json > $OUT/pth_decode_bench2.txt 2>&1
_l bench pth-decode-bench2 - - "$( [[ -f $OUT/pth_decode_bench2.env ]] && echo OK || echo FAIL)" "$(grep 'sum over' $OUT/pth_decode_bench2.txt | cut -c1-200)"

# 9. controlled micro (P01 cold prefill, P02 warm, P03/P04 decode scaling, P05 shared prefix, P08 reload)
run micro-v122 $OUT/micro-v122 production/submission.yaml micro
_l analyse micro-v122 - - OK "$(python3 -c "
import json; d=json.load(open('$OUT/micro-v122/micro.json'))
print('; '.join('%s ttft %s dec %s' % (c['case'], (c['ttft_s'] or ['-'])[0], (c.get('engine') or {}).get('decode_step_ms_p50') if isinstance(c.get('engine'), dict) else '-') for c in d['cases']))" 2>&1 | cut -c1-700)"

# 10. Nsight Systems (Level 2), only if nsys can be installed in time: (a) a 10 s window inside a W03 run (real mixed
# steps with paced chunks + decode-only steps under load: the 34 ms / mixed step and 4.4 ms decode fixed-part
# overheads of profiling/reports/baseline_profile.md), (b) the controlled micro (batch-1 / batch-4 decode)
NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)
if [[ -z "$NSYS" ]]; then
  timeout 300 bash -c 'apt-get update -qq >/dev/null 2>&1; P=$(apt-cache search --names-only "^nsight-systems" | awk "{print \$1}" | sort -V | tail -1); echo "candidate: $P"; [ -n "$P" ] && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq "$P" >/dev/null 2>&1; echo "rc $?"' > $OUT/nsys_install.txt 2>&1
  NSYS=$(command -v nsys || ls /opt/nvidia/nsight-systems*/bin/nsys /opt/nvidia/nsight-systems/*/bin/nsys 2>/dev/null | head -1)
fi
nsysrun() {   # name client
  local d=$OUT/$1; mkdir -p $d
  export SERVER_PREFIX="$NSYS profile -t cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -f true -o /root/hermes/$d/timeline"
  run $1 $d experiments/a100/prof_nsys_v122.yaml "$2"
  unset SERVER_PREFIX
  ls -la $d/ > $d/files.txt 2>&1
  if [[ -f $d/timeline.nsys-rep ]]; then
    timeout 600 "$NSYS" stats -r cuda_gpu_kern_sum,cuda_api_sum,cuda_gpu_mem_time_sum -f csv -o $d/stats $d/timeline.nsys-rep > $d/stats.log 2>&1
    timeout 600 "$NSYS" export -t sqlite -o $d/timeline.sqlite $d/timeline.nsys-rep > $d/export.log 2>&1
    _l analyse $1 - - OK "$(ls -s $d | tr '\n' ' ' | cut -c1-300)"
  else
    _l analyse $1 - - FAIL "no report: $(tail -3 $d/server.log | tr '\n' ' ' | cut -c1-300)"
  fi
}
if [[ -n "$NSYS" ]]; then
  nsysrun nsys-w03win "nsyswin:60:10:--books official --arrival burst --burst 60"
  nsysrun nsys-v122 "nsysmicro:cold:131072x1,cold:32768x4"
else
  _l bench nsys - - NOT_AVAILABLE "$(tail -2 $OUT/nsys_install.txt | tr '\n' ' ')"
fi
echo "$(date +%T) campaign19 done"

#!/usr/bin/env bash
# q67 (2026-12-12 afternoon) = prefill hot-spot measurement for the GEMM + full-attention track. Nothing here decides
# a release: it decides which kernel work is worth building.
#   1. micro (no server; runs while the model downloads): benchmarks/micro/prefill_kernels_bench.py: attention tile
#      kernels at the SEG-FA2 shapes (FA2 = production, cuDNN SDPA, FlashInfer), dense GEMM backends at every prompt
#      shape (cuBLAS = production, cuBLASLt, Triton), gate_up + SiLU x mul fused vs production; each with the SM clock
#      and board power over its timed loop. Then the same GEMMs with TunableOp choosing the algorithm.
#   2. golden v1.3.5 on T8 (no-reuse overload) with the step trace and the scheduler timers: the step-level split of
#      the 414 s that the ceiling model could only infer (5.2 s UNKNOWN), and the clock / power while serving.
#   3. only if time is left: Nsight Compute on one FA2 hd-256 call and one gate_up GEMM (needs counter permission;
#      fails fast without it).
# Marks are pod age in minutes. Budget: user approval 2026-12-12 (<= $12 that day; $5.59 used before this session).
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
source /root/hermes/scripts/runpod/lib_ab.sh
T0=$(date +%s)
QNAME=q67_hx_prefill_micro
BASE=/root/hermes/artifacts/image_overlay/v1.3.5-rc9
CAND=$BASE
[[ -f $BASE/manifest.json ]] || { _l note "$QNAME" - - BLOCKED "bundle v1.3.5-rc9 is missing"; exit 3; }
ssh_bootstrap_aside
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 5 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
nvidia-smi -q > "$OUT/nvidia_smi_q.txt" 2>&1

M=$OUT/micro; mkdir -p "$M"
for f in prefill_kernels prefill_kernels_tunableop; do   # run by rest_attach.py while the model downloaded
  [[ -s $M/$f.json ]] && _l analyse "micro-$f" - - OK "$(grep -c '"part"' "$M/$f.log") rows (during model download)"
done
PY="env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3"
if [[ ! -s $M/prefill_kernels.json ]] && pod_within 30 micro-kernels; then
  timeout 900 $PY benchmarks/micro/prefill_kernels_bench.py --part attn gemm swiglu --min-s 1.0 \
    --out "$M/prefill_kernels.json" > "$M/prefill_kernels.log" 2>&1
  _l analyse micro-kernels - - "$([[ $? == 0 ]] && echo OK || echo FAIL)" "$(grep -c '"part"' "$M/prefill_kernels.log") rows; $(tail -1 "$M/prefill_kernels.log" | cut -c1-160)"
fi
if [[ ! -s $M/prefill_kernels_tunableop.json ]] && pod_within 42 micro-tunableop; then
  timeout 420 env PYTORCH_TUNABLEOP_ENABLED=1 PYTORCH_TUNABLEOP_TUNING=1 PYTORCH_TUNABLEOP_VERBOSE=1 \
    PYTORCH_TUNABLEOP_FILENAME="$M/tunableop_results%d.csv" \
    $PY benchmarks/micro/prefill_kernels_bench.py --part gemm --rows 7616 1088 --min-s 0.5 \
    --out "$M/prefill_kernels_tunableop.json" > "$M/prefill_kernels_tunableop.log" 2>&1
  _l analyse micro-tunableop - - "$([[ $? == 0 ]] && echo OK || echo FAIL)" "$(grep -c '"part"' "$M/prefill_kernels_tunableop.log") rows"
fi

NR="stress:--scenario t8-overload"
pod_within 50 base-nr-trace && arm base-nr-trace "$BASE" no-ref "$NR" 0 --warm --trace

if pod_within 56 micro-ncu; then
  N=$M/ncu; mkdir -p "$N"
  if ! command -v ncu >/dev/null; then
    timeout 200 bash -c 'apt-get update -qq >/dev/null 2>&1; apt-get install -y -qq cuda-nsight-compute-13-0 >/dev/null 2>&1' \
      > "$N/install.log" 2>&1
    export PATH=$PATH:$(ls -d /opt/nvidia/nsight-compute/*/ 2>/dev/null | tail -1)
  fi
  if command -v ncu >/dev/null; then
    timeout 240 ncu --set full --target-processes all -k regex:flash_fwd -c 1 -o "$N/fa2_hd256" \
      $PY benchmarks/micro/prefill_kernels_bench.py --part attn --quick --min-s 0.05 > "$N/fa2.log" 2>&1
    _l analyse micro-ncu-fa2 - - "$([[ $? == 0 ]] && echo OK || echo FAIL)" "$(grep -m1 -E 'ERR_|error' "$N/fa2.log" | cut -c1-160)"
  else
    _l analyse micro-ncu - - SKIPPED "ncu not installable on the pod image"
  fi
fi
kill "$CLK" 2>/dev/null
_l note "$QNAME" - - DONE "queue finished after $(elapsed_min) min, pod age $(age) min"
exit 0

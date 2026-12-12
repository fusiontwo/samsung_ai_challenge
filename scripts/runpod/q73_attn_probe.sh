#!/usr/bin/env bash
# q73 / q74 (2026-12-12): no model, attention probes only (~10 min of GPU). PROFILE -> ISOLATE for the full-attention gap.
#   1. benchmarks/micro/attn_probe_bench.py: FA2 2.7.4's hd256 loop (bit-identity check of the copy vs vLLM's FA2),
#      per-warp phase timers + per-CTA SM records, ablations (no exp, no QK / PV mma, no in-loop K/V copies, no
#      ldmatrix, extra barrier), HX-PV2 with timers and without its third barrier. Probe outputs are wrong by design
#      (work removed); only the timing is read.
#   2. Nsight Compute on vLLM FA2 / FA2 copy / HX-PV2 at 7,616 x 16,384 if ncu can be installed and the provider lets a
#      container read the performance counters (else recorded as BLOCKED, not as a result).
# The power limit is never changed; clocks are recorded, not set.
OUT=/root/hermes/${C19_OUT:?}
M=$OUT/micro; mkdir -p "$M"
cd /root/hermes || exit 2
nvidia-smi -q > "$OUT/nvidia_smi_q.txt" 2>&1
nvidia-smi --query-gpu=timestamp,name,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active \
  --format=csv,noheader -l 1 > "$OUT/clock_power.csv" 2>/dev/null &
CLK=$!
led() { printf '%s\t%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$1" "$2" "$3" >> "$OUT/ledger.tsv"; echo "LEDGER $1 $2 $3"; }
PE="env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1"
SO=/root/hermes/build/attn_probe/attn_probe.so
( echo "$(sha256sum "$SO")"; cat build/attn_probe/attn_probe.so.sha256 ) > "$M/so_sha256.txt"
# q76: every variant that decides something is re-measured as an A/B pair against the FA2 copy (power-cap neighbour bias)
PAIRS=vllm,fa2_timer,hx_timer,fa2_noexp,fa2_nogmem,fa2_noexp_nogmem,fa2_mma_only,fa2_bar3,fa2_noldsm,hx,hx_nobar3,hx_norescale,fa2_pstore,fa2_lazyrs,fa2_halfk,fa2_halfv,fa2_halfkv,fa2_64x64_1cta
timeout 900 $PE python3 benchmarks/micro/attn_probe_bench.py --so "$SO" --json "$M/attn_probe.json" --pairs "$PAIRS" --edge > "$M/attn_probe.log" 2>&1
led attn-probe "$([[ -s $M/attn_probe.json ]] && echo OK || echo FAIL)" "$(grep -c '^== ' "$M/attn_probe.log") shapes; $(grep -m1 -o "bit-identical vs vLLM: {[^}]*}" "$M/attn_probe.log")"
# Nsight Compute: install from the image's CUDA apt repository (network on the pod only), then profile 3 kernels.
# q73 and q74: BLOCKED by the provider (ERR_NVGPUCTRPERM: no counter access in the container) -> off unless PROBE_NCU=1.
if [[ ${PROBE_NCU:-0} != 1 ]]; then led ncu SKIPPED "provider denies counters (q73: ERR_NVGPUCTRPERM)"; kill "$CLK" 2>/dev/null; exit 0; fi
NCU=$(command -v ncu || ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu 2>/dev/null | head -1)
if [[ -z $NCU ]]; then
  ( timeout 240 apt-get update -qq && timeout 300 apt-get install -y -qq --no-install-recommends cuda-nsight-compute-13-0 ) > "$M/ncu_install.log" 2>&1
  NCU=$(command -v ncu || ls /opt/nvidia/nsight-compute/*/ncu /usr/local/cuda/bin/ncu /usr/local/cuda-13*/bin/ncu 2>/dev/null | head -1)
fi
if [[ -n $NCU ]]; then
  timeout 600 $PE "$NCU" --target-processes all -k 'regex:flash_fwd|fa2_probe|hx_probe' --launch-skip 3 --launch-count 3 \
    --set full --import-source no -f -o "$M/ncu_attn" python3 benchmarks/micro/attn_probe_ncu_driver.py "$SO" > "$M/ncu_run.log" 2>&1
  if [[ -s $M/ncu_attn.ncu-rep ]]; then
    "$NCU" -i "$M/ncu_attn.ncu-rep" --page details --csv > "$M/ncu_details.csv" 2>&1
    "$NCU" -i "$M/ncu_attn.ncu-rep" --page raw --csv > "$M/ncu_raw.csv" 2>&1
    "$NCU" -i "$M/ncu_attn.ncu-rep" --page source --csv --print-source sass > "$M/ncu_source_sass.csv" 2>&1
    led ncu OK "$(wc -l < "$M/ncu_details.csv") detail rows; $(du -h "$M/ncu_attn.ncu-rep" | cut -f1)"
  else
    led ncu BLOCKED "$(grep -m1 -oE 'ERR_NVGPUCTRPERM|permission[^.]*|==ERROR==.*' "$M/ncu_run.log" | cut -c1-160)"
  fi
else
  led ncu BLOCKED "ncu not installable: $(tail -1 "$M/ncu_install.log" | cut -c1-160)"
fi
kill "$CLK" 2>/dev/null
exit 0

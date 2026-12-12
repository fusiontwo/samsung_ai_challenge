#!/usr/bin/env bash
# q77 (2026-12-12): no model, KSQ attention kernel only (~3 min of GPU). REDESIGN -> MEASURE for the full-attention gap.
#   KSQ = FA2 2.7.4 hd256 with key-split QK warp pairs (csrc/hx_attn/ksq_fwd.h; prefill_ceiling_a100.md s15-16).
#   1. exact sweep: ksq / ksq_lazyrs vs vLLM's FA2 on irregular shapes (partial blocks, varlen, causal q < k, 1-row seqs)
#   2. interleave + A/B pairs vs the FA2 copy (power-cap neighbour bias, q76): ksq, ksq_lazyrs, ksq_noxchg (diagnostic,
#      exchange removed, wrong output), fa2_lazyrs and fa2_halfk as the q76 anchors
#   3. edge inputs (attention sink, rising scores, subnormal V): bit identity of ksq / ksq_lazyrs
# The power limit is never changed; clocks are recorded, not set. ncu is not attempted (provider blocks counters, q73).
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
VARS=fa2_lazyrs,fa2_halfk,ksq,ksq_lazyrs,ksq_noxchg
timeout 600 $PE python3 benchmarks/micro/attn_probe_bench.py --so "$SO" --json "$M/attn_probe.json" --exact --edge \
  --variants "$VARS" --pairs "vllm,$VARS" > "$M/attn_probe.log" 2>&1
led ksq-probe "$([[ -s $M/attn_probe.json ]] && echo OK || echo FAIL)" "$(grep -m1 -o 'KSQ EXACT [A-Z]*' "$M/attn_probe.log"); $(grep -c '^== ' "$M/attn_probe.log") shapes"
kill "$CLK" 2>/dev/null
exit 0

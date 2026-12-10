#!/usr/bin/env bash
# Queue script (pod_chain.sh), session 1 of the "SLO guarantee" directive (2026-12-10 evening): the v1.3.2 candidate
# IMAGE against same-pod references, the v1.3.0 IMAGE as the control, and the arms that decide the final config.
# Every server here is the image itself (image-overlay mode, lib_image.sh): files, ENV, ENTRYPOINT and, for the
# release-deciding runs, the config baked into the image. A run with `--config` is an ARM of the same image files.
# Order = value for the release decision first (a pod can vanish mid-queue, 2026-12-10 03:56 KST):
#   1. candidate image, COLD start (empty JIT caches), official sample, no tracing      [T1, gate F, start-up time]
#   2. BF16 single-run reference of the official sample on this pod (R2 warm; R1 cold derived from it)
#   3. round-robin order (T5 interleave, 0.1 req/s): candidate           [host KV tier / returning books: never measured]
#   4. no prefix reuse above the prefill capacity (t8-overload: 22 cold requests, one per book, Poisson 0.1 req/s):
#      BF16 sequential reference of that task set, the candidate (S11 overload order baked), the arm without S11
#   5. saturated burst of the 60 sample requests: candidate
#   6. the candidate's own single run (R4 warm, R3 cold derived) and every run above against all four references
#   7. as time allows: the v1.3.0 IMAGE on the overload workload (control), sustained Poisson 0.2 req/s in the sample's
#      order (candidate, then the v1.3.0 image)
# Not here any more (closed-loop simulator, MODEL, results/sim/ctrl_sim: no resolvable gain or a loss): parity ceiling
# 8.0, S9 late binding, step cap 0.5 s. Their configs stay (exp_v132_{k80,defer,t050}.yaml).
# Blocks 6-7 are skipped when the session is past their time mark (LIMIT_*), so the approved GPU time is kept.
# ESTIMATE: ~80 min for blocks 1-5, up to ~120 min with everything, + ~25 min pod setup. Nothing here is an official
# verdict: the evaluator's reference and pass rule are not published; every run is reported against every reference
# with the sensitivity multipliers.
# Usage: SYNC_DIRS=artifacts/image_overlay scripts/runpod/pod_retry_multi.sh "<pod requests>" "<deadline>" q26_slo_s8.sh <session> <out> <cap min>
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
T0=$(date +%s)
# The candidate's bundle: artifacts/image_overlay/CANDIDATE names it (written on the dev host next to the bundles,
# synced by pod_retry_multi.sh SYNC_DIRS), so the queue script does not change when the candidate image does.
CAND=/root/hermes/${CAND_BUNDLE:-artifacts/image_overlay/$(cat /root/hermes/artifacts/image_overlay/CANDIDATE 2>/dev/null || echo MISSING)}
V130=/root/hermes/${V130_BUNDLE:-artifacts/image_overlay/v1.3.0}
BF=$(cfg baseline/ref_bf16_uncapped.yaml)
OS="--tasks official-sample"
NR="stress:--scenario t8-overload"
NRSEQ="stress:--scenario t8-overload --arrival closed --concurrency 1"
P02="stress:$OS --arrival poisson --rate 0.2 --class capacity"
ILV="stress:--scenario t5-interleave"
W3S="stress:--scenario t2-burst"
for b in "$CAND" "$V130"; do
  [[ -f $b/manifest.json ]] || { _l note q26 - - STOP "bundle missing: $b"; exit 3; }
done
_l note q26 - - OK "candidate bundle $(basename "$CAND") $(python3 -I -S -c "
import json
m = json.load(open('$CAND/manifest.json'))
print(m['image']['id'][:19], 'revision', str(m['image'].get('revision'))[:12])" 2>&1 | cut -c1-90)"

# 1. the release artifact from a cold start, exactly as an evaluator container (no --config, no --trace)
irun img-official-1 "$CAND" official
started img-official-1
if ! ok_in_ledger img-official-1; then
  # the image did not start, did not finish, or does not run its own config: nothing else is a measurement of it
  _l note q26 - - STOP "the candidate image did not produce a valid official-sample run: see img-official-1.log"
  exit 3
fi

# 2. references on this pod (stock vLLM BF16/BF16 through the same launcher, baseline config)
irun ref-warm "$CAND" single --warm --config "$BF"   # --warm: keep the candidate's JIT caches for the runs after it
REFS=("R2 BF16 warm=$OUT/ref-warm" "R1 BF16 cold (derived)=$OUT/ref-warm@cold")
slo img-official-1 "T1 official sample 0.1 rps (image, cold start)" $OUT/ref-warm "${REFS[@]}"

# 3. returning books (round-robin over the 10 books at the sample's rate): every request needs a prefix that other
#    books have pushed out of the 290K-token pool since; served from the host KV tier or prefilled again. NEVER
#    measured on an A100 for any build; if the host tier does not carry it, the offered prefill work exceeds capacity.
irun ilv-cand "$CAND" "$ILV" --warm --trace
slo ilv-cand "T5 interleave 0.1 rps" $OUT/ref-warm "${REFS[@]}"
cpa $OUT/ilv-cand
_l analyse ilv-cand-kv - - OK "$(grep -c 'Preempt\|preempt' $OUT/ilv-cand/server.log) preempt lines; host tier: $(grep -oiE '(restor|offload|loaded from cpu)[a-z ]*[:=] *[0-9]+' $OUT/ilv-cand/server.log | sort | uniq -c | sort -rn | head -3 | tr '\n' ';' | cut -c1-200); prefix hits: $(grep -oE 'prefix_cache_hits_total[^ ]* [0-9.e+]+' $OUT/ilv-cand/metrics.prom | tail -1) queries: $(grep -oE 'prefix_cache_queries_total[^ ]* [0-9.e+]+' $OUT/ilv-cand/metrics.prom | tail -1)"

# 4. no prefix reuse above capacity: cold documents queue, so the ORDER of the queue decides how many requests keep
#    their TTFT bound, and a paced long answer meets prefill work for its whole length (D1). The reference of this
#    task set is its own sequential BF16 run (every request is cold by construction: one request per book).
irun nr-ref "$CAND" "$NRSEQ" --warm --config "$BF"
NREFS=("R1 BF16 cold (sequential)=$OUT/nr-ref")
irun nr-cand "$CAND" "$NR" --warm --trace
slo nr-cand "T8 overload: 22 cold requests, Poisson 0.1 rps" $OUT/nr-ref "${NREFS[@]}"
cpa $OUT/nr-cand
shed() { _l analyse "$1-order" - - OK "$(grep -o "slo: kappa=[0-9.]* stats={[^}]*}" $OUT/$1/server.log | tail -1 | grep -oE "'(shed_[a-z_]+|edf_reorders)': [0-9]+" | tr '\n' ' ')"; }
shed nr-cand
irun nr-noshed "$CAND" "$NR" --warm --trace --config "$(cfg experiments/a100/exp_v132_noshed.yaml)"
slo nr-noshed "T8 overload: 22 cold requests, Poisson 0.1 rps" $OUT/nr-ref "${NREFS[@]}"
cpa $OUT/nr-noshed
shed nr-noshed

# 5. saturated burst of the 60 sample requests (capacity diagnostic; continuity with the W03 history)
irun w03s-cand "$CAND" "$W3S" --warm --trace
slo w03s-cand "T2 burst of the 60 sample requests" $OUT/ref-warm "${REFS[@]}"
cpa $OUT/w03s-cand

# 6. the candidate's own single run (R4 warm, R3 cold derived; the final image's own references are measured again
#    by q27_final_image.sh) and the runs on the sample's task set against all four references
if within ${LIMIT_OWN:-84} own-single; then
  irun own-warm "$CAND" single --warm
  slo own-warm "single run (sequential)" $OUT/ref-warm "R2 BF16 warm=$OUT/ref-warm"
  OWN=("R4 own warm=$OUT/own-warm" "R3 own cold (derived)=$OUT/own-warm@cold")
  for n in img-official-1 ilv-cand w03s-cand; do
    [[ -f $OUT/$n/summary.json ]] && slo $n "$n (all references)" $OUT/ref-warm "${REFS[@]}" "${OWN[@]}"
  done
fi

# 7. as time allows: the v1.3.0 image as the control on the overload workload, then sustained Poisson 0.2 req/s
if within ${LIMIT_NRV130:-94} nr-v130; then
  irun nr-v130 "$V130" "$NR" --warm --trace
  started nr-v130
  slo nr-v130 "T8 overload: 22 cold requests, Poisson 0.1 rps" $OUT/nr-ref "${NREFS[@]}"
  cpa $OUT/nr-v130
fi
if within ${LIMIT_P02:-102} p02-cand; then
  irun p02-cand "$CAND" "$P02" --warm --trace
  slo p02-cand "T6p Poisson 0.2 rps, sample order" $OUT/ref-warm "${REFS[@]}"
  cpa $OUT/p02-cand
fi
if within ${LIMIT_V130:-110} p02-v130; then
  irun p02-v130 "$V130" "$P02" --warm --trace
  slo p02-v130 "T6p Poisson 0.2 rps, sample order" $OUT/ref-warm "${REFS[@]}"
  cpa $OUT/p02-v130
fi
slo_table
_l note q26 - - OK "queue finished after $(elapsed_min) min"

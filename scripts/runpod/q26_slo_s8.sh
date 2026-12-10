#!/usr/bin/env bash
# Queue script (pod_chain.sh), session 1 of the "SLO guarantee" directive (2026-12-10 evening): the v1.3.2 candidate
# IMAGE against same-pod references, the v1.3.0 IMAGE as the control, and the arms that decide the final config.
# Every server here is the image itself (image-overlay mode, lib_image.sh): files, ENV, ENTRYPOINT and, for the
# release-deciding runs, the config baked into the image. A run with `--config` is an ARM of the same image files.
# Order = value for the release decision first (a pod can vanish mid-queue, 2026-12-10 03:56 KST):
#   1. candidate image, COLD start (empty JIT caches), official sample, no tracing      [T1, gate F, start-up time]
#   2. THE reference of the official sample on this pod: stock vLLM, BF16 / BF16, NO 24 GiB cap, every request alone
#      and COLD (prefix cache off) = the organizers' definition (official Q&A relayed 2026-12-10 21:30 KST). Measured,
#      not derived. A warm reference is not an official condition: diagnostic only, block 7.
#   3. round-robin order (T5 interleave, 0.1 req/s): candidate           [host KV tier / returning books: never measured]
#   4. no prefix reuse above the prefill capacity (t8-overload: 22 cold requests, one per book, Poisson 0.1 req/s):
#      BF16 sequential reference of that task set, the candidate (S11 overload order baked), the arm without S11
#   5. saturated burst of the 60 sample requests: candidate
#   6. speculative decoding arms of the same image files (native MTP / prompt lookup; allowed by the same Q&A), only
#      the arms named in artifacts/image_overlay/SPEC_ARMS (written on the dev host after the dev-GPU feasibility
#      runs, synced with the bundles; missing or empty = none): a start-only capacity probe (what KV pool does the
#      arm get under the 24 GiB plan on this card), then its runs if the session is ahead of schedule
#   7. as time allows: the v1.3.0 IMAGE on the overload workload (control), sustained Poisson 0.2 req/s in the sample's
#      order (candidate, then the v1.3.0 image), the burst with EMB-SO off (what the stream-ordered embedding gather
#      is worth end to end), the BF16 WARM single run (diagnostic: cache-hit follow-ups)
# Not here any more (closed-loop simulator, MODEL, results/sim/ctrl_sim: no resolvable gain or a loss): parity ceiling
# 8.0, S9 late binding, step cap 0.5 s. Their configs stay (exp_v132_{k80,defer,t050}.yaml).
# Blocks 6-7 are skipped when the session is past their time mark (LIMIT_*), so the approved GPU time is kept:
# approved 192 min for both sessions; this one = ~25 min setup + ~98 min (blocks 1-5 with the non-root start) + the
# 3 min capacity probe of block 6 = ~126 min, which leaves ~66 min for q27 on a final image that differs from this
# candidate (its minimum is ~68 min with setup). The speculative arm's own runs and block 7 start only when the
# session is ahead of that plan (marks 80-92 min). Environment variables do not reach the pod: the marks are these
# defaults.
# ESTIMATE: ~98 min for blocks 1-5 (the cold reference alone is ~25 min: 60 cold prefills), ~101 min with the probe,
# + ~25 min pod setup. Nothing here is an official verdict: the evaluator's GPU, scenario and pass rule
# are not published; every run is reported against the same-pod cold reference with the sensitivity multipliers
# (a faster reference: x0.9 ... x0.5).
# Usage: SYNC_DIRS=artifacts/image_overlay scripts/runpod/pod_retry_multi.sh "<pod requests>" "<deadline>" scripts/runpod/q26_slo_s8.sh <session> <out> <cap min>
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
T0=$(date +%s)
# The candidate's bundle: artifacts/image_overlay/CANDIDATE names it (written on the dev host next to the bundles,
# synced by pod_retry_multi.sh SYNC_DIRS), so the queue script does not change when the candidate image does.
CAND=/root/hermes/${CAND_BUNDLE:-artifacts/image_overlay/$(cat /root/hermes/artifacts/image_overlay/CANDIDATE 2>/dev/null || echo MISSING)}
V130=/root/hermes/${V130_BUNDLE:-artifacts/image_overlay/v1.3.0}
BF=$(cfg baseline/ref_bf16_uncapped.yaml)            # warm variant (prefix cache on): diagnostic only
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)      # the official definition: uncapped, per request, cold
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

# 2. the reference on this pod (stock vLLM BF16/BF16 through the same launcher, uncapped, prefix cache off: every
#    request of the sequential run is alone and cold)
irun ref-cold "$CAND" single --warm --config "$BFC"  # --warm: keep the candidate's JIT caches for the runs after it
started ref-cold
if ! ok_in_ledger ref-cold; then
  _l note q26 - - STOP "no cold reference on this pod: nothing after it can be judged (see ref-cold.log)"
  exit 3
fi
REFS=("R1 BF16 cold uncapped (official definition)=$OUT/ref-cold")
# the reference TPOT line the candidate's controller is calibrated to (S12), against this pod's measurement
refline() { _l analyse "$1-line" - - OK "$(.venv/bin/python benchmarks/analysis/ref_line.py $OUT/$1 --config "$(cfg production/submission.yaml)" 2>&1 | tr '\n' ' ' | cut -c1-300)"; }
refline ref-cold
slo img-official-1 "T1 official sample 0.1 rps (image, cold start)" $OUT/ref-cold "${REFS[@]}"
# Blocks 1-2 + these two lines are what scripts/release_check.sh needs for THIS image (CAND_RESULT=$OUT/img-official-1
# REF_RESULT=$OUT/ref-cold SINGLE_RESULT=$OUT/ref-cold): if the candidate goes out unchanged, no second pod session
# is needed for the minimal gate (q27 then only adds repeats).
IMG_ID=$(python3 -I -S -c "import json; print(json.load(open('$CAND/manifest.json'))['image']['id'])")
art() {   # NAME: is this result a release-mode run of the image?
  local r; r=$(.venv/bin/python benchmarks/evaluation/artifact_check.py "$OUT/$1" --image-id "$IMG_ID" --json "$OUT/$1/artifact_check.json" 2>&1)
  _l analyse "$1-artifact" - - "$([[ $? -eq 0 ]] && echo OK || echo NOT_RELEASE_ARTIFACT)" "$(echo "$r" | tr '\n' ' ' | cut -c1-300)"
}
art img-official-1
irun img-uid "$CAND" none --warm --uid 12345      # non-root start (the evaluator's uid is not published), ~3 min
started img-uid

# 3. returning books (round-robin over the 10 books at the sample's rate): every request needs a prefix that other
#    books have pushed out of the 290K-token pool since; served from the host KV tier or prefilled again. NEVER
#    measured on an A100 for any build; if the host tier does not carry it, the offered prefill work exceeds capacity.
irun ilv-cand "$CAND" "$ILV" --warm --trace
slo ilv-cand "T5 interleave 0.1 rps" $OUT/ref-cold "${REFS[@]}"
cpa $OUT/ilv-cand
_l analyse ilv-cand-kv - - OK "$(grep -c 'Preempt\|preempt' $OUT/ilv-cand/server.log) preempt lines; host tier: $(grep -oiE '(restor|offload|loaded from cpu)[a-z ]*[:=] *[0-9]+' $OUT/ilv-cand/server.log | sort | uniq -c | sort -rn | head -3 | tr '\n' ';' | cut -c1-200); prefix hits: $(grep -oE 'prefix_cache_hits_total[^ ]* [0-9.e+]+' $OUT/ilv-cand/metrics.prom | tail -1) queries: $(grep -oE 'prefix_cache_queries_total[^ ]* [0-9.e+]+' $OUT/ilv-cand/metrics.prom | tail -1)"

# 4. no prefix reuse above capacity: cold documents queue, so the ORDER of the queue decides how many requests keep
#    their TTFT bound, and a paced long answer meets prefill work for its whole length (D1). The reference of this
#    task set is its own sequential BF16 run (every request is cold by construction: one request per book).
irun nr-ref "$CAND" "$NRSEQ" --warm --config "$BFC"
NREFS=("R1 BF16 cold uncapped (sequential)=$OUT/nr-ref")
refline nr-ref          # the same line from a task set with 12 held-out books (it is a timing property, not content)
irun nr-cand "$CAND" "$NR" --warm --trace
slo nr-cand "T8 overload: 22 cold requests, Poisson 0.1 rps" $OUT/nr-ref "${NREFS[@]}"
cpa $OUT/nr-cand
shed() { _l analyse "$1-order" - - OK "$(grep -o "slo: kappa=[0-9.]* stats={[^}]*}" $OUT/$1/server.log | tail -1 | grep -oE "'(shed_[a-z_]+|edf_reorders)': [0-9]+" | tr '\n' ' ')"; }
shed nr-cand
spec() { _l analyse "$1-spec" - - OK "$(grep -hE '^vllm:spec_decode_(num_drafts|num_draft_tokens|num_accepted_tokens)_total' $OUT/$1/metrics.prom 2>/dev/null | sed -E 's/\{[^}]*\}//; s/^vllm:spec_decode_//' | tr '\n' ' ')"; }
irun nr-noshed "$CAND" "$NR" --warm --trace --config "$(cfg experiments/a100/exp_v132_noshed.yaml)"
slo nr-noshed "T8 overload: 22 cold requests, Poisson 0.1 rps" $OUT/nr-ref "${NREFS[@]}"
cpa $OUT/nr-noshed
shed nr-noshed

# 5. saturated burst of the 60 sample requests (capacity diagnostic; continuity with the W03 history)
irun w03s-cand "$CAND" "$W3S" --warm --trace
slo w03s-cand "T2 burst of the 60 sample requests" $OUT/ref-cold "${REFS[@]}"
cpa $OUT/w03s-cand

# 6. speculative decoding arms (same image files, --config arm). First a start-only probe: the native MTP head costs
#    GPU memory (0.45 GiB of weights, 1/8 larger KV pages, 3 x k more state blocks per running request; dev GPU
#    EXP-075: pool 97 blocks instead of 168). The arms therefore run with a context limit of 212,992 and a 1.3 GiB
#    margin (see the arm files: a measurement of MTP, not a release configuration); vLLM refuses to start when the
#    pool cannot hold one request of that length. The probe files the pool the arm really gets on this card; the
#    arm's runs follow only if it started and the pool holds the largest request of the sample (official sample at
#    the official rate: outputs, SLO, memory; then the saturated burst: throughput). Speculator counters come from
#    the /metrics snapshot of the bench (metrics.prom).
kvpool() {   # NAME -> "<tokens> <blocks>" of the KV pool the server of that run reported
  local t b
  t=$(grep -o "GPU KV cache size: [0-9,]* tokens" $OUT/$1/server.log 2>/dev/null | tail -1 | tr -dc '0-9')
  b=$(grep -o "Extended KV cache to [0-9]* blocks" $OUT/$1/server.log 2>/dev/null | tail -1 | tr -dc '0-9')
  echo "${t:-0} ${b:-0}"
}
_l analyse cand-kvpool - - OK "candidate pool: $(kvpool img-official-1) (tokens blocks)"
for arm in ${SPEC_ARMS:-$(cat /root/hermes/artifacts/image_overlay/SPEC_ARMS 2>/dev/null)}; do
  within ${LIMIT_SPEC:-102} "spec-$arm" || break
  SC=$(cfg experiments/a100/exp_v132_$arm.yaml)
  irun cap-$arm "$CAND" none --warm --config "$SC"
  started cap-$arm
  read -r ptok pblk < <(kvpool cap-$arm)
  if (( ptok < ${SPEC_MIN_POOL:-210000} )); then
    _l analyse "cap-$arm" - - INFEASIBLE "pool $ptok tokens ($pblk blocks) < ${SPEC_MIN_POOL:-210000}: not started, or the largest request of the sample (209.4K tokens) does not fit; arm not run"
    continue
  fi
  _l analyse "cap-$arm" - - OK "pool $ptok tokens ($pblk blocks)"
  # The arm's runs are OFF by default (mark 0). Dev GPU, EXP-075 run 4 (hermes:v1.3.2-rc8, k=2 with the full 1 + k
  # step budget): all 7 answers ended after 2-29 tokens with finish reason "stop" = wrong tokens. Rows of 1 + k query
  # tokens are uniform-decode batches (FULL CUDA graph) and went through the SEG-FA2 split path, whose host-side
  # lengths are baked at capture and are upper bounds under speculation. An image without that fix must not spend
  # pod time on these runs; the start-only probe above is not affected. With a fixed image: LIMIT_SPEC_RUN=80 (the
  # approved pod time must still cover q27 on a final image that differs from this candidate, >= 68 min).
  within ${LIMIT_SPEC_RUN:-0} "os-$arm" || continue
  irun os-$arm "$CAND" official --warm --config "$SC"
  slo os-$arm "T1 official sample 0.1 rps ($arm)" $OUT/ref-cold "${REFS[@]}"
  spec os-$arm
  if ok_in_ledger os-$arm && within ${LIMIT_SPEC_B:-92} "w03s-$arm"; then
    irun w03s-$arm "$CAND" "$W3S" --warm --trace --config "$SC"
    slo w03s-$arm "T2 burst of the 60 sample requests ($arm)" $OUT/ref-cold "${REFS[@]}"
    cpa $OUT/w03s-$arm
    spec w03s-$arm
  fi
done

# 7. as time allows: the v1.3.0 image as the control on the overload workload, then sustained Poisson 0.2 req/s
if within ${LIMIT_NRV130:-90} nr-v130; then
  irun nr-v130 "$V130" "$NR" --warm --trace
  started nr-v130
  slo nr-v130 "T8 overload: 22 cold requests, Poisson 0.1 rps" $OUT/nr-ref "${NREFS[@]}"
  cpa $OUT/nr-v130
fi
if within ${LIMIT_P02:-86} p02-cand; then
  irun p02-cand "$CAND" "$P02" --warm --trace
  slo p02-cand "T6p Poisson 0.2 rps, sample order" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/p02-cand
fi
if within ${LIMIT_V130:-86} p02-v130; then
  irun p02-v130 "$V130" "$P02" --warm --trace
  slo p02-v130 "T6p Poisson 0.2 rps, sample order" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/p02-v130
fi
if within ${LIMIT_EMB:-88} w03s-noembso; then
  # EMB-SO off on the burst: with w03s-cand (EMB-SO active in the image) the end-to-end effect of the stream-ordered
  # embedding gather on an A100 (never measured: the 2026-12-10 source installs ran the synchronous fallback)
  irun w03s-noembso "$CAND" "$W3S" --warm --trace --config "$(cfg experiments/a100/exp_v132_noembso.yaml)"
  slo w03s-noembso "T2 burst of the 60 sample requests (EMB-SO off)" $OUT/ref-cold "${REFS[@]}"
  cpa $OUT/w03s-noembso
fi
if within ${LIMIT_WARM:-86} ref-warm; then
  # diagnostic, not an SLO condition: how cache-hit follow-ups of the candidate compare with the baseline's own
  irun ref-warm "$CAND" single --warm --config "$BF"
  ok_in_ledger ref-warm && slo img-official-1 "T1 official sample (DIAGNOSTIC: warm reference)" $OUT/ref-cold "R2 BF16 warm (diagnostic, not official)=$OUT/ref-warm"
fi
slo_table
_l note q26 - - OK "queue finished after $(elapsed_min) min"

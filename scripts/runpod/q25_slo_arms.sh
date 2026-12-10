#!/usr/bin/env bash
# Queue script, tier 2 of the SLO recovery session (after q24_slo_recovery.sh, same pod: it reuses that queue's
# references). ESTIMATE: ~2.7 h (~5.6 $ at 2.09 $/h); the 0.04 req/s run alone is 28 min.
#   6. S03 low rate 0.04 req/s (v1.3.1): strict references at low load
#   7. ablation arms a1 / a2 / a3 / k5 at Poisson 0.2 and 0.4: what each S7 part contributes
#   8. S04 bursty Poisson, S11 revisit order (books come back after eviction), S10 interleaved order
#   9. S12 held-out books: BF16 sequential reference, v1.3.1 sequential, Poisson 0.2 and the burst (accuracy + SLO)
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_arm.sh
source /root/hermes/scripts/runpod/lib_slo.sh
reinstall q25
NEW=candidates/release_v131.yaml
BF=baseline/ref_bf16_uncapped.yaml
LREFS=("R2 BF16 warm=$OUT/seq-bf16" "R1 BF16 cold (derived)=$OUT/seq-bf16@cold"
       "R4 own warm=$OUT/seq-v131" "R3 own cold (derived)=$OUT/seq-v131@cold")

# 6. low rate
run poisson0.04-v131 $OUT/poisson0.04-v131 $NEW "stress:--books official --arrival poisson --rate 0.04"
slo poisson0.04-v131 "S03 Poisson 0.04 rps" $OUT/seq-bf16 "${LREFS[@]}"

# 7. ablation arms
for arm in a1 a2 a3 k5; do
  for rate in 0.2 0.4; do
    n=poisson$rate-$arm
    run $n $OUT/$n experiments/a100/exp_v131_$arm.yaml "stress:--books official --arrival poisson --rate $rate"
    slo $n "S03 Poisson $rate rps" $OUT/seq-bf16 "${LREFS[@]}"
  done
done

# 8. other arrival patterns / orders (same request set as the references)
run bursty-v131 $OUT/bursty-v131 $NEW "stress:--books official --arrival burst --burst 6 --rate 0.2"
slo bursty-v131 "S04 bursts of 6 at 0.2 rps" $OUT/seq-bf16 "${LREFS[@]}"
for order in revisit interleave; do
  run $order-v131 $OUT/$order-v131 $NEW "stress:--books official --arrival poisson --rate 0.2 --order $order"
  slo $order-v131 "S10/S11 Poisson 0.2 rps, order $order" $OUT/seq-bf16 "${LREFS[@]}"
  cpa $OUT/$order-v131
done

# 9. held-out books (seed 303, as H10)
HSEQ="stress:--books heldout:10 --seed 303 --arrival closed --concurrency 1"
run h10-seq-bf16 $OUT/h10-seq-bf16 $BF  "$HSEQ"
run h10-seq-v131 $OUT/h10-seq-v131 $NEW "$HSEQ"
HREFS=("R2 BF16 warm=$OUT/h10-seq-bf16" "R1 BF16 cold (derived)=$OUT/h10-seq-bf16@cold"
       "R4 own warm=$OUT/h10-seq-v131" "R3 own cold (derived)=$OUT/h10-seq-v131@cold")
run h10-poisson0.2-v131 $OUT/h10-poisson0.2-v131 $NEW "stress:--books heldout:10 --seed 303 --arrival poisson --rate 0.2"
slo h10-poisson0.2-v131 "S12 held-out Poisson 0.2 rps" $OUT/h10-seq-bf16 "${HREFS[@]}"
run h10-burst-v131 $OUT/h10-burst-v131 $NEW "$H10"
slo h10-burst-v131 "S12 held-out burst" $OUT/h10-seq-bf16 "${HREFS[@]}"

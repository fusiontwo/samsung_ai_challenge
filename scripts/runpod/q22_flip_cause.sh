#!/usr/bin/env bash
# Queue script (pod_chain.sh): what makes the held-out borderline answer en_sum_next/1/0 flip (A in the BF16 reference
# and in single runs, D in most bursts of the int8-KV line)? Same requests (seeded held-out set, book 1 only) served
#   b1-burst : the 6 requests of the book at once, staged v1.3.0 arm config
#   b1-c4096 : the same with a 4,096-token step budget (different prefill chunk grid)
#   b1-seq   : the same one at a time (single-run numerics of our server)
# plus one repeat of the full held-out burst (how often does it flip with v1.3.0). Outputs only; no candidate changes.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_arm.sh
reinstall q22
C=experiments/a100/exp_v130_rc_bank.yaml
ans() {   # run name: answer of en_sum_next/1/0 and of its book siblings
  _l analyse $1-ans - - OK "$(.venv/bin/python - "$OUT/$1/requests.jsonl" <<'PY' 2>&1 | tr '\n' ' ' | cut -c1-400
import json, sys
for l in open(sys.argv[1]):
    d = json.loads(l)
    if "/1/" in d["id"] and d["kind"] != "en_sum":
        print(d["id"].replace("en_sum_", ""), repr((d.get("output") or "")[:2]), round(d.get("score") or 0, 2), "|")
PY
)"
}
B1="stress:--books heldout:10 --seed 303 --arrival burst --burst 60 --id-prefix /1/"
run h10b1-burst $OUT/h10b1-burst $C "$B1"; ans h10b1-burst
run h10b1-seq $OUT/h10b1-seq $C "stress:--books heldout:10 --seed 303 --arrival closed --concurrency 1 --id-prefix /1/"; ans h10b1-seq
run h10b1-c4096 $OUT/h10b1-c4096 experiments/a100/exp_v130_rc_bank_c4096.yaml "$B1"; ans h10b1-c4096
run h10-exact-r2 $OUT/h10-exact-r2 $C "$H10"
gate $OUT/h10-exact-r2 $R0/h10-ref h10
ans h10-exact-r2

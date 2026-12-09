# Block K (sourced by pod_campaign19.sh after block R, 2026-12-10): K3-I14 = K3 (decode-time KV block selection for
# long-output requests) on the I-14 path, the RCR-1 lever (KV-capacity stall, 57.8 s of the 216 s W03 span).
# Order: W03 with overcommit (production admission) and without (FP8-line K3 was faster without it), then the
# evaluator's workload and the held-out books with the better arm (K3 is not exact: accuracy on unseen documents
# decides), then a repeat. Uses run / gate / w03 / cpa / _l and OUT, R0, W3 of the campaign.
# the source may have been re-synced since the campaign started (scripts/runpod/pod_sync.sh): install what is on disk
python3 -m pip install -q --no-deps --no-build-isolation --root-user-action=ignore /root/hermes 2>&1 | tail -1
_l note k3-src - - OK "$(tail -1 /root/hermes/.commit 2>/dev/null) kv_compress $(md5sum src/hermes/engine/kv_compress.py | cut -c1-12)"
k3stats() {   # run name
  grep -E "kvc:" $OUT/$1/server.log > $OUT/$1/kvc.txt 2>/dev/null
  _l analyse $1-kvc - - OK "compacted $(grep -c ' keeps ' $OUT/$1/kvc.txt) freed $(grep -c 'kvc: freed' $OUT/$1/kvc.txt) disabled $(grep -c DISABLED $OUT/$1/kvc.txt) preempted $(grep -c 'kvc: preempted' $OUT/$1/kvc.txt) | $(grep 'kvc: stats' $OUT/$1/kvc.txt | tail -1 | sed 's/.*kvc: stats //' | cut -c1-260)"
}
w03 w03-v124-k3-1 candidates/v124_k3.yaml;                     k3stats w03-v124-k3-1
w03 w03-v124-k3-nooc-1 experiments/a100/exp_v124_k3_nooc.yaml; k3stats w03-v124-k3-nooc-1
K3CFG=$(python3 - "$LEDGER" <<'PY'
import sys
best = {}
for line in open(sys.argv[1]):
    f = line.rstrip("\n").split("\t")
    if len(f) > 6 and f[1] == "gate" and f[3] == "w03cold" and f[2].startswith("w03-v124-k3"):
        arm = "nooc" if "nooc" in f[2] else "oc"
        w = f[6].split()
        q = float(w[w.index("qps") + 1]) if "qps" in w else 0.0
        best[arm] = max(best.get(arm, (0, 0.0)), (int(f[4] == "VALID"), q))
print("experiments/a100/exp_v124_k3_nooc.yaml" if best.get("nooc", (0, 0.0)) > best.get("oc", (0, 0.0)) else "candidates/v124_k3.yaml")
PY
)
_l note k3-arm - - OK "$K3CFG"
run official-k3 $OUT/official-k3 $K3CFG official
gate $OUT/official-k3 $R0/ref-single-cold cold-official
gate $OUT/official-k3 $R0/ref-single warm-official
k3stats official-k3
run h10-k3 $OUT/h10-k3 $K3CFG "stress:--books heldout:10 --seed 303 --arrival burst --burst 60"
gate $OUT/h10-k3 $R0/h10-ref h10
k3stats h10-k3
w03 w03-v124-k3-2 $K3CFG; k3stats w03-v124-k3-2

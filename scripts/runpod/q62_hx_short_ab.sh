#!/usr/bin/env bash
# q62 = the short-output failure of rc6 (T2 shuffled, book 147: two 4-5 token answers at 44x / 51x TPOT) as a small
# workload, rc7 against rc9 on ONE pod with ONE reference: every book's six requests arrive together (one summary of
# up to 1200 tokens, five short answers on the same long prefix), books ~29 s apart (Poisson), so short answers start
# next to the long summary, next to each other and next to the following book's cold prefill. first-kind next: a short
# answer opens the book and the summary starts with the other short answers (the failing pattern); first-kind sum: the
# summary opens the book and decodes while the short answers start. rc7 = hermes:v1.3.5-rc7-settle sha256:65e5d412...
# (unchanged fallback), rc9 = rc7 + API-FLUSH (sha256:31a9730e...). Runs only after the user's explicit approval.
source /root/hermes/scripts/runpod/lib_campaign.sh
source /root/hermes/scripts/runpod/lib_slo.sh
source /root/hermes/scripts/runpod/lib_image.sh
source /root/hermes/scripts/runpod/lib_session.sh
T0=$(date +%s)
CAND=/root/hermes/artifacts/image_overlay/v1.3.5-rc7
BFC=$(cfg baseline/ref_bf16_uncapped_cold.yaml)
[[ -f $CAND/manifest.json ]] || { _l note q62_hx_short_ab - - BLOCKED "v1.3.5-rc7 bundle is missing"; exit 3; }
ID=$(bundle_id "$CAND")

aside=$(mktemp -d /tmp/hermes-ssh-bootstrap.XXXXXX)
for entry in /usr/lib/python3/dist-packages/ssh_import_id /usr/lib/python3/dist-packages/ssh_import_id-5.11.egg-info; do
  if [[ -e $entry ]]; then mv -- "$entry" "$aside/" || exit 3; fi
done
restore_ssh_bootstrap() {
  local p
  for p in "$aside"/*; do [[ ! -e $p ]] || mv -- "$p" /usr/lib/python3/dist-packages/; done
  rmdir "$aside"
}
trap restore_ssh_bootstrap EXIT

gate() {
  local name=$1 ref=$2
  shift 2
  local verdict rc=0
  verdict=$(.venv/bin/python benchmarks/evaluation/final_run_gate.py "$OUT/$name" "$OUT/$ref" \
    --image-id "$ID" --json "$OUT/$name/final_gate.json" \
    --requests-csv "$OUT/$name/request_slo_breakdown.csv" "$@") || rc=$?
  _l analyse "$name-gate" - "$ref" "$([[ $rc == 0 ]] && echo PASS || echo FAIL)" "$verdict"
  # hard stop only on what the official evaluation itself would fail besides latency
  if ! .venv/bin/python - "$OUT/$name/final_gate.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["checks"]
bad = [k for k in ("errors", "memory_official", "accuracy_official", "features", "artifact") if c.get(k) != "PASS"]
print("hard checks:", "PASS" if not bad else "FAIL " + ",".join(bad))
sys.exit(1 if bad else 0)
PY
  then _l note q62_hx_short_ab - - STOP "$name failed a hard check (errors / memory / accuracy / features / artifact)"; exit 4; fi
  return 0
}

# candidate run; LIMIT_S > 0 bounds the client (a run cut by the bound is filed, gated later as NOT MEASURED)
cand() {
  local name=$1 ref=$2 client=$3 limit=${4:-0}
  shift 4 2>/dev/null || shift $#
  local guard=""
  if (( limit > 0 )); then
    ( sleep "$limit"
      for p in $(pgrep -f "loadgen\.py .*--out [^ ]*/${name}( |\$)" 2>/dev/null); do kill "$p" 2>/dev/null; done
      echo "client bound ${limit}s reached for $name" ) &
    guard=$!
  fi
  irun "$name" "$CAND" "$client" "$@"
  [[ -n $guard ]] && kill "$guard" 2>/dev/null
  if ! ok_in_ledger "$name"; then _l note "$name" - - FAIL "startup, feature or client failure (or client bound)"; return 3; fi
  art "$name" "$ID"
  jitstall "$name"
  kvsrc "$name"
  shed "$name"
  [[ -d $OUT/$ref ]] && ok_in_ledger "$ref" && gate "$name" "$ref"
  return 0
}

reference() {
  local name=$1 client=$2
  irun "$name" "$CAND" "$client" --warm --config "$BFC"
  if ! ok_in_ledger "$name"; then _l note "$name" - - BLOCKED "cold uncapped reference failed"; return 3; fi
}


RC7=$CAND; ID7=$ID
RC9=/root/hermes/artifacts/image_overlay/v1.3.5-rc9
[[ -f $RC9/manifest.json ]] || { _l note q62 - - BLOCKED "rc9 bundle is missing"; exit 3; }
ID9=$(bundle_id "$RC9")
FAM="stress:--tasks official-sample --arrival family --book-rate 0.034 --within-gap 0 --class capacity"
ab() { # ab SUFFIX ARGS: the same workload on rc7, then on rc9
  local sfx=$1 args=$2
  CAND=$RC7 ID=$ID7 cand "rc7-mix-$sfx" release-ref "$FAM $args" 480 --warm
  CAND=$RC9 ID=$ID9 cand "rc9-mix-$sfx" release-ref "$FAM $args" 480 --warm
}
ab next-s11 "--first-kind next --seed 11"
# shortened window (approval arrived at 22:00 KST): the reference right after the first pair, the other pairs only if time
if pod_within 24 release-ref && CAND=$RC7 reference release-ref single; then
  for n in next-s11; do
    ok_in_ledger "rc7-mix-$n" && ID=$ID7 gate "rc7-mix-$n" release-ref
    ok_in_ledger "rc9-mix-$n" && ID=$ID9 gate "rc9-mix-$n" release-ref
  done
fi

_l note q62_hx_short_ab - - DONE "queue finished after $(elapsed_min) min"
exit 0

# Shared by the screening / validation queues of 2026-12-12 (q65, q66): a release CANDIDATE bundle, other bundles on
# the same pod as A/B ARMS, and the same-pod cold uncapped REFERENCE. Source after lib_campaign.sh, lib_slo.sh,
# lib_image.sh, lib_session.sh. The caller sets: QNAME, CAND (bundle dir), ID=$(bundle_id "$CAND"), BFC (reference
# config). Functions are the ones of q63 / q64 with two changes: (1) an arm never stops the queue, (2) a candidate
# that fails a hard check (errors / memory / accuracy / features / artifact) stops FURTHER CANDIDATE runs only
# (CAND_DEAD=1): the arms and diagnostics are still worth their pod minutes.
#   cand NAME REF CLIENT LIMIT_S [irun args]        candidate run; gated at once when REF exists
#   arm NAME BUNDLE REF CLIENT LIMIT_S [irun args]  another bundle (or the candidate with --config/--trace)
#   reference NAME CLIENT                           BF16/BF16 uncapped, every request alone and cold, candidate bundle
#   gate NAME REF [gate args]                       candidate gate (sets CAND_DEAD on a hard failure)
#   gate_arm NAME REF BUNDLE                        the same verdict for an arm, never stops anything
# LIMIT_S > 0 bounds the client and COUNTS THE SERVER START (up to 340 s on a fresh pod); 0 = no bound (deadman only).
CAND_DEAD=0

# sets _GUARD to the pid of a watchdog that kills the client of run NAME after LIMIT_S seconds ("" when LIMIT_S = 0).
# Not a command substitution on purpose: a background job inside $(...) keeps the pipe open until it ends.
_bound() { local name=$1 limit=$2
  _GUARD=""
  (( limit > 0 )) || return 0
  ( sleep "$limit"
    for p in $(pgrep -f "loadgen\.py .*--out [^ ]*/${name}( |\$)" 2>/dev/null); do kill "$p" 2>/dev/null; done
    echo "client bound ${limit}s reached for $name" ) &
  _GUARD=$!
}

gate() {
  local name=$1 ref=$2
  shift 2
  local verdict rc=0
  verdict=$(.venv/bin/python benchmarks/evaluation/final_run_gate.py "$OUT/$name" "$OUT/$ref" \
    --image-id "$ID" --json "$OUT/$name/final_gate.json" \
    --requests-csv "$OUT/$name/request_slo_breakdown.csv" "$@") || rc=$?
  _l analyse "$name-gate" - "$ref" "$([[ $rc == 0 ]] && echo PASS || echo FAIL)" "$verdict"
  # what the official evaluation itself would fail besides latency
  if ! .venv/bin/python - "$OUT/$name/final_gate.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))["checks"]
bad = [k for k in ("errors", "memory_official", "accuracy_official", "features", "artifact") if c.get(k) != "PASS"]
print("hard checks:", "PASS" if not bad else "FAIL " + ",".join(bad))
sys.exit(1 if bad else 0)
PY
  then CAND_DEAD=1; _l note "$QNAME" - - CAND_STOP "$name failed a hard check: no further candidate runs, arms continue"; fi
  return 0
}

gate_arm() {
  local name=$1 ref=$2 bundle=$3 v rc=0
  [[ -d $OUT/$name && -d $OUT/$ref ]] && ok_in_ledger "$name" && ok_in_ledger "$ref" || return 0
  v=$(.venv/bin/python benchmarks/evaluation/final_run_gate.py "$OUT/$name" "$OUT/$ref" --image-id "$(bundle_id "$bundle")" \
    --json "$OUT/$name/final_gate.json" --requests-csv "$OUT/$name/request_slo_breakdown.csv") || rc=$?
  _l analyse "$name-gate" - "$ref" "$([[ $rc == 0 ]] && echo PASS || echo FAIL)" "$v"
  return 0
}

cand() {
  local name=$1 ref=$2 client=$3 limit=${4:-0}
  shift 4 2>/dev/null || shift $#
  if (( CAND_DEAD )); then _l note "$name" - - SKIPPED "candidate failed a hard check earlier in this queue"; return 3; fi
  _bound "$name" "$limit"; local guard=$_GUARD
  irun "$name" "$CAND" "$client" "$@"
  [[ -n $guard ]] && kill "$guard" 2>/dev/null
  if ! ok_in_ledger "$name"; then _l note "$name" - - FAIL "startup, feature or client failure (or client bound)"; return 3; fi
  art "$name" "$ID"; jitstall "$name"; kvsrc "$name"; shed "$name"; spec "$name"
  _l analyse "$name-pool" - - OK "kv pool tokens/blocks: $(kvpool "$name")"
  [[ -d $OUT/$ref ]] && ok_in_ledger "$ref" && gate "$name" "$ref"
  return 0
}

arm() {
  local name=$1 bundle=$2 ref=$3 client=$4 limit=${5:-0}
  shift 5 2>/dev/null || shift $#
  _bound "$name" "$limit"; local guard=$_GUARD
  irun "$name" "$bundle" "$client" "$@"
  [[ -n $guard ]] && kill "$guard" 2>/dev/null
  if ! ok_in_ledger "$name"; then _l note "$name" - - FAIL "startup, feature or client failure (or client bound)"; return 3; fi
  jitstall "$name"; kvsrc "$name"; shed "$name"; spec "$name"
  _l analyse "$name-pool" - - OK "kv pool tokens/blocks: $(kvpool "$name")"
  gate_arm "$name" "$ref" "$bundle"
  return 0
}

reference() {
  local name=$1 client=$2
  irun "$name" "$CAND" "$client" --warm --config "$BFC"
  if ! ok_in_ledger "$name"; then _l note "$name" - - BLOCKED "cold uncapped reference failed"; return 3; fi
}

# The pod image ships ssh-import-id with a .pth that the system python3 imports; keep it out of the way while the
# queue runs (as q57-q64 do) and put it back at exit.
ssh_bootstrap_aside() {
  _AB_ASIDE=$(mktemp -d /tmp/hermes-ssh-bootstrap.XXXXXX)
  local entry
  for entry in /usr/lib/python3/dist-packages/ssh_import_id /usr/lib/python3/dist-packages/ssh_import_id-5.11.egg-info; do
    if [[ -e $entry ]]; then mv -- "$entry" "$_AB_ASIDE/" || exit 3; fi
  done
  trap 'for p in "$_AB_ASIDE"/*; do [[ ! -e $p ]] || mv -- "$p" /usr/lib/python3/dist-packages/; done; rmdir "$_AB_ASIDE"' EXIT
}

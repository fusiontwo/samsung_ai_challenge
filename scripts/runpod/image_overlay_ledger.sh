# lib_ledger.sh `run` for the release artifact. Source AFTER lib_ledger.sh (uses its _l, ok_in_ledger and $LEDGER);
# lib_ledger.sh itself is unchanged, and `gate` / `gate_internal` work on the result directory as before.
#
#   run_image NAME DIR BUNDLE CLIENT [pod_image_bench.sh options: --warm --uid N --config PATH --trace]
#
# Ledger line: kind `run`, config column `image:<bundle name>` plus the options, so an ARM (--config) or a traced
# run can never be mistaken for the release configuration when the ledger is read later. Status as in `run`:
# OK | FAIL (rc != 0: not ready within 900 s = rc 3, /model written = rc 6) | INCOMPLETE | MISMATCH | REUSED.
: "${LEDGER:?LEDGER must be set (source lib_ledger.sh first)}"
declare -F _l > /dev/null || { echo "image_overlay_ledger.sh: source scripts/runpod/lib_ledger.sh first" >&2; return 1; }

run_image() { local name=$1 dir=$2 bundle=$3 client=$4; shift 4
  local cfg="image:$(basename "$bundle")${*:+ $*}"
  if ok_in_ledger "$name"; then _l run "$name" "$cfg" "$client" REUSED "$dir"; return 0; fi
  rm -rf "$dir"; mkdir -p "$(dirname "$dir")"; echo "$(date +%T) == $name ($cfg, $client)"
  scripts/runpod/pod_image_bench.sh "$@" "$bundle" "$dir" "$client" > "$dir.log" 2>&1; local rc=$?
  local detail
  detail=$(python3 -I -S - "$dir" <<'PY'
import json, os, sys
d = sys.argv[1]
try:
    o = json.load(open(f"{d}/summary.json"))["overall"]
except Exception as e:
    print(f"no summary ({type(e).__name__})"); sys.exit(2)
try:
    p = json.load(open(f"{d}/provenance.json"))
    tail = f" mode={p.get('mode')} startup_s={p.get('startup_s')} image={str(p.get('image_id'))[:19]}"
except Exception:
    tail = " no provenance"
if "num_requests" not in o:
    print("summary without requests" + tail); sys.exit(0)
n = sum(1 for _ in open(f"{d}/requests.jsonl")) if os.path.exists(f"{d}/requests.jsonl") else -1
print(f"requests={o['num_requests']} lines={n} errors={o['num_errors']} qps={o['req_throughput']}" + tail)
sys.exit(0 if n == o["num_requests"] else 3)
PY
); local prc=$?
  if [[ $rc -ne 0 ]]; then _l run "$name" "$cfg" "$client" FAIL "rc=$rc $detail $(grep -m1 -E '^(STARTUP FAIL|IMAGE BENCH FAIL|MODEL DIR CHANGED)' "$dir.log" | cut -c1-160)"; return 1
  elif [[ $prc -ne 0 ]]; then _l run "$name" "$cfg" "$client" INCOMPLETE "$detail"; return 1
  elif grep -q "FEATURE MISMATCH" "$dir/warnings.txt" 2>/dev/null; then
    _l run "$name" "$cfg" "$client" MISMATCH "$detail | not active: $(python3 -I -S -c "
import json; print(','.join(x['flag'] for x in json.load(open('$dir/features_active.json'))['not_active']))" 2>&1 | cut -c1-200)"; return 1
  else _l run "$name" "$cfg" "$client" OK "$detail"; return 0; fi
}

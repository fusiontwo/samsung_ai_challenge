# Shared run/gate helpers for pod campaigns. Every run and every gate leaves one line in $LEDGER (TSV):
#   time  kind  name  config/ref  client/verdict  status  detail
# status: OK | FAIL (client/server exit != 0) | INCOMPLETE (summary missing or requests != expected / errors > 0 noted)
#         | MISMATCH (a feature the config requested was not active in the server: not a measurement of that config)
# A run is reused (status REUSED) only if the ledger already holds an OK line for the same name. Nothing is ignored
# silently: a failed gate computation is a GATE_ERROR line, not a skipped file.
: "${LEDGER:?LEDGER must be set}"
mkdir -p "$(dirname "$LEDGER")"; touch "$LEDGER"
_l() { printf '%s\t%s\n' "$(date -u +%FT%TZ)" "$(IFS=$'\t'; echo "$*")" >> "$LEDGER"; echo "LEDGER $*"; }
ok_in_ledger() { awk -F'\t' -v n="$1" '$2=="run" && $3==n && $6=="OK"{f=1} END{exit !f}' "$LEDGER"; }

# run NAME DIR CONFIG CLIENT
run() { local name=$1 dir=$2 cfg=$3 client=$4
  if ok_in_ledger "$name"; then _l run "$name" "$cfg" "$client" REUSED "$dir"; return 0; fi
  rm -rf "$dir"; mkdir -p "$(dirname "$dir")"; echo "$(date +%T) == $name ($cfg, $client)"
  scripts/runpod/pod_bench.sh "$cfg" "$dir" "$client" > "$dir.log" 2>&1; local rc=$?
  _file_run "$name" "$cfg" "$client" "$dir" "$rc"
}

# _file_run NAME CFG CLIENT DIR RC: one ledger line for a finished run (shared by `run` and lib_image.sh `irun`)
_file_run() { local name=$1 cfg=$2 client=$3 dir=$4 rc=$5
  local detail
  detail=$(python3 - "$dir" <<'PY'
import json, os, sys
d = sys.argv[1]
try:
    o = json.load(open(f"{d}/summary.json"))["overall"]
except Exception as e:
    print(f"no summary ({type(e).__name__})"); sys.exit(2)
if "num_requests" not in o:
    print("summary without requests"); sys.exit(0)
n = sum(1 for _ in open(f"{d}/requests.jsonl")) if os.path.exists(f"{d}/requests.jsonl") else -1
print(f"requests={o['num_requests']} lines={n} errors={o['num_errors']} qps={o['req_throughput']}")
sys.exit(0 if n == o["num_requests"] else 3)
PY
); local prc=$?
  if [[ $rc -ne 0 ]]; then _l run "$name" "$cfg" "$client" FAIL "rc=$rc $detail"; return 1
  elif [[ $prc -ne 0 ]]; then _l run "$name" "$cfg" "$client" INCOMPLETE "$detail"; return 1
  elif grep -q "FEATURE MISMATCH" "$dir/warnings.txt" 2>/dev/null; then
    _l run "$name" "$cfg" "$client" MISMATCH "$detail | not active: $(python3 -c "
import json; print(','.join(x['flag'] for x in json.load(open('$dir/features_active.json'))['not_active']))" 2>&1 | cut -c1-200)"; return 1
  else _l run "$name" "$cfg" "$client" OK "$detail"; return 0; fi
}

# gate CANDIDATE_DIR REF_DIR TAG [SINGLE_DIR] -> writes CANDIDATE_DIR/gates_TAG.json, ledger line with verdict
#   REF_DIR: accuracy reference; SINGLE_DIR (default REF_DIR): single-run TTFT/TPOT reference
gate() { local c=$1 ref=$2 tag=$3 single=${4:-$2}
  if [[ ! -f "$c/summary.json" || ! -f "$ref/summary.json" || ! -f "$single/summary.json" ]]; then _l gate "$(basename "$c")" "$tag" - GATE_ERROR "missing candidate or reference"; return 1; fi
  if ! .venv/bin/python benchmarks/evaluation/gates.py "$c" --ref "$ref" --single "$single" --out "$c/gates_$tag.json" > "$c/gates_$tag.log" 2>&1; then
    _l gate "$(basename "$c")" "$tag" - GATE_ERROR "$(tail -1 "$c/gates_$tag.log" | cut -c1-200)"; return 1; fi
  local v; v=$(python3 -c "
import json; d=json.load(open('$c/gates_$tag.json'))
print(d['verdict'], 'failed=' + (','.join(k for k, x in d['checks'].items() if not x) or 'none'), 'qps', d['req_throughput'],
      'mean', d['mean_ratio'], 'min', d['min_ratio'], 'viol', len(d['slo']['violations']), 'ttft_x', d.get('worst_ttft_ratio'),
      'tpot_x', d.get('worst_tpot_ratio'), 'peak', d['peak_gpu_GiB'])")
  _l gate "$(basename "$c")" "$tag" "$(echo "$v" | cut -d' ' -f1)" GATED "$v"
}

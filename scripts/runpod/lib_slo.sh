# SLO evaluation helpers for queue scripts (source after lib_campaign.sh). Every result is evaluated against ALL
# latency references of the same workload measured on the same pod (docs/evaluation_protocol.md, 2026-12-10):
#   slo NAME WORKLOAD ACC_REF "LABEL=DIR[@cold]" ...   -> $OUT/NAME/slo_eval.{json,md}, one ledger line per reference,
#                                                         and $OUT/NAME/slo_forensics_<n>.txt per reference
#                                                         + slo_report.md (sensitivity at reference x 1.0 .. 0.5),
#                                                         slo_row.jsonl (result schema), sustain.{json,md}
#   slo_table                                          -> $OUT/slo_matrix.md (tables A and B of the report format)
# Nothing here is an official verdict: the evaluator's reference is not published.
slo_table() {
  if .venv/bin/python benchmarks/analysis/slo_matrix.py "$OUT" --excl-tiny > "$OUT/slo_matrix.md" 2> "$OUT/slo_matrix.err"; then
    _l analyse slo-matrix - - OK "$OUT/slo_matrix.md ($(wc -l < "$OUT/slo_matrix.md") lines)"
  else _l analyse slo-matrix - - SLO_ERROR "$(tail -1 "$OUT/slo_matrix.err" | cut -c1-200)"; fi
}
slo() { local name=$1 wl=$2 acc=$3; shift 3
  local d=$OUT/$name args=() r
  if [[ ! -f $d/summary.json ]]; then _l slo "$name" - - SLO_ERROR "no summary"; return 1; fi
  for r in "$@"; do
    if [[ -f "${r#*=}/summary.json" || -f "$(echo "${r#*=}" | sed 's/@cold$//')/summary.json" ]]; then args+=(--ref "$r")
    else _l slo "$name" "${r%%=*}" - SLO_ERROR "reference missing: ${r#*=}"; fi
  done
  [[ ${#args[@]} -eq 0 ]] && return 1
  local hw ver
  hw=$(.venv/bin/python -c "import json; print(json.load(open('$d/pod.json'))['gpu'].split(',')[0])" 2>/dev/null || echo unknown)
  ver=$(.venv/bin/python -c "import json; print(json.load(open('$d/provenance.json'))['config_name'])" 2>/dev/null || echo unknown)
  local acc_arg=(); [[ -f $acc/summary.json ]] && acc_arg=(--acc-ref "$acc")
  if ! .venv/bin/python benchmarks/evaluation/slo_eval.py "$d" "${args[@]}" "${acc_arg[@]}" \
        --label "version=$ver,hardware=$hw,workload=$wl" --json "$d/slo_eval.json" --report "$d/slo_report.md" \
        --schema-row "$d/slo_row.jsonl" --md > "$d/slo_eval.md" 2> "$d/slo_eval.err"; then
    _l slo "$name" - - SLO_ERROR "$(tail -1 "$d/slo_eval.err" | cut -c1-200)"; return 1; fi
  .venv/bin/python - "$d/slo_eval.json" <<'PY' | while IFS=$'\t' read -r ref verdict detail; do _l slo "$name" "$ref" "$verdict" EVALUATED "$detail"; done
import json, sys
j = json.load(open(sys.argv[1]))
a = j["accuracy"]
acc = "acc NOT MEASURED" if a is None else f"acc mean {a['mean_ratio']} min {a['min_ratio']}"
for name, r in j["references"].items():
    v = "ALL" if r["valid_qps"] > 0 else "PARTIAL"
    sens = " ".join(f"{m}:{c['joint_pass']}" for m, c in r.get("sensitivity", {}).get("both", {}).items())
    print(f"{name}\t{v}\tjoint {100 * r['joint_attainment']:.0f}% ttft_viol {r['ttft_violations']} tpot_viol "
          f"{r['tpot_violations']} worst_ttft {r['worst_ttft_ratio']} worst_tpot {r['worst_tpot_ratio']} "
          f"internal7x {'PASS' if r['internal']['pass'] else 'FAIL'} qps {r['raw_qps']} valid_qps {r['valid_qps']} "
          f"{acc} peak {j['peak_memory_GiB']} | joint pass at reference x m: {sens}")
PY
  # backlog / sustainability verdict of the run (official-client runs have no trace.json: arrivals from the seed)
  local sus=(); [[ -f $d/trace.json ]] || sus=(--official-sample)
  if .venv/bin/python benchmarks/evaluation/sustain.py "$d" --slo-eval "$d/slo_eval.json" "${sus[@]}" --json "$d/sustain.json" \
        > "$d/sustain.md" 2> "$d/sustain.err"; then
    _l analyse "$name-sustain" - - OK "$(tail -1 "$d/sustain.md" | cut -c1-300)"
  else _l analyse "$name-sustain" - - SLO_ERROR "$(tail -1 "$d/sustain.err" | cut -c1-200)"; fi
  local n=0
  for r in "$@"; do
    n=$((n + 1)); local rd=${r#*=}; [[ $rd == *@cold ]] && continue
    [[ -f $rd/summary.json ]] || continue
    .venv/bin/python benchmarks/analysis/slo_forensics.py "$d" "$rd" --json "$d/slo_forensics_$n.json" > "$d/slo_forensics_$n.txt" 2>&1
    _l analyse "$name-violations" "${r%%=*}" - OK "$(head -1 "$d/slo_forensics_$n.txt" | cut -c1-300)"
  done
}

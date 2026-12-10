# Helpers shared by the queue scripts of one pod session (source after lib_campaign.sh, lib_slo.sh, lib_image.sh).
# Budget marks are the POD'S AGE, not a script's start: the approved GPU time counts from pod creation, and several
# queue scripts share one session. Pod age = age of the container's PID 1 + POD_AGE_PAD_MIN (default 2: the pod is
# billed from creation, the container starts after the image pull).
#   age                     -> pod age in minutes
#   pod_within MIN WHAT     -> false (and a SKIPPED ledger line) once the pod is older than MIN minutes
#   art NAME IMAGE_ID       -> is $OUT/NAME a release-mode run of that image (artifact_check.py)
#   bundle_id BUNDLE        -> image id of a bundle
#   spec NAME               -> speculator counters of a run (vllm:spec_decode_* of metrics.prom)
#   kvsrc NAME              -> where prompt tokens came from (device cache / host tier) and host-tier traffic
#   jitstall NAME           -> kernels compiled while serving (vLLM's JIT monitor) and the JIT cache growth
#   shed NAME               -> overload-order counters of the SLO controller
#   kvpool NAME             -> "<tokens> <blocks>" of the KV pool the server reported
#   refline NAME            -> the reference TPOT line of a single-run directory against the controller's anchor
age() { echo $(( $(ps -o etimes= -p 1 | tr -dc '0-9') / 60 + ${POD_AGE_PAD_MIN:-2} )); }
pod_within() { local lim=$1 what=$2 a; a=$(age)
  if (( a >= lim )); then _l note "$what" - - SKIPPED "pod age ${a} min >= ${lim} min mark"; return 1; fi
  return 0; }
bundle_id() { python3 -I -S -c "import json; print(json.load(open('$1/manifest.json'))['image']['id'])"; }
art() { local r; r=$(.venv/bin/python benchmarks/evaluation/artifact_check.py "$OUT/$1" --image-id "$2" --json "$OUT/$1/artifact_check.json" 2>&1)
  _l analyse "$1-artifact" - - "$([[ $? -eq 0 ]] && echo OK || echo NOT_RELEASE_ARTIFACT)" "$(echo "$r" | tr '\n' ' ' | cut -c1-300)"; }
spec() { _l analyse "$1-spec" - - OK "$(grep -hE '^vllm:spec_decode_(num_drafts|num_draft_tokens|num_accepted_tokens|num_accepted_tokens_per_pos)_total' $OUT/$1/metrics.prom 2>/dev/null | sed -E 's/engine="0",model_name="[^"]*",?//; s/\{\}//; s/^vllm:spec_decode_//' | tr '\n' ' ' | cut -c1-400) | generation_tokens $(grep -hE '^vllm:generation_tokens_total' $OUT/$1/metrics.prom 2>/dev/null | awk '{print $NF}')"; }
kvsrc() { _l analyse "$1-kv" - - OK "$(grep -hE '^vllm:(prompt_tokens_total|prompt_tokens_cached_by_source_total|kv_offload_total_bytes_total|kv_offload_total_time_total)' $OUT/$1/metrics.prom 2>/dev/null | sed -E 's/engine="0",model_name="[^"]*",?//; s/\{\}//; s/^vllm://' | tr '\n' ' ' | cut -c1-500) | preempt lines $(grep -c 'Preempt\|preempt' $OUT/$1/server.log 2>/dev/null)"; }
jitstall() { _l analyse "$1-jit" - - OK "compiled while serving: $(grep -c 'JIT compilation during inference' $OUT/$1/server.log 2>/dev/null) ($(grep -o 'JIT compilation during inference: [A-Za-z0-9_]*' $OUT/$1/server.log 2>/dev/null | sed 's/.*: //' | sort | uniq -c | tr '\n' ' ' | cut -c1-200)) cache $(cat $OUT/$1/jit_cache.json 2>/dev/null | tr -d '\n' | cut -c1-120)"; }
shed() { _l analyse "$1-order" - - OK "$(grep -o "slo: kappa=[0-9.]* stats={[^}]*}" $OUT/$1/server.log | tail -1 | grep -oE "'(shed_[a-z_]+|edf_reorders)': [0-9]+" | tr '\n' ' ')"; }
kvpool() { local t b
  t=$(grep -o "GPU KV cache size: [0-9,]* tokens" $OUT/$1/server.log 2>/dev/null | tail -1 | tr -dc '0-9')
  b=$(grep -o "Extended KV cache to [0-9]* blocks" $OUT/$1/server.log 2>/dev/null | tail -1 | tr -dc '0-9')
  echo "${t:-0} ${b:-0}"; }
refline() { _l analyse "$1-line" - - OK "$(.venv/bin/python benchmarks/analysis/ref_line.py $OUT/$1 --config "$(cfg production/submission.yaml)" 2>&1 | tr '\n' ' ' | cut -c1-300)"; }

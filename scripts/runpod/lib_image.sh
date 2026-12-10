# Image-overlay helpers for queue scripts (source after lib_campaign.sh). The pod's root filesystem is the image's
# base; scripts/runpod/image_overlay_apply.sh lays the image's own layers over it and verifies every file, and
# scripts/runpod/pod_image_bench.sh starts the server from `env -i` with the image ENV / ENTRYPOINT / config
# (docs/status/release_artifact_validation.md). Runs filed by `irun` are runs of the IMAGE, not of a source install.
#   irun NAME BUNDLE CLIENT [pod_image_bench.sh options: --warm --uid N --config ABS_PATH --trace]
#     same ledger semantics as `run` (OK / FAIL / INCOMPLETE / MISMATCH / REUSED). The overlay is (re)applied and
#     verified before every run: lib_campaign.sh pip-installs the source when it is sourced, and a run of another
#     image may have been in between.
#   cfg PATH_UNDER_CONFIGS -> absolute config path on the pod (for --config: an ARM, not the release configuration)
cfg() { echo "/root/hermes/configs/$1"; }
irun() { local name=$1 bundle=$2 client=$3; shift 3
  local dir=$OUT/$name tag="image:$(basename "$bundle")${*:+ $*}"
  if ok_in_ledger "$name"; then _l run "$name" "$tag" "$client" REUSED "$dir"; return 0; fi
  rm -rf "$dir"; mkdir -p "$(dirname "$dir")"; echo "$(date +%T) == $name ($tag, $client)"
  if ! scripts/runpod/image_overlay_apply.sh "$bundle" > "$dir.overlay.log" 2>&1; then
    _l run "$name" "$tag" "$client" FAIL "overlay not applied: $(tail -1 "$dir.overlay.log" | cut -c1-240)"; return 1
  fi
  # the campaign shell's tracing variables never reach the server (pod_image_bench.sh starts it from env -i)
  scripts/runpod/pod_image_bench.sh "$@" "$bundle" "$dir" "$client" > "$dir.log" 2>&1; local rc=$?
  cp "$dir.overlay.log" "$dir/overlay_apply.log" 2>/dev/null
  _file_run "$name" "$tag" "$client" "$dir" "$rc"
}
# started NAME -> one ledger line with the start-up facts of an image run (readiness time, JIT cache, model_ro)
started() { local d=$OUT/$1
  _l analyse "$1-start" - - OK "$(grep -h -oE 'startup_s=[0-9]+' "$d/ready.json" 2>/dev/null | tail -1) $(tr -d '\n' < "$d/jit_cache.json" 2>/dev/null | cut -c1-120) $(grep -h -m1 '^model_ro:' "$OUT/$1.log" 2>/dev/null) $(grep -h -m1 -oE 'OVERLAY OK image=[^ ]+ files=[0-9]+' "$d/overlay_apply.log" 2>/dev/null)"
}
# elapsed_min -> minutes since this queue script started (T0 is set by the script); past LIMIT the optional blocks
# are skipped so that the release-deciding ones always fit the approved GPU time
elapsed_min() { echo $(( ($(date +%s) - ${T0:?T0 not set}) / 60 )); }
within() { local lim=$1 what=$2; local e; e=$(elapsed_min)
  if (( e >= lim )); then _l note "$what" - - SKIPPED "elapsed ${e} min >= ${lim} min budget of this block"; return 1; fi
  return 0; }

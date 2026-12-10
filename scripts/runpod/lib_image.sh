# Image-overlay helpers for queue scripts (source after lib_campaign.sh, which sources lib_ledger.sh). The pod's root
# filesystem is the image's base; scripts/runpod/image_overlay_apply.sh lays the image's own layers over it and
# verifies every file, and scripts/runpod/pod_image_bench.sh starts the server from `env -i` with the image ENV /
# ENTRYPOINT / baked-in config (docs/status/release_artifact_validation.md). Runs filed by `irun` are runs of the
# IMAGE, not of a source install.
#   irun NAME BUNDLE CLIENT [pod_image_bench.sh options: --warm --uid N --config ABS_PATH --trace]
#     ledger semantics of `run_image` (OK / FAIL / INCOMPLETE / MISMATCH / REUSED), directory $OUT/NAME. The overlay
#     is (re)applied and verified before every run: lib_campaign.sh pip-installs the source when it is sourced, and a
#     run of another image may have been in between. Apply is strict first; when the only refusal is "site drift"
#     (the pod's setup added python modules the base image does not have) it is repeated with --allow-site-drift
#     and the drift is filed in the ledger once per bundle: such a run is still the image's files, on a python
#     environment that is not exactly the base (reported, never silent).
#   cfg PATH_UNDER_CONFIGS -> absolute config path on the pod (for --config: an ARM, not the release configuration)
#   started NAME           -> one ledger line with the start-up facts of an image run
#   within MIN WHAT        -> false (and a SKIPPED ledger line) once the queue is past MIN minutes (T0 = queue start)
source /root/hermes/scripts/runpod/image_overlay_ledger.sh
cfg() { echo "/root/hermes/configs/$1"; }
_overlay() { local bundle=$1 log=$2
  if scripts/runpod/image_overlay_apply.sh "$bundle" > "$log" 2>&1; then return 0; fi
  if grep -q -- "--allow-site-drift" "$log"; then
    cp "$log" "$log.strict"
    if scripts/runpod/image_overlay_apply.sh "$bundle" --allow-site-drift > "$log" 2>&1; then
      if ! grep -q "^LEDGER.*overlay-drift.*$(basename "$bundle")" "$LEDGER" 2>/dev/null; then
        _l note overlay-drift "image:$(basename "$bundle")" - RECORDED "$(grep -m1 -oE 'site_drift=[0-9]+' "$log") $(grep -iE 'extra|missing' "$log.strict" | head -3 | tr '\n' ' ' | cut -c1-240)"
      fi
      return 0
    fi
  fi
  return 1
}
irun() { local name=$1 bundle=$2 client=$3; shift 3
  local dir=$OUT/$name
  if ! ok_in_ledger "$name"; then
    mkdir -p "$OUT"
    if ! _overlay "$bundle" "$OUT/$name.overlay.log"; then
      _l run "$name" "image:$(basename "$bundle")${*:+ $*}" "$client" FAIL "overlay not applied: $(tail -1 "$OUT/$name.overlay.log" | cut -c1-240)"
      return 1
    fi
  fi
  # the campaign shell's tracing variables never reach the server (pod_image_bench.sh starts it from env -i)
  run_image "$name" "$dir" "$bundle" "$client" "$@"; local rc=$?
  [[ -f $OUT/$name.overlay.log && -d $dir ]] && cp "$OUT/$name.overlay.log" "$dir/overlay_apply.log"
  return $rc
}
started() { local d=$OUT/$1
  _l analyse "$1-start" - - OK "$(python3 -I -S -c "
import json
p = json.load(open('$d/provenance.json'))
print('mode', p.get('mode'), 'startup_s', p.get('startup_s'), 'image', str(p.get('image_id'))[:19], 'config', p.get('config_name'), 'model_ro', p.get('model_ro'))" 2>&1 | cut -c1-200) jit $(cat "$d/jit_cache.json" 2>/dev/null | tr -d '\n ' | cut -c1-90) $(grep -h -m1 -oE 'OVERLAY OK image=[^ ]+ files=[0-9]+( site_drift=[0-9]+)?' "$d/overlay_apply.log" 2>/dev/null)"
}
elapsed_min() { echo $(( ($(date +%s) - ${T0:?T0 not set}) / 60 )); }
within() { local lim=$1 what=$2; local e; e=$(elapsed_min)
  if (( e >= lim )); then _l note "$what" - - SKIPPED "elapsed ${e} min >= ${lim} min mark of this block"; return 1; fi
  return 0; }

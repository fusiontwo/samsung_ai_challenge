#!/usr/bin/env bash
# Everything that must hold before asking the user to approve a submission. Never pushes.
# Usage: scripts/release_check.sh IMAGE
# Env:   FINAL_SUITE_DIR (q42 results from the exact image on an A100, includes all six required runs),
#        CAND_RESULT (official-client result dir of IMAGE ITSELF on an A100: pod_image_bench.sh release mode),
#        REF_RESULT (BF16/BF16 reference of the same task set: accuracy),
#        SINGLE_RESULT (the SLO reference: per-request single-run values the limits are 10x of. Official definition,
#        Q&A relayed 2026-12-10: the organizers' Baseline = stock vLLM BF16, NO 24 GiB cap, every request alone and
#        COLD, same GPU -> configs/baseline/ref_bf16_uncapped_cold.yaml; normally the same directory as REF_RESULT.
#        An own or a warm single run is diagnostic only), DEV_CONFIG (dev GPUs only; makes the check NOT releasable)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
IMAGE="$1"
OUT="$ROOT/artifacts/release_check/$(date +%Y%m%d-%H%M%S)"; mkdir -p "$OUT"
status=0
step() { echo "== $1"; }
note() { echo "$1" | tee -a "$OUT/summary.txt"; }

step "unit + compliance tests"
if "$ROOT/.venv/bin/python" -m pytest -q "$ROOT/tests/unit" "$ROOT/tests/compliance" > "$OUT/pytest.txt" 2>&1; then note "PASS tests"; else note "FAIL tests"; status=1; fi

step "git state"
if [[ -z "$(git -C "$ROOT" status --porcelain -- . ':!artifacts/release_check' ':!artifacts/validate' ':!artifacts/submissions')" ]]; then note "PASS git clean @ $(git -C "$ROOT" rev-parse --short HEAD)"
else note "FAIL git working tree dirty (release must be reproducible from a commit)"; status=1; fi
lbl=$(docker image inspect -f '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMAGE" 2>/dev/null)
if [[ "$lbl" == "$(git -C "$ROOT" rev-parse HEAD)" ]]; then note "PASS image built from HEAD ($lbl)"
else note "FAIL image revision label '$lbl' != HEAD"; status=1; fi

step "image validation"
if "$ROOT/scripts/validate_image.sh" "$IMAGE" > "$OUT/validate.txt" 2>&1; then note "PASS validate-image"; else note "FAIL validate-image (see validate.txt)"; status=1; fi

step "performance gates"
if [[ -n "${FINAL_SUITE_DIR:-}" ]]; then
  img_id=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null)
  if "$ROOT/.venv/bin/python" "$ROOT/benchmarks/evaluation/final_run_gate.py" --suite "$FINAL_SUITE_DIR" \
        --image-id "$img_id" --json "$OUT/final_suite.json" > "$OUT/final_suite.txt" 2>&1; then
    note "PASS A100 final suite"
  else note "FAIL A100 final suite (see final_suite.txt)"; status=1; fi
elif [[ -n "${DEV_CONFIG:-}" ]]; then
  note "BLOCKED gates: DEV_CONFIG set (non-A100 host) - this check cannot release"; status=1
elif [[ -n "${CAND_RESULT:-}" && -n "${REF_RESULT:-}" && -n "${SINGLE_RESULT:-}" ]]; then
  gpu=$(python3 -c "import json;print(json.load(open('$CAND_RESULT/gpu_mem.json'))['device'])" 2>/dev/null)
  [[ "$gpu" == *A100* ]] || { note "FAIL candidate result not from an A100 ($gpu)"; status=1; }
  # config fidelity: every feature the candidate's config requested must have been active in the measured server
  # (2026-12-10: the pod's source install ran without EMB-SO while the image runs with it)
  if fc=$("$ROOT/.venv/bin/python" "$ROOT/benchmarks/evaluation/feature_check.py" "$CAND_RESULT" --strict --no-write 2>&1); then
    note "PASS candidate result measures its config ($(echo "$fc" | head -1 | sed 's/^.*: features //'))"
  else note "FAIL candidate result does not measure its config: $(echo "$fc" | tr '\n' ' ' | sed 's/^.*: features //' | cut -c1-300)"; status=1; fi
  # artifact identity (defect D8): the result must be a release-mode run of THIS image (image-overlay on a pod or a
  # docker run; no config override, no tracing, start within the evaluator's 900 s), not of a source install
  img_id=$(docker image inspect -f '{{.Id}}' "$IMAGE" 2>/dev/null)
  if ac=$("$ROOT/.venv/bin/python" "$ROOT/benchmarks/evaluation/artifact_check.py" "$CAND_RESULT" --image-id "$img_id" \
          --json "$OUT/artifact_check.json" 2>&1); then
    note "PASS candidate result is a release-mode run of this image ($(echo "$ac" | head -1 | sed 's/^ARTIFACT OK //' | cut -c1-200))"
    echo "$ac" | sed -n 's/^  note: /NOTE artifact: /p' | while read -r l; do note "$l"; done
  else note "FAIL candidate result is not a release-mode run of this image: $(echo "$ac" | tr '\n' ' ' | cut -c1-400)"; status=1; fi
  for mode in official internal; do
    flag=$([[ $mode == internal ]] && echo --internal)
    "$ROOT/.venv/bin/python" "$ROOT/benchmarks/evaluation/gates.py" "$CAND_RESULT" --ref "$REF_RESULT" --single "$SINGLE_RESULT" \
      $flag --out "$OUT/gates_$mode.json" > /dev/null
    v=$(python3 -c "import json;print(json.load(open('$OUT/gates_$mode.json'))['verdict'])")
    note "$([[ $v == VALID ]] && echo PASS || echo FAIL) gates ($mode thresholds): $v"
    [[ $v == VALID ]] || status=1
  done
else
  note "BLOCKED gates: CAND_RESULT/REF_RESULT/SINGLE_RESULT not given"; status=1
fi

echo; cat "$OUT/summary.txt"
echo "image id: $(docker image inspect -f '{{.Id}}' "$IMAGE")"
(( status == 0 )) && echo "RELEASE-CHECK PASS (still requires explicit user approval before any push)" || echo "RELEASE-CHECK NOT PASSED"
exit $status

#!/usr/bin/env bash
# Local proof that "base container + image_overlay_apply.sh" equals a container of the real image (host side, CPU
# only: no --gpus, --network none, --pull never, the server is never started, nothing is pushed).
#
# Usage: scripts/release/overlay_equivalence_proof.sh BUNDLE_A BUNDLE_B OUT_DIR
#   BUNDLE_A / BUNDLE_B: image_manifest.py bundles of two images on the same base (A = the candidate, B = another
#   release, e.g. hermes:v1.3.2-rc1 and hermes:v1.3.0); both images and the base must be in the local docker.
#
# Cases, each one line "PROOF <case> PASS|FAIL <detail>":
#   apply-A           fresh base container -> apply A -> every entry of A's image-defined trees equals the real image
#   sha256sum-A       coreutils `sha256sum -c files.sha256` in the overlaid container (independent of our verifier)
#   docker-diff-A     `docker diff` of the base container: the changed paths are exactly A's own-layer paths
#   idempotent-A      second apply: same line, same files
#   entrypoints-A     vLLM plugin entry points as the real image reports them
#   dry-run-A         `python3 -m hermes.server.launch --config $HERMES_CONFIG --dry-run` with the image ENV: same
#                     output as in the real image
#   switch A->B->A    apply B (compare with real B), apply A again (compare with real A)
#   pip-first         real `pip install` of this checkout's source + stale dist-info / console script / editable hook
#                     / modified and extra files -> verify must FAIL -> apply A -> equals the real image
#   remove            image_overlay_apply.sh --remove -> the base again (docker diff: nothing added or deleted),
#                     then apply A again
#   refuse-nonbase    a modified vLLM file in the base -> apply must refuse and change nothing; a foreign module in
#                     site-packages -> refused unless --allow-site-drift
#   bundle-tools      apply with the copies in BUNDLE/tools (no repo checkout), as on a bare base container
# Containers are named overlay-test-* and removed at exit. Exit 0 only when every case passes.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ $# -eq 3 ]] || { sed -n '5,7p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
A="$(cd "$1" && pwd)"; B="$(cd "$2" && pwd)"; OUT="$3"
mkdir -p "$OUT" && OUT="$(cd "$OUT" && pwd)" || exit 2
LIB="$ROOT/scripts/release/image_overlay.py"
jget() { python3 -I -c 'import json,sys; d=json.load(open(sys.argv[1]+"/manifest.json"))
for k in sys.argv[2].split("."): d=d[k]
print(d if isinstance(d,str) else " ".join(d))' "$1" "$2"; }
IMG_A="$(jget "$A" image.ref)"; IMG_B="$(jget "$B" image.ref)"; BASE="$(jget "$A" base.ref)"
ID_A="$(jget "$A" image.id)"; ID_B="$(jget "$B" image.id)"
[[ "$(jget "$A" base.id)" == "$(jget "$B" base.id)" ]] || { echo "PROOF setup FAIL the two bundles have different bases"; exit 2; }
C="overlay-test-base-$$"
FAILS=0
res() { local name=$1 ok=$2; shift 2; if [[ $ok -eq 0 ]]; then echo "PROOF $name PASS $*"; else echo "PROOF $name FAIL $*"; FAILS=$((FAILS + 1)); fi; }
cleanup() { docker rm -f "$C" > /dev/null 2>&1; }
trap cleanup EXIT
LOG="$OUT/proof.log"; : > "$LOG"
exec > >(tee -a "$LOG") 2>&1
echo "# $(date -u +%FT%TZ) A=$IMG_A ($ID_A) B=$IMG_B ($ID_B) base=$BASE host docker $(docker version --format '{{.Server.Version}}')"

# --- references: the image-defined trees as a container of each REAL image has them
ref_probe() { # bundle image tag
  python3 -I -c 'import json,sys; m=json.load(open(sys.argv[1]+"/manifest.json"))
json.dump({"trees": sorted(set(m["owned_roots"])|set(m["opaque"]))}, open(sys.argv[2],"w"))' "$1" "$OUT/req_$3.json"
  docker run --rm --name "overlay-test-ref-$$-$3" --pull never --network none --read-only --entrypoint python3 \
    -v "$LIB:/ovl/image_overlay.py:ro" -v "$OUT/req_$3.json:/ovl/req.json:ro" "$2" -I -S -B /ovl/image_overlay.py probe /ovl/req.json \
    > "$OUT/ref_$3.json"
}
ref_probe "$A" "$IMG_A" A || { echo "PROOF setup FAIL reference probe of $IMG_A"; exit 2; }
ref_probe "$B" "$IMG_B" B || { echo "PROOF setup FAIL reference probe of $IMG_B"; exit 2; }

# --- the "pod": a container of the BASE image, no GPU, no network, entrypoint replaced by sleep
docker run -d --name "$C" --pull never --network none --entrypoint sleep "$BASE" infinity > /dev/null || { echo "PROOF setup FAIL cannot start a base container"; exit 2; }
docker exec "$C" mkdir -p /ovl/repo/scripts/runpod
docker cp "$A" "$C:/ovl/A" > /dev/null && docker cp "$B" "$C:/ovl/B" > /dev/null \
  && docker cp "$ROOT/scripts/release" "$C:/ovl/repo/scripts/release" > /dev/null \
  && docker cp "$ROOT/scripts/runpod/image_overlay_apply.sh" "$C:/ovl/repo/scripts/runpod/" > /dev/null \
  && docker cp "$OUT/req_A.json" "$C:/ovl/req_A.json" > /dev/null && docker cp "$OUT/req_B.json" "$C:/ovl/req_B.json" > /dev/null \
  || { echo "PROOF setup FAIL docker cp"; exit 2; }
APPLY=/ovl/repo/scripts/runpod/image_overlay_apply.sh
apply() { docker exec "$C" "$APPLY" "/ovl/$1" --quiet; }
cmp_live() { # X tag -> compare the live trees with the real image X; prints the summary line
  docker exec "$C" python3 -I -S /ovl/repo/scripts/release/image_overlay.py probe "/ovl/req_$1.json" > "$OUT/live_$2.json" \
    && python3 -I "$LIB" compare "$OUT/ref_$1.json" "$OUT/live_$2.json" --ignore /opt/hermes/OVERLAY_IMAGE_ID | tail -4
}

# 1. apply A on the fresh base
line="$(apply A 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line" == "OVERLAY OK image=$ID_A files="* ]]; res apply-A.line $? "$line"
s="$(cmp_live A apply_A)"; rc=$?; res apply-A.equal $rc "$s"
[[ "$(docker exec "$C" cat /opt/hermes/OVERLAY_IMAGE_ID)" == "$ID_A" ]]; res apply-A.marker $? "/opt/hermes/OVERLAY_IMAGE_ID"

# 2. independent re-check with coreutils
s="$(docker exec "$C" sha256sum -c --quiet /ovl/A/files.sha256 2>&1 | tail -3)"; rc=${PIPESTATUS[0]}
res sha256sum-A $rc "$(grep -c . "$A/files.sha256") files ${s:+($s)}"

# 3. nothing else changed: docker's own view of what differs from the base image
docker diff "$C" > "$OUT/docker_diff_A.txt"
s="$(python3 -I - "$A" "$OUT/docker_diff_A.txt" <<'PY'
import json, sys
m = json.load(open(sys.argv[1] + "/manifest.json"))
own = {e["path"] for e in m["own_paths"]}
allowed_prefix = ("/ovl", "/var/lib/hermes-image-overlay")   # the bundle copy and the tool's state file
allowed = {"/opt/hermes/OVERLAY_IMAGE_ID", "/var", "/var/lib"}
seen, bad = set(), []
for ln in open(sys.argv[2]):
    kind, p = ln[0], ln[2:].rstrip("\n")
    if p in allowed or p.startswith(allowed_prefix):
        continue
    seen.add(p)
    if kind == "D" or p not in own:
        bad.append(ln.strip())
missing = sorted(p for p in own if p not in seen and not any(e["path"] == p and e["kind"] == "dir" and e["in_base"] for e in m["own_paths"]))
print(f"changed={len(seen)} own_paths={len(own)} unexpected={len(bad)} own_not_reported={len(missing)} {bad[:5]} {missing[:5]}")
sys.exit(1 if bad or missing else 0)
PY
)"; rc=$?; res docker-diff-A $rc "$s"

# 4. idempotent
line2="$(apply A 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line2" == "$line" ]]; res idempotent-A.line $? "$line2"
s="$(cmp_live A apply_A2)"; rc=$?; res idempotent-A.equal $rc "$s"

# 5. entry points and launcher dry-run with the image environment, against the real image
EP='from importlib.metadata import entry_points as e; print(sorted((p.group, p.name, p.value) for p in e() if "hermes" in p.value))'
ref_ep="$(docker run --rm --name "overlay-test-ep-$$" --pull never --network none --entrypoint python3 "$IMG_A" -c "$EP" 2>/dev/null | tail -1)"
live_ep="$(docker exec "$C" python3 -c "$EP" 2>/dev/null | tail -1)"
[[ -n "$ref_ep" && "$ref_ep" == "$live_ep" ]]; res entrypoints-A $? "$live_ep"
CFG_A="$(python3 -I -c 'import json,sys; print(dict(kv.partition("=")[::2] for kv in json.load(open(sys.argv[1]+"/manifest.json"))["config"]["Env"])["HERMES_CONFIG"])' "$A")"
WD_A="$(jget "$A" config.WorkingDir)"
docker run --rm --name "overlay-test-dry-$$" --pull never --network none --entrypoint python3 "$IMG_A" \
  -m hermes.server.launch --config "$CFG_A" --dry-run > "$OUT/dryrun_ref_A.txt" 2>&1; rc_ref=$?
# the overlaid container gets the environment pod_image_bench.sh builds (image ENV + HOME + HOSTNAME + evaluator)
docker exec "$C" python3 -I -S /ovl/repo/scripts/release/image_overlay.py env /ovl/A --out /ovl/env_A --hostname overlay-test > /dev/null
docker exec -w "$WD_A" "$C" bash -c 'mapfile -d "" E < /ovl/env_A/image_env.0; exec env -i "${E[@]}" python3 -m hermes.server.launch --config "$1" --dry-run' _ "$CFG_A" \
  > "$OUT/dryrun_live_A.txt" 2>&1; rc_live=$?
# The `host kv tier` line prints the host's free memory at that instant (MemAvailable, cgroup usage): two runs of
# the SAME container differ there. Those numbers are masked; every other character must be identical.
mask() { sed -E 's/"(allowed_GiB|cgroup_usage|mem_available|usable|shm_free)": -?[0-9.e+]+/"\1": N/g; s/only -?[0-9.]+ GiB/only N GiB/' "$1"; }
if [[ $rc_ref -eq 0 && $rc_live -eq 0 ]] && cmp -s <(mask "$OUT/dryrun_ref_A.txt") <(mask "$OUT/dryrun_live_A.txt"); then
  res dry-run-A 0 "identical ($(wc -l < "$OUT/dryrun_ref_A.txt") lines, sha256 $(mask "$OUT/dryrun_ref_A.txt" | sha256sum | cut -c1-16); raw files differ in $(diff "$OUT/dryrun_ref_A.txt" "$OUT/dryrun_live_A.txt" | grep -c '^<') line(s): live host-memory numbers of the host kv tier line, masked)"
else
  res dry-run-A 1 "rc image=$rc_ref overlay=$rc_live, $(diff <(mask "$OUT/dryrun_ref_A.txt") <(mask "$OUT/dryrun_live_A.txt") | grep -c '^[<>]') differing lines after masking (dryrun_*_A.txt)"
fi

# 6. switching A -> B -> A must leave exactly each image's files
line="$(apply B 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line" == "OVERLAY OK image=$ID_B files="* ]]; res switch-A-B.line $? "$line"
s="$(cmp_live B switch_B)"; rc=$?; res switch-A-B.equal $rc "$s"
s="$(docker exec "$C" sha256sum -c --quiet /ovl/B/files.sha256 2>&1 | tail -3)"; rc=${PIPESTATUS[0]}; res switch-A-B.sha256sum $rc "$(grep -c . "$B/files.sha256") files"
line="$(apply A 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line" == "OVERLAY OK image=$ID_A files="* ]]; res switch-B-A.line $? "$line"
s="$(cmp_live A switch_A)"; rc=$?; res switch-B-A.equal $rc "$s"
docker diff "$C" | grep -v '^. /ovl\|^. /var\|/opt/hermes/OVERLAY_IMAGE_ID' | sort > "$OUT/docker_diff_ABA.txt"
grep -v '^. /ovl\|^. /var\|/opt/hermes/OVERLAY_IMAGE_ID' "$OUT/docker_diff_A.txt" | sort | cmp -s - "$OUT/docker_diff_ABA.txt"
res switch-A-B-A.docker-diff $? "docker diff after A->B->A equals docker diff after A ($(wc -l < "$OUT/docker_diff_ABA.txt") paths)"

# 7. pip-installed source first (what lib_campaign.sh does on a pod), plus other leftovers of a source install
SITE="$(jget "$A" python.site_dir)"
docker exec "$C" mkdir -p /root/hermes && docker cp "$ROOT/pyproject.toml" "$C:/root/hermes/" > /dev/null && docker cp "$ROOT/src" "$C:/root/hermes/src" > /dev/null
docker exec "$C" python3 -m pip install -q --no-deps --no-build-isolation --root-user-action=ignore /root/hermes > "$OUT/pip_install.txt" 2>&1
res pip-first.pip-install $? "pip install of this checkout's source in the base container ($(tail -1 "$OUT/pip_install.txt" | cut -c1-80))"
docker exec "$C" bash -c "
  set -e
  echo '# modified by a source install' >> $SITE/hermes/__init__.py
  echo 'x = 1' > $SITE/hermes/extra_from_source.py
  mkdir -p $SITE/hermes/stale_pkg && echo 'y = 2' > $SITE/hermes/stale_pkg/mod.py
  echo stale > /opt/hermes/configs/production/stale.yaml
  mkdir -p $SITE/hermes_serving-9.9.9.dist-info
  printf 'hermes/__init__.py,,\n../../../bin/hermes-stale-script,,\nhermes_serving-9.9.9.dist-info/RECORD,,\n' > $SITE/hermes_serving-9.9.9.dist-info/RECORD
  printf '[vllm.general_plugins]\nstale = hermes.stale:register\n' > $SITE/hermes_serving-9.9.9.dist-info/entry_points.txt
  printf '#!/bin/sh\necho stale\n' > /usr/local/bin/hermes-stale-script && chmod 755 /usr/local/bin/hermes-stale-script
  echo /root/hermes/src > $SITE/__editable__.hermes_serving-9.9.9.pth
"; res pip-first.setup $? "modified __init__.py, extra module + package, stale config, dist-info 9.9.9 with console script, editable .pth"
s="$(docker exec "$C" python3 -I -S /ovl/repo/scripts/release/image_overlay.py verify /ovl/A 2>&1)"; rc=$?
[[ $rc -ne 0 ]]; res pip-first.verify-detects $? "verify rc=$rc: $(echo "$s" | head -1 | cut -c1-110)"
line="$(apply A 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line" == "OVERLAY OK image=$ID_A files="* ]]; res pip-first.apply $? "$line"
s="$(cmp_live A pip_A)"; rc=$?; res pip-first.equal $rc "$s"
s="$(docker exec "$C" bash -c "ls -d /usr/local/bin/hermes-stale-script $SITE/hermes_serving-9.9.9.dist-info $SITE/__editable__.hermes_serving-9.9.9.pth $SITE/hermes/extra_from_source.py /opt/hermes/configs/production/stale.yaml 2>/dev/null | wc -l")"
[[ "$s" == "0" ]]; res pip-first.leftovers $? "$s stale paths left"
live_ep="$(docker exec "$C" python3 -c "$EP" 2>/dev/null | tail -1)"
[[ "$ref_ep" == "$live_ep" ]]; res pip-first.entrypoints $? "$live_ep"
docker diff "$C" | grep -v '^. /ovl\|^. /var\|/opt/hermes/OVERLAY_IMAGE_ID\|^. /root\|^. /tmp' | sort > "$OUT/docker_diff_pip.txt"
s="$(grep -v '^. /ovl\|^. /var\|/opt/hermes/OVERLAY_IMAGE_ID\|^. /root\|^. /tmp' "$OUT/docker_diff_A.txt" | sort | diff - "$OUT/docker_diff_pip.txt" | grep '^[<>]' | head -5)"
[[ -z "$s" ]]; res pip-first.docker-diff $? "docker diff after pip + apply equals docker diff after A (outside /root, /tmp) ${s:+: $s}"

# 7b. remove: back to the base (needed before a source-install run on the same pod), then apply again
line="$(docker exec "$C" "$APPLY" --remove --quiet 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line" == "OVERLAY REMOVED image=$ID_A paths="* ]]; res remove.line $? "$line"
s="$(docker diff "$C" | grep -v '^. /ovl\|^. /root\|^. /tmp\|^. /var' | grep -v '^C ' | head -5)"
left="$(docker exec "$C" bash -c "ls -d /opt/hermes $SITE/hermes $SITE/hermes_serving* /var/lib/hermes-image-overlay/state.json 2>/dev/null | wc -l")"
[[ -z "$s" && "$left" == "0" ]]; res remove.base-restored $? "docker diff: no added or deleted path outside /ovl /root /tmp /var; /opt/hermes, the package, its dist-info and the state file are gone ($left left) ${s:+: $s}"
line="$(apply A 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line" == "OVERLAY OK image=$ID_A files="* ]]; res remove.reapply $? "$line"
s="$(cmp_live A reapply_A)"; rc=$?; res remove.reapply-equal $rc "$s"

# 8. the bundle's own tool copies (no repo checkout on the machine)
line="$(docker exec "$C" /ovl/A/tools/image_overlay_apply.sh /ovl/A --quiet 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line" == "OVERLAY OK image=$ID_A files="* ]]; res bundle-tools $? "$line"

# 9. a root filesystem that is not the base must be refused before anything is written
VLLM_FILE="$SITE/vllm/version.py"
docker exec "$C" bash -c "echo '# patched' >> $VLLM_FILE"
before="$(docker exec "$C" stat -c %Y /var/lib/hermes-image-overlay/state.json)"
s="$(apply B 2>&1)"; rc=$?
after="$(docker exec "$C" stat -c %Y /var/lib/hermes-image-overlay/state.json)"
[[ $rc -eq 1 && "$s" == *"base file differs: $VLLM_FILE"* && "$before" == "$after" && "$(docker exec "$C" cat /opt/hermes/OVERLAY_IMAGE_ID)" == "$ID_A" ]]
res refuse-nonbase $? "rc=$rc $(echo "$s" | grep -m1 'base file differs' | cut -c1-110); image id on disk still A"
docker exec "$C" sed -i '$ d' "$VLLM_FILE"   # take the appended line away again: the base file is itself again
docker exec "$C" touch "$SITE/foreign_module.py"
s="$(apply A 2>&1)"; rc=$?
[[ $rc -eq 1 && "$s" == *"+$SITE/foreign_module.py"* ]]; res refuse-site-drift $? "rc=$rc $(echo "$s" | grep -m1 'differ from the base' | cut -c1-120)"
line="$(docker exec "$C" "$APPLY" /ovl/A --quiet --allow-site-drift 2>&1)"; rc=$?
[[ $rc -eq 0 && "$line" == "OVERLAY OK image=$ID_A files="*" site_drift=1" ]]; res allow-site-drift $? "$line"

echo "PROOF SUMMARY fails=$FAILS log=$LOG"
[[ $FAILS -eq 0 ]]

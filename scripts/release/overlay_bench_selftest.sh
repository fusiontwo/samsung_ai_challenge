#!/usr/bin/env bash
# CPU-only self-test of scripts/runpod/pod_image_bench.sh (host side; no GPU, no network, the real server is never
# brought up: there is no GPU in the container).
#
# Why: pod_image_bench.sh can only run for real on a pod, and pod time is paid for. Everything around the server
# (environment from `env -i`, cwd, argv, /model handling, cache state, uid switch, readiness, provenance, config
# override, trace flag, refusals) is exercised here in a container of the BASE image with the bundle applied and
# the image's Entrypoint replaced, in a COPY of the bundle, by a stub HTTP server that prints what it was given.
#
# Usage: scripts/release/overlay_bench_selftest.sh BUNDLE OUT_DIR
# One line per check: "SELFTEST <case> PASS|FAIL <detail>". Exit 0 only when all pass.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
[[ $# -eq 2 ]] || { sed -n '10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//' >&2; exit 2; }
A="$(cd "$1" && pwd)"; OUT="$2"
mkdir -p "$OUT" && OUT="$(cd "$OUT" && pwd)" || exit 2
BASE="$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]+"/manifest.json"))["base"]["ref"])' "$A")"
ID_A="$(python3 -I -c 'import json,sys; print(json.load(open(sys.argv[1]+"/manifest.json"))["image"]["id"])' "$A")"
C="overlay-test-bench-$$"
FAILS=0
res() { local name=$1 ok=$2; shift 2; if [[ $ok -eq 0 ]]; then echo "SELFTEST $name PASS $*"; else echo "SELFTEST $name FAIL $*"; FAILS=$((FAILS + 1)); fi; }
cleanup() { docker rm -f "$C" > /dev/null 2>&1; }
trap cleanup EXIT
exec > >(tee "$OUT/selftest.log") 2>&1
echo "# $(date -u +%FT%TZ) bundle=$A image=$ID_A base=$BASE"

cat > "$OUT/stub_server.py" <<'PY'
#!/usr/bin/python3 -IS
"""Stands in for the image's Entrypoint in the self-test: prints what it was started with, then answers the
readiness probe (GET /v1/models, POST /v1/completions as a one-token stream)."""
import http.server, json, os, sys
# the environment block exactly as exec passed it (os.environ would add LC_CTYPE: the interpreter coerces the C locale)
env0 = dict(kv.split("=", 1) for kv in open("/proc/self/environ").read().split("\0") if kv)
info = {"env": env0, "cwd": os.getcwd(), "uid": os.getuid(), "gid": os.getgid(), "groups": os.getgroups(),
        "argv": sys.argv, "stdin": os.readlink("/proc/self/fd/0"), "sid_is_pid": os.getsid(0) == os.getpid(),
        "model_readable": os.access("/model/config.json", os.R_OK), "model_writable": os.access("/model/config.json", os.W_OK),
        "old_cache_present": os.path.exists("/tmp/.cache/decoy")}
print("[stub] " + json.dumps(info, sort_keys=True), flush=True)
try:  # two entries in the Triton cache directory the entrypoint would use (one hidden): jit_cache.json must count 2
    os.makedirs("/tmp/.cache/triton", exist_ok=True)
    for n in ("kernel_a", ".hermes_prewarm_marker"):
        open("/tmp/.cache/triton/" + n, "w").close()
except OSError:  # warm run under another uid: /tmp/.cache belongs to root, the directory stays absent (-> null)
    pass
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, body, ctype="application/json"):
        self.send_response(200); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)
    def do_GET(self):
        if self.path == "/v1/models": self._send(json.dumps({"data": [{"id": os.environ["SERVED_MODEL_NAME"]}]}).encode())
        else: self._send(b"stub_metric 1\n", "text/plain")
    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self._send(b'data: {"choices": [{"text": "Hi"}]}\n\ndata: [DONE]\n\n', "text/event-stream")
http.server.HTTPServer(("0.0.0.0", int(os.environ["PORT"])), H).serve_forever()
PY
chmod 755 "$OUT/stub_server.py"

docker run -d --name "$C" --pull never --network none --entrypoint sleep "$BASE" infinity > /dev/null || { echo "SELFTEST setup FAIL cannot start a base container"; exit 2; }
# the repo as a pod has it (pod_sync.sh: no .venv, no .git): only the files the script touches
docker exec "$C" mkdir -p /root/hermes/scripts/runpod /root/hermes/benchmarks /root/hermes/.venv/bin /srv/model /ovl /out
docker cp "$ROOT/scripts/release" "$C:/root/hermes/scripts/release" > /dev/null \
  && docker cp "$ROOT/scripts/runpod/pod_image_bench.sh" "$C:/root/hermes/scripts/runpod/" > /dev/null \
  && docker cp "$ROOT/scripts/runpod/image_overlay_apply.sh" "$C:/root/hermes/scripts/runpod/" > /dev/null \
  && docker cp "$ROOT/scripts/provenance.py" "$C:/root/hermes/scripts/" > /dev/null \
  && docker cp "$ROOT/benchmarks/evaluation" "$C:/root/hermes/benchmarks/evaluation" > /dev/null \
  && docker cp "$A" "$C:/ovl/A" > /dev/null && docker cp "$OUT/stub_server.py" "$C:/ovl/stub_server.py" > /dev/null \
  || { echo "SELFTEST setup FAIL docker cp"; exit 2; }
docker exec "$C" bash -c '
  set -e
  ln -s /usr/bin/python3 /root/hermes/.venv/bin/python          # stands in for the repo venv
  printf "#!/bin/sh\ncase \"\$*\" in *memory.used*) echo 0;; *) echo \"Fake GPU, 81920 MiB, 0\";; esac\n" > /usr/local/bin/nvidia-smi
  chmod 755 /usr/local/bin/nvidia-smi                             # no GPU in this container
  echo "{}" > /srv/model/config.json; echo data > /srv/model/weights.bin; chmod 644 /srv/model/*; chmod 755 /srv/model
  printf "extends: base.yaml\nname: arm\n" > /root/hermes/arm.yaml; printf "name: base\n" > /root/hermes/base.yaml
  /root/hermes/scripts/runpod/image_overlay_apply.sh /ovl/A --quiet
  # the stub bundle: same image, same files, only the Entrypoint replaced (and the sidecar hash dropped with it)
  cp -a /ovl/A /ovl/A_stub && rm /ovl/A_stub/MANIFEST.sha256
  python3 -I -S -c "
import json; p=\"/ovl/A_stub/manifest.json\"; m=json.load(open(p)); m[\"config\"][\"Entrypoint\"]=[\"/ovl/stub_server.py\"]; m[\"config\"][\"Cmd\"]=[\"--stub-arg\"]; json.dump(m, open(p,\"w\"))"
  cp -a /ovl/A_stub /ovl/A_secret
  python3 -I -S -c "
import json; p=\"/ovl/A_secret/manifest.json\"; m=json.load(open(p)); m[\"config\"][\"Env\"].append(\"GHCR_TOKEN=x\"); json.dump(m, open(p,\"w\"))"
' > "$OUT/setup.txt" 2>&1; res setup $? "$(tail -1 "$OUT/setup.txt")"

# the calling shell is polluted on purpose: none of this may reach the server
POLLUTE='export HF_TOKEN=decoy RUNPOD_POD_ID=decoy RUNPOD_API_KEY=decoy HERMES_STEP_TRACE=2 HERMES_MEM_TRACE_S=0.5 HERMES_SCHED_PROF=1 HERMES_CONFIG=/nonexistent NVIDIA_VISIBLE_DEVICES=GPU-decoy LD_LIBRARY_PATH=/decoy PYTHONPATH=/decoy MODEL_DIR=/srv/model'
bench() { docker exec "$C" bash -c "$POLLUTE; mkdir -p /tmp/.cache && touch /tmp/.cache/decoy; cd /root/hermes && scripts/runpod/pod_image_bench.sh $*"; }
check() { # OUT_SUBDIR python-expression over (env_json, stub, prov, ready_text, man) -> prints detail, exit status
  docker exec "$C" python3 -I -S -c '
import json, sys
o = sys.argv[1]
envj = json.load(open(o + "/image_env.json"))
stub = json.loads(next(l for l in open(o + "/server.log") if l.startswith("[stub] "))[7:])
try: prov = json.load(open(o + "/provenance.json"))
except FileNotFoundError: prov = {}
ready = open(o + "/ready.json").read()
man = json.load(open("/ovl/A/manifest.json"))
img = dict(kv.partition("=")[::2] for kv in man["config"]["Env"])
ok, detail = eval(sys.argv[2])
print(detail); sys.exit(0 if ok else 1)' "$1" "$2"
}

# T1: the release mode (no flags), root, cold
bench /ovl/A_stub /out/t1 none > "$OUT/t1.txt" 2>&1; rc=$?
res t1.rc $rc "rc=$rc $(grep -m1 '^IMAGE BENCH DONE' "$OUT/t1.txt" | cut -c1-150)"
s="$(check /out/t1 '(stub["env"] == envj["env"], "server environment == image_env.json, %d variables" % len(stub["env"]))')"; res t1.env-exact $? "$s"
s="$(check /out/t1 '(set(stub["env"]) == set(img) | {"HOME", "HOSTNAME"} and all(stub["env"][k] == v for k, v in img.items()), "names = image ENV (%d) + HOME + HOSTNAME; every image value unchanged" % len(img))')"; res t1.env-is-image $? "$s"
s="$(check /out/t1 '(not [k for k in stub["env"] if k.startswith(("RUNPOD", "PYTHONPATH")) or k == "HF_TOKEN" or "TRACE" in k or "SCHED_PROF" in k] and stub["env"]["HERMES_CONFIG"] == img["HERMES_CONFIG"] and stub["env"]["NVIDIA_VISIBLE_DEVICES"] == "all" and "/decoy" not in stub["env"]["LD_LIBRARY_PATH"], "nothing of the polluted shell: HERMES_CONFIG=%s NVIDIA_VISIBLE_DEVICES=%s" % (stub["env"]["HERMES_CONFIG"], stub["env"]["NVIDIA_VISIBLE_DEVICES"]))')"; res t1.no-inherit $? "$s"
s="$(check /out/t1 '((stub["env"]["HOME"], stub["env"]["MODEL_PATH"], stub["env"]["SERVED_MODEL_NAME"], stub["env"]["PORT"]) == ("/root", "/model", "submission", "8000"), "HOME=/root MODEL_PATH=/model SERVED_MODEL_NAME=submission PORT=8000")')"; res t1.evaluator-env $? "$s"
s="$(check /out/t1 '(stub["cwd"] == man["config"]["WorkingDir"] and stub["argv"] == ["/ovl/stub_server.py", "--stub-arg"] and stub["uid"] == 0 and stub["stdin"] == "/dev/null" and stub["sid_is_pid"], "cwd=%s argv=Entrypoint+Cmd uid=0 stdin=/dev/null own session" % stub["cwd"])')"; res t1.process $? "$s"
s="$(check /out/t1 '(stub["old_cache_present"] is False and "/tmp/.cache" in prov["cold_removed"] and prov["cache_state"] == "cold", "cold: /tmp/.cache of the previous run was gone when the server started")')"; res t1.cold $? "$s"
s="$(check /out/t1 '(prov["mode"] == "image-overlay" and prov["image_id"] == man["image"]["id"] and prov["config_path"] == img["HERMES_CONFIG"] and "config_override" not in prov and prov["trace"] is False and prov["own_layer_digests"] == [l["digest"] for l in man["own_layers"]] and prov["overlay_verification"].startswith("OVERLAY OK image=" + man["image"]["id"]) and "git_commit" in prov and "gpu" in prov, "mode=%s config_path=%s own layers=%d %s" % (prov["mode"], prov["config_path"], len(prov["own_layer_digests"]), prov["overlay_verification"][:40]))')"; res t1.provenance $? "$s"
s="$(check /out/t1 '(prov["model_ro"] == "not enforceable as root" and prov["model_dir_unchanged"] is True, "model_ro: %s; model dir unchanged" % prov["model_ro"])')"; res t1.model-ro $? "$s"
s="$(check /out/t1 '("\"ready\": true" in ready and "startup_s=" in ready and isinstance(prov["startup_s"], int), ready.replace("\n", " ")[:110])')"; res t1.ready $? "$s"
grep -q '^startup_s=[0-9]' "$OUT/t1.txt" && grep -q '^model_ro: not enforceable as root' "$OUT/t1.txt"; res t1.printed-lines $? "startup_s= and model_ro: lines printed"
s="$(docker exec "$C" cat /out/t1/jit_cache.json)"
[[ "$s" == '{"dir": "/tmp/.cache/triton", "at_ready": 2, "at_end": 2}' ]] && grep -q 'jit_cache=2->2' "$OUT/t1.txt"; res t1.jit-cache $? "jit_cache.json $s; summary line has jit_cache=2->2"
s="$(docker exec "$C" bash -c 'ls -d /model 2>/dev/null; stat -c "%a" /srv/model /srv/model/config.json /srv/model/weights.bin | tr "\n" " "; ls /out/t1 | tr "\n" " "')"
[[ "$s" == "755 644 644 "* && "$s" == *"features_active.json"* && "$s" == *"pod.json"* && "$s" == *"summary.json"* && "$s" != *"image_env.0"* ]]; res t1.restore-and-files $? "/model removed, modes restored (755 644 644); files: $(echo "$s" | cut -d' ' -f4- | cut -c1-200)"

# T2: an ARM with every option: config override (with an extends chain), trace, warm, non-root uid
bench --warm --trace --config /root/hermes/arm.yaml --uid 12345 /ovl/A_stub /out/t2 none > "$OUT/t2.txt" 2>&1; rc=$?
res t2.rc $rc "rc=$rc $(grep -m1 '^IMAGE BENCH DONE' "$OUT/t2.txt" | cut -c1-150)"
grep -q '^ARM: config override /root/hermes/arm.yaml (not the release configuration)$' "$OUT/t2.txt"; res t2.arm-line $? "$(grep -m1 '^ARM:' "$OUT/t2.txt")"
s="$(check /out/t2 '(prov["mode"] == "image-overlay-arm" and prov["config_override"] == "/root/hermes/arm.yaml" and prov["config_path"] == "/root/hermes/arm.yaml" and prov["image_config_path"] == img["HERMES_CONFIG"] and len(prov["config_sha256"]) == 64 and [c["path"] for c in prov["config_chain_sha256"]] == ["/root/hermes/arm.yaml", "/root/hermes/base.yaml"] and prov["trace"] is True and prov["cache_state"] == "warm" and prov["server_uid"] == 12345, "mode=%s config_sha256=%s.. chain=%d files trace=%s cache=%s uid=%d" % (prov["mode"], prov["config_sha256"][:12], len(prov["config_chain_sha256"]), prov["trace"], prov["cache_state"], prov["server_uid"]))')"; res t2.provenance $? "$s"
s="$(check /out/t2 '(stub["env"] == envj["env"] and set(stub["env"]) == set(img) | {"HOME", "HOSTNAME", "HERMES_STEP_TRACE", "HERMES_SCHED_PROF"} and stub["env"]["HERMES_STEP_TRACE"] == "2" and stub["env"]["HERMES_SCHED_PROF"] == "1" and stub["env"]["HERMES_CONFIG"] == "/root/hermes/arm.yaml" and sum(stub["env"][k] != v for k, v in img.items()) == 1, "image ENV + HOME + HOSTNAME + the 2 trace variables; only HERMES_CONFIG differs from the image")')"; res t2.env $? "$s"
s="$(check /out/t2 '(stub["uid"] == 12345 and stub["gid"] == 12345 and stub["groups"] == [] and stub["env"]["HOME"] == "/" and stub["model_readable"] and not stub["model_writable"] and prov["model_ro"].startswith("write bits cleared") and stub["old_cache_present"] is True, "uid=12345 gid=12345 groups=[] HOME=/ (docker, no passwd entry); /model readable, not writable; cache kept (warm); runas=%s" % prov["runas"])')"; res t2.uid-model-warm $? "$s"
s="$(docker exec "$C" cat /out/t2/jit_cache.json)"
[[ "$s" == '{"dir": "/tmp/.cache/triton", "at_ready": 2, "at_end": 2}' ]]; res t2.jit-cache-warm $? "jit_cache.json $s (warm: the entries of the previous start are still there)"

# T3: the REAL entrypoint of the image: no GPU here, so the launcher must die and the script must report it and
#     put /model and the modes back. Its first lines still show which config the image itself selects.
bench /ovl/A /out/t3 none > "$OUT/t3.txt" 2>&1; rc=$?
s="$(docker exec "$C" bash -c 'ls -d /model 2>/dev/null | wc -l; stat -c "%a" /srv/model/config.json; grep -c "\"ready\": false" /out/t3/ready.json' | tr '\n' ' ')"
[[ $rc -eq 3 && "$s" == "0 644 1 "* ]]; res t3.real-entrypoint-no-gpu $? "rc=$rc (3 = not ready) /model removed, modes restored; server.log starts: $(docker exec "$C" head -1 /out/t3/server.log | cut -c1-120)"
grep -q '^STARTUP FAIL' "$OUT/t3.txt"; res t3.startup-fail-line $? "$(grep -m1 '^STARTUP FAIL' "$OUT/t3.txt" | cut -c1-100)"

# T4: a secret-looking variable name in the environment: refused before anything is started
bench /ovl/A_secret /out/t4 none > "$OUT/t4.txt" 2>&1; rc=$?
[[ $rc -eq 1 ]] && grep -q 'look like secrets.*GHCR_TOKEN' "$OUT/t4.txt" && ! docker exec "$C" test -e /out/t4/server.log
res t4.secret-name-refused $? "rc=$rc $(grep -m1 'look like secrets' "$OUT/t4.txt" | cut -c1-140)"

# T5: usage errors and a live filesystem that is no longer the image
bench --config relative.yaml /ovl/A_stub /out/t5 none > "$OUT/t5a.txt" 2>&1; rc=$?
[[ $rc -eq 2 ]]; res t5.relative-config-refused $? "rc=$rc $(head -1 "$OUT/t5a.txt" | cut -c1-110)"
bench /ovl/A_stub /out/t5 profile:x > "$OUT/t5b.txt" 2>&1; rc=$?
[[ $rc -eq 2 ]]; res t5.unknown-client-refused $? "rc=$rc"
docker exec "$C" bash -c 'echo "# edited on the pod" >> /opt/hermes/entrypoint.sh'
bench /ovl/A_stub /out/t6 none > "$OUT/t6.txt" 2>&1; rc=$?
[[ $rc -eq 1 ]] && grep -q 'content differs: /opt/hermes/entrypoint.sh' "$OUT/t6.txt" && ! docker exec "$C" test -e /out/t6/server.log
res t6.modified-file-refused $? "rc=$rc $(grep -m1 'content differs' "$OUT/t6.txt" | cut -c1-90)"

docker cp "$C:/out" "$OUT/runs" > /dev/null 2>&1
echo "SELFTEST SUMMARY fails=$FAILS log=$OUT/selftest.log"
[[ $FAILS -eq 0 ]]

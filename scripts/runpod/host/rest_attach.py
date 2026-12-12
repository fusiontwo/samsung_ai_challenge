import base64, io, json, os, pathlib, signal, subprocess, sys, tarfile, time, urllib.error, urllib.request
from pathlib import Path

root = Path.cwd()
pod, deadline, name, queue = sys.argv[1:5]
deadline = int(deadline)
old_launcher, old_ssh = (int(x) for x in sys.argv[5:7]) if len(sys.argv) > 5 else (0, 0)
base = "https://api.runpod.io/v2/pods/" + pod
key = (Path.home()/".runpod/api_key").read_text().strip()
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
out = Path("results/a100pod") / name
out.mkdir(parents=True, exist_ok=True)
archive = "/tmp/hermes-hx-in.tar.gz"
log = f"/root/{name}.log"

def api(suffix, data=None, timeout=15):
    req = urllib.request.Request(base+suffix, data=None if data is None else json.dumps(data).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as response:
        raw = response.read()
        return json.loads(raw) if raw else None

def execute(command, timeout=12):
    result = api("/exec", {"command":command, "timeoutSeconds":timeout}, timeout+5)
    if result["exitCode"] != 0 or result["truncated"]:
        raise RuntimeError(f"pod exec failed: {result['stderr'][:220]!r}, rc={result['exitCode']}")
    return result["stdout"]

def bash(shell, timeout=10):
    return execute(["bash","-c",shell],timeout)

def upload(data):
    for off in range(0, len(data), 450_000):
        enc = base64.b64encode(data[off:off+450_000]).decode()
        args = [enc[j:j+3900] for j in range(0,len(enc),3900)]
        for attempt in range(3):
            try:
                execute(["python3","-c",
                    "import base64,sys; f=open(sys.argv[1],'r+b'); f.seek(int(sys.argv[2])); f.write(base64.b64decode(''.join(sys.argv[3:])))",
                    archive,str(off),*args],15)
                break
            except (OSError, RuntimeError):
                if attempt == 2:
                    raise

def pull():
    filters = r'/(critical_path/steps.csv|critical_path/requests.csv|model_modes.json|model_before.json|model_after.json|nvml.log)$'
    if queue.endswith("q41_hx_exact.sh"):
        filters = filters[:-2] + "|server.log|tasks.json)$"

    cmd = (f"cd /root/hermes && find {out} -type f | grep -Ev '{filters}' > /tmp/hx-files; "
           "tar -czf /tmp/hx-results.tar.gz --ignore-failed-read -T /tmp/hx-files 2>/dev/null; "
           "stat -c %s /tmp/hx-results.tar.gz")
    total=int(bash(cmd,15).strip())
    chunks=[]
    for off in range(0,total,500_000):
        chunks.append(base64.b64decode(bash(f"dd if=/tmp/hx-results.tar.gz bs=500000 skip={off//500000} count=1 status=none | base64 -w0")))
    with tarfile.open(fileobj=io.BytesIO(b"".join(chunks)),mode="r:gz") as tar:
        tar.extractall(root,filter="data")

print(f"REST attachment for {pod}, pod deadline {time.strftime('%H:%M:%S',time.localtime(deadline))}", flush=True)
if old_launcher:
    assert "launch.py" in Path(f"/proc/{old_launcher}/cmdline").read_bytes().decode()
    assert f"PPid:\t{old_launcher}\n" in Path(f"/proc/{old_ssh}/status").read_text()
    os.kill(old_launcher,signal.SIGSTOP)
    os.kill(old_ssh,signal.SIGKILL)
    os.kill(old_launcher,signal.SIGKILL)
try:
    if os.environ.get("HERMES_REST_WATCH_ONLY") != "1":
        boot_deadline = min(time.time() + 210, deadline - 120)
        while True:
            try:
                print(bash(f"mkdir -p /root/hermes; : > {archive}; nvidia-smi --query-gpu=name --format=csv,noheader").strip(),flush=True)
                break
            except urllib.error.HTTPError as e:
                if e.code not in (409, 429, 502, 503, 504) or time.time() >= boot_deadline:
                    raise
                print(f"Waiting for the provider container to come up: HTTP {e.code}",flush=True)
                time.sleep(12)
        no_model = name.endswith(("-seg-stages", "-seg-fix", "-overlap-micro", "-attn-probe"))
        tracked = ["src","configs","tests","third_party","benchmarks","scripts","requirements-dev.txt","pyproject.toml"]
        bundles = ["MTPW","HX_EXACT","HX_FINAL","v1.3.4-mtpw2","v1.3.2-rc11","v1.3.5-exact2","v1.3.5-rc1","v1.3.5-rc3","v1.3.5-rc4"]
        if no_model:
            tracked, bundles = ["src", "benchmarks/micro/pth_prefill_stage_repeat.py", "benchmarks/micro/pth_prefill_staging_bench.py", queue], []
            if name.endswith("-attn-probe"):
                tracked = ["src", "benchmarks/micro/attn_probe_bench.py", "benchmarks/micro/attn_probe_ncu_driver.py",
                           "benchmarks/micro/hx_attn_bench.py", "build/attn_probe/attn_probe.so",
                           "build/attn_probe/attn_probe.so.sha256", queue]
            if name.endswith("-overlap-micro"):
                tracked = ["src", "benchmarks/micro/overlap_power_bench.py", "benchmarks/micro/pth_decode_conv_bench.py",
                           "tests/correctness", queue]
        if name.endswith("-tpot-clock"):
            bundles = ["v1.3.5-rc5", "v1.3.2-rc11"]
        if name.endswith("-rc5-final"):
            bundles = ["v1.3.5-rc5"]
        if name.endswith("-rc6-final"):
            bundles = ["v1.3.5-rc6"]
        if name.endswith("-rc6-ttft-diag"):
            bundles = ["v1.3.5-rc6-ttftdiag"]
        if name.endswith("-rc6-val"):
            bundles = ["v1.3.5-rc6"]
        if name.endswith("-rc7-val"):
            bundles = ["v1.3.5-rc7"]
        if name.endswith("-rc7-holdout"):
            bundles = ["v1.3.5-rc7"]
        if name.endswith("-rc9-core") or name.endswith("-rc9-holdout"):
            bundles = ["v1.3.5-rc9"]
        if name.endswith("-v136-core") or name.endswith("-v136-noreuse"):
            bundles = ["v1.3.6-rc1", "v1.3.5-rc9"]
        if name.endswith("-noreuse-ab") or name.endswith("-core-ab"):
            bundles = ["v1.3.6-rc2", "v1.3.6-rc1", "v1.3.5-rc9"]
        if name.endswith("-short-ab"):
            bundles = ["v1.3.5-rc7", "v1.3.5-rc9"]
        if name.endswith("-prefill-micro"):
            bundles = ["v1.3.5-rc9"]
        if name.endswith("-decode-anatomy"):
            bundles = ["v1.3.5-rc9"]
        if name.endswith("-dec-ab"):
            bundles = ["v1.3.6-rc4-dec", "v1.3.5-rc9"]
        if name.endswith("-exact-ab"):
            bundles = ["v1.3.6-rc5-exact", "v1.3.5-rc9"]
        if name.endswith("-rc10-val"):
            bundles = ["v1.3.6-rc10-chunk", "v1.3.5-rc9"]
        elif name.endswith("-rc11-val"):
            bundles = ["v1.3.6-rc11-ws", "v1.3.6-rc10-chunk"]
        if name.endswith("-v136-rc6x"):
            bundles = ["v1.3.6-rc6-exact"]
            tracked = tracked + ["build/attn_probe/attn_probe.so", "build/attn_probe/attn_probe.so.sha256"]
        if name.endswith("-v136-rc6"):
            bundles = ["v1.3.6-rc6-hx", "v1.3.6-rc6-exact"]
            tracked = tracked + ["build/hx_attn/hx_attn_a100.so", "build/hx_attn/provenance.json"]
        # 2026-12-12 q80: a stale copy of this script lacked the campaign's bundle and the missing path was dropped
        # silently, so the pod started a queue without its candidate. The campaign manifest names the images; every
        # one of them must travel, and a missing bundle stops the session before any upload.
        _man = out / "campaign_manifest.json"
        if _man.exists():
            _imgs = json.loads(_man.read_text()).get("images", {})
            for _b in (_imgs.get("candidate"), _imgs.get("fallback"), _imgs.get("arm")):
                if _b and _b not in bundles:
                    bundles = bundles + [_b]
        _missing = [b for b in bundles if not (Path("artifacts/image_overlay") / b / "MANIFEST.sha256").exists()]
        if _missing:
            raise SystemExit(f"bundle(s) missing locally: {_missing}; refusing to start the queue")
        paths = [p for p in tracked if Path(p).exists()] + [f"artifacts/image_overlay/{b}" for b in bundles]
        print(f"bundles: {bundles}", flush=True)
        blob = subprocess.check_output(["tar","--exclude=.git","--exclude=__pycache__","-czf","-",*paths])
        upload(blob)
        print(f"Transferred {len(blob):,} compressed bytes",flush=True)
        early_micro = (f"mkdir -p {out}; timeout 80 env PYTHONPATH=/root/hermes/src python3 benchmarks/micro/pth_prefill_repeat_check.py --out {out}/fa2_repeat.json > {out}/fa2_repeat.log 2>&1; " if name.endswith("-single-draft") else "")
        if name.endswith("-prefill-micro"):
            # kernel micro benchmarks need no model: they run while it downloads (q67 skips what is already there)
            mb = f"{out}/micro"
            early_micro = (f"mkdir -p {mb}; timeout 900 env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 python3 "
                           f"benchmarks/micro/prefill_kernels_bench.py --part attn gemm swiglu --min-s 1.0 "
                           f"--out {mb}/prefill_kernels.json > {mb}/prefill_kernels.log 2>&1; "
                           f"timeout 420 env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 PYTORCH_TUNABLEOP_ENABLED=1 "
                           f"PYTORCH_TUNABLEOP_TUNING=1 PYTORCH_TUNABLEOP_FILENAME={mb}/tunableop_results%d.csv python3 "
                           f"benchmarks/micro/prefill_kernels_bench.py --part gemm --rows 7616 1088 --min-s 0.5 "
                           f"--out {mb}/prefill_kernels_tunableop.json > {mb}/prefill_kernels_tunableop.log 2>&1; ")
        if name.endswith("-decode-anatomy"):
            mb = f"{out}/micro"
            early_micro = (f"mkdir -p {mb}; (python3 -m pip install -q pytest >/dev/null 2>&1; cd tests/correctness && "
                           f"timeout 300 env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q "
                           f"-p no:cacheprovider test_pth_decode_conv.py) > {mb}/conv_test.log 2>&1; "
                           f"timeout 600 env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1 python3 "
                           f"benchmarks/micro/pth_decode_conv_bench.py --min-s 1.0 --out {mb}/pth_decode_conv.json "
                           f"> {mb}/pth_decode_conv.log 2>&1; ")
        if name.endswith("-exact-ab"):
            mb = f"{out}/micro"
            pe = "env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1"
            early_micro = (f"mkdir -p {mb}; python3 -m pip install -q pytest >/dev/null 2>&1; "
                           f"(cd tests/correctness && timeout 400 {pe} python3 -m pytest -q -p no:cacheprovider "
                           f"test_gdn_tril.py) > {mb}/tril_tests.log 2>&1; "
                           f"(cd tests/correctness && timeout 300 {pe} python3 -m pytest -q -p no:cacheprovider "
                           f"test_pth_decode_conv.py) > {mb}/dec_tests.log 2>&1; "
                           f"timeout 400 {pe} python3 benchmarks/micro/gdn_tril_bench.py --lens '7616;6530' "
                           f"--out {mb}/gdn_tril_bench.json > {mb}/gdn_tril_bench.log 2>&1; ")
        if name.endswith("-v136-rc6"):
            # no model needed: HX-PV2 bit identity (a100 tile vs unmodified FA2 2.7.4) + micro vs vLLM FA2, GDN-TRIL
            mb = f"{out}/micro"
            pe = "env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1"
            so = "/root/hermes/build/hx_attn/hx_attn_a100.so"
            early_micro = (f"mkdir -p {mb}; python3 -m pip install -q pytest >/dev/null 2>&1; "
                           f"(cd tests/correctness && timeout 300 {pe} HX_TEST_TILE=a100 HX_ATTN_SO={so} python3 -m pytest "
                           f"-q -p no:cacheprovider test_hx_attn.py) > {mb}/hx_tests.log 2>&1; "
                           f"timeout 420 {pe} python3 benchmarks/micro/hx_attn_bench.py --so {so} "
                           f"--json {mb}/hx_attn.json > {mb}/hx_attn.log 2>&1; "
                           f"(cd tests/correctness && timeout 400 {pe} python3 -m pytest -q -p no:cacheprovider "
                           f"test_gdn_tril.py) > {mb}/tril_tests.log 2>&1; "
                           f"timeout 300 {pe} python3 benchmarks/micro/gdn_tril_bench.py --lens '7616;6530' "
                           f"--out {mb}/gdn_tril_bench.json > {mb}/gdn_tril_bench.log 2>&1; ")
        if name.endswith("-v136-rc6x"):
            # no model needed: attention probes (round 3 = exact lazy acc_o rescale), before the venv and the model
            mb = f"{out}/micro"
            pe = "env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1"
            so = "/root/hermes/build/attn_probe/attn_probe.so"
            early_micro = (f"mkdir -p {mb}; (sha256sum {so}; cat build/attn_probe/attn_probe.so.sha256) > {mb}/so_sha256.txt; "
                           f"timeout 600 {pe} python3 benchmarks/micro/attn_probe_bench.py --so {so} "
                           f"--json {mb}/attn_probe.json > {mb}/attn_probe.log 2>&1; ")
        if name.endswith("-dec-ab"):
            mb = f"{out}/micro"
            early_micro = (f"mkdir -p {mb}; (python3 -m pip install -q pytest >/dev/null 2>&1; cd tests/correctness && "
                           f"timeout 300 env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1 python3 -m pytest -q "
                           f"-p no:cacheprovider test_pth_decode_conv.py) > {mb}/dec_tests.log 2>&1; "
                           f"timeout 900 env PYTHONPATH=/root/hermes/src PYTHONDONTWRITEBYTECODE=1 python3 "
                           f"benchmarks/micro/pth_decode_conv_bench.py --sweep --min-s 0.4 --out {mb}/pth_decode_sweep.json "
                           f"> {mb}/pth_decode_sweep.log 2>&1; ")
        setup = (
          "set -o pipefail; cd /root/hermes; "
          "scripts/fetch_model.sh /root/models/Qwen3.5-9B > /root/fetch_model.log 2>&1 & model_pid=$!; "
          f"{early_micro}"
          "python3 -m venv .venv && .venv/bin/pip install -q -r requirements-dev.txt || exit 2; "
          "wait $model_pid || { tail -15 /root/fetch_model.log; exit 3; }; "
          "echo REMOTE_SETUP_OK; "
          f"HERMES_FINAL_REMAINDER={int(name.endswith(chr(45)+chr(99)+chr(111)+chr(110)+chr(116)))} C19_OUT={out} scripts/runpod/pod_chain.sh {name} {queue}")
        if name.endswith("-rc6-ttft-diag"):
            setup = setup.replace("python3 -m venv .venv && .venv/bin/pip install -q -r requirements-dev.txt",
                                  "python3 -m venv --system-site-packages .venv && .venv/bin/pip install -q datasets nltk rouge-score")
        if no_model:
            setup = f"cd /root/hermes; C19_OUT={out} {queue}; echo {name} done"
        print(bash(f"cd /root/hermes && tar xzf {archive} && rm {archive} && "
                   f"(nohup bash -c {json.dumps(setup).replace(chr(36), chr(92)+chr(36))} > {log} 2>&1 < /dev/null &)",20),flush=True)
    last = ""
    while time.time() < deadline-45:
        try:
            tail=bash(f"tail -3 {log}; test ! -f /root/hermes/{out}/ledger.tsv || wc -l </root/hermes/{out}/ledger.tsv")
            if tail != last:
                print(time.strftime('%H:%M:%S'),tail.rstrip(),flush=True)
                if "LEDGER" in tail or f"{name} done" in tail:
                    pull()
                last=tail
            if f"{name} done" in tail or "Model download failed" in tail:
                break
        except (OSError, RuntimeError, ValueError) as err:
            print(f"poll retry: {err}",flush=True)
        time.sleep(22)
    if time.time() < deadline-15:
        try: pull()
        except (OSError, RuntimeError, ValueError) as err: print(f"last pull: {err}",flush=True)
finally:
    try:
        api("/action",{"action":"terminate"})
        print("REST attachment terminated pod",pod,time.strftime('%H:%M:%S'),flush=True)
    except OSError as err:
        print(f"Termination status: {err}; independent creation deadman still active",flush=True)

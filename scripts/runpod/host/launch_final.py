import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.error
import urllib.request

work, root = pathlib.Path(sys.argv[1]), pathlib.Path.cwd()
name = sys.argv[2]
out = 'results/a100pod/' + name
queue = 'scripts/runpod/' + sys.argv[3]
mins = int(sys.argv[4])
base = pathlib.Path.home() / '.runpod'
key = (base / 'api_key').read_text().strip()
headers = {'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}
url = 'https://api.runpod.io/v2/pods'

def call(method, path='', data=None):
    request = urllib.request.Request(url + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=35) as response:
        return json.load(response) if method != 'POST' or path == '' else response.status

# parallel session: the only pod allowed to exist already is HERMES_ALLOW_POD (the approved rc6 session's pod)
_pods = call('GET')
_pods = _pods if isinstance(_pods, list) else (_pods or {}).get('pods', [])
# the RunPod account is the lab's SHARED account (2026-12-12): pods of other members (any name not starting with
# 'hermes') are neither ours to count nor ours to touch; only another HERMES pod blocks a new allocation
_other = [p.get('id') for p in _pods if str(p.get('name') or '').startswith('hermes')
          and p.get('id') not in os.environ.get('HERMES_ALLOW_POD', '').split(',')]
if _other:
    sys.exit(f'Existing pod on account ({_other}), stopping this allocation.')
subprocess.run([str(root/'.venv/bin/python'), 'scripts/runpod/campaign_manifest.py', 'check', str(work/f'{name}-manifest.json'),
                '--first-queue', queue, '--cap', os.environ.get('HERMES_WATCH_CAP_MIN',str(mins-8)), '--deadman', str(mins)], check=True)
# CPU preflight (2026-12-12, after the q80 blocked start): bundles, launcher/attach path, queue functions, no tracing
subprocess.run([str(root/'.venv/bin/python'), 'scripts/runpod/host/preflight.py', str(work), name, queue], check=True)
for request in ('40-community','40-secure','80-community','80-secure'):
    started = time.time()
    try:
        specification = json.loads((work/f'{request}.json').read_bytes())
        if regions := os.environ.get('HERMES_A100_REGIONS'):
            specification['dataCenterIds'] = regions.split(',')
        pod = call('POST', data=json.dumps(specification).encode())
    except urllib.error.HTTPError as err:
        response = err.read(450).decode(errors='replace').replace(key, '[redacted]')
        print(f'{request} HTTP {err.code} {response}', flush=True)
        if err.code in (401, 402, 403) or err.code >= 500:
            sys.exit(3)
        continue
    break
else:
    sys.exit('No approved SKU available')
pod_id = pod.get('id')
if not pod_id:
    sys.exit('Provider response lacked pod id')
deadline = int(started + mins*60)
(base/f'current_pod_id_{name}').write_text(pod_id+'\n')
with open(work/f'{name}-deadman.log', 'a') as guard:
    subprocess.Popen(['bash','scripts/runpod/pod_deadman.sh',pod_id,str(deadline),str(work/f'{name}-guard.log')],
                     stdin=subprocess.DEVNULL, stdout=guard, stderr=guard, start_new_session=True)
rate = pod.get('costPerHr',pod.get('cost'))
print(f'pod {pod_id} {request} rate={rate} USD/hour created {time.strftime("%T")}', flush=True)
try:
    if rate is None:
        detail=call('GET', '/'+pod_id)
        rate=detail.get('costPerHr',detail.get('cost'))
        print(f'rate from GET: {rate}', flush=True)
    if rate is None or not 0 < float(rate) <= 2.09:
        sys.exit('Rate not verified within budget, terminating')
    pathlib.Path(out).mkdir(parents=True, exist_ok=True)
    (pathlib.Path(out)/'campaign_manifest.json').write_bytes((work/f'{name}-manifest.json').read_bytes())
    if os.environ.get('HERMES_POD_TRANSPORT') == 'rest':
        subprocess.run([sys.executable, '-u', str(root/'scripts/runpod/host/rest_attach.py'), pod_id, str(deadline), name, queue],
                       timeout=max(30, deadline-int(time.time())), check=True)
        sys.exit(0)
    env=dict(os.environ, SSH_TRIES='18', SSH_TIMEOUT='5')
    subprocess.run(['bash','scripts/runpod/pod_up.sh','--attach'], env=env,
                   timeout=mins*60-180,check=True)
    ssh_config=str(base/'ssh_config')
    ssh=['ssh','-F',ssh_config,'-o','ConnectTimeout=10','a100']
    subprocess.run(ssh+['grep -q "exit 0" /root/fetch_model.done && test -f /root/models/Qwen3.5-9B/config.json && mkdir -p /root/hermes/artifacts/image_overlay'], check=True,timeout=25)
    subprocess.run(['rsync','-az','-e',f'ssh -F {ssh_config} -o ConnectTimeout=10','artifacts/image_overlay/','a100:/root/hermes/artifacts/image_overlay/'],check=True,timeout=90)
    subprocess.run(ssh+[f'cd /root/hermes && (C19_OUT={out} nohup scripts/runpod/pod_chain.sh {name} {queue} > /root/{name}.log 2>&1 &)'],check=True,timeout=25)
    cap=max(1,(deadline-int(time.time())-90)//60)
    print(f'queue started {time.strftime("%T")}, watcher cap {cap} min, creation hard cap {mins} min',flush=True)
    subprocess.run(['bash','scripts/runpod/pod_watch.sh',name,f'/root/{name}.log',out,str(cap)],check=True,timeout=max(30,deadline-int(time.time())))
finally:
    try:
        pods=call('GET')
        pods=pods if isinstance(pods,list) else pods.get('pods',[])
        if pod_id in {p.get('id') for p in pods}:
            print('Terminate',call('POST',f'/{pod_id}/action',b'{"action":"terminate"}'),flush=True)
    except Exception as e:
        print('Pod termination check:', type(e).__name__, str(e).replace(key,'[redacted]'),flush=True)
    print('Session finished',time.strftime('%T'),flush=True)
    # durable + re-verifiable: SHA256SUMS, engine trace extract, backup tarball outside /tmp (q65/q66 loss, 12-12)
    if pathlib.Path(out).is_dir():
        subprocess.run([sys.executable, 'scripts/runpod/host/preserve_results.py', str(out)], timeout=300)

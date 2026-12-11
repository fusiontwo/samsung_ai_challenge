# Host side of a pod session (runs on the dev host, never on the pod)

Until 2026-12-12 these two files lived only in session scratch directories; every A100 session of 12-11 and 12-12
was started with them. They are kept here so a session can be repeated from the repository.

| File | What it does |
|---|---|
| `launch_final.py WORK NAME QUEUE MINUTES` | refuses to start when another pod exists (unless `HERMES_ALLOW_POD` names it), checks the campaign manifest against the tree (`scripts/runpod/campaign_manifest.py check`), asks for a pod in the order A100 40GB PCIe community / secure, A100 80GB PCIe community / secure (request bodies `WORK/{40,80}-{community,secure}.json`), arms the independent deadman (`pod_deadman.sh`, MINUTES after creation), refuses a rate above 2.09 $/h, then hands over to `rest_attach.py`; terminates the pod in `finally` |
| `rest_attach.py POD DEADLINE NAME QUEUE` | uploads the tracked tree and the image bundles through the provider's exec API, starts the model download and `pod_chain.sh NAME QUEUE` on the pod, polls the log, pulls results after every ledger line, terminates the pod when the queue prints `NAME done` or 45 s before the deadline |

Run from a clean worktree of the validation branch (it has `.venv` and `artifacts/image_overlay/<bundle>`):

    HERMES_POD_TRANSPORT=rest .venv/bin/python -u WORK/launch_final.py WORK 20261212-noreuse-ab q65_hx_noreuse_ab.sh 120

Not in the repository on purpose: the API key (`~/.runpod/api_key`) and the pod request bodies (they carry the
public SSH key). A request body is `{"name", "cloud": "SECURE"|"COMMUNITY", "image": "<the base image by digest>",
"gpu": {"id": "NVIDIA A100 80GB PCIe"|"NVIDIA A100-PCIE-40GB", "count": 1}, "disk": 120, "ports": ["22/tcp"],
"env": {"PUBLIC_KEY", "POD_MAX_HOURS"}, "entrypoint": [sshd bootstrap + sleep]}`.

Known gaps: the bundle list in `rest_attach.py` is keyed by the campaign-name suffix (add a line for a new
campaign); a tree that changes between two creation attempts fails the manifest check (commit before launching and
leave the worktree alone until the pod is up).

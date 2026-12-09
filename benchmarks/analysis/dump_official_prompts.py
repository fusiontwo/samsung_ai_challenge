"""Write the official sample's requests (client bench.build_requests, seed 20261201 by default) as JSON lines
{"id", "prompt", "max_tokens"} for CPU-only micro-benchmarks (request_cpu_path.py). The output holds raw prompts:
write it OUTSIDE the repo's results/ (e.g. /root/tmp on a pod); never commit it. Uses the official client unmodified.
Usage: MODEL_DIR=... python dump_official_prompts.py OUT.jsonl [SEED]"""
import json
import os
import pathlib
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))
from transformers import AutoTokenizer  # noqa: E402
import bench  # noqa: E402

out = pathlib.Path(sys.argv[1]).resolve()
if (ROOT / "results") in out.parents:
    sys.exit("refusing to write raw prompts under results/")
seed = int(sys.argv[2]) if len(sys.argv) > 2 else 20261201
tok = AutoTokenizer.from_pretrained(os.environ.get("MODEL_DIR", "/model"))
reqs = bench.build_requests(tok, seed)
out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w") as f:
    for r in reqs:
        f.write(json.dumps({"id": r["id"], "prompt": r["prompt"], "max_tokens": r.get("max_tokens")}) + "\n")
print(f"{len(reqs)} requests -> {out}")

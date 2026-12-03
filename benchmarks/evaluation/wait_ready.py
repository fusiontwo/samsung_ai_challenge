#!/usr/bin/env python3
"""Readiness probe identical in spirit to the evaluator: GET /v1/models lists SERVED_MODEL_NAME and a
1-token streaming completion returns a non-empty token. Exits non-zero on timeout or container death."""
import argparse
import json
import subprocess
import sys
import time
import urllib.request


def get_json(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def one_token(base, model):
    body = json.dumps({"model": model, "prompt": "Hello", "max_tokens": 1, "temperature": 0.0, "stream": True}).encode()
    req = urllib.request.Request(f"{base}/v1/completions", data=body, headers={"Content-Type": "application/json"})
    text = ""
    with urllib.request.urlopen(req, timeout=120) as r:
        for line in r:
            line = line.decode().strip()
            if line.startswith("data:") and line[5:].strip() not in ("", "[DONE]"):
                ch = json.loads(line[5:]).get("choices") or []
                text += (ch[0].get("text") or "") if ch else ""
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("--model", default="submission")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--container")
    a = ap.parse_args()
    t0 = time.time()
    models_ok_at = None
    while time.time() - t0 < a.timeout:
        if a.container:
            st = subprocess.run(["docker", "inspect", "-f", "{{.State.Running}}", a.container], capture_output=True, text=True)
            if st.stdout.strip() != "true":
                print(json.dumps({"ready": False, "reason": "container exited", "elapsed_s": round(time.time() - t0, 1)}))
                sys.exit(3)
        try:
            ids = [m["id"] for m in get_json(f"{a.base}/v1/models")["data"]]
            if a.model in ids:
                models_ok_at = models_ok_at or time.time() - t0
                tok = one_token(a.base, a.model)
                if tok:
                    print(json.dumps({"ready": True, "models": ids, "models_ok_s": round(models_ok_at, 1),
                                      "first_token": tok, "elapsed_s": round(time.time() - t0, 1)}))
                    return
        except Exception:
            pass
        time.sleep(2)
    print(json.dumps({"ready": False, "reason": "timeout", "elapsed_s": round(time.time() - t0, 1)}))
    sys.exit(4)


if __name__ == "__main__":
    main()

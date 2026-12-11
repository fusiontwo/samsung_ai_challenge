"""JIT prewarm of a fresh container (compliance row 13e): a profiling pass of the identical launcher before the
real start, and in `jit_prewarm_mode: full` a private serving pass driven by synthetic requests, so that the
kernels are compiled before the evaluator's requests arrive."""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from hermes.server.resources import device_used_before_us


def _jit_caches_empty(env: Mapping[str, str]) -> bool:
    d = Path(env.get("TRITON_CACHE_DIR") or Path(env.get("HOME", str(Path.home()))) / ".triton" / "cache")
    try:
        return not any(d.iterdir())
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _jit_prewarm_marker(env: Mapping[str, str], cfg: dict) -> Path:
    """Marker written by the prewarm engine after a successful profiling pass of this exact build (config incl. the
    feature env, hermes and vLLM versions) into the Triton cache dir; its absence means the server's kernels may not
    be in the cache, whatever else the cache holds."""
    import hashlib
    import importlib.metadata as md
    import json as _json
    vers = []
    for pkg in ("hermes", "vllm", "triton"):
        try:
            vers.append(md.version(pkg))
        except Exception:  # noqa: BLE001
            vers.append("?")
    key = hashlib.sha1((_json.dumps(cfg, sort_keys=True, default=str) + "|" + "|".join(vers)).encode()).hexdigest()
    d = Path(env.get("TRITON_CACHE_DIR") or Path(env.get("HOME", str(Path.home()))) / ".triton" / "cache")
    return d / (".hermes_prewarm_" + key[:16])


def _jit_prewarm(cmd: list[str], env: Mapping[str, str], timeout_s: float) -> None:
    """Fresh container (empty Triton cache): the first vLLM start compiles its kernels inside the memory profiling
    pass and then reports ~2.2 GiB more consumed memory (A100 2026-12-09, v1.0.5 and v1.2.0: 17.2-17.5 vs 15.0-15.3
    GiB), which leaves less KV than one 262144-token request needs, and the start fails. So a fresh container runs
    the identical launcher once (HERMES_JIT_PREWARM=1: same plan and argv, the engine exits right after that pass and
    takes its process group with it; nothing is served, the API port is never opened because the engine never
    becomes ready), then starts for real with the filled caches. Costs one model load + profiling pass (~1.7 min on
    the A100 pod); no request is affected."""
    import signal
    import subprocess
    import time
    t0 = time.time()
    print("[hermes] jit prewarm: no prewarm marker for this build in the JIT cache, running the profiling pass once",
          flush=True)
    p = subprocess.Popen(cmd, env={**env, "HERMES_JIT_PREWARM": "1"}, start_new_session=True)
    try:
        rc = p.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        rc = "timeout"
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    # the engine's CUDA context must be gone before the real start measures free memory
    for _ in range(30):
        if device_used_before_us() in (None, 0):
            break
        time.sleep(1)
    print("[hermes] jit prewarm: done in %.0f s (rc %s)" % (time.time() - t0, rc), flush=True)


def _http_json(url: str, body: dict | None = None, timeout: float = 600.0) -> tuple[int, Any]:
    import urllib.request
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"} if data else {})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read().decode() or "null")


def _prewarm_text(n_words: int, seed: int) -> str:
    """Synthetic filler (no evaluation data): ~n_words tokens of deterministic pseudo-words."""
    import random
    rnd = random.Random(seed)
    vocab = ["alpha", "river", "stone", "light", "north", "garden", "silver", "window", "morning", "letter",
             "harbor", "candle", "forest", "bridge", "winter", "signal", "copper", "meadow", "lantern", "voyage"]
    return " ".join(rnd.choice(vocab) for _ in range(n_words))


def _prewarm_requests(base: str, model: str, long_words: int = 40000) -> list[tuple[str, bool, Any]]:
    """Drive the real serving paths once so every kernel they JIT-compile lands in the on-disk caches: a long
    multi-chunk prefill while a short request decodes (mixed steps), a prefix hit on it with a new suffix (block-aligned
    recompute + hybrid-state reuse), a burst of short requests (decode batches). Returns [(name, ok, detail)]."""
    import threading
    res = []

    def go(name, prompt, max_tokens):
        try:
            st, js = _http_json(base + "/v1/completions", {"model": model, "prompt": prompt, "max_tokens": max_tokens,
                                                           "temperature": 0.0})
            res.append((name, st == 200, js["usage"]["prompt_tokens"] if st == 200 else st))
        except Exception as e:  # noqa: BLE001
            res.append((name, False, "%s: %s" % (type(e).__name__, e)))

    long_p = _prewarm_text(long_words, 1)
    ts = [threading.Thread(target=go, args=("short-decode", _prewarm_text(300, 2), 96)),
          threading.Thread(target=go, args=("long-prefill", long_p, 8))]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    ts = [threading.Thread(target=go, args=("prefix-hit", long_p + " " + _prewarm_text(200, 3), 24)),
          threading.Thread(target=go, args=("short-decode-2", _prewarm_text(700, 4), 48))]
    ts += [threading.Thread(target=go, args=("burst-%d" % i, _prewarm_text(50 + 37 * i, 10 + i), 6 + i))
           for i in range(6)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    return res


def _jit_prewarm_serve(cmd: list[str], env: Mapping[str, str], marker: Path, timeout_s: float,
                       max_model_len: int = 262144) -> None:
    """Second prewarm phase (`jit_prewarm_mode: full`). The profiling-pass prewarm leaves kernels that are first
    compiled while serving (A100 2026-12-09, every run: _merge_kernel and kernel_unified_attention on the first long
    prefill chunk, _fused_gdn_gated_rms_norm_kernel on a later mixed step); in a fresh container each is a multi-second
    stall inside a measured request (TTFT, or TPOT of whatever decodes then). So: start the identical server once on
    a private loopback port, send synthetic requests that exercise those paths, stop it, then start for real. Nothing
    of this server survives (no prefix cache, no responses); the evaluator's port opens only with the real start."""
    import signal
    import subprocess
    import time
    t0 = time.time()
    port = int(env.get("HERMES_PREWARM_PORT", "18731"))
    model = env.get("SERVED_MODEL_NAME", "submission")
    print("[hermes] jit prewarm (serve): private server on 127.0.0.1:%d" % port, flush=True)
    p = subprocess.Popen(cmd, env={**env, "HERMES_JIT_PREWARM": "2", "PORT": str(port), "HERMES_BIND_HOST": "127.0.0.1",
                                   "HERMES_JIT_PREWARM_MARKER": ""}, start_new_session=True)
    base = "http://127.0.0.1:%d" % port
    ok, res = False, []
    try:
        while time.time() - t0 < timeout_s and p.poll() is None:
            try:
                if _http_json(base + "/v1/models", timeout=5)[0] == 200:
                    break
            except Exception:  # noqa: BLE001
                time.sleep(2)
        if p.poll() is None and time.time() - t0 < timeout_s:
            # the long prompt must fit the context limit (dev configs: 32K; a 400 would leave the multi-segment
            # prefill kernels uncompiled) and span several 16,384-token attention segments where the limit allows
            res = _prewarm_requests(base, model, long_words=max(2000, min(40000, int(0.6 * max_model_len))))
            ok = bool(res) and all(r[1] for r in res)
    finally:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            pass
        for _ in range(60):
            if device_used_before_us() in (None, 0):
                break
            time.sleep(1)
    if ok:
        try:
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text("serving prewarm completed\n")
        except OSError as e:
            print("[hermes] jit prewarm (serve): marker not written (%s)" % e, flush=True)
    print("[hermes] jit prewarm (serve): %s in %.0f s %s" % ("done" if ok else "INCOMPLETE", time.time() - t0, res),
          flush=True)

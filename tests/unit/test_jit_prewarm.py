"""Fresh-container JIT prewarm in the launcher (A100 cold starts fail the 262K KV requirement otherwise)."""
import sys

from hermes.server import launch as L
from hermes.server import prewarm as P   # _jit_prewarm / _jit_prewarm_serve look device_used_before_us up here


def test_production_prewarms_jit_caches():
    cfg = L.load_config("configs/production/submission.yaml")
    assert cfg["hermes"].get("jit_prewarm") is True


def test_cache_empty_detection(tmp_path):
    env = {"TRITON_CACHE_DIR": str(tmp_path / "missing")}
    assert L._jit_caches_empty(env)
    (tmp_path / "c").mkdir()
    env = {"TRITON_CACHE_DIR": str(tmp_path / "c")}
    assert L._jit_caches_empty(env)
    (tmp_path / "c" / "abc").mkdir()
    assert not L._jit_caches_empty(env)


def test_prewarm_runs_the_command_once_with_the_flag(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "device_used_before_us", lambda: 0)
    out = tmp_path / "flag"
    cmd = [sys.executable, "-c", "import os,sys; open(sys.argv[1],'w').write(os.environ['HERMES_JIT_PREWARM'])",
           str(out)]
    L._jit_prewarm(cmd, {"PATH": "/usr/bin:/bin"}, timeout_s=30)
    assert out.read_text() == "1"


def test_prewarm_timeout_kills_the_group(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "device_used_before_us", lambda: 0)
    L._jit_prewarm([sys.executable, "-c", "import time; time.sleep(60)"], {"PATH": "/usr/bin:/bin"}, timeout_s=1)


def test_marker_is_build_specific(tmp_path):
    env = {"TRITON_CACHE_DIR": str(tmp_path)}
    cfg = L.load_config("configs/production/submission.yaml")
    m1 = L._jit_prewarm_marker(env, cfg)
    assert m1.parent == tmp_path and m1.name.startswith(".hermes_prewarm_")
    cfg2 = dict(cfg, hermes={**cfg["hermes"], "env": {**cfg["hermes"].get("env", {}), "X": "1"}})
    assert L._jit_prewarm_marker(env, cfg2) != m1
    assert L._jit_prewarm_marker(env, cfg) == m1


def test_non_empty_cache_without_marker_still_prewarms(tmp_path, monkeypatch):
    """A100 2026-12-09: 307 unrelated cache entries skipped the prewarm and the 262K start failed."""
    (tmp_path / "unrelated").mkdir()
    env = {"TRITON_CACHE_DIR": str(tmp_path)}
    cfg = L.load_config("configs/production/submission.yaml")
    assert not L._jit_caches_empty(env)
    assert not L._jit_prewarm_marker(env, cfg).exists()          # -> main() prewarms


STUB = r'''
import json, os, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
log = sys.argv[1]
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def _send(self, obj):
        b = json.dumps(obj).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        self._send({"data": [{"id": os.environ.get("SERVED_MODEL_NAME", "submission")}]})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with open(log, "a") as f:
            f.write("%s %d %d %s %s %s\n" % (body["model"], len(body["prompt"].split()), body["max_tokens"],
                                          body["temperature"], os.environ.get("HERMES_JIT_PREWARM"),
                                          os.environ.get("HERMES_BIND_HOST")))
        self._send({"usage": {"prompt_tokens": len(body["prompt"].split())}})
HTTPServer(("127.0.0.1", int(os.environ["PORT"])), H).serve_forever()
'''


def test_serving_prewarm_drives_requests_then_writes_marker(tmp_path, monkeypatch):
    import socket
    monkeypatch.setattr(P, "device_used_before_us", lambda: 0)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    log = tmp_path / "log"
    marker = tmp_path / "cache" / ".hermes_prewarm_x"
    # max_model_len 4000 -> the long prompt is 0.6 x 4000 = 2400 words: it must fit the context limit (dev GPU
    # 2026-12-10: the fixed 40,000-word prompt got HTTP 400 at a 32K limit and the pass was INCOMPLETE)
    L._jit_prewarm_serve([sys.executable, "-c", STUB, str(log)],
                         {"PATH": "/usr/bin:/bin", "HERMES_PREWARM_PORT": str(port), "SERVED_MODEL_NAME": "submission"},
                         marker, timeout_s=60, max_model_len=4000)
    rows = log.read_text().splitlines()
    assert len(rows) == 10                                   # long + short, then prefix hit + short + 6 burst
    assert all(r.split()[0] == "submission" and r.split()[3] == "0.0" and r.split()[4] == "2"
               and r.split()[5] == "127.0.0.1" for r in rows)
    longest = max(int(r.split()[1]) for r in rows)
    assert 2400 <= longest <= 2400 + 200 < 4000              # the long prompt and its prefix-hit extension fit
    assert marker.exists()


def _main_with_prewarm_times(monkeypatch, tmp_path, t_profile, budget):
    """Run launch.main() up to the prewarm decisions with fake passes; returns the serve timeout or None (skipped)."""
    import time as _time
    calls = {}
    clock = [1000.0]
    monkeypatch.setattr(_time, "time", lambda: clock[0])

    def fake_profile(cmd, env, timeout_s):
        clock[0] += t_profile

    def fake_serve(cmd, env, marker, timeout_s, max_model_len=262144):
        calls["serve"] = (timeout_s, max_model_len)
    monkeypatch.setattr(L, "_jit_prewarm", fake_profile)
    monkeypatch.setattr(L, "_jit_prewarm_serve", fake_serve)
    monkeypatch.setattr(L, "device_used_before_us", lambda: (_ for _ in ()).throw(SystemExit(0)))   # stop after prewarm
    cfg = tmp_path / "c.yaml"
    cfg.write_text("vllm_args: {dtype: bfloat16, max_model_len: 262144}\n"
                   "hermes: {jit_prewarm: true, jit_prewarm_mode: full, startup_budget_s: %d}\n" % budget)
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "empty"))
    monkeypatch.delenv("HERMES_JIT_PREWARM", raising=False)
    try:
        L.main(["--config", str(cfg)])
    except SystemExit:
        pass
    return calls.get("serve")


def test_serve_prewarm_fits_the_startup_budget(tmp_path, monkeypatch):
    """S8: the serve pass runs only if it and the real start still fit the readiness window, with a timeout that
    leaves the real start its share (A100 pod: profiling pass 176 s -> serve pass allowed, timeout 433 s)."""
    got = _main_with_prewarm_times(monkeypatch, tmp_path, t_profile=176.0, budget=780)
    assert got is not None and got[1] == 262144
    assert abs(got[0] - (780 - 176 - 0.8 * 176 - 30)) < 1e-6


def test_serve_prewarm_is_skipped_on_a_slow_host(tmp_path, monkeypatch):
    """A host whose profiling pass already took 300 s cannot afford two more starts in 780 s: the serve pass is
    skipped (kernels compile on first use, as in v1.3.0) and the readiness deadline is kept."""
    assert _main_with_prewarm_times(monkeypatch, tmp_path, t_profile=300.0, budget=780) is None


def test_serving_prewarm_without_server_writes_no_marker(tmp_path, monkeypatch):
    monkeypatch.setattr(P, "device_used_before_us", lambda: 0)
    marker = tmp_path / ".hermes_prewarm_y"
    L._jit_prewarm_serve([sys.executable, "-c", "import sys; sys.exit(3)"], {"PATH": "/usr/bin:/bin",
                         "HERMES_PREWARM_PORT": "1"}, marker, timeout_s=10)
    assert not marker.exists()


L._prewarm_requests_orig = L._prewarm_requests

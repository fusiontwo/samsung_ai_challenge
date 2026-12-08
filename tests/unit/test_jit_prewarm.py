"""Fresh-container JIT prewarm in the launcher (A100 cold starts fail the 262K KV requirement otherwise)."""
import sys

from hermes.server import launch as L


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
    monkeypatch.setattr(L, "device_used_before_us", lambda: 0)
    out = tmp_path / "flag"
    cmd = [sys.executable, "-c", "import os,sys; open(sys.argv[1],'w').write(os.environ['HERMES_JIT_PREWARM'])",
           str(out)]
    L._jit_prewarm(cmd, {"PATH": "/usr/bin:/bin"}, timeout_s=30)
    assert out.read_text() == "1"


def test_prewarm_timeout_kills_the_group(tmp_path, monkeypatch):
    monkeypatch.setattr(L, "device_used_before_us", lambda: 0)
    L._jit_prewarm([sys.executable, "-c", "import time; time.sleep(60)"], {"PATH": "/usr/bin:/bin"}, timeout_s=1)

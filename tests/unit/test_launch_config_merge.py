"""Config inheritance: nested dicts merge recursively (a child's hermes.env must not drop the parent's env keys)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from hermes.server.launch import load_config  # noqa: E402


def test_nested_env_is_merged(tmp_path):
    (tmp_path / "a.yaml").write_text("name: a\nhermes:\n  seg_fa2: true\n  env:\n    X: '1'\n    Y: '1'\n")
    (tmp_path / "b.yaml").write_text("extends: a.yaml\nname: b\nhermes:\n  env:\n    Y: '2'\n    Z: '3'\n")
    c = load_config(tmp_path / "b.yaml")
    assert c["name"] == "b" and c["hermes"]["seg_fa2"] is True
    assert c["hermes"]["env"] == {"X": "1", "Y": "2", "Z": "3"}


def test_production_config_unchanged_by_merge():
    root = Path(__file__).resolve().parents[2]
    c = load_config(root / "configs/production/submission.yaml")
    assert c["vllm_args"]["kv_cache_dtype"] == "int8_per_token_head" and c["hermes"]["memory_cap_gib"] == 24


def test_server_keep_alive_outlives_official_client_idle_timeout():
    """aiohttp (official client) keeps idle connections 15 s; the server must not close them first."""
    from hermes.server.launch import feature_env
    root = Path(__file__).resolve().parents[2]
    c = load_config(root / "configs/production/submission.yaml")
    assert int(feature_env(c)["VLLM_HTTP_TIMEOUT_KEEP_ALIVE"]) > 15

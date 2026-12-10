"""Every config that can reach an image must pass the launcher's compliance guard."""
from pathlib import Path

import pytest

from hermes.server.launch import build_argv, check_compliance, load_config

ROOT = Path(__file__).resolve().parents[2]
RELEASABLE = sorted((ROOT / "configs/production").glob("*.yaml")) + sorted((ROOT / "configs/candidates").glob("*.yaml"))


@pytest.mark.parametrize("path", RELEASABLE, ids=lambda p: p.name)
def test_releasable_configs_are_compliant(path):
    cfg = load_config(path)
    assert not cfg.get("hermes", {}).get("dev_only"), "dev_only config in a releasable directory"
    assert check_compliance(cfg) == []
    argv = build_argv(cfg, None)
    joined = " ".join(argv)
    for bad in ("--quantization", "--speculative-model", "--cpu-offload-gb", "--load-format"):
        assert bad not in joined
    assert check_compliance(cfg) == [] and "draft_model" not in joined


def test_guard_rejects_forbidden():
    assert check_compliance({"vllm_args": {"quantization": "fp8"}})
    # speculative decoding: native MTP and own-prompt lookup are allowed (official Q&A 2026-12-10); a draft model,
    # another model's head, other weights, or a cache of other requests' outputs are not
    spec = lambda **kw: check_compliance({"vllm_args": {"speculative_config": kw}})
    assert spec(method="qwen3_next_mtp") and spec(method="draft_model", model="x") and spec(method="eagle3", model="x")
    assert spec(method="mtp", model="/weights/other") and spec(method="suffix", suffix_decoding_max_cached_requests=100)
    assert check_compliance({"vllm_args": {"speculative_config": "ngram"}})
    assert check_compliance({"vllm_args": {"speculative_model": "x"}})
    assert not spec(method="mtp", num_speculative_tokens=2) and not spec(method="qwen3_5_mtp", num_speculative_tokens=1)
    assert not spec(method="ngram", num_speculative_tokens=4, prompt_lookup_max=4, prompt_lookup_min=2)
    assert not spec(method="ngram_gpu", num_speculative_tokens=4) and not spec(method="suffix", num_speculative_tokens=8)
    assert check_compliance({"vllm_args": {"dtype": "float16"}})
    assert check_compliance({"vllm_args": {"cpu_offload_gb": 4}})
    assert not check_compliance({"vllm_args": {"cpu_offload_gb": 4}, "hermes": {"dev_only": True}})
    assert check_compliance({"vllm_args": {"cpu_offload_gb": 4, "quantization": "x"}, "hermes": {"dev_only": True}})


def test_env_contract_in_argv(monkeypatch):
    monkeypatch.setenv("MODEL_PATH", "/model")
    monkeypatch.setenv("SERVED_MODEL_NAME", "submission")
    monkeypatch.setenv("PORT", "8000")
    argv = build_argv({"vllm_args": {"enable_prefix_caching": True}}, {"gpu_memory_utilization": 0.55})
    assert argv[:3] == ["vllm", "serve", "/model"]
    assert "--host" in argv and argv[argv.index("--host") + 1] == "0.0.0.0"
    assert argv[argv.index("--port") + 1] == "8000"
    assert argv[argv.index("--served-model-name") + 1] == "submission"
    assert "--gpu-memory-utilization" in argv


def test_embed_modes():
    from hermes.server.launch import feature_env
    assert feature_env({"hermes": {"embed_on_cpu": "copy"}})["HERMES_EMBED_ON_CPU"] == "copy"
    assert feature_env({"hermes": {"embed_on_cpu": True}})["HERMES_EMBED_ON_CPU"] == "copy"
    assert feature_env({"hermes": {}})["HERMES_EMBED_ON_CPU"] == "0"
    assert check_compliance({"vllm_args": {}, "hermes": {"embed_on_cpu": "uva"}})
    assert check_compliance({"vllm_args": {}, "hermes": {"embed_on_cpu": "copy"}})  # needs prompt-embeds path


def test_boolean_flag_spelling():
    argv = build_argv({"vllm_args": {"enable_prompt_embeds": False, "enforce_eager": False, "language_model_only": True}}, None)
    assert "--disable-prompt-embeds" in argv and "--no-enforce-eager" in argv and "--language-model-only" in argv


def test_spa_gray_guard():
    """SPA (sparse prefill attention) is GRAY (compliance matrix row 13b): dev configs, or a candidate carrying the
    user's approval note in hermes.gray_ack; never in production until the user approves a release with it."""
    base = {"vllm_args": {}, "hermes": {"seg_fa2": True, "spa": True}}
    assert check_compliance(base)
    assert not check_compliance({"vllm_args": {}, "hermes": {"seg_fa2": True, "spa": True, "dev_only": True}})
    assert not check_compliance({"vllm_args": {}, "hermes": {"seg_fa2": True, "spa": True, "gray_ack": "x"}})
    assert check_compliance({"vllm_args": {}, "hermes": {"spa": True, "dev_only": True}})     # needs SEG-FA2
    from hermes.server.launch import feature_env
    assert feature_env({"hermes": {"seg_fa2": True, "spa": "shadow"}})["HERMES_SPA"] == "shadow"
    assert feature_env({"hermes": {"seg_fa2": True, "spa": True}})["HERMES_SPA"] == "1"
    assert feature_env({"hermes": {"spa": True}})["HERMES_SPA"] == "0"
    for path in sorted((ROOT / "configs/production").glob("*.yaml")):
        assert not load_config(path).get("hermes", {}).get("spa"), f"{path.name}: SPA in production needs approval"


def test_kv_fakequant_is_dev_only():
    from hermes.server.launch import check_compliance
    cfg = {"vllm_args": {"dtype": "bfloat16"}, "hermes": {"env": {"HERMES_KV_FAKEQUANT": "kv:fp8"}}}
    assert any("FAKEQUANT" in e for e in check_compliance(cfg))
    cfg["hermes"]["dev_only"] = True
    assert not check_compliance(cfg)


def test_step_profiler_is_not_releasable():
    from hermes.server.launch import check_compliance
    cfg = {"vllm_args": {"dtype": "bfloat16"}, "hermes": {"env": {"HERMES_STEP_PROF": "40"}}}
    assert any("STEP_PROF" in e for e in check_compliance(cfg))
    cfg["hermes"]["dev_only"] = True
    assert not check_compliance(cfg)


def test_scheduler_cprofile_is_not_releasable():
    """HERMES_SCHED_PROF=2 (cProfile around schedule()) is an observation mode; mode 1 (a few timers) may ride on a
    measured diagnostic run, and neither is set in the production config."""
    import yaml
    from hermes.server.launch import check_compliance
    cfg = {"vllm_args": {"dtype": "bfloat16"}, "hermes": {"env": {"HERMES_SCHED_PROF": "2"}}}
    assert any("SCHED_PROF" in e for e in check_compliance(cfg))
    cfg["hermes"]["dev_only"] = True
    assert not check_compliance(cfg)
    assert not check_compliance({"vllm_args": {"dtype": "bfloat16"}, "hermes": {"env": {"HERMES_SCHED_PROF": "1"}}})
    prod = yaml.safe_load(open("configs/production/submission.yaml"))
    env = (prod.get("hermes") or {}).get("env") or {}
    assert not any(k in env for k in ("HERMES_SCHED_PROF", "HERMES_STEP_PROF"))


def test_mtp_window_is_never_in_a_release_config():
    """A restricted draft head is RULE_UNCERTAIN (compliance row 4c)."""
    for k in ("HERMES_MTP_W", "HERMES_MTP_VOCAB"):
        assert check_compliance({"vllm_args": {}, "hermes": {"env": {k: "2176"}}})
        assert not check_compliance({"vllm_args": {}, "hermes": {"env": {k: "0"}}})
        assert not check_compliance({"vllm_args": {}, "hermes": {"env": {k: "2176"}, "dev_only": True}})
    for path in (ROOT / "configs" / "production").glob("*.yaml"):
        env = load_config(path).get("hermes", {}).get("env") or {}
        assert not any(int(env.get(k) or 0) for k in ("HERMES_MTP_W", "HERMES_MTP_VOCAB")), path.name

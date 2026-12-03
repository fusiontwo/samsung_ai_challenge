import json
from pathlib import Path

import pytest

from hermes.memory.budget import GiB, Qwen35Text, kv_capacity_tokens

ROOT = Path(__file__).resolve().parents[2]


def test_layer_split_and_kv_size():
    m = Qwen35Text()
    assert (m.n_full, m.n_linear) == (8, 24)
    assert m.kv_bytes_per_token("bfloat16") == 32 * 1024
    assert m.kv_bytes_per_token("fp8") == 16 * 1024


def test_gdn_state_size():
    s = Qwen35Text().gdn_state_bytes()
    assert s["recurrent"] == 24 * 32 * 128 * 128 * 4  # fp32 mamba_ssm_dtype


def test_weights_match_safetensors_measurement():
    meas = ROOT / "artifacts/model/weight_breakdown.json"
    if not meas.exists():
        pytest.skip("run the weight breakdown first")
    b = json.loads(meas.read_text())["bytes"]
    w = Qwen35Text().weight_bytes()
    lm = b["decoder_layers"] + b["embed_tokens"] + b["lm_head"]
    assert abs(w["total"] - lm) / lm < 0.001
    assert w["embed"] == b["embed_tokens"]


def test_capacity_ordering():
    m = Qwen35Text()
    a = kv_capacity_tokens(24 * GiB, m)["kv_tokens"]
    b = kv_capacity_tokens(24 * GiB, m, embed_on_cpu=True)["kv_tokens"]
    c = kv_capacity_tokens(24 * GiB, m, kv_dtype="fp8")["kv_tokens"]
    assert a < b and a * 2 == pytest.approx(c, rel=1e-3)

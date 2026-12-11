"""Operator inventory of Qwen3.5-9B (profiling/ceiling/model_inventory.py) against the checkpoint headers.

Needs the model directory (HERMES_MODEL_DIR, default /home/yereum/models/Qwen3.5-9B); skipped cleanly without it.
"""
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "profiling" / "ceiling"))

import common  # noqa: E402
import model_inventory as mi  # noqa: E402

MODEL = common.model_dir()
pytestmark = pytest.mark.skipif(not (MODEL / "config.json").exists() or not list(MODEL.glob("*.safetensors")),
                                reason=f"model directory {MODEL} not present")


@pytest.fixture(scope="module")
def inv():
    return mi.build(MODEL)


def test_weight_bytes_sum_to_checkpoint(inv):
    headers = mi.read_headers(MODEL)
    total = sum(v["nbytes"] for v in headers.values())
    assert inv["weight_bytes"]["checkpoint_total"] == total
    assert sum(o["weight_bytes"] for o in inv["operators"]) == total
    # every tensor belongs to exactly one operator
    names = [n for o in inv["operators"] for n in o["checkpoint_tensors"]]
    assert len(names) == len(set(names)) == len(headers)


def test_shard_sizes_cover_headers():
    # file size = 8-byte length + JSON header + tensor bytes
    import json
    import struct
    for f in MODEL.glob("*.safetensors"):
        with open(f, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            hdr = json.loads(fh.read(n))
        hdr.pop("__metadata__", None)
        end = max(v["data_offsets"][1] for v in hdr.values())
        assert f.stat().st_size == 8 + n + end


def test_gemm_flops_equal_two_per_matrix_parameter(inv):
    # one prompt token through every decoder matrix: 2 FLOPs per BF16 weight of the decoder GEMMs
    params = sum(o["weight_bytes"] // 2 for o in inv["operators"]
                 if o["kind"] == "gemm" and o["block"] in ("gdn", "attn", "mlp") and o["loaded_in_production"])
    assert inv["per_token"]["gemm_flops_all_rows"] == 2 * params


def test_layer_structure_from_config(inv):
    v = inv["verified_facts"]
    assert v["num_hidden_layers"] == v["layers_linear_attention"] + v["layers_full_attention"]
    fa = v["full_attention"]
    assert inv["pairs"]["flops_per_pair_per_layer"] == 4 * fa["head_dim"] * fa["query_heads"]
    assert inv["kv_cache"]["bytes_per_token_per_layer_int8_per_token_head"] == \
        2 * fa["kv_heads"] * fa["head_dim"] + 2 * fa["kv_heads"] * 4


def test_decode_step_reads_resident_weights_once(inv):
    w = inv["weight_bytes"]
    ops = mi.step_cost(inv, tokens=1, pairs=1001, sampled_rows=1, sampled_pairs=1001, ctx_tokens=1000, decode=True)
    assert sum(o["weight_bytes"] for o in ops) == w["read_per_decode_step"]
    # a prefill step without a sampled row and with last-layer elimination skips the last layer's MLP and o_proj
    ops = mi.step_cost(inv, tokens=7616, pairs=7616 * 7617 // 2, lldce=True)
    skipped = sum(o["weight_bytes"] for o in inv["operators"]
                  if o["layer"] == inv["verified_facts"]["num_hidden_layers"] - 1 and o["block"] == "mlp")
    assert sum(o["weight_bytes"] for o in ops) < w["read_per_prefill_step_without_head"]
    assert w["read_per_prefill_step_without_head"] - sum(o["weight_bytes"] for o in ops) >= skipped


def test_chunked_pairs_are_chunking_independent():
    n = 123457
    total = sum(mi.chunk_pairs(min(7616, n - s), s) for s in range(0, n, 7616))
    assert total == mi.prefill_pairs(0, n) == n * (n + 1) // 2

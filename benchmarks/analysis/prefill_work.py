"""Audit compulsory prefill work on the public sample with exact, unpaged prefix sharing."""
from __future__ import annotations

import argparse
import json
import sys
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/official_challenge/2627/client")]

from hermes.memory.budget import Qwen35Text  # noqa: E402


def prefix_work(prompts):
    """In trie order, a prompt shares its longest existing prefix with its predecessor."""
    prompts = sorted([[], *prompts])
    tokens = pairs = 0
    for prev, cur in pairwise(prompts):
        shared = next((i for i, (a, b) in enumerate(zip(prev, cur)) if a != b), min(len(prev), len(cur)))
        n = len(cur) - shared
        tokens += n
        pairs += n * (shared + 1) + n * (n - 1) // 2
    return tokens, pairs


def operation_count(model, unique_tokens, pairs, prompt_lengths):
    h, d = model.hidden, model.head_dim
    q = model.n_heads * d * (1 + model.attn_output_gate)
    kv = 2 * model.n_kv_heads * d
    gdn_in = 2 * model.lin_k_heads * model.lin_k_dim + 2 * model.lin_v_heads * model.lin_v_dim
    mlp = 3 * h * model.intermediate
    full = h * (q + kv + model.n_heads * d) + mlp
    linear = h * (gdn_in + 2 * model.lin_v_heads + model.lin_v_heads * model.lin_v_dim) + mlp
    dense = 2 * unique_tokens * (model.n_full * full + model.n_linear * linear)
    q_full_pairs = pairs * model.n_full
    last = sum(prompt_lengths)  # one final-layer query per request, with its full causal context
    compact = dense - 2 * (unique_tokens - len(prompt_lengths)) * (full - h * kv)
    factor = 4 * model.n_heads * d  # QK and PV, two FLOPs per multiply-add
    return {
        "dense_full_flops": dense,
        "dense_with_perfect_final_layer_row_elimination_flops": compact,
        "full_attention_all_rows_flops": factor * q_full_pairs,
        "full_attention_with_final_layer_sampled_rows_flops": factor * ((model.n_full - 1) * pairs + last),
        "gdn_sequential_formulation_flops": (
            6 * unique_tokens * model.n_linear * model.lin_v_heads * model.lin_k_dim * model.lin_v_dim
        ),
        "compulsory_int8_kv_write_bytes": unique_tokens * model.n_full * kv // d * (d + 4),
        "per_sequence_fp32_gdn_state_and_bf16_conv_bytes": model.gdn_state_bytes(),
        "host_embedding_h2d_bytes_if_each_unique_row_is_copied_once": unique_tokens * h * 2,
    }


def main():
    import bench
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    a = p.parse_args()
    model = Qwen35Text.from_hf(a.model)
    tok = AutoTokenizer.from_pretrained(a.model)
    requests = bench.build_requests(tok, bench.SEED)
    prompts = [tok.encode(r["prompt"], add_special_tokens=False) for r in requests]
    lengths = [len(x) for x in prompts]
    unique, pairs = prefix_work(prompts)
    ops = operation_count(model, unique, pairs, lengths)
    compact_pf = (ops["dense_with_perfect_final_layer_row_elimination_flops"]
                  + ops["full_attention_with_final_layer_sampled_rows_flops"])
    # This is a conditional roofline for conventional exact dense QK/PV and projection GEMMs on one GPU.
    # GDN, softmax, transfers and decode are excluded. A different exact algorithm can change the work.
    print(json.dumps({"workload": "unchanged official sample prompts, all available",
                      "requests": len(requests), "logical_tokens": sum(lengths), "unique_prefix_trie_tokens": unique,
                      "unique_causal_query_key_pairs": pairs, **ops,
                      "a100_dense_bf16_peak_tflops": 312,
                      "prefill_conditional_floor_seconds": compact_pf / 312e12,
                      "attention_and_dense_seconds_at_280_tflops": compact_pf / 280e12,
                      "optimistic_qps_ceiling_at_312_tflops": len(requests) * 312e12 / compact_pf}, indent=2))


if __name__ == "__main__":
    main()

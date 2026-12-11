"""Audit compulsory prefill work on the public sample with exact, unpaged prefix sharing."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from itertools import pairwise
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "third_party/official_challenge/2627/client")]

from hermes.memory.budget import Qwen35Text  # noqa: E402


def decoder_matrix_headers(model_dir):
    marker = "language_model.layers."
    for shard in sorted(Path(model_dir).glob("*.safetensors")):
        with shard.open("rb") as stream:
            size = int.from_bytes(stream.read(8), "little")
            header = json.loads(stream.read(size))
        for name, tensor in header.items():
            if marker not in name or not name.endswith(".weight"):
                continue
            if tensor["dtype"] == "BF16" and len(tensor["shape"]) == 2:
                layer, matrix = name.split(marker, 1)[1].split(".", 1)
                yield shard, size, int(layer), matrix, tensor


def checkpoint_gemm_work(model_dir, model, unique_tokens, final_rows):
    """Count required GEMM arithmetic directly from checkpoint matrix dimensions."""
    import collections
    import math

    if model.layer_types[-1] != "full_attention":
        raise ValueError("this final-layer row reduction assumes full attention in the final layer")
    seen_layers = set()
    seen_matrices = set()
    groups = collections.Counter()
    for _, _, layer, name, tensor in decoder_matrix_headers(model_dir):
        if (layer, name) in seen_matrices:
            raise ValueError(f"duplicate decoder matrix header: {layer}.{name}")
        seen_layers.add(layer)
        seen_matrices.add((layer, name))
        final_kv = name in ("self_attn.k_proj.weight", "self_attn.v_proj.weight")
        group = name.split(".", 1)[0]
        rows = final_rows if layer == model.layers - 1 and not final_kv else unique_tokens
        groups[group] += 2 * math.prod(tensor["shape"]) * rows
    if seen_layers != set(range(model.layers)):
        raise ValueError("checkpoint matrix headers do not cover every configured text layer")
    return {"matrix_count": len(seen_matrices), "flops_by_family": dict(groups),
            "dense_with_perfect_final_layer_row_elimination_flops": sum(groups.values())}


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
    mlp_compact = 2 * ((model.n_full + model.n_linear - 1) * unique_tokens + len(prompt_lengths)) * mlp
    gdn_proj = 2 * unique_tokens * model.n_linear * (linear - mlp)
    factor = 4 * model.n_heads * d  # QK and PV, two FLOPs per multiply-add
    return {
        "dense_full_flops": dense,
        "dense_with_perfect_final_layer_row_elimination_flops": compact,
        "dense_mlp_flops_after_elimination": mlp_compact,
        "dense_gdn_projection_flops_after_elimination": gdn_proj,
        "dense_full_attention_projection_flops_after_elimination": compact - mlp_compact - gdn_proj,
        "full_attention_all_rows_flops": factor * q_full_pairs,
        "full_attention_with_final_layer_sampled_rows_flops": factor * ((model.n_full - 1) * pairs + last),
        "gdn_sequential_formulation_flops": (
            6 * unique_tokens * model.n_linear * model.lin_v_heads * model.lin_k_dim * model.lin_v_dim
        ),
        "compulsory_int8_kv_write_bytes": unique_tokens * model.n_full * kv // d * (d + 4),
        "per_sequence_fp32_gdn_state_and_bf16_conv_bytes": model.gdn_state_bytes(),
        "host_embedding_h2d_bytes_if_each_unique_row_is_copied_once": unique_tokens * h * 2,
    }


def execution_budget(ops, request_count, target_qps, gpu_tflops, cpu_tflops):
    """Optimistic resource bounds, all independent of the implementation and benchmark instrumentation."""
    dense = ops["dense_with_perfect_final_layer_row_elimination_flops"]
    attention = ops["full_attention_with_final_layer_sampled_rows_flops"]
    work = dense + attention
    seconds = request_count / target_qps
    gpu_capacity = gpu_tflops * 1e12 * seconds
    cpu_capacity = cpu_tflops * 1e12 * seconds
    attention_reductions = {
        # Arithmetic counts only. Strassen on BF16 cannot simply round its intermediate sums and preserve results.
        f"strassen_{levels}_levels": (1 - (7 / 8) ** levels) * attention
        for levels in (1, 2)
    }
    return {
        "target_seconds": seconds,
        "conditional_gpu_remaining_flops_over_budget": max(work - gpu_capacity, 0),
        "minimum_extra_independent_tflops_to_hit_budget": max(work - gpu_capacity, 0) / seconds / 1e12,
        "cpu_fp32_peak_assumed_tflops": cpu_tflops,
        "conditional_perfect_cpu_gpu_overlap_seconds": work / ((gpu_tflops + cpu_tflops) * 1e12),
        "conditional_gpu_cpu_flops_over_budget": max(work - gpu_capacity - cpu_capacity, 0),
        "attention_multiplication_flop_reduction_ignoring_additions_and_padding": attention_reductions,
    }


def checkpoint_structure(model_dir):
    """Count existing exact zeros and duplicate rows without changing the checkpoint."""
    import numpy as np

    total = zeros = groups = sparse_groups = duplicate_rows = matrix_count = sparse_matrices = 0
    for shard, n, _, _, tensor in decoder_matrix_headers(model_dir):
        rows, cols = tensor["shape"]
        data = np.memmap(shard, dtype="<u2", mode="r", offset=8 + n + tensor["data_offsets"][0],
                         shape=(rows, cols))
        matrix_count += 1
        total += data.size
        groups += rows * (cols // 4)
        digests = set()
        eligible = 0
        for start in range(0, rows, 256):
            block = data[start:start + 256]
            zero = (block & 0x7fff) == 0
            zeros += int(zero.sum())
            aligned = zero[:, :cols // 4 * 4].reshape(-1, 4)
            eligible += int((aligned.sum(axis=1) >= 2).sum())
            digests.update(hashlib.blake2b(row, digest_size=16).digest() for row in block)
        sparse_groups += eligible
        sparse_matrices += cols % 4 == 0 and eligible == rows * cols // 4
        duplicate_rows += rows - len(digests)
        del data
    if matrix_count == 0:
        raise ValueError("no BF16 language decoder matrices found")
    return {"decoder_matrices": matrix_count, "bf16_values": total, "exact_zeros": zeros,
            "groups_of_four_along_input": groups, "groups_with_at_least_two_exact_zeros": sparse_groups,
            "fully_2to4_matrices": sparse_matrices, "duplicate_rows_within_same_matrix": duplicate_rows}


def main():
    import bench
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--target-qps", type=float, default=0.8)
    p.add_argument("--checkpoint-structure", action="store_true", help="scan checkpoint matrices for exact redundancy")
    p.add_argument("--cpu-tflops", type=float, default=64 * 2.8 * 32 / 1e3,
                   help="assumed dual EPYC 7543 FP32 vector peak at base frequency (optimistic for BF16 operands)")
    a = p.parse_args()
    if a.target_qps <= 0 or a.cpu_tflops < 0:
        p.error("target QPS must be positive and CPU peak nonnegative")
    model = Qwen35Text.from_hf(a.model)
    tok = AutoTokenizer.from_pretrained(a.model)
    requests = bench.build_requests(tok, bench.SEED)
    prompts = [tok.encode(r["prompt"], add_special_tokens=False) for r in requests]
    lengths = [len(x) for x in prompts]
    unique, pairs = prefix_work(prompts)
    ops = operation_count(model, unique, pairs, lengths)
    checkpoint = checkpoint_gemm_work(a.model, model, unique, len(requests))
    if checkpoint["dense_with_perfect_final_layer_row_elimination_flops"] != ops["dense_with_perfect_final_layer_row_elimination_flops"]:
        raise ValueError("checkpoint matrix dimensions and config-derived GEMM arithmetic disagree")
    compact_pf = (ops["dense_with_perfect_final_layer_row_elimination_flops"]
                  + ops["full_attention_with_final_layer_sampled_rows_flops"])
    # This is a conditional roofline for conventional exact dense QK/PV and projection GEMMs on one GPU.
    # GDN, softmax, transfers and decode are excluded. A different exact algorithm can change the work.
    print(json.dumps({"workload": "unchanged official sample prompts, all available",
                      "requests": len(requests), "logical_tokens": sum(lengths), "unique_prefix_trie_tokens": unique,
                      "unique_causal_query_key_pairs": pairs, **ops,
                      "checkpoint_gemm": checkpoint,
                      **({"checkpoint_structure": checkpoint_structure(a.model)} if a.checkpoint_structure else {}),
                      "execution_budget": execution_budget(ops, len(requests), a.target_qps, 312, a.cpu_tflops),
                      "a100_dense_bf16_peak_tflops": 312,
                      "prefill_conditional_floor_seconds": compact_pf / 312e12,
                      "attention_and_dense_seconds_at_280_tflops": compact_pf / 280e12,
                      "optimistic_qps_ceiling_at_312_tflops": len(requests) * 312e12 / compact_pf}, indent=2))


if __name__ == "__main__":
    main()

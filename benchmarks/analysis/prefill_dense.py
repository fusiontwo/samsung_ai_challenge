"""Join Qwen3.5 decoder weights to the pinned vLLM packed operators and scheduler shapes."""
import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

from prefill_work import decoder_matrix_headers


# Qwen3_5ForCausalLM.packed_modules_mapping and the GDN weight loader.
PACKED_MODULES = {
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "mlp.gate_up_proj": ("mlp.gate_proj", "mlp.up_proj"),
    "linear_attn.in_proj_qkvz": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    "linear_attn.in_proj_ba": ("linear_attn.in_proj_b", "linear_attn.in_proj_a"),
}
SOURCE_TO_RUNTIME = {source: runtime for runtime, sources in PACKED_MODULES.items() for source in sources}


def packed_operations(model):
    operations = defaultdict(list)
    for _, _, layer, name, tensor in decoder_matrix_headers(model):
        source = name.removesuffix(".weight")
        operations[layer, SOURCE_TO_RUNTIME.get(source, source)].append((source, *tensor["shape"]))
    if not operations:
        raise ValueError("no BF16 text decoder matrices found")
    for (layer, op), weights in sorted(operations.items()):
        input_dims = {shape[2] for shape in weights}
        expected = set(PACKED_MODULES.get(op, (op,)))
        if len(weights) != len(expected) or {shape[0] for shape in weights} != expected or len(input_dims) != 1:
            raise ValueError(f"unexpected checkpoint layout for layer {layer}, operator {op}: {weights}")
        yield layer, op, weights, sum(shape[1] for shape in weights), input_dims.pop()


def scheduler_shapes(steps):
    with steps.open(newline="") as stream:
        rows = [(int(r["pf_tok"]), int(r["dec_tok"])) for r in csv.DictReader(stream)]
    # This records useful rows before CUDA Graph padding and applies only to prefill-bearing steps.
    return Counter(prefill + decode for prefill, decode in rows if prefill)


def write_workload_shapes(model, steps, weights_path, shapes_path):
    operations = list(packed_operations(model))
    with weights_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("layer", "checkpoint_weight", "n", "k", "serving_operator", "packed_n", "packed_k"))
        for layer, op, weights, n, k in operations:
            for name, weight_n, weight_k in weights:
                writer.writerow((layer, f"{name}.weight", weight_n, weight_k, op, n, k))

    operations_by_shape = Counter((op, n, k) for _, op, _, n, k in operations)
    batches = scheduler_shapes(steps)
    if not batches:
        raise ValueError("no prefill-bearing steps in scheduler trace")
    rows = []
    for m, steps_seen in batches.items():
        for (op, n, k), layers in operations_by_shape.items():
            invocations = steps_seen * layers
            rows.append((op, m, n, k, steps_seen, layers, invocations, 2 * m * n * k * invocations,
                         2 * n * k * invocations, 2 * m * (k + n) * invocations))
    with shapes_path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("serving_operator", "scheduled_m", "n", "k", "scheduler_steps", "layers_per_step",
                         "inferred_invocations", "logical_flops", "weight_operand_bytes",
                         "activation_operand_bytes"))
        writer.writerows(sorted(rows, key=lambda row: -row[7]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--steps", required=True, type=Path)
    parser.add_argument("--weights-out", required=True, type=Path)
    parser.add_argument("--shapes-out", required=True, type=Path)
    args = parser.parse_args()
    write_workload_shapes(args.model, args.steps, args.weights_out, args.shapes_out)


if __name__ == "__main__":
    main()

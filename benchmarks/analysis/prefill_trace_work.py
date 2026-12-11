"""Reconcile actual T2 prompt work with the exact-prefix arithmetic floor."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def audit(trie, runs):
    reports = {}
    for run in runs:
        target_count = trie["requests"]
        rows = [json.loads(line.split("[hermes] req ", 1)[1])
                for line in (run / "server.log").read_text(errors="replace").splitlines()
                if "[hermes] req " in line]
        warmup = [row for row in rows if row["prompt"] == 1]
        rows = [row for row in rows if row["prompt"] != 1]
        if len(rows) != target_count or sum(r["prompt"] for r in rows) != trie["logical_tokens"]:
            raise ValueError(f"{run.name}: the engine trace does not match the workload")
        if any(min(r["hit_gpu"], r["hit_host"]) < 0 or r["preempt"] for r in rows):
            raise ValueError(f"{run.name}: one-hit arithmetic is invalid for missing hits or replayed requests")
        work = [(row["prompt"], row["hit_gpu"] + row["hit_host"]) for row in rows]
        computed = sum(length - hit for length, hit in work)
        unique = trie["unique_prefix_trie_tokens"]
        # The final-layer dead-row optimization, launch padding and speculative
        # cells are outside this logical one-pass QK/PV count.
        pairs = sum((length * (length + 1) - hit * (hit + 1)) // 2 for length, hit in work)
        prefix_pairs = trie["unique_causal_query_key_pairs"]
        reports[run.name] = {
            "logical_input_tokens": sum(length for length, _ in work),
            "ideal_unique_input_tokens": unique,
            "actual_prompt_tokens_after_recorded_hits": computed,
            "duplicate_initial_tokens_above_ideal": computed - unique,
            "recomputed_after_preemption": 0,
            "target_generated_tokens": sum(row["out"] for row in rows),
            "warmup_generated_tokens_excluded": sum(row["out"] for row in warmup),
            "required_logical_causal_pairs": prefix_pairs,
            "logical_causal_pairs_before_last_layer_elimination": pairs,
            "token_amplification": computed / unique,
            "logical_attention_amplification": pairs / prefix_pairs,
            "dense_prefill_flops_if_all_token_rows_execute": round(trie["dense_full_flops"] / unique) * computed,
            "executed_attention_flops_including_masked_tiles": None,
            "kv_hbm_traffic_amplification": None,
        }
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trie", type=Path, help="prefill_work.py JSON for the identical prompt set")
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--json", required=True, type=Path)
    args = parser.parse_args()
    record = audit(json.loads(args.trie.read_text()), args.runs)
    args.json.write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()

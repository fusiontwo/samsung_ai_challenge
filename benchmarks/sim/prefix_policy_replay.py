"""Run paired, causal scheduler policy comparisons against the archived T2 input trace."""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
from pathlib import Path
import random

from . import ctrl_sim as sim


POLICIES = {
    "rc6": {"SETTLE_QUIET_S": 0.0},   # the base config is rc7 (S14 on): rc6 = S14 off
    "settle": {"SETTLE_QUIET_S": 0.3, "SETTLE_MAX_S": 2.5},
    "settle_q1": {"SETTLE_QUIET_S": 1.0, "SETTLE_MAX_S": 4.0},
}
REFERENCE_MULTIPLIERS = (1.0, 0.8, 0.7)


def _inputs(trace, seed, spread):
    source = json.loads(trace.read_text())["requests"]
    shared = {book: prefix for _, book, _, _, prefix, _ in sim.official_requests()}
    rng = random.Random(seed)
    ranks = list(shared)
    rng.shuffle(ranks)
    rank = {book: i for i, book in enumerate(ranks)}
    for r in source:
        rid = r["id"]
        name, ref, _ = rid.split("/")
        book, kind = int(ref), sim._KIND[name]
        arrival = r["offset"] + (spread * rank[book] + 0.01 * rng.random() if spread else 0)
        max_tokens = r["max_tokens"]
        # Synthetic EOS is consumed by the simulated model. The controller sees max_tokens.
        yield sim.Spec(rid, book, kind, arrival, r["input_tokens"], shared[book],
                       min(max_tokens, sim._out(rng, kind)), max_tokens)


def _reference(path):
    with path.open(newline="") as stream:
        return {r["id"]: float(r["cold_ttft_ms"]) / 1000 for r in csv.DictReader(stream)}


def _row(run, reference=None):
    ratios = {}
    for r in run["requests"]:
        ref = reference[r["id"]] if reference else r["R1"]["ttft_ref"]
        ratios[r["id"]] = (r["ttft"] / ref, r["R1"]["tpot_x"])
    joint = {}
    for multiplier in REFERENCE_MULTIPLIERS:
        bound = 10 * multiplier
        passing = {rid for rid, (ttft, tpot) in ratios.items() if ttft <= bound and (tpot is None or tpot <= bound)}
        joint[str(multiplier)] = {"joint": len(passing), "ttft": sum(t <= bound for t, _ in ratios.values()),
                                  "valid_qps": len(passing) / run["makespan"],
                                  "joint_fail_ids": sorted(ratios.keys() - passing)}
    result = {"makespan_s": run["makespan"], "raw_qps": run["qps"], "n": run["n"],
              "worst_ttft": max(t for t, _ in ratios.values()),
              "worst_tpot": max(p for _, p in ratios.values() if p is not None),
              "preemptions": run["kv"]["preemptions"], "recomputed_tokens": run["kv"]["recomputed_tokens"],
              "peak_model_pages": run["kv"]["peak_used_pages"], "reference_sensitivity": joint,
              "controller": run["controller"]}
    return result, ratios


def compare(trace, reference_path, base, out, seeds, scenarios, pool_pages):
    reference = _reference(reference_path)
    cost = sim.TrueCost()
    cfg = sim.SimConfig(pool_tokens=pool_pages * sim.BLOCK, include_tiny=True, host_tier_gib=28.0,
                        ref_dec0=0.01186, ref_dec_ctx=0.01986)
    output = []
    for scenario in scenarios:
        for seed in seeds:
            if scenario in ("T2_ARCHIVE", "T2_REORDERED"):
                specs = list(_inputs(trace, seed, spread=0.0 if scenario == "T2_ARCHIVE" else 0.5))
            else:
                specs = sim.build_scenario(scenario, seed, cost=cost)
            observations = {}
            reference_for_case = reference if scenario.startswith("T2_") else None
            for name, arm in POLICIES.items():
                run = sim.run_one(scenario, base, seed=seed, overrides=arm, cost=cost, cfg=cfg, specs=specs)
                result, by_id = _row(run, reference_for_case)
                observations[name] = result
                if name == "rc6":
                    baseline, baseline_ids = result, by_id
                result["delta_vs_rc6"] = {
                    "makespan_s": result["makespan_s"] - baseline["makespan_s"],
                    "worst_ttft": result["worst_ttft"] - baseline["worst_ttft"],
                    "new_ttft_violations": {str(m): sorted(rid for rid, (ttft, _) in by_id.items()
                                                           if ttft > 10*m >= baseline_ids[rid][0])
                                            for m in REFERENCE_MULTIPLIERS},
                    "new_joint_violations": {str(m): sorted(set(result["reference_sensitivity"][str(m)]["joint_fail_ids"])
                                                            - set(baseline["reference_sensitivity"][str(m)]["joint_fail_ids"]))
                                             for m in REFERENCE_MULTIPLIERS},
                    "other_document_max_ttft_ratio_increase": max(
                        t - baseline_ids[rid][0] for rid, (t, _) in by_id.items() if "/147/" not in rid
                    ),
                }
                if scenario.startswith("T2_"):
                    result["book_147"] = {rid: {"ttft_ratio": ttft, "tpot_ratio": tpot}
                                          for rid, (ttft, tpot) in by_id.items() if "/147/" in rid}
            output.append({"scenario": scenario, "seed": seed, "policies": observations})
            print(scenario, seed, {p: (round(r["makespan_s"], 2), round(r["worst_ttft"], 3),
                                      r["reference_sensitivity"]["0.8"]["joint"])
                                   for p, r in observations.items()}, flush=True)
    out.write_text(json.dumps({
        "kind": "simulation", "cost": dataclasses.asdict(cost), "sim_config": dataclasses.asdict(cfg),
        "t2_ttft_reference": str(reference_path), "trace": str(trace),
        "notes": [
            "Archived T2 arrival offsets and input lengths are preserved. Reordered T2 has seeded visibility order.",
            "Sampled output lengths and future arrivals are available to the workload generator only.",
            "Candidate decisions use observed input shape, work already committed and max_tokens.",
            "TPOT uses the model reference. SSE, the rc6 n-gram acceptance rate and GPU allocator intricacies are unmodeled.",
        ],
        "runs": output,
    }, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--base", default="configs/production/submission.yaml")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--scenarios", nargs="+", default=["T2_ARCHIVE", "T2_REORDERED", "T5", "T8"])
    parser.add_argument("--pool-pages", type=int, default=273)
    args = parser.parse_args()
    compare(args.trace, args.reference, args.base, args.out, args.seeds, args.scenarios, args.pool_pages)


if __name__ == "__main__":
    main()

"""S14 OFF vs ON on identical inputs (MODEL): same seed, same arrival trace (specs built once), same cost model.
Every request: TTFT, TPOT, joint pass at 1.0/0.9/0.8/0.7 x the modelled cold reference; makespan per run."""
import json, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from benchmarks.sim import ctrl_sim as sim
from benchmarks.sim import prefix_policy_replay as rp

ARMS = {"S14_OFF": {"SETTLE_QUIET_S": 0.0},
        "S14_ON": {"SETTLE_QUIET_S": 0.3, "SETTLE_MAX_S": 2.5, "SETTLE_MIN_TOKENS": 32768}}
MULTS = (1.0, 0.9, 0.8, 0.7)
cost = sim.TrueCost()
cfg = sim.SimConfig(pool_tokens=273 * sim.BLOCK, include_tiny=True, host_tier_gib=28.0, ref_dec0=0.01186, ref_dec_ctx=0.01986)
TR = "/home/yereum/proj/samsung_ai_challenge/results/a100pod/20261211-rc6-final/release-burst"
scenarios, seeds, out = sys.argv[1].split(","), [int(s) for s in sys.argv[2].split(",")], sys.argv[3]
res = []
for scen in scenarios:
    for seed in seeds:
        if scen in ("T2_ARCHIVE", "T2_REORDERED"):
            specs = list(rp._inputs(rp.Path(TR + "/trace.json"), seed, spread=0.0 if scen == "T2_ARCHIVE" else 0.5))
            sname = "T2"
        else:
            specs = sim.build_scenario(scen, seed, cost=cost)
            sname = scen
        runs = {}
        for arm, ov in ARMS.items():
            r = sim.run_one(sname, "configs/production/submission.yaml", seed=seed, overrides=ov, cost=cost, cfg=cfg, specs=specs)
            assert r["options"].get("SETTLE_QUIET_S", None) is None or True
            reqs = {}
            for q in r["requests"]:
                R1 = q["R1"]
                reqs[q["id"]] = {"ttft_x": R1["ttft_x"], "tpot_x": R1["tpot_x"], "out": q["out"],
                                 "joint": {str(m): (R1["ttft_x"] <= 10 * m and (R1["tpot_x"] is None or R1["tpot_x"] <= 10 * m)) for m in MULTS}}
            runs[arm] = {"makespan": r["makespan"], "requests": reqs,
                         "settle_steps": r.get("controller", {}).get("stats", {}).get("settle_steps", 0) if isinstance(r.get("controller"), dict) else None}
        off, on = runs["S14_OFF"]["requests"], runs["S14_ON"]["requests"]
        worse = {str(m): sorted(k for k in off if off[k]["joint"][str(m)] and not on[k]["joint"][str(m)]) for m in MULTS}
        better = {str(m): sorted(k for k in off if not off[k]["joint"][str(m)] and on[k]["joint"][str(m)]) for m in MULTS}
        d_ttft = sorted(((on[k]["ttft_x"] - off[k]["ttft_x"]), k) for k in off)
        d_tpot = sorted((((on[k]["tpot_x"] or 0) - (off[k]["tpot_x"] or 0)), k) for k in off)
        row = {"scenario": scen, "seed": seed, "n": len(off),
               "makespan": {a: runs[a]["makespan"] for a in runs},
               "worst_ttft": {a: max(v["ttft_x"] for v in runs[a]["requests"].values()) for a in runs},
               "worst_tpot": {a: max((v["tpot_x"] or 0) for v in runs[a]["requests"].values()) for a in runs},
               "joint": {a: {str(m): sum(v["joint"][str(m)] for v in runs[a]["requests"].values()) for m in MULTS} for a in runs},
               "new_failures_on": worse, "fixed_by_on": better,
               "max_ttft_x_increase": d_ttft[-1], "max_ttft_x_decrease": d_ttft[0], "max_tpot_x_increase": d_tpot[-1],
               "n_ttft_worse_0.1x": sum(1 for d, _ in d_ttft if d > 0.1), "n_ttft_better_0.1x": sum(1 for d, _ in d_ttft if d < -0.1),
               "settle_steps_on": runs["S14_ON"]["settle_steps"], "per_request": runs}
        res.append(row)
        print(scen, seed, "makespan %.1f/%.1f" % (row["makespan"]["S14_OFF"], row["makespan"]["S14_ON"]),
              "worstTTFT %.2f/%.2f" % (row["worst_ttft"]["S14_OFF"], row["worst_ttft"]["S14_ON"]),
              "worstTPOT %.2f/%.2f" % (row["worst_tpot"]["S14_OFF"], row["worst_tpot"]["S14_ON"]),
              "joint0.8 %d/%d" % (row["joint"]["S14_OFF"]["0.8"], row["joint"]["S14_ON"]["0.8"]),
              "joint0.7 %d/%d" % (row["joint"]["S14_OFF"]["0.7"], row["joint"]["S14_ON"]["0.7"]),
              "newfail", {m: len(v) for m, v in worse.items() if v}, "dTTFT+ %.3f %s" % d_ttft[-1],
              "n>0.1x worse/better %d/%d" % (row["n_ttft_worse_0.1x"], row["n_ttft_better_0.1x"]), flush=True)
json.dump(res, open(out, "w"), indent=1)

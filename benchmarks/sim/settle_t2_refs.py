"""T2 OFF vs ON (same specs / seed / cost) judged against BOTH references: the simulator's modelled cold reference
and the measured same-pod A100 cold reference of the rc6-final session (results/a100pod/20261211-rc6-final)."""
import json, sys, collections
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2]))
from benchmarks.sim import ctrl_sim as sim
from benchmarks.sim import prefix_policy_replay as rp
TR = rp.Path("/home/yereum/proj/samsung_ai_challenge/results/a100pod/20261211-rc6-final/release-burst")
meas = rp._reference(TR / "request_slo_breakdown.csv")
cost = sim.TrueCost()
cfg = sim.SimConfig(pool_tokens=273 * sim.BLOCK, include_tiny=True, host_tier_gib=28.0, ref_dec0=0.01186, ref_dec_ctx=0.01986)
ARMS = {"OFF": {"SETTLE_QUIET_S": 0.0}, "ON": {"SETTLE_QUIET_S": 0.3, "SETTLE_MAX_S": 2.5, "SETTLE_MIN_TOKENS": 32768}}
out = []
for scen in ("T2_ARCHIVE", "T2_REORDERED"):
    for seed in (0, 1, 2, 3):
        specs = list(rp._inputs(TR / "trace.json", seed, spread=0.0 if scen == "T2_ARCHIVE" else 0.5))
        rows = {}
        for arm, ov in ARMS.items():
            r = sim.run_one("T2", "configs/production/submission.yaml", seed=seed, overrides=ov, cost=cost, cfg=cfg, specs=specs)
            rows[arm] = {q["id"]: (q["ttft"], q["R1"]["ttft_ref"], q["R1"]["tpot_x"]) for q in r["requests"]}
            rows[arm + "_mk"] = r["makespan"]
        line = [scen, seed]
        for refname in ("model", "a100"):
            def ratio(arm, rid):
                t, mref, tp = rows[arm][rid]
                return t / (mref if refname == "model" else meas[rid])
            for arm in ("OFF", "ON"):
                rs = {rid: ratio(arm, rid) for rid in rows[arm]}
                tp = {rid: rows[arm][rid][2] or 0 for rid in rows[arm]}
                j = {m: sum(1 for rid in rs if rs[rid] <= 10 * m and tp[rid] <= 10 * m) for m in (1.0, 0.8, 0.7)}
                line.append(f"{refname}/{arm} worst {max(rs.values()):.2f} j1.0 {j[1.0]} j0.8 {j[0.8]} j0.7 {j[0.7]}")
            new08 = sorted(rid for rid in rows["OFF"] if ratio("OFF", rid) <= 8 < ratio("ON", rid))
            line.append(f"{refname} new>8x {len(new08)} {sorted(set(r.split('/')[1] for r in new08))}")
        book = collections.defaultdict(dict)
        for rid in rows["OFF"]:
            b = rid.split("/")[1]
            for arm in ("OFF", "ON"):
                book[b][arm] = max(book[b].get(arm, 0), rows[arm][rid][0] / meas[rid])
        line.append("a100 per-book worst OFF->ON " + " ".join(f"{b}:{v['OFF']:.1f}->{v['ON']:.1f}" for b, v in sorted(book.items(), key=lambda kv: -kv[1]['ON'])))
        line.append(f"makespan {rows['OFF_mk']:.1f}->{rows['ON_mk']:.1f}")
        print(" | ".join(map(str, line)), flush=True)

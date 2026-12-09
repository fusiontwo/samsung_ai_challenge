"""MODEL: the calibrated v1.2.2 simulator (calibrate_w03.py best fit) on the official-sample requests under Poisson
arrivals at several rates, N seeds each: where would the worst TTFT / TPOT ratio cross 10x? Research only.
Usage: rate_sweep.py RATES(comma list) [SEEDS=10] [OUT=results/sim/rate_sweep_v122.json]"""
import dataclasses, json, random, sys, time
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import calibrate_w03 as cw

reqs0, rows = cw.workload()
c = cw.cost(t0_prefill=0.005, ctx_s=1e-7)          # best fit (sim_calibration.json)
pool = 285 * cw.PAGE
pol = cw.policy(incremental=False)
sref = cw.single(reqs0, c)                          # single-run reference (arrival-independent)
out = {}
for rate in [float(x) for x in sys.argv[1].split(",")]:
    res = []
    for seed in range(int(sys.argv[2]) if len(sys.argv) > 2 else 10):
        rng = random.Random(f"{20261201 + seed}:sample:arrival")
        t, reqs = 0.0, []
        for r in reqs0:
            t += rng.expovariate(rate)
            reqs.append(dataclasses.replace(r, arrival=t))
        t0 = time.time()
        s = cw.simulate(c, pol, pool_tokens=pool, reqs=reqs, sref=sref)
        res.append({"seed": seed, "qps": s["qps"], "span": s["span"], "last_arrival": reqs[-1].arrival,
                    "ttft_x": s["max_ttft_x"], "tpot_x": s["max_tpot_x"], "sim_s": time.time() - t0})
    out[rate] = res
    q = sorted(x["qps"] for x in res); tt = sorted(x["ttft_x"] for x in res); tp = sorted(x["tpot_x"] for x in res)
    lag = sorted(x["span"] - x["last_arrival"] for x in res)
    print(f"rate {rate:5.3f}: qps {q[0]:.4f}..{q[-1]:.4f}  tail after last arrival {lag[0]:6.1f}..{lag[-1]:6.1f} s  "
          f"worst ttft_x {tt[len(tt)//2]:5.2f} (median) {tt[-1]:5.2f} (max)  worst tpot_x {tp[len(tp)//2]:5.2f} / {tp[-1]:5.2f}  "
          f"seeds over 10x: {sum(1 for x in res if x['ttft_x'] > 10 or x['tpot_x'] > 10)}/{len(res)}", flush=True)
json.dump(out, open(sys.argv[3] if len(sys.argv) > 3 else "results/sim/rate_sweep_v122.json", "w"), indent=1)

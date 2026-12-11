#!/usr/bin/env python3
"""Four performance ceilings per workload + kernel roofline + Amdahl levers (CPU only; arithmetic on recorded data).

Outputs (next to this file unless --out):
  performance_ceiling.json   per workload: measured QPS, Theoretical / Empirical / SOTA / Integrated ceilings,
                             calibration of the schedule model against the measured makespans
  kernel_roofline.csv        operator family x representative shape: FLOPs, bytes, nominal 40GB bound, measured rate
  amdahl.csv                 levers on the current system (T8, T2): cost now, achievable, saving, resulting QPS

Ceilings (all MODEL compositions; their inputs are tagged where they are defined):
  Theoretical   NOMINAL A100 40GB rates (rates.theoretical40), no KV limit, no SLO pacing, decode rows ride prompt
                chunks; the workload's real arrival times and prompt / output / reuse token counts
  Empirical     the same schedule at the best rates MEASURED on the A100 80GB pods (rates.empirical80), plus the 40GB
                projection (bandwidth terms x 1555/1935, compute unchanged)
  SOTA          empirical + implementations the repository's literature notes name (fused SwiGLU; the model's own
                MTP head at the dev-measured 2.24 tokens per target pass); UNKNOWN elsewhere (= empirical)
  Integrated    24 GiB plan: KV pool of the golden build (vLLM "GPU KV cache size"), TPOT pacing just inside the SLO
                (kappa 9.7 x the reference TPOT), EDF order; three numbers: finite-workload QPS (real arrivals),
                sustainable capacity (long saturated stream), SLO-constrained ceiling (largest Poisson rate with
                every request within 10x TTFT and TPOT of the cold single-run reference)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import random
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import model_inventory as mi  # noqa: E402
import rates  # noqa: E402
import sim  # noqa: E402
import traces  # noqa: E402

KAPPA_SLO = 9.7            # pacing just inside the 10x TPOT limit (integrated ceiling)
KAPPA_PROD = 6.0           # production S8 ceiling of kappa (configs/production/submission.yaml HERMES_SLO_KAPPA_MAX)
MTP_PHI = 2.24             # tokens per target forward, native MTP k=2, dev RTX 5080 EXP-075 (AGENTS.md 2026-12-10 22:30)
POOL_PER_GIB = None        # set in main(): KV pool tokens per GiB of KV memory (golden build)
SOTA = [   # repository literature notes only (no web); UNKNOWN = no faster SM80 figure in the notes
    {"operator": "dense BF16 GEMM (M = 7,616)", "sota": "UNKNOWN beyond measured",
     "measured": "216.7-240.1 TF/s (results/a100pod/20261210/hw_ceiling_pcie.json)",
     "note": "docs/research/sota_2025/B_hybrid_models.md:283 estimates 170-235 TF/s on A100: below the measurement"},
    {"operator": "SwiGLU (gate_up + act_mul)", "sota": "packed gate/up + fused activation: gate_up 15.13 -> 13.91 ms, "
     "bit-identical (dev RTX 5080; A100 NOT MEASURED)",
     "source": "results/a100pod/20261211-profile-audit/packed_swiglu_rtx5080_ab.json"},
    {"operator": "prefill attention (head_dim 256, GQA 4, causal)", "sota": "UNKNOWN beyond measured (FA2 class on SM80)",
     "measured": "183.4-186.9 TF/s isolated (a100_pcie_host_prefill_fixed.json, bubble_bench_pcie_c7616.json)",
     "note": "B_hybrid_models.md:284 estimates 130-190 TF/s; FA3 / FA4 are Hopper / Blackwell only "
             "(D_prefill_kernels_kv_precision.md:68-69); INT8 QK (D:98) is activation INT8 = not permitted "
             "(compliance row 23)"},
    {"operator": "GDN chunked prefill", "sota": "FlashInfer GDN on SM80: 1.439 vs 1.619 ms per layer at 7,616 tokens "
     "(-11%, A100 80GB, isolated)", "source": "results/a100pod/20261210/bubble_bench_pcie_c7616.json",
     "note": "SparseGDN 1.50-1.93x (B_hybrid_models.md:176) is approximate: not permitted"},
    {"operator": "decode weight passes", "sota": "native MTP k = 2: 2.24 tokens per target forward (dev RTX 5080, "
     "EXP-075, functional); MTP-W on the A100: T2 240.26 -> 210.99 s (RULE_UNCERTAIN, compliance row 4c)",
     "source": "AGENTS.md decisions 2026-12-10 22:30 / 2026-12-11 04:02; results/a100pod/20261211-mtpw"},
    {"operator": "decode attention, norms, KV write, sampling", "sota": "UNKNOWN"},
]


def group_of(rid: str):
    p = rid.split("/")
    return p[1] if len(p) >= 2 else rid


def sim_requests(w):
    line = traces.ref_tpot_line()
    out = []
    for r in w["requests"]:
        out.append({"arrival": r["arrival"], "n": r["n"], "hit": r["hit"], "out": r["out"], "group": group_of(r["id"]),
                    "ref_ttft": r["ref_ttft"],
                    "ref_tpot_line": line["dec0_s"] + line["per_Mtok_s"] * (r["n"] + r["out"] / 2) / 1e6})
    return out


def stream(w, n_cycles, rate, seed):
    """Long stream of the workload's documents (no reuse between them), Poisson arrivals at `rate` (inf = all at 0)."""
    base = sim_requests(w)
    rnd = random.Random(seed)
    out, t = [], 0.0
    for c in range(n_cycles):
        docs = base[:]
        rnd.shuffle(docs)
        for d in docs:
            if rate != math.inf:
                t += rnd.expovariate(rate)
            out.append(dict(d, arrival=t, hit=0, group=f"{c}:{d['group']}"))
    return out


def run(reqs, stepper, **kw):
    r = sim.simulate(reqs, stepper, **kw)
    r.pop("requests")
    return r


def slo_rate(w, stepper, *, pool, kappa, phi=1.0, lo=0.005, hi=None, n_cycles=5, seeds=(1, 2), iters=8):
    """Largest Poisson rate with every request of the stream within 10x TTFT and TPOT (bisection)."""
    if hi is None:
        hi = 0.2
    ok_at = None
    for _ in range(iters):
        mid = math.sqrt(lo * hi)
        good = all(sim.simulate(stream(w, n_cycles, mid, s), stepper, pool=pool, kappa=kappa, phi=phi)["slo_all"]
                   for s in seeds)
        if good:
            lo, ok_at = mid, mid
        else:
            hi = mid
    return {"rate": ok_at, "bracket": [lo, hi], "seeds": list(seeds), "stream_requests": n_cycles * len(w["requests"])}


# ---------------------------------------------------------------------------------------------------------------
def kernel_roofline(inv, regs, path):
    """Operator family x representative step shape -> FLOPs, bytes, nominal 40GB bound, measured rate."""
    meas = regs["_measured"]
    t40 = regs["theoretical40"]
    A40 = common.A100_40GB_PCIE
    P40, BW40 = A40["bf16_tensor_tflops"] * 1e12, A40["hbm_GBps"] * 1e9
    rows = []
    shapes = [("prefill chunk 7616 rows, context 0", dict(R=7616, S=0, P=7616 * 7617 // 2, Ps=0, C=0, Q=1), False),
              ("prefill chunk 7616 rows, context 65,280", dict(R=7616, S=0, P=7616 * 65280 + 7616 * 7617 // 2, Ps=0,
                                                               C=65280, Q=1), False),
              ("prefill chunk 7616 rows, context 195,840", dict(R=7616, S=0, P=7616 * 195840 + 7616 * 7617 // 2,
                                                                Ps=0, C=195840, Q=1), False),
              ("decode 1 row, context 100,000", dict(R=1, S=1, P=100001, Ps=100001, C=100000, Q=1), True)]
    hw_src = rates.HW
    for label, sh, dec in shapes:
        rws, prs, ran, F, B = t40.op_terms(sh["R"], sh["S"], sh["P"], sh["Ps"], sh["C"], sh["Q"], decode_only=dec)
        fam = {}
        for j, o in enumerate(t40.ops):
            if not ran[j]:
                continue
            key = o["serving_operator"]
            if o["kind"] not in ("gemm", "attention", "recurrence") and key not in rates.GDN_GROUP:
                key = "memory-bound (norms, activation, rope/gate, kv write, sampling)"
            elif key in rates.GDN_GROUP:
                key = "GDN group (conv1d, prep, chunked delta rule, gated norm)"
            e = fam.setdefault(key, {"F": 0.0, "B": 0.0, "n": 0, "rows": rws[j], "tc": t40.tc[j]})
            e["F"] += F[j]
            e["B"] += B[j]
            e["n"] += 1
        for key, e in fam.items():
            tc = e["F"] / P40 if e["F"] else 0.0
            tm = e["B"] / BW40
            bound = max(tc, tm)
            mrate, msrc, mfrac, mtime = None, None, None, None
            M = int(e["rows"])
            if key in rates.GEMM_KEYS:
                g = meas["gemm"].get(key, {})
                if M >= 1088 and g.get(7616):
                    mrate = g[7616] if M >= 7616 else g[1088]
                    msrc = hw_src
                    mfrac = mrate / A40["bf16_tensor_tflops"]
                    mtime = e["F"] / (mrate * 1e12)
                elif M <= 4 and meas["gemv"].get(key, {}).get(1):
                    gb = meas["gemv"][key][1]
                    mrate, msrc, mfrac = f"{gb} GB/s", hw_src, gb / A40["hbm_GBps"]
                    mtime = e["B"] / (gb * 1e9)
            elif key == "self_attn.attention" and not dec:
                best = max(a["TFLOPS"] for a in meas["attn"] if a["rows"] == 7616)
                mrate, msrc, mfrac, mtime = round(best, 1), rates.ATTN, best / A40["bf16_tensor_tflops"], \
                    e["F"] / (best * 1e12)
            elif key.startswith("GDN") and not dec and regs["empirical80"].gdn_s_per_tok:
                mtime = regs["empirical80"].gdn_s_per_tok * sh["R"]
                mrate, msrc = f"{regs['empirical80'].gdn_s_per_tok * 1e6:.2f} us per prompt token (24 layers, " \
                              f"serving)", rates.T2CP
                mfrac = bound / mtime if mtime else None
            elif key.startswith("memory") or (key == "self_attn.attention" and dec):
                mrate, msrc = f"{meas['hbm_read_GBps']} GB/s HBM read (copy kernel)", hw_src
                mfrac = meas["hbm_read_GBps"] / A40["hbm_GBps"]
                mtime = e["B"] / (meas["hbm_read_GBps"] * 1e9)
            rows.append({"shape": label, "operator": key, "kernels_per_step": e["n"], "rows": M,
                         "flops": int(e["F"]), "dram_bytes_compulsory": int(e["B"]),
                         "intensity_flop_per_byte": round(e["F"] / e["B"], 1) if e["B"] else None,
                         "nominal40_bound_s": bound, "nominal40_compute_s": tc, "nominal40_memory_s": tm,
                         "bound_type": "compute" if tc >= tm else "memory",
                         "nominal_tag": common.NOMINAL,
                         "measured_rate": mrate, "measured_source": msrc,
                         "measured_fraction_of_nominal40": round(mfrac, 3) if isinstance(mfrac, float) else mfrac,
                         "measured_time_s": mtime, "measured_tag": common.MEASURED if msrc else common.UNKNOWN})
    with open(path, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    return rows


# ---------------------------------------------------------------------------------------------------------------
def ceilings_for(name, w, regs, cur, pool, *, slo_search=True):
    reqs = sim_requests(w)
    burst = [dict(r, arrival=0.0) for r in reqs]
    N = len(reqs)
    res = {"workload": name, "requests": N, "prompt_tokens": w["prompt_tokens"],
           "computed_prompt_tokens": w["computed_prompt_tokens"], "reused_tokens": w["reused_tokens"],
           "output_tokens": w["output_tokens"], "causal_pairs_per_layer_computed": w["causal_pairs_per_layer"],
           "arrival_window_s": w["arrival_window_s"], "sources": {"golden": w["golden"], "hits": w["hits_from"],
                                                                 "reference": w["reference"]},
           "measured": dict(w["measured"], tag=common.MEASURED)}
    # arrival bound (no server can finish before the last arrival + its own work)
    res["arrival_bound_qps"] = {"value": N / w["arrival_window_s"] if w["arrival_window_s"] > 0 else None,
                                "tag": common.MODEL, "note": "requests / arrival window: no schedule beats it"}
    ce = {}
    for key, regime, extra in (("theoretical", "theoretical40", {}), ("empirical", "empirical80", {}),
                               ("empirical_40gb_projection", "empirical40", {}),
                               ("sota", "sota80", {"phi": MTP_PHI})):
        st = sim.Stepper(regs[regime])
        fin = run(reqs, st, **extra)
        wb = run(burst, st, **extra)
        ce[key] = {"regime": regime, "tag": common.MODEL, "inputs_tag": regs[regime].tag, "note": regs[regime].note,
                   "finite_qps": fin["qps"], "finite_makespan_s": fin["makespan_s"],
                   "work_bound_qps_all_at_once": wb["qps"], "work_bound_makespan_s": wb["makespan_s"],
                   "class_s": fin["class_s"], "tail_s": fin["tail_s"], "phi": extra.get("phi", 1.0)}
    # integrated: pool + SLO pacing + arrivals; three numbers
    integ = {}
    # 40GB projection of the current kernels: prompt steps unchanged (compute-bound; same sustained clock assumed:
    # UNKNOWN), decode-only steps: their weight / KV read part (10.54 of ~13.1 ms, hw_ceiling M=1 GEMV) x 1935/1555
    dec40 = 1 + (10.542e-3 / cur.fit["d0"]) * (common.A100_80GB_PCIE["hbm_GBps"] / common.A100_40GB_PCIE["hbm_GBps"] - 1)
    for key, stepper in (("current_kernels", sim.Stepper(cur)),
                         ("current_kernels_40gb_projection", sim.Stepper(cur, dec_only_scale=dec40)),
                         ("empirical_kernels", sim.Stepper(regs["empirical80"])),
                         ("empirical_kernels_40gb_projection", sim.Stepper(regs["empirical40"])),
                         ("nominal40_kernels", sim.Stepper(regs["theoretical40"]))):
        fin = run(reqs, stepper, pool=pool, kappa=KAPPA_SLO)
        wb = run(burst, stepper, pool=pool, kappa=KAPPA_SLO)
        e = {"tag": common.MODEL, "pool_tokens": pool, "kappa": KAPPA_SLO,
             "decode_only_scale_40gb": dec40 if key == "current_kernels_40gb_projection" else None,
             "finite_qps": fin["qps"], "finite_makespan_s": fin["makespan_s"], "finite_slo_ok": fin["slo_ok"],
             "finite_worst_ttft_ratio": fin["worst_ttft_ratio"], "finite_worst_tpot_ratio": fin["worst_tpot_ratio"],
             "class_s": fin["class_s"], "tail_s": fin["tail_s"], "burst_qps": wb["qps"], "burst_slo_ok": wb["slo_ok"]}
        if name == "t8":
            cap = run(stream(w, 5, math.inf, 7), stepper, pool=pool, kappa=KAPPA_SLO)
            e["sustainable_capacity_qps"] = cap["qps"]
            e["sustainable_capacity_note"] = f"{5 * N} T8 documents queued at t = 0 (5 shuffled cycles), " \
                                             f"requests / makespan"
            if slo_search:
                e["slo_constrained"] = slo_rate(w, stepper, pool=pool, kappa=KAPPA_SLO, hi=min(0.5, 2 * cap["qps"]))
        else:
            e["sustainable_capacity_qps"] = wb["qps"]
            e["sustainable_capacity_note"] = "the 60 requests queued at once (T2 burst = saturated service rate of " \
                                             "this book family with its reuse)"
        integ[key] = e
    ce["integrated"] = integ
    res["ceilings"] = ce
    return res


def calibration(cur_t8, cur_t2, w8, w8r, w2, pools):
    """Schedule model (current kernels, production kappa 6) against the measured makespans."""
    out = []
    for label, w, cur, pool, meas in (
            ("T8 rc11 trace run (pool rc11)", w8r, cur_t8, pools["rc11"], w8r["measured"]["makespan_s"]),
            ("T8 golden rc9 (pool golden)", w8, cur_t8, pools["golden"], w8["measured"]["makespan_s"]),
            ("T2 golden rc9 (pool golden)", w2, cur_t2, pools["golden"], w2["measured"]["makespan_s"])):
        for kap in (3.0, KAPPA_PROD):
            r = run(sim_requests(w), sim.Stepper(cur), pool=pool, kappa=kap)
            out.append({"case": label, "kappa": kap, "model_makespan_s": r["makespan_s"], "measured_makespan_s": meas,
                        "rel_err": r["makespan_s"] / meas - 1, "class_s": r["class_s"], "tail_s": r["tail_s"],
                        "slo_ok": r["slo_ok"], "worst_ttft_ratio": r["worst_ttft_ratio"],
                        "worst_tpot_ratio": r["worst_tpot_ratio"]})
    return out


# ---------------------------------------------------------------------------------------------------------------
def levers(regs, cur_t8, cur_t2, w8, w2, pool, inv):
    """One lever at a time on the current system (production kappa 6, golden pool), then combined scenarios."""
    comp = regs["_t2_components"]
    meas = regs["_measured"]
    tok_t2 = 1238317.0
    gemm_serv = comp["Dense GEMM"] / tok_t2                                # s per prompt token (serving)
    lld = inv["per_token"]["gemm_flops_with_last_layer_elimination"]
    e80 = regs["empirical80"]
    t40 = regs["theoretical40"]
    gemm_best = e80.step(7616, 0, 7616 * 7617 // 2, 0, 0, 1, breakdown=True)[1]["gemm"] / 7616
    gemm_nom = lld / (common.A100_40GB_PCIE["bf16_tensor_tflops"] * 1e12)
    hbm = meas["hbm_read_GBps"] * 1e9
    I, H, L = 12288, 4096, 32
    actmul = (2 * I * 2 + I * 2) * L / hbm                                # act_mul bytes per token at measured HBM
    gate_up_tok = meas["gemm"]["mlp.gate_up_proj"][7616]
    gate_up_s_tok = 2 * 2 * I * H * L / (gate_up_tok * 1e12)
    swiglu = actmul + gate_up_s_tok * (1 - 13.91 / 15.13)
    gdn_gap = 0.23 * comp["Gated DeltaNet"] / tok_t2
    gemm_frac = (lld / gemm_serv) / (common.A100_40GB_PCIE["bf16_tensor_tflops"] * 1e12)
    # serving attention rate implied by the fit, and the same at the GEMM's fraction of nominal
    att_fit = {k: c.fit["c_pair"] for k, c in (("t8", cur_t8), ("t2", cur_t2))}
    att_rate_serv = {k: 4 * 256 * 16 * 7 / v for k, v in att_fit.items()}
    att_target = gemm_frac * 312e12
    # marginal cost of a decode row riding a prompt chunk, empirical per-operator roofline at 100K context
    base = e80.step(7616, 0, 7616 * 100000 + 7616 * 7617 // 2, 0, 100000, 1, pf_rows=7616)
    plus = e80.step(7617, 1, 7616 * 100000 + 7616 * 7617 // 2 + 100001, 100001, 200000, 2, pf_rows=7616)
    dec_marg = plus - base
    per_gib = pool / 5.51          # golden: 5.51 GiB of KV memory -> pool tokens (server.log)
    L_ = []

    def lever(name, assumption, *, mk8=None, mk2=None, kw=None, comp_cur=None, comp_ach=None, src="",
              unit="s per prompt token"):
        L_.append({"lever": name, "assumption": assumption, "mk8": mk8, "mk2": mk2, "kw": kw or {},
                   "component": (comp_cur, comp_ach), "source": src, "unit": unit if comp_cur is not None else ""})

    lever("GEMM at the measured-best isolated rate", "prompt-token GEMM time = isolated M=7616 rates (216.7-240.1 "
          "TF/s) instead of the serving GEMM time per token", mk8=dict(tok_saving_s=gemm_serv - gemm_best),
          mk2=dict(tok_saving_s=gemm_serv - gemm_best), comp_cur=gemm_serv, comp_ach=gemm_best,
          src=f"{rates.T2CP} (Dense GEMM, prefill-carrying) / {rates.HW}")
    lever("GEMM at nominal 312 TF/s", "prompt-token GEMM FLOPs (last-layer elimination) at 312 TF/s",
          mk8=dict(tok_saving_s=gemm_serv - gemm_nom), mk2=dict(tok_saving_s=gemm_serv - gemm_nom),
          comp_cur=gemm_serv, comp_ach=gemm_nom, src="NOMINAL")
    lever("fused SwiGLU (gate+up one GEMM, no intermediate)", "act_mul kernel removed (its bytes at measured HBM) and "
          "gate_up 8.1% faster as on the dev GPU (15.13 -> 13.91 ms)", mk8=dict(tok_saving_s=swiglu),
          mk2=dict(tok_saving_s=swiglu), comp_cur=actmul + gate_up_s_tok, comp_ach=actmul + gate_up_s_tok - swiglu,
          src="results/a100pod/20261211-profile-audit/packed_swiglu_rtx5080_ab.json (dev GPU)")
    lever("attention at the GEMM's fraction of nominal", f"prefill attention at {gemm_frac:.3f} x 312 = "
          f"{att_target / 1e12:.0f} TF/s instead of the serving {att_rate_serv['t8'] / 1e12:.0f} TF/s",
          mk8=dict(attn_scale=att_rate_serv["t8"] / att_target), mk2=dict(attn_scale=att_rate_serv["t2"] / att_target),
          comp_cur=att_rate_serv["t8"] / 1e12, comp_ach=att_target / 1e12, src="trace fit (c_pair) / " + rates.T2CP,
          unit="TF/s (prefill attention, 7 layers under last-layer elimination)")
    lever("GDN launch gaps removed", "23% of the serving GDN time (bubble_inventory.md row 6) removed",
          mk8=dict(tok_saving_s=gdn_gap), mk2=dict(tok_saving_s=gdn_gap), comp_cur=comp["Gated DeltaNet"] / tok_t2,
          comp_ach=comp["Gated DeltaNet"] / tok_t2 - gdn_gap, src=rates.T2CP)
    lever("decode row in a prompt chunk at its marginal cost", f"a decode row riding a chunk costs "
          f"{dec_marg * 1e3:.1f} ms (empirical roofline at 100K context) instead of the fitted "
          f"{cur_t8.fit['c_dec'] * 1e3:.1f} ms", mk8=dict(mixed_dec_cost=dec_marg),
          mk2=dict(mixed_dec_cost=dec_marg), comp_cur=cur_t8.fit["c_dec"], comp_ach=dec_marg, src="trace fit (c_dec)",
          unit="s per decode row in a prompt-carrying step")
    lever("decode-only weight passes halved (speculation)", "2 tokens per decode pass at the same pass cost "
          "(acceptance not modelled; dev MTP k=2: 2.24 tokens per target pass)", kw=dict(phi=2.0))
    lever("decode-only weight passes to 1/3 (speculation)", "3 tokens per decode pass at the same pass cost",
          kw=dict(phi=3.0))
    lever("KV-capacity wait removed", "unbounded KV pool", kw=dict(pool=None))
    lever("end tail removed", "makespan ends at the last first token", kw=dict(tail_cut=True))
    lever("+0.5 GiB KV pool", f"+{0.5 * per_gib:,.0f} tokens ({per_gib:,.0f} tokens per GiB, golden)",
          kw=dict(pool=int(pool + 0.5 * per_gib)))
    lever("+1.0 GiB KV pool", f"+{1.0 * per_gib:,.0f} tokens", kw=dict(pool=int(pool + 1.0 * per_gib)))
    lever("prefill step at the empirical per-operator sum", "per-token cost = empirical per-operator composition "
          "(removes host / launch / idle / unexplained per-chunk time)",
          mk8=dict(tok_saving_s=cur_t8.fit["c_tok"] - e80.step(7616, 0, 7616 * 7617 // 2, 0, 0, 1) / 7616),
          mk2=dict(tok_saving_s=cur_t2.fit["c_tok"] - e80.step(7616, 0, 7616 * 7617 // 2, 0, 0, 1) / 7616),
          comp_cur=cur_t8.fit["c_tok"], comp_ach=e80.step(7616, 0, 7616 * 7617 // 2, 0, 0, 1) / 7616,
          src="trace fit (c_tok) vs rates.empirical80")

    def eval_one(cur, w, mk, kw):
        st = sim.Stepper(cur, **(mk or {}))
        args = dict(pool=pool, kappa=KAPPA_PROD)
        args.update(kw)
        return run(sim_requests(w), st, **args)

    b8 = eval_one(cur_t8, w8, None, {})
    b2 = eval_one(cur_t2, w2, None, {})
    rows = []
    for lv in L_:
        r8 = eval_one(cur_t8, w8, lv["mk8"], lv["kw"])
        r2 = eval_one(cur_t2, w2, lv["mk2"], lv["kw"])
        cc, ca = lv["component"]
        rows.append({"lever": lv["lever"], "assumption": lv["assumption"], "tag": common.MODEL,
                     "component_cost_now": cc, "component_cost_achievable": ca,
                     "component_unit": lv["unit"],
                     "t8_max_saving_s": _component_saving(lv, b8, r8, w8, cur_t8, pool),
                     "t8_critical_path_saving_s": b8["makespan_s"] - r8["makespan_s"],
                     "t8_makespan_s": r8["makespan_s"], "t8_qps": r8["qps"], "t8_slo_ok": r8["slo_ok"],
                     "t2_critical_path_saving_s": b2["makespan_s"] - r2["makespan_s"],
                     "t2_makespan_s": r2["makespan_s"], "t2_qps": r2["qps"], "t2_slo_ok": r2["slo_ok"],
                     "source": lv["source"]})
    rows.sort(key=lambda r: -r["t8_critical_path_saving_s"])
    # combined scenarios (simulated jointly, not summed)
    combos = [
        ("C1 exact software, near term", "fused SwiGLU + GDN gaps + decode row at marginal cost + 0.5 GiB more KV",
         dict(tok_saving_s=swiglu + gdn_gap, mixed_dec_cost=dec_marg), dict(pool=int(pool + 0.5 * per_gib))),
        ("C2 = C1 + MTP-class decode (2 tokens per decode pass)", "C1 + phi 2 at the same pass cost",
         dict(tok_saving_s=swiglu + gdn_gap, mixed_dec_cost=dec_marg), dict(pool=int(pool + 0.5 * per_gib), phi=2.0)),
        ("C3 = C2 + kernel work (attention at the GEMM's fraction of nominal, per-chunk overhead removed)",
         "C2 + prefill attention at the GEMM fraction + prompt step = empirical per-operator sum",
         dict(tok_saving_s=None, mixed_dec_cost=dec_marg, attn_scale=None),
         dict(pool=int(pool + 0.5 * per_gib), phi=2.0)),
    ]
    comb = []
    for name, ass, mk, kw in combos:
        out = {"scenario": name, "assumption": ass, "tag": common.MODEL}
        for wl, cur, w, b, ak in (("t8", cur_t8, w8, b8, "t8"), ("t2", cur_t2, w2, b2, "t2")):
            m = dict(mk)
            if "attn_scale" in m:
                m["attn_scale"] = att_rate_serv[ak] / att_target
            if m.get("tok_saving_s", 0) is None:
                over = cur.fit["c_tok"] - e80.step(7616, 0, 7616 * 7617 // 2, 0, 0, 1) / 7616
                m["tok_saving_s"] = over + swiglu + gdn_gap
            r = eval_one(cur, w, m, kw)
            out[f"{wl}_makespan_s"] = r["makespan_s"]
            out[f"{wl}_qps"] = r["qps"]
            out[f"{wl}_saving_s"] = b["makespan_s"] - r["makespan_s"]
            out[f"{wl}_slo_ok"] = r["slo_ok"]
        comb.append(out)
    base = {"t8_makespan_s": b8["makespan_s"], "t8_qps": b8["qps"], "t8_class_s": b8["class_s"],
            "t2_makespan_s": b2["makespan_s"], "t2_qps": b2["qps"], "t2_class_s": b2["class_s"],
            "pool": pool, "kappa": KAPPA_PROD, "tag": common.MODEL}
    return base, rows, comb


def _component_saving(lv, b, r, w, cur, pool):
    """Saving of the component itself, summed over the work (no schedule effects)."""
    mk = lv["mk8"] or {}
    comp_tok = sum(q["n"] - q["hit"] for q in w["requests"])
    if "tok_saving_s" in mk:
        return mk["tok_saving_s"] * comp_tok
    if "attn_scale" in mk:
        pairs = w["causal_pairs_per_layer"]
        return cur.fit["c_pair"] * pairs * (1 - mk["attn_scale"])
    if "mixed_dec_cost" in mk:
        return None
    kw = lv["kw"]
    if "phi" in kw:
        dec = b["class_s"]["decode-only, kv-wait"] + b["class_s"]["decode-only, pacing"] + \
            b["class_s"]["decode-only, nothing waiting"]
        return dec * (1 - 1 / kw["phi"])
    if kw.get("pool", 0) is None:
        return b["class_s"]["decode-only, kv-wait"]
    if kw.get("tail_cut"):
        return b["tail_s"]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(HERE))
    ap.add_argument("--no-slo-search", action="store_true")
    a = ap.parse_args(argv)
    out = pathlib.Path(a.out)
    t_start = time.time()
    inv = mi.build()
    regs = rates.make_regimes(inv)
    st8 = traces.steps("t8_rc11_trace")
    st2 = traces.steps("t2_trace")
    cur8 = rates.Current(rates.fit_no_intercept(st8), "current (T8 trace fit)")
    cur2 = rates.Current(rates.fit_no_intercept(st2), "current (T2 trace fit)")
    if traces.exists("t8_golden_trace") and (traces.run_path("t8_golden_trace") / "server.log").exists():
        stg = traces.steps("t8_golden_trace")
        cur8 = rates.Current(rates.fit_no_intercept(stg), "current (golden T8 trace fit)")
    pools = {"golden": traces.kv_pool_tokens("t8_golden"), "rc11": traces.kv_pool_tokens("t8_rc11_trace"),
             "golden_t2": traces.kv_pool_tokens("t2_golden")}
    w8 = traces.workload("t8")
    w8r = traces.workload("t8", golden="t8_rc11_trace")
    w2 = traces.workload("t2")
    wp = traces.workload("public")
    pool = pools["golden"]
    ttft_fit = traces.ref_ttft_fit()
    result = {
        "schema": 1, "generated_by": "profiling/ceiling/ceilings.py", "tag_legend": {
            common.MEASURED: "read from an A100 80GB PCIe pod run file (path given)",
            common.NOMINAL: "datasheet figure, never measured by the team on the evaluator card",
            common.MODEL: "arithmetic / schedule model of these tools"},
        "hardware": {"evaluator": common.A100_40GB_PCIE, "pods": common.A100_80GB_PCIE,
                     "measured_on_pods": {k: v for k, v in regs["_measured"].items() if k != "attn"},
                     "measured_attention": regs["_measured"]["attn"]},
        "reference": {"ttft_fit": ttft_fit, "tpot_line": traces.ref_tpot_line(),
                      "slo": "TTFT <= 10 x and mean TPOT <= 10 x the cold single-run reference of the same request"},
        "kv_pool_tokens": {"value": pools, "tag": common.MEASURED,
                           "source": "server.log 'GPU KV cache size' of t8_golden / t8_rc11_trace / t2_golden",
                           "pages_of_1088": {k: v / 1088 for k, v in pools.items() if v}},
        "step_models": {"t8": cur8.fit, "t2": cur2.fit, "tag": common.MEASURED + " step times (fit = MODEL)"},
        "trace_checks": {"t8": st8["check"], "t2": st2["check"]},
    }
    result["sota_per_operator"] = SOTA
    w8docs = sorted(r["n"] for r in w8["requests"])
    result["documents_fit_at_once"] = {
        "tag": common.MODEL, "pool_tokens": pool,
        "t8_prompt_tokens_min_median_max": [w8docs[0], w8docs[len(w8docs) // 2], w8docs[-1]],
        "max_t8_documents_resident_together": _max_fit(w8docs, pool),
        "pairs_that_fit": sum(1 for i in range(len(w8docs)) for j in range(i + 1, len(w8docs))
                              if w8docs[i] + w8docs[j] <= pool) / (len(w8docs) * (len(w8docs) - 1) / 2),
        "note": "share of T8 document pairs whose prompts fit the pool together (output tokens ignored)"}
    result["calibration"] = calibration(cur8, cur2, w8, w8r, w2, pools)
    result["workloads"] = {}
    for name, w, cur in (("t8", w8, cur8), ("t2", w2, cur2), ("public", wp, cur2)):
        result["workloads"][name] = ceilings_for(name, w, regs, cur, pool, slo_search=not a.no_slo_search)
        print(f"[{time.time() - t_start:.0f}s] {name} done", flush=True)
    base, lev, comb = levers(regs, cur8, cur2, w8, w2, pool, inv)
    result["amdahl"] = {"baseline": base, "levers": lev, "combined": comb}
    kr = kernel_roofline(inv, regs, out / "kernel_roofline.csv")
    result["kernel_roofline_rows"] = len(kr)
    with open(out / "amdahl.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(lev[0]))
        wr.writeheader()
        for r in lev:
            wr.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
        f.write("\n")
        wc = csv.DictWriter(f, fieldnames=list(comb[0]))
        wc.writeheader()
        for r in comb:
            wc.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    common.write_json(out / "performance_ceiling.json", result)
    print(f"[{time.time() - t_start:.0f}s] -> {out / 'performance_ceiling.json'}, kernel_roofline.csv, amdahl.csv")
    return result


def _max_fit(docs, pool):
    s, k = 0, 0
    for d in docs:
        if s + d > pool:
            break
        s += d
        k += 1
    return k


if __name__ == "__main__":
    main()

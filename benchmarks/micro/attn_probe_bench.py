"""Attention probes on the A100 (diagnostic only): where FA2's hd256 cycles go, and why HX-PV2 is slower.

Kernels (attn_probe.so, csrc/hx_attn/attn_probe.h): FA2 2.7.4's loop copied with probe bits, and HX-PV2 with a Probe
parameter. Every bit except TIMER removes work, so those outputs are wrong by design: they are cost probes, never a
serving measurement. Per shape and variant: median kernel time of interleaved rounds (CUDA events), NVML SM clock and
board power while it runs, cycles per 64-key block per SM (time x clock x SMs / KV blocks of all CTAs). TIMER variants
add per-warp phase cycles (clock() laps, lane 0, summed per CTA) and per-CTA SM id + globaltimer start / end, from
which SM busy fraction (CTA imbalance + wave tail) follows. The TIMER build's own overhead is reported against the
copy without timers; phases are read as shares, not as absolute removable time.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from hermes.kernels import hx_attn  # noqa: E402
from hx_attn_bench import Sampler, flops, make  # noqa: E402

TIMER, NOEXP, NOQK, NOPV, NOGMEM, BAR3, NOLDSM, NOBAR3, NORESCALE, PSTORE, LAZYRS, HALFK, HALFV, COUNT = (
    1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)
PHASES = ["top_barrier", "v_issue_qk", "second_barrier", "k_issue_softmax", "pv", "hx_p_store", "third_barrier",
          "epilogue"]
VARIANTS = [  # label, kind, bits, causal allowed
    ("fa2_copy", "fa2", 0, True), ("fa2_timer", "fa2", TIMER, True),
    ("fa2_noexp", "fa2", NOEXP, False), ("fa2_noqk", "fa2", NOQK, False), ("fa2_nopv", "fa2", NOPV, False),
    ("fa2_nogmem", "fa2", NOGMEM, False), ("fa2_bar3", "fa2", BAR3, False), ("fa2_noldsm", "fa2", NOLDSM, False),
    ("fa2_mma_only", "fa2", NOEXP | NOLDSM | NOGMEM, False), ("fa2_no_mma", "fa2", NOQK | NOPV, False),
    ("fa2_noexp_nogmem", "fa2", NOEXP | NOGMEM, False), ("fa2_timer_bar3", "fa2", TIMER | BAR3, False),
    ("hx", "hx", 0, False), ("hx_timer", "hx", TIMER, True), ("hx_nobar3", "hx", NOBAR3, False),
    ("hx_timer_nobar3", "hx", TIMER | NOBAR3, False),
    # round 2 (q74): P round trip in FA2, HX without the rescale, stock FA2 64 x 64 x 4 with 2 / 1 CTAs per SM
    ("fa2_pstore", "fa2p", PSTORE, False), ("hx_norescale", "hx", NORESCALE, False),
    ("fa2_64x64_2cta", "fa2s2", 0, True), ("fa2_64x64_1cta", "fa2s1", 0, True),
    # round 3 (q75): exact lazy acc_o rescale (skip when every factor of the warp is 1.0)
    ("fa2_lazyrs", "fa2", LAZYRS, True), ("fa2_lazyrs_count", "fa2", LAZYRS | COUNT, True),
    # round 4: shared-memory byte sensitivity with copies and softmax intact (-20 % / -40 % of the smem traffic)
    ("fa2_halfk", "fa2", HALFK, False), ("fa2_halfv", "fa2", HALFV, False), ("fa2_halfkv", "fa2", HALFK | HALFV, False),
    # round 5: KSQ (csrc/hx_attn/ksq_fwd.h), key-split QK warp pairs; ksq / ksq_lazyrs exact, ksq_noxchg diagnostic
    ("ksq", "ksq", 0, True), ("ksq_lazyrs", "ksq_lazyrs", 0, True), ("ksq_noxchg", "ksq_noxchg", 0, False),
    # round 6: PPG (csrc/hx_attn/ppg_fwd.h), two ping-pong warp groups with named barriers; both exact
    ("ppg", "ppg", 0, True), ("ppg_free", "ppg_free", 0, True),
]
SHAPES = [
    ("seg16k_q7616", False, [(7616, 16384)]),
    ("seg6k_q7616", False, [(7616, 6000)]),
    ("chunk_causal_7616", True, [(7616, 7616)]),
]
KH, NW, NP = 4, 8, 8


def kv_blocks(causal, seqs, h=16, bm=128, bn=64):
    n = 0
    for lq, lk in seqs:
        for m in range(math.ceil(lq / bm)):
            nb = math.ceil(lk / bn)
            if causal:
                nb = min(nb, math.ceil(((m + 1) * bm + lk - lq) / bn))
            n += max(nb, 0) * h
    return n


def lazy_counts(rec, n_cta):
    """COUNT record: per warp [calls, warp-uniform skips, lanes with all factors 1.0]"""
    r = rec.view(-1, KH + NW * NP)[:n_cta].cpu()
    r = r[r[:, 3] > 0][:, KH:].reshape(-1, NW, NP)
    calls, skips, lanes = (int(r[:, :, c].sum()) for c in range(3))
    return {"rescale_calls_per_warp": calls, "warp_uniform_skips": skips, "skip_rate": round(skips / max(calls, 1), 4),
            "lane_all_one_rate": round(lanes / max(32 * calls, 1), 4)}


EDGE = (   # name, causal, seqs: lazy-rescale bit identity and skip rate on inputs built to stress its condition
    ("rand_seg", False, [(2048, 8192)]), ("sink_seg", False, [(2048, 8192)]), ("rising_seg", False, [(2048, 8192)]),
    ("tinyv_seg", False, [(2048, 8192)]), ("rand_causal", True, [(2048, 2048), (1024, 6144)]),
    ("sink_causal", True, [(2048, 2048), (1024, 6144)]),
)


def edge_data(kind, seqs, dev):
    q, k, v, cu_q, cu_k, mq, mk = make(seqs, dev, seed=7)
    g = torch.Generator(device=dev).manual_seed(11)
    u = torch.randn(256, device=dev, generator=g)
    u = u / u.norm()
    if kind.startswith(("sink", "rising")):   # every query shares a direction u (q.u ~ 3): scores along u are positive
        q = (0.5 * q.float() + 3.0 * u).to(q.dtype)
    if kind.startswith("sink"):        # the first key of each sequence scores ~12 (scaled) vs ~0 +- 0.5 for the rest
        for i in range(len(seqs)):
            k[int(cu_k[i])] = (64.0 * u).to(k.dtype)
    elif kind.startswith("rising"):    # scores grow ~0.16 per 64-key block: the row max changes in every block
        idx = torch.cat([torch.arange(b, device=dev, dtype=torch.float32) for _, b in seqs]).view(-1, 1, 1)
        k = (0.1 * k.float() + (0.2 + idx * (30.0 / 8192)) * 4.0 * u).to(k.dtype)
    elif kind.startswith("tinyv"):     # V near the bottom of the fp32/bf16 exponent range: subnormal accumulators
        v = (v.float() * 1e-38).to(v.dtype)
    return q, k, v, cu_q, cu_k, mq, mk


EXACT = [  # (name, causal, seqs): bit identity of the exact KSQ variants on irregular shapes, before any timing
    ("one_block", False, [(64, 64)]), ("tiny_causal", True, [(1, 1), (5, 5), (100, 100)]),
    ("ragged", False, [(1000, 3001), (77, 5000), (129, 63)]), ("ragged_causal", True, [(129, 4097), (300, 300), (7616, 7616)]),
    ("tail_rows", False, [(7617, 16385)]), ("prefix_causal", True, [(2049, 10000), (1, 4096)]),
]


def run_exact(mod, fa2, dev):
    out, ok = [], True
    for name, causal, seqs in EXACT:
        for seed in (0, 1):
            q, k, v, cu_q, cu_k, mq, mk = make(seqs, dev, seed=seed)
            scale = 0.0625
            n_cta = math.ceil(mq / 128) * len(seqs) * 16
            o_v = torch.empty_like(q)
            _, l_v = fa2(q, k, v, max_seqlen_q=mq, cu_seqlens_q=cu_q, max_seqlen_k=mk, cu_seqlens_k=cu_k, causal=causal,
                         softmax_scale=scale, out=o_v, return_softmax_lse=True, fa_version=2)
            row = {"name": name, "seed": seed, "causal": causal, "seqs": seqs}
            for lab, kind, bits in (("fa2_copy", "fa2", 0), ("fa2_lazyrs", "fa2", LAZYRS), ("ksq", "ksq", 0),
                                    ("ksq_lazyrs", "ksq_lazyrs", 0), ("ppg", "ppg", 0), ("ppg_free", "ppg_free", 0)):
                o = torch.full_like(q, float("nan"))
                l = torch.empty(16, q.shape[0], dtype=torch.float32, device=dev)
                rec = torch.full((n_cta * (KH + NW * NP),), -1, dtype=torch.int64, device=dev)
                mod.run(kind, bits, q, k, v, o, l, cu_q, cu_k, mq, mk, scale, causal, rec)
                torch.cuda.synchronize()
                same = bool(torch.equal(o.view(torch.int16), o_v.view(torch.int16)) and torch.equal(l.view(torch.int32), l_v.view(torch.int32)))
                row[lab] = {"bit_identical_vs_vllm": same,
                            "max_abs_diff": float((o.float() - o_v.float()).abs().nan_to_num(float("inf")).max())}
                if lab.startswith(("ksq", "ppg")):
                    ok = ok and same
            out.append(row)
            print("exact %-14s seed %d bit fa2_copy %s lazyrs %s ksq %s (max |d| %.3g) ksq_lazyrs %s ppg %s (max |d| %.3g) ppg_free %s" % (
                name, seed, row["fa2_copy"]["bit_identical_vs_vllm"], row["fa2_lazyrs"]["bit_identical_vs_vllm"],
                row["ksq"]["bit_identical_vs_vllm"], row["ksq"]["max_abs_diff"], row["ksq_lazyrs"]["bit_identical_vs_vllm"],
                row["ppg"]["bit_identical_vs_vllm"], row["ppg"]["max_abs_diff"], row["ppg_free"]["bit_identical_vs_vllm"]),
                flush=True)
            del q, k, v, o_v
    print("KSQ EXACT %s" % ("PASS" if ok else "FAIL"), flush=True)  # covers KSQ and PPG variants
    return out


def run_edge(mod, fa2, dev):
    out = []
    for name, causal, seqs in EDGE:
        q, k, v, cu_q, cu_k, mq, mk = edge_data(name, seqs, dev)
        scale = 0.0625
        n_cta = math.ceil(mq / 128) * len(seqs) * 16
        o_v = torch.empty_like(q)
        _, l_v = fa2(q, k, v, max_seqlen_q=mq, cu_seqlens_q=cu_q, max_seqlen_k=mk, cu_seqlens_k=cu_k, causal=causal,
                     softmax_scale=scale, out=o_v, return_softmax_lse=True, fa_version=2)
        row = {"name": name, "causal": causal, "seqs": seqs,
               "v_subnormal_frac": round(float((v.float().abs() < 1.1754944e-38).float().mean()), 4)}
        for lab, kind, bits in (("fa2_copy", "fa2", 0), ("fa2_lazyrs", "fa2", LAZYRS), ("fa2_lazyrs_count", "fa2", LAZYRS | COUNT),
                                ("ksq", "ksq", 0), ("ksq_lazyrs", "ksq_lazyrs", 0), ("ppg", "ppg", 0), ("ppg_free", "ppg_free", 0)):
            o = torch.empty_like(q)
            l = torch.empty(16, q.shape[0], dtype=torch.float32, device=dev)
            rec = torch.full((n_cta * (KH + NW * NP),), -1, dtype=torch.int64, device=dev)
            mod.run(kind, bits, q, k, v, o, l, cu_q, cu_k, mq, mk, scale, causal, rec)
            torch.cuda.synchronize()
            row[lab] = {"bit_identical_vs_vllm": bool(torch.equal(o.view(torch.int16), o_v.view(torch.int16))
                                                      and torch.equal(l.view(torch.int32), l_v.view(torch.int32))),
                        "out_subnormal_frac": round(float(((o.float().abs() < 1.1754944e-38) & (o != 0)).float().mean()), 6)}
            if bits & COUNT:
                row[lab].update(lazy_counts(rec, n_cta))
        out.append(row)
        print("edge %-12s bit fa2_copy %s lazyrs %s ksq %s ksq_lazyrs %s ppg %s ppg_free %s count-variant %s | skip %.3f lane %.3f | V subnormal %.3f" % (
            name, row["fa2_copy"]["bit_identical_vs_vllm"], row["fa2_lazyrs"]["bit_identical_vs_vllm"],
            row["ksq"]["bit_identical_vs_vllm"], row["ksq_lazyrs"]["bit_identical_vs_vllm"],
            row["ppg"]["bit_identical_vs_vllm"], row["ppg_free"]["bit_identical_vs_vllm"],
            row["fa2_lazyrs_count"]["bit_identical_vs_vllm"], row["fa2_lazyrs_count"]["skip_rate"],
            row["fa2_lazyrs_count"]["lane_all_one_rate"], row["v_subnormal_frac"]), flush=True)
        del q, k, v, o_v
    return out


def analyse_rec(rec, n_cta):
    r = rec[: n_cta].cpu()
    valid = r[:, 3] > 0
    r = r[valid]
    nblk = int(r[:, 3].sum())
    ph = r[:, KH:].view(-1, NW, NP).double()
    per_block = (ph.sum(dim=(0, 1)) / (NW * nblk)).tolist()
    warp_sum = ph.sum(dim=2)                                   # cycles per warp (all phases)
    sm = r[:, 0].tolist()
    t0, t1 = r[:, 1].double(), r[:, 2].double()
    span = float(t1.max() - t0.min())
    busy = {}
    end = {}
    for i, s in enumerate(sm):
        busy[s] = busy.get(s, 0.0) + float(t1[i] - t0[i])
        end[s] = max(end.get(s, 0.0), float(t1[i]))
    fr = [b / span for b in busy.values()]
    ends = sorted(e - float(t0.min()) for e in end.values())
    ns_blk = ((t1 - t0) / r[:, 3].double()).tolist()
    return {
        "ctas": int(valid.sum()), "kv_blocks": nblk, "sms_used": len(busy),
        "phase_cycles_per_block": {PHASES[i]: round(per_block[i], 1) for i in range(NP)},
        "lap_cycles_per_block": round(sum(per_block), 1),
        "warp_skew_cycles_per_block": round(float((warp_sum.max(dim=1).values - warp_sum.min(dim=1).values).sum())
                                            / nblk, 1),
        "sm_busy_fraction_mean": round(statistics.mean(fr), 4), "sm_busy_fraction_min": round(min(fr), 4),
        "span_us": round(span / 1e3, 1), "first_sm_done_us": round(ends[0] / 1e3, 1),
        "median_sm_done_us": round(ends[len(ends) // 2] / 1e3, 1),
        "cta_ns_per_block_median": round(statistics.median(ns_blk), 1),
        "cta_ns_per_block_p10_p90": [round(sorted(ns_blk)[len(ns_blk) // 10], 1),
                                     round(sorted(ns_blk)[len(ns_blk) * 9 // 10], 1)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--so", required=True, help="attn_probe.so (scripts/build_attn_probe.sh)")
    ap.add_argument("--json", default=None)
    ap.add_argument("--iters", type=int, default=6)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--shapes", default=",".join(s[0] for s in SHAPES))
    ap.add_argument("--pairs", default="", help="comma list of variants (or 'all') to re-measure as A/B pairs against "
                    "fa2_copy only: removes the power-cap neighbour bias of the many-variant interleave")
    ap.add_argument("--pair-ms", type=float, default=250.0, help="target length of one A or B window")
    ap.add_argument("--pair-rounds", type=int, default=6)
    ap.add_argument("--variants", default="all", help="comma list of variant labels to time (fa2_copy always)")
    ap.add_argument("--exact", action="store_true", help="KSQ bit identity on irregular shapes before timing")
    ap.add_argument("--edge", action="store_true", help="lazy-rescale bit identity + skip rate on stress inputs")
    a = ap.parse_args()
    from vllm.vllm_flash_attn import flash_attn_varlen_func as fa2

    dev = torch.device("cuda")
    mod = hx_attn.load_so(a.so)
    props = torch.cuda.get_device_properties(dev)
    nsm = props.multi_processor_count
    smp = Sampler()
    res = {"gpu": props.name, "sms": nsm, "layout": list(mod.layout()), "note": "probe outputs except copy / timer "
           "variants are wrong by design (work removed); diagnostic only", "shapes": []}
    print("gpu %s, %d SMs, layout %s" % (props.name, nsm, list(mod.layout())), flush=True)
    if a.exact:
        res["exact"] = run_exact(mod, fa2, dev)
    for name, causal, seqs in SHAPES:
        if name not in a.shapes.split(","):
            continue
        q, k, v, cu_q, cu_k, mq, mk = make(seqs, dev)
        scale = 0.0625
        n_cta = math.ceil(mq / 128) * len(seqs) * 16
        nblk = kv_blocks(causal, seqs)
        vars_ = [x for x in VARIANTS if (x[3] or not causal) and (a.variants == "all" or x[0] == "fa2_copy"
                                                                    or x[0] in a.variants.split(","))]
        outs = {lab: (torch.empty_like(q), torch.empty(16, q.shape[0], dtype=torch.float32, device=dev),
                      torch.full((n_cta * (KH + NW * NP),), -1, dtype=torch.int64, device=dev)) for lab, *_ in vars_}
        o_v = torch.empty_like(q)

        def run_vllm():
            return fa2(q, k, v, max_seqlen_q=mq, cu_seqlens_q=cu_q, max_seqlen_k=mk, cu_seqlens_k=cu_k, causal=causal,
                       softmax_scale=scale, out=o_v, return_softmax_lse=True, fa_version=2)

        def runner(lab, kind, bits):
            o, l, rec = outs[lab]
            return lambda: mod.run(kind, bits, q, k, v, o, l, cu_q, cu_k, mq, mk, scale, causal, rec)

        fns = {"vllm": run_vllm}
        for lab, kind, bits, _ in vars_:
            fns[lab] = runner(lab, kind, bits)
        _, l_v = run_vllm()
        for lab in outs:
            fns[lab]()
        torch.cuda.synchronize()
        bit = {}
        for lab in ("fa2_copy", "fa2_timer", "hx", "hx_timer", "fa2_64x64_2cta", "fa2_64x64_1cta", "fa2_lazyrs",
                    "fa2_lazyrs_count", "ksq", "ksq_lazyrs", "ppg", "ppg_free"):
            if lab in outs:
                o, l, _ = outs[lab]
                bit[lab] = bool(torch.equal(o.view(torch.int16), o_v.view(torch.int16))
                                and torch.equal(l.view(torch.int32), l_v.view(torch.int32)))
        recs = {}
        for lab, kind, bits, _ in vars_:
            if bits & TIMER:
                recs[lab] = analyse_rec(outs[lab][2].view(-1, KH + NW * NP), n_cta)
            if bits & COUNT:
                recs[lab] = lazy_counts(outs[lab][2], n_cta)
        for f in fns.values():
            for _ in range(2):
                f()
        torch.cuda.synchronize()
        times = {key: [] for key in fns}
        keys = list(fns)
        for r in range(a.rounds):
            order = keys if r % 2 == 0 else keys[::-1]
            for key in order:
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                smp.tag = (name, key)
                e0.record()
                for _ in range(a.iters):
                    fns[key]()
                e1.record()
                e1.synchronize()
                smp.tag = None
                times[key].append(e0.elapsed_time(e1) / a.iters)
        fl = flops(causal, seqs)
        row = {"name": name, "causal": causal, "seqs": seqs, "gflop": fl / 1e9, "kv_blocks": nblk, "ctas": n_cta,
               "bit_identical_vs_vllm": bit, "variants": {}}
        base = None
        for key in keys:
            ms = statistics.median(times[key])
            clk, pw = smp.stats((name, key))
            f = (clk or 1410) * 1e6
            cyc = ms * 1e-3 * f * nsm / nblk
            peak = nsm * 1024 * 2 * f / 1e12
            d = {"ms": round(ms, 4), "ms_all": [round(x, 4) for x in times[key]], "sm_mhz": clk, "power_w": pw,
                 "cycles_per_block_per_sm": round(cyc, 1),
                 "equiv_tflops": round(fl / (ms * 1e-3) / 1e12, 1), "eff_vs_clock_peak": round(fl / (ms * 1e-3) / 1e12 / peak, 3)}
            if key in recs:
                d["timer"] = recs[key]
            row["variants"][key] = d
            if key == "fa2_copy":
                base = d
        for key, d in row["variants"].items():
            if base:
                d["delta_cycles_vs_fa2_copy"] = round(d["cycles_per_block_per_sm"] - base["cycles_per_block_per_sm"], 1)
        pair_keys = [k for k in keys if k != "fa2_copy" and (k in a.pairs.split(",") or (
            a.pairs == "all" and "timer" not in k and not k.endswith("_count")))]
        if pair_keys and "fa2_copy" in fns:
            row["pairs"] = {}
            for key in pair_keys:
                it = {k2: max(2, int(round(a.pair_ms / max(statistics.median(times[k2]), 0.05)))) for k2 in ("fa2_copy", key)}
                pt = {"fa2_copy": [], key: []}
                for r in range(a.pair_rounds):
                    for k2 in (("fa2_copy", key) if r % 2 == 0 else (key, "fa2_copy")):
                        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        smp.tag = (name, "pair", key, k2)
                        e0.record()
                        for _ in range(it[k2]):
                            fns[k2]()
                        e1.record()
                        e1.synchronize()
                        smp.tag = None
                        pt[k2].append(e0.elapsed_time(e1) / it[k2])
                mc, mv = statistics.median(pt["fa2_copy"]), statistics.median(pt[key])
                cc, _ = smp.stats((name, "pair", key, "fa2_copy"))
                cv, _ = smp.stats((name, "pair", key, key))
                row["pairs"][key] = {"ms_copy": round(mc, 4), "ms": round(mv, 4), "mhz_copy": cc, "mhz": cv,
                                     "ratio_ms": round(mv / mc, 4),
                                     "ratio_cycles": round(mv * (cv or 1) / (mc * (cc or 1)), 4),
                                     "ms_all": [round(x, 4) for x in pt[key]],
                                     "ms_copy_all": [round(x, 4) for x in pt["fa2_copy"]]}
        res["shapes"].append(row)
        print("== %s (causal %s, %d CTAs, %d KV blocks) bit-identical vs vLLM: %s" % (name, causal, n_cta, nblk, bit),
              flush=True)
        for key, d in row["variants"].items():
            extra = ""
            if "timer" in d and "skip_rate" in d["timer"]:
                extra = " | lazy rescale skip %.3f, lanes all-one %.3f" % (d["timer"]["skip_rate"], d["timer"]["lane_all_one_rate"])
            elif "timer" in d:
                t = d["timer"]
                extra = " | laps %s sum %.0f, SM busy %.3f (min %.3f), skew %.0f" % (
                    {k2: round(v2) for k2, v2 in t["phase_cycles_per_block"].items() if v2},
                    t["lap_cycles_per_block"], t["sm_busy_fraction_mean"], t["sm_busy_fraction_min"],
                    t["warp_skew_cycles_per_block"])
            print("  %-18s %8.3f ms %6s MHz %6s W  %7.0f cyc/blk  d %+6.0f  eff %.3f%s" % (
                key, d["ms"], d["sm_mhz"], d["power_w"], d["cycles_per_block_per_sm"],
                d.get("delta_cycles_vs_fa2_copy", 0), d["eff_vs_clock_peak"], extra), flush=True)
        for key, d in row.get("pairs", {}).items():
            print("  pair %-16s %8.3f ms vs copy %8.3f ms  ratio %.4f (cycles %.4f)  %s / %s MHz" % (
                key, d["ms"], d["ms_copy"], d["ratio_ms"], d["ratio_cycles"], d["mhz"], d["mhz_copy"]), flush=True)
        del q, k, v, o_v, outs
        torch.cuda.empty_cache()
    if a.edge:
        res["edge"] = run_edge(mod, fa2, dev)
    smp.stop = True
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

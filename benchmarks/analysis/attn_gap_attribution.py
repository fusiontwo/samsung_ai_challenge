#!/usr/bin/env python3
"""Attribute the FA2 hd256 attention gap on the A100 to causes, from attn_probe_bench.py output (q73).

Rules (HERMES-X directive 2026-12-12 ~16:00):
  * An ablation's delta against the FA2 copy (same tile, same shape) is the EXPOSED cost of the removed work: what the
    kernel would save if that work were free. Deltas overlap, so they are never summed; pairs show the interaction.
  * Cycles per 64-key block per SM (time x measured SM clock x SMs / KV blocks) separate clock (power) from work.
  * T8 seconds: the fraction of kernel time removed at each shape, applied to the T8 SEG-FA2 call histogram
    (scripts/runpod/hx_decide.py: full 16,384-key segments, partial segments, causal chunks; 7 layers). Causal chunks
    have no ablation runs: the seg16k fraction is used for them and the share is printed separately (EXTRAPOLATED).
  * Probe outputs are wrong by design: nothing here is a serving result.
"""
from __future__ import annotations

import json
import sys

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), "..", "..", "scripts", "runpod"))
from hx_decide import C, S, T8  # noqa: E402

WHAT = {
    "fa2_noexp": "softmax (max, exp2, sum, acc_o rescale)", "fa2_noqk": "QK^T mma + K ldmatrix",
    "fa2_nopv": "PV mma + V ldmatrix", "fa2_nogmem": "in-loop K/V global->smem copies",
    "fa2_bar3": "(adds) one barrier between softmax and PV", "fa2_noldsm": "smem operand traffic (ldmatrix) of QK and PV",
    "fa2_mma_only": "everything but the mma (no exp, no ldmatrix, no copies)", "fa2_no_mma": "both mma (loads + softmax stay)",
    "fa2_noexp_nogmem": "softmax + copies", "hx": "HX-PV2", "hx_nobar3": "HX-PV2 without its third barrier (race)",
    "vllm": "vLLM FA2 (reference)", "fa2_timer": "FA2 copy + timers (overhead)", "hx_timer": "HX + timers",
}


def t8_split(t16, t6, tc):
    full = part = caus = 0.0
    for L in T8:
        for c0 in range(0, L, C):
            f = min(C, L - c0) / C
            nfull, p = divmod(c0, S)
            full += f * nfull * t16
            caus += f * tc
            if p:
                part += f * (t6 + (t16 - t6) * (p - 6000) / (S - 6000))
    k = 7 / 1000
    return full * k, part * k, caus * k


def main():
    j = json.load(open(sys.argv[1]))
    sh = {s["name"]: s for s in j["shapes"]}
    s16, s6, sc = sh["seg16k_q7616"]["variants"], sh["seg6k_q7616"]["variants"], sh["chunk_causal_7616"]["variants"]
    base16, base6, basec = s16["fa2_copy"], s6["fa2_copy"], sc["fa2_copy"]
    full, part, caus = t8_split(base16["ms"], base6["ms"], basec["ms"])
    tot = full + part + caus
    print(f"GPU {j['gpu']}; FA2 copy bit-identical to vLLM: "
          f"{ {k: v['bit_identical_vs_vllm'].get('fa2_copy') for k, v in sh.items()} }")
    print(f"T8 SEG-FA2 attention with the FA2 copy (model from the call histogram): {tot:.1f} s = full segments "
          f"{full:.1f} + partial {part:.1f} + causal chunks {caus:.1f}")
    print(f"FA2 copy at seg16k: {base16['ms']} ms, {base16['sm_mhz']} MHz, {base16['power_w']} W, "
          f"{base16['cycles_per_block_per_sm']} cycles per 64-key block per SM (ideal mma 4,096), "
          f"eff {base16['eff_vs_clock_peak']}")
    print("\n| Variant | Removed / changed | seg16k cycles/blk | delta | seg6k delta | MHz | T8 s (segments, measured) "
          "| + causal (extrap.) |")
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    rows = []
    for key in s16:
        if key not in s6:
            continue
        a, b = s16[key], s6[key]
        f16 = 1 - a["ms"] / base16["ms"]
        f6 = 1 - b["ms"] / base6["ms"]
        seg_s = full * f16 + part * f6
        cau_s = caus * f16
        rows.append((key, seg_s, cau_s))
        print(f"| {key} | {WHAT.get(key, '')} | {a['cycles_per_block_per_sm']:.0f} | "
              f"{a['cycles_per_block_per_sm'] - base16['cycles_per_block_per_sm']:+.0f} | "
              f"{b['cycles_per_block_per_sm'] - base6['cycles_per_block_per_sm']:+.0f} | {a['sm_mhz']} | "
              f"{seg_s:+.1f} | {cau_s:+.1f} |")
    print("\nPositive T8 s = time the kernel would save if that work were free (or the change itself saves);"
          " negative = the change costs time. Not additive.")
    for name, s in (("seg16k", s16), ("chunk_causal", sc)):
        for key in ("fa2_timer", "hx_timer", "fa2_timer_bar3", "hx_timer_nobar3"):
            if key in s and "timer" in s[key]:
                t = s[key]["timer"]
                ph = {k: v for k, v in t["phase_cycles_per_block"].items() if v}
                tot_l = t["lap_cycles_per_block"]
                print(f"\n{name} {key}: laps per block {tot_l:.0f} cycles (kernel {s[key]['cycles_per_block_per_sm']:.0f}, "
                      f"timer overhead vs copy {s[key]['cycles_per_block_per_sm'] - s['fa2_copy']['cycles_per_block_per_sm']:+.0f})")
                print("   " + ", ".join(f"{k} {v:.0f} ({100 * v / tot_l:.0f}%)" for k, v in ph.items()))
                print(f"   SM busy mean {t['sm_busy_fraction_mean']:.3f} min {t['sm_busy_fraction_min']:.3f}; warp skew "
                      f"{t['warp_skew_cycles_per_block']:.0f} cycles/blk; CTA ns/blk p10-p90 {t['cta_ns_per_block_p10_p90']}")
    # interactions
    if all(k in s16 for k in ("fa2_noexp", "fa2_nogmem", "fa2_noexp_nogmem")):
        d = lambda k: base16["cycles_per_block_per_sm"] - s16[k]["cycles_per_block_per_sm"]  # noqa: E731
        a, b, ab = d("fa2_noexp"), d("fa2_nogmem"), d("fa2_noexp_nogmem")
        kind = "super-additive: each hides the other" if ab > a + b else "sub-additive: they overlap"
        print(f"\ninteraction seg16k: noexp {a:.0f} + nogmem {b:.0f} = {a + b:.0f} vs both {ab:.0f} cycles/blk ({kind})")


if __name__ == "__main__":
    main()

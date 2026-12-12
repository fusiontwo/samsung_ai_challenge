#!/usr/bin/env python3
"""q72 decision: adopt HX-PV2 (rc6-hx) only if it is bit-identical to vLLM's FA2 on every micro shape AND the T8-weighted
SEG-FA2 attention time is >= MIN_SPEEDUP faster; else rc6-exact. Exit 0 = hx, 1 = exact. Prints the evidence as JSON.

T8 call histogram (our own t8-overload scenario, 22 prompt lengths of the 12-12 golden run): every 7,616-token chunk at
context ctx makes ctx // 16,384 full-segment calls (7,616 x 16,384), one partial segment (ctx mod 16,384 keys,
interpolated between the 6,000- and 16,384-key shapes) and one causal chunk call; a shorter last chunk is scaled by C / 7,616.
"""
import json
import sys

MIN_SPEEDUP = 1.03
T8 = [71155, 73791, 76139, 85963, 86248, 88520, 93004, 93413, 100210, 105110, 116145, 117536, 120648, 122595, 134650,
      144436, 155607, 180141, 185021, 196657, 201058, 208696]
C, S = 7616, 16384


def main():
    j = json.load(open(sys.argv[1]))
    r = {x["name"]: x for x in j["shapes"]}
    bit = {k: v["bit"]["hx_vs_vllm"] for k, v in r.items()}
    out = {"bit_identical_all": all(bit.values()), "bit": bit}
    for key in ("vllm", "hx"):
        t16, t6, tc = r["seg16k_q7616"][key]["ms"], r["seg6k_q7616"][key]["ms"], r["chunk_causal_7616"][key]["ms"]
        tot = 0.0
        for L in T8:
            for c0 in range(0, L, C):
                f = min(C, L - c0) / C
                full, part = divmod(c0, S)
                t = full * t16 + tc + (0 if part == 0 else t6 + (t16 - t6) * (part - 6000) / (S - 6000))
                tot += f * t
        out[f"t8_attention_s_{key}"] = round(tot * 7 / 1000, 2)   # 7 layers on all rows (layer 31: LL-DCE)
    out["t8_weighted_speedup"] = round(out["t8_attention_s_vllm"] / out["t8_attention_s_hx"], 4)
    out["t8_attention_saving_s_model"] = round(out["t8_attention_s_vllm"] - out["t8_attention_s_hx"], 2)
    out["choice"] = "hx" if out["bit_identical_all"] and out["t8_weighted_speedup"] >= MIN_SPEEDUP else "exact"
    print(json.dumps(out))
    sys.exit(0 if out["choice"] == "hx" else 1)


if __name__ == "__main__":
    main()

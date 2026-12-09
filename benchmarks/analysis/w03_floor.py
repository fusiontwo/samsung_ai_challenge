#!/usr/bin/env python3
"""Work and lower-bound audit of a W03-style run (HERMES_STEP_TRACE=1 server log + requests.jsonl).

Counts (from the run): prompt tokens, engine-prefilled tokens (cache misses incl. junction recompute), decode tokens,
attention query-key pairs (causal; reused prefix p and new suffix m: m*p + m(m+1)/2 per request, with the engine's
prefilled total apportioned to the follow-up requests of a document), FLOPs per component from the checkpoint's
tensor shapes (/model safetensors headers: only the tensors a text prefill row runs: decoder layers; embedding is a
lookup, LM head only for sampled rows), decode weight/KV bytes, and the measured wall-time decomposition. Lower
bounds use 312 TFLOPS dense BF16 (A100, no sparsity) and the HBM bandwidth given (2.039 TB/s SXM4-80GB pod,
1.555 TB/s PCIe-40GB evaluator). Usage: w03_floor.py RUN_DIR [--model ~/models/Qwen3.5-9B]
"""
import argparse
import collections
import glob
import json
import os
import struct
from pathlib import Path

PEAK = 312e12


def shapes(model):
    out = {}
    for f in sorted(glob.glob(os.path.join(model, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            h = json.loads(fh.read(n))
        for k, v in h.items():
            if k != "__metadata__":
                p = 1
                for s in v["shape"]:
                    p *= s
                out[k] = (v["shape"], p)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--model", default=os.path.expanduser("~/models/Qwen3.5-9B"))
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "config.json")))
    t = cfg.get("text_config", cfg)
    L_attn = sum(1 for x in t["layer_types"] if x == "full_attention")
    HQ, HKV, D = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
    sh = shapes(a.model)
    grp = collections.Counter()
    for k, (s, p) in sh.items():
        if ".layers." not in k or "mtp" in k or "visual" in k:
            if "lm_head" in k:
                grp["lm_head"] += p
            continue
        if len(s) == 1:
            grp["norm/bias (elementwise)"] += p
        elif ".mlp." in k:
            grp["mlp"] += p
        elif ".self_attn." in k:
            grp["full-attn proj"] += p
        elif ".linear_attn." in k:
            grp["gdn proj+conv"] += p
        else:
            grp["other:" + k.split(".layers.")[1].split(".", 1)[1]] += p
    dense_params = grp["mlp"] + grp["full-attn proj"] + grp["gdn proj+conv"]

    recs = [json.loads(l) for l in open(Path(a.run_dir, "requests.jsonl"))]
    rows = []
    for line in open(Path(a.run_dir, "server.log"), errors="replace"):
        i = line.find("[hermes] step ")
        if i >= 0:
            try:
                rows.append([float(x) for x in line[i + 14:].strip().split(",")])
            except ValueError:
                pass
    prefilled = sum(r[2] for r in rows)
    dec_tok = sum(r["output_tokens"] for r in recs)
    prompt_tok = sum(r["input_tokens"] for r in recs)
    by = collections.defaultdict(list)
    for r in recs:
        by[r["ref"]].append(r)
    first_tok = 0
    pairs_first = 0.0
    follow = []
    for ref, g in by.items():
        g.sort(key=lambda r: r["seq"])
        L = g[0]["input_tokens"]
        first_tok += L
        pairs_first += L * (L + 1) / 2
        follow += [r["input_tokens"] for r in g[1:]]
    m = max(prefilled - first_tok, 0) / max(len(follow), 1)        # recomputed suffix per follow-up (mean)
    pairs_follow = sum((Lr - m) * m + m * (m + 1) / 2 for Lr in follow)
    pairs = pairs_first + pairs_follow
    f_pair = 4 * L_attn * HQ * D                                   # QK^T + PV, multiply-add = 2 FLOPs each
    F_attn = f_pair * pairs
    F_attn_dce = F_attn * (L_attn - 1) / L_attn                     # LL-DCE: last layer only for 2 rows per request
    # GDN core (chunked delta rule, chunk 64): ~6 dk dv + 4 C (dk + dv) FLOPs per token per value head
    dk, dv, hv = t["linear_key_head_dim"], t["linear_value_head_dim"], t["linear_num_value_heads"]
    n_gdn = sum(1 for x in t["layer_types"] if x == "linear_attention")
    f_gdn_tok = n_gdn * hv * (6 * dk * dv + 4 * 64 * (dk + dv))
    F_dense = 2 * dense_params * prefilled
    F_gdn = f_gdn_tok * prefilled
    kv_tok = L_attn * HKV * 2 * (D + 4)                             # int8 per-token-head: D bytes + fp32 scale, K and V
    w_bytes = 2 * (dense_params + grp["lm_head"] + grp["norm/bias (elementwise)"])

    print(f"== {a.run_dir}")
    print(f"config: {L_attn} full-attn layers (HQ {HQ}, HKV {HKV}, d {D}), {n_gdn} GDN layers (hv {hv}, dk {dk}, dv {dv})")
    print("params (B): " + ", ".join(f"{k} {v/1e9:.3f}" for k, v in grp.items()) + f"; dense per prefill row {dense_params/1e9:.3f}")
    print(f"requests {len(recs)}, prompt tokens {prompt_tok/1e6:.3f}M, documents {len(by)}, first-request prompts {first_tok/1e6:.4f}M")
    print(f"engine-prefilled tokens {prefilled/1e6:.4f}M (cache hits {(prompt_tok-prefilled)/1e6:.3f}M); follow-up recompute ~{m:.0f} tokens each "
          f"({(prefilled-first_tok)/1e3:.1f}K total)")
    print(f"attention q-k pairs {pairs/1e9:.2f}G (first requests {pairs_first/1e9:.2f}G)")
    print(f"FLOPs: dense projections+MLP {F_dense/1e15:.2f} PF, full attention {F_attn/1e15:.2f} PF ({F_attn_dce/1e15:.2f} with LL-DCE), "
          f"GDN core ~{F_gdn/1e15:.3f} PF")
    t_dense, t_attn, t_gdn = F_dense / PEAK, F_attn_dce / PEAK, F_gdn / PEAK
    print(f"312 TFLOPS lower bound (prefill): dense {t_dense:.1f} s + attention {t_attn:.1f} s + GDN {t_gdn:.1f} s = {t_dense+t_attn+t_gdn:.1f} s")
    print(f"decode: {dec_tok} tokens; weights read per decode step {w_bytes/1e9:.2f} GB -> {w_bytes/2.039e12*1e3:.1f} ms (2.039 TB/s) "
          f"/ {w_bytes/1.555e12*1e3:.1f} ms (1.555 TB/s); KV {kv_tok} B/token of context")
    longest = max(r["output_tokens"] for r in recs)
    print(f"longest output {longest} tokens -> sequential decode floor {longest * w_bytes/2.039e12:.1f} s (2.039 TB/s)")
    # measured decomposition
    c = collections.defaultdict(lambda: [0, 0.0, 0, 0])
    for tt, dt, pf, pr, dc, dr, run, wait in rows[1:]:
        if dt > 2.0 and run <= 1 and (pf or dc):
            dt = min(dt, 0.6)
        k = "prefill-only" if pf and not dc else "mixed" if pf else "decode-only"
        e = c[k]; e[0] += 1; e[1] += dt; e[2] += pf; e[3] += dc
    tot = sum(e[1] for e in c.values())
    print("measured: " + ", ".join(f"{k} {e[1]:.1f} s ({e[0]} steps)" for k, e in c.items()) + f"; traced {tot:.1f} s")
    s = json.load(open(Path(a.run_dir, "summary.json"))) if Path(a.run_dir, "summary.json").exists() else {}
    print(f"client: {json.dumps({k: s.get(k) for k in ('duration_s', 'req_throughput')})}")


if __name__ == "__main__":
    main()

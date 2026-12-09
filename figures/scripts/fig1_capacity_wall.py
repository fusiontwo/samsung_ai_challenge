#!/usr/bin/env python3
"""Figure 1 - GPU memory needed for ONE request vs context length, per configuration, against the 24GiB cap.
Inputs: artifacts/model/weight_breakdown.json (measured weight bytes) + src/hermes/memory/budget.py (KV, GDN state).
Runtime overhead (context, activations, graphs) = 1.6 GiB analytic assumption, stated on the figure.
Outputs: figures/fig1_capacity_wall.{pdf,svg} and figures/data/fig1_capacity_wall.csv (the plotted numbers)."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from hermes.memory.budget import GiB, Qwen35Text  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

W = json.loads((ROOT / "artifacts/model/weight_breakdown.json").read_text())["bytes"]
m = Qwen35Text()
OVERHEAD = 1.6 * GiB
lm = W["decoder_layers"] + W["embed_tokens"] + W["lm_head"]
configs = [  # (label, gpu weight bytes, kv dtype, color)
    ("BF16 KV", lm, "bfloat16", style.C["BF16 KV"]),
    ("BF16 KV + host embedding", lm - W["embed_tokens"], "bfloat16", style.C["BF16 KV + host embedding"]),
    ("FP8 KV", lm, "fp8", style.C["FP8 KV"]),
    ("FP8 KV + host embedding", lm - W["embed_tokens"], "fp8", style.C["FP8 KV + host embedding"]),
]
ctx = [8192 * i for i in range(1, 33)]  # 8K..256K
rows = []
style.apply()
fig, ax = plt.subplots(figsize=(6.2, 3.2))
for label, wb, kv, col in configs:
    ys = [(wb + OVERHEAD + m.gdn_state_bytes()["total"] + c * m.kv_bytes_per_token(kv)) / GiB for c in ctx]
    ax.plot([c / 1024 for c in ctx], ys, color=col, lw=1.2, label=label)
    ax.annotate(label, (ctx[-1] / 1024, ys[-1]), xytext=(4, 0), textcoords="offset points", va="center",
                fontsize=style.FS - 1)
    rows += [{"config": label, "context_tokens": c, "gpu_GiB": round(y, 3)} for c, y in zip(ctx, ys)]
ax.axhline(24, color=style.C["fail"], lw=1.0, ls="--")
ax.text(150, 24.2, "24 GiB cap", fontsize=style.FS - 1, color=style.C["fail"])
for x, lbl, y in [(208710 / 1024, "longest sample\nprompt 208,710", 15.2), (256, "max_model_len\n262,144", 16.3)]:
    ax.axvline(x, color="black", lw=style.LW, ls=":")
    ax.text(x - 2, y, lbl, fontsize=style.FS - 1, ha="right")
ax.set_xlabel("Context length of one request (K tokens)")
ax.set_ylabel("GPU memory needed (GiB)")
ax.set_xlim(0, 300)
ax.set_ylim(15, 28.5)
# lines are labelled at their right end (no separate legend)
ax.set_title("Weights measured; KV/GDN analytic; +1.6 GiB runtime overhead (assumed)", fontsize=style.FS - 1, loc="left")
(ROOT / "figures/data").mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "svg", "png"):
    fig.savefig(ROOT / f"figures/fig1_capacity_wall.{ext}", dpi=300)
with open(ROOT / "figures/data/fig1_capacity_wall.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print("wrote figures/fig1_capacity_wall.{pdf,svg,png}")

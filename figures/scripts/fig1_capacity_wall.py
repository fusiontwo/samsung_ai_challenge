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

W = json.loads((ROOT / "artifacts/model/weight_breakdown.json").read_text())["bytes"]
m = Qwen35Text()
OVERHEAD = 1.6 * GiB
lm = W["decoder_layers"] + W["embed_tokens"] + W["lm_head"]
configs = [  # (label, gpu weight bytes, kv dtype, color)
    ("BF16 KV", lm, "bfloat16", "#257de0"),
    ("BF16 KV + host embedding", lm - W["embed_tokens"], "bfloat16", "#f47230"),
    ("FP8 KV", lm, "fp8", "#00b894"),
    ("FP8 KV + host embedding", lm - W["embed_tokens"], "fp8", "#f2a600"),
]
ctx = [8192 * i for i in range(1, 33)]  # 8K..256K
rows = []
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, ax = plt.subplots(figsize=(6.2, 3.6))
for label, wb, kv, col in configs:
    ys = [(wb + OVERHEAD + m.gdn_state_bytes()["total"] + c * m.kv_bytes_per_token(kv)) / GiB for c in ctx]
    ax.plot([c / 1024 for c in ctx], ys, color=col, lw=2, label=label)
    ax.annotate(label, (ctx[-1] / 1024, ys[-1]), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color="#333333")
    rows += [{"config": label, "context_tokens": c, "gpu_GiB": round(y, 3)} for c, y in zip(ctx, ys)]
ax.axhline(24, color="#555555", lw=1, ls="--")
ax.text(150, 24.2, "24 GiB cap", fontsize=8, color="#333333")
for x, lbl, y in [(208710 / 1024, "longest sample\nprompt 208,710", 15.2), (256, "max_model_len\n262,144", 16.3)]:
    ax.axvline(x, color="#bbbbbb", lw=0.8, ls=":")
    ax.text(x - 2, y, lbl, fontsize=7, color="#555555", ha="right")
ax.set_xlabel("context length (K tokens) of one request")
ax.set_ylabel("GPU memory needed (GiB)")
ax.set_xlim(0, 300)
ax.set_ylim(15, 28.5)
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.set_title("Weights measured; KV/GDN analytic; +1.6 GiB runtime overhead (assumed)", fontsize=8, color="#555555", loc="left")
fig.tight_layout()
(ROOT / "figures/data").mkdir(parents=True, exist_ok=True)
for ext in ("pdf", "svg", "png"):
    fig.savefig(ROOT / f"figures/fig1_capacity_wall.{ext}", dpi=200)
with open(ROOT / "figures/data/fig1_capacity_wall.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
print("wrote figures/fig1_capacity_wall.{pdf,svg,png}")

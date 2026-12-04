#!/usr/bin/env python3
"""Fig. 4 — A100 performance MODEL (benchmarks/sim/a100_sim.py, analytic constants, not measurements): worst request
TPOT and TTFT relative to a single run, and QPS, for stock vLLM (v1.0.1) vs HERMES v2 (S6) as load grows."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/sim/a100_model_fp8pen1.0.json"
COLORS = {"stock": "#257de0", "hermes": "#00b894"}
NAMES = {"stock": "stock vLLM (v1.0.1)", "hermes": "HERMES v2 (S6)"}
INK, MUTED, GRID = "#222222", "#555555", "#e6e6e6"

data = json.load(open(SRC))
series = {}
for r in data:
    s = r["summary"]
    series.setdefault(s["policy"], []).append(s)

fig, axes = plt.subplots(1, 3, figsize=(8.6, 2.9))
panels = [("max_tpot_x", "(a) worst TPOT / single run", True), ("max_ttft_x_cold", "(b) worst TTFT / single run", True),
          ("qps", "(c) QPS (req/s)", False)]
rows = []
for ax, (key, title, limit) in zip(axes, panels):
    for pol in ("stock", "hermes"):
        pts = sorted(series[pol], key=lambda s: s["rate_scale"])
        x = [p["rate_scale"] * 0.1 for p in pts]
        y = [p[key] for p in pts]
        ax.plot(x, y, color=COLORS[pol], lw=2, marker="o", ms=5, mec="white", mew=1.2, label=NAMES[pol], zorder=3)
        ax.annotate(f"{y[-1]:.1f}" if key != "qps" else f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=7, color=INK, va="center")
        for p in pts:
            rows.append({"policy": pol, "rate_req_s": p["rate_scale"] * 0.1, "metric": key, "value": p[key]})
    if limit:
        ax.axhline(10, color=MUTED, lw=0.8, ls="--")
        ax.text(0.1, 10.6, "SLO bound 10×", fontsize=6.5, color=MUTED)
    if key == "max_tpot_x":
        ax.set_yscale("log")
        ax.set_ylim(1, 120)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")
    ax.set_xlabel("arrival rate (req/s); sample = 0.1", fontsize=7.5, color=INK)
    ax.set_xlim(0.05, 0.7)
axes[2].legend(fontsize=7, frameon=False, loc="lower right")
fig.text(0.01, 0.005, "MODEL, not measurement: official sample workload with arrivals scaled; analytic A100-40GB step costs; "
         "single run = cold, alone. Strict per-request reading.", fontsize=6.3, color=MUTED)
fig.tight_layout(rect=(0, 0.05, 1, 1))
out = ROOT / "figures/fig4_slo_model"
for ext in ("pdf", "svg", "png"):
    fig.savefig(f"{out}.{ext}", dpi=200)
with open(ROOT / "figures/data/fig4_slo_model.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", out)

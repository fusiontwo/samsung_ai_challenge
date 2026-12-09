#!/usr/bin/env python3
"""Fig. 4 — A100 performance MODEL (benchmarks/sim/a100_sim.py, analytic constants, not measurements): worst request
TPOT and TTFT relative to a single run, and QPS, for stock vLLM (v1.0.1) vs HERMES v2 (S6) as load grows."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
style.apply()

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "results/sim/a100_model_fp8pen1.0.json"
COLORS = {"stock": style.C["stock vLLM"], "hermes": style.C["HERMES v2 (S6)"]}
NAMES = {"stock": "stock vLLM (v1.0.1)", "hermes": "HERMES v2 (S6)"}
INK = MUTED = "black"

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
        ax.plot(x, y, color=COLORS[pol], lw=1.2, marker="o", ms=4, mec="black", mew=style.LW, label=NAMES[pol],
                zorder=3)
        bad = limit and y[-1] > 10          # SLO violation (rule 14: failures in red bold)
        ax.annotate(f"{y[-1]:.1f}" if key != "qps" else f"{y[-1]:.3f}", (x[-1], y[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=style.FS - 1, va="center",
                    color=style.C["fail"] if bad else "black", fontweight="bold" if bad else "normal")
        for p in pts:
            rows.append({"policy": pol, "rate_req_s": p["rate_scale"] * 0.1, "metric": key, "value": p[key]})
    if limit:
        ax.axhline(10, color=style.C["fail"], lw=1.0, ls="--")
        ax.text(0.1, 10.6, "SLO bound 10×", fontsize=style.FS - 1, color=style.C["fail"])
    if key == "max_tpot_x":
        ax.set_yscale("log")
        ax.set_ylim(1, 120)
    ax.set_axisbelow(True)
    ax.set_title(title, fontsize=style.FS, loc="left")
    ax.set_xlabel("Arrival rate (req/s); sample = 0.1")
    ax.set_xlim(0.05, 0.7)
axes[2].legend(fontsize=style.FS - 1, loc="lower right", borderaxespad=0.1)
fig.text(0.01, 0.005, "MODEL, not measurement: official sample workload with arrivals scaled; analytic A100-40GB step costs; "
         "single run = cold, alone. Strict per-request reading.", fontsize=style.FS - 1.5)
fig.tight_layout(rect=(0, 0.05, 1, 1), w_pad=0.6)
out = ROOT / "figures/fig4_slo_model"
for ext in ("pdf", "svg", "png"):
    fig.savefig(f"{out}.{ext}", dpi=300)
with open(ROOT / "figures/data/fig4_slo_model.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", out)

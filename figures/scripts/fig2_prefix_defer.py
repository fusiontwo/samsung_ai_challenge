#!/usr/bin/env python3
"""Fig. 2 — S3 prefix deferral vs a per-step prefill cap (EXP-003). Reads results/, writes PDF/SVG/PNG + CSV.
Data: RTX 5080 dev GPU with dev-only weight offload. Relative evidence only, not A100 numbers."""
import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/dev-rtx5080/ab-hol-2books-interleave"
ARMS = [("base", "stock vLLM\n(8192 tok/step)"), ("lpt2048", "prefill cap\n2048"), ("lpt2048-defer", "prefill cap 2048\n+ S3 deferral")]
COLORS = {"base": "#257de0", "lpt2048": "#f47230", "lpt2048-defer": "#00b894"}
INK, MUTED, GRID = "#222222", "#555555", "#e6e6e6"


def prom(d):
    txt = (d / "metrics.prom").read_text()
    def tot(name):
        return sum(float(m.group(1)) for m in re.finditer(rf"^{name}(?:{{[^}}]*}})? ([0-9.eE+]+)$", txt, re.M))
    return tot("vllm:prompt_tokens_total"), tot("vllm:prompt_tokens_cached_total"), tot("vllm:num_preemptions_total")


def tasks(d):
    rows = []
    for line in (d / "tasks.log").read_text().splitlines():
        p = line.split()
        if p and p[0].isdigit():
            rows.append({"id": p[1], "out": int(p[3]), "ttft": float(p[4])})
    return rows


data, csv_rows = [], []
for arm, label in ARMS:
    d = RES / arm
    pt, cached, pre = prom(d)
    rows = tasks(d)
    short = [r["ttft"] for r in rows if not r["id"].startswith("en_sum/")]
    data.append((arm, label, (pt - cached) / 1e3, cached / pt, short, pre))
    for r in rows:
        csv_rows.append({"arm": arm, "request": r["id"], "ttft_s": r["ttft"], "out_tokens": r["out"],
                         "arm_prefill_tokens_computed": int(pt - cached), "arm_cached_fraction": round(cached / pt, 4),
                         "arm_preemptions": int(pre)})

fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.25]})
for ax in (a1, a2):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=MUTED, labelsize=7.5)
    ax.grid(axis="y" if ax is a1 else "x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)

# (a) prefill work
xs = range(len(data))
for i, (arm, label, work, frac, _, pre) in enumerate(data):
    a1.bar(i, work, width=0.55, color=COLORS[arm], edgecolor="white", linewidth=2)
    a1.text(i, work + 8, f"{work:,.0f}K\n({frac:.0%} cached)", ha="center", va="bottom", fontsize=7, color=INK)
a1.set_xticks(list(xs), [d[1] for d in data], fontsize=7)
a1.set_ylabel("prompt tokens actually prefilled (K)", fontsize=8, color=INK)
a1.set_ylim(0, 640)
a1.set_title("(a) prefill work, 12 requests / 2 books", fontsize=8.5, color=INK, loc="left")

# (b) TTFT of the 10 short (cached-prefix) requests
for i, (arm, label, _, _, short, _) in enumerate(data):
    y = len(data) - 1 - i
    a2.scatter(short, [y] * len(short), s=26, color=COLORS[arm], edgecolor="white", linewidth=1.0, zorder=3)
    mean = sum(short) / len(short)
    a2.plot([mean, mean], [y - 0.28, y + 0.28], color=INK, lw=1.4, zorder=4)
    a2.text(max(short) + 2, y, f"mean {mean:.1f} s", va="center", fontsize=7, color=MUTED)
a2.set_yticks(range(len(data)), [d[1].replace("\n", " ") for d in reversed(data)], fontsize=7)
a2.set_xlabel("TTFT of short follow-up requests (s)", fontsize=8, color=INK)
a2.set_xlim(0, 100)
a2.set_ylim(-0.6, len(data) - 0.4)
a2.set_title("(b) head-of-line wait, 10 short requests", fontsize=8.5, color=INK, loc="left")

fig.text(0.01, 0.005, "RTX 5080 16GB dev GPU, dev-only weight offload, eager mode; one trace (seed 21). Not A100 numbers.",
         fontsize=6.5, color=MUTED)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = ROOT / "figures/fig2_prefix_defer"
for ext in ("pdf", "svg", "png"):
    fig.savefig(f"{out}.{ext}", dpi=200 if ext == "png" else None)
(ROOT / "figures/data").mkdir(exist_ok=True)
with open(ROOT / "figures/data/fig2_prefix_defer.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
    w.writeheader()
    w.writerows(csv_rows)
print("wrote figures/fig2_prefix_defer.{pdf,svg,png}")

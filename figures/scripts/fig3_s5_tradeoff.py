#!/usr/bin/env python3
"""Fig. 3 — S5 ready-request reservation: TTFT of short requests vs TPOT (EXP-007). Reads results/, writes PDF/SVG/PNG + CSV.
RTX 5080 dev GPU with dev-only weight offload: relative evidence only, not A100 numbers."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402
style.apply()

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/dev-rtx5080"
RUNS = [("seed 21", "base", R / "ab-hol-2books-interleave/base"), ("seed 21", "S5", R / "ab-hol-2books-interleave/s5"),
        ("seed 22", "base", R / "ab-hol-2books-interleave-seed22/base"), ("seed 22", "S5", R / "ab-hol-2books-interleave-seed22/s5")]
COLORS = {"base": style.C["stock vLLM"], "S5": style.C["S5"]}
INK = MUTED = "black"


def rows(d):
    out = []
    for line in (d / "tasks.log").read_text().splitlines():
        p = line.split()
        if p and p[0].isdigit():
            out.append({"id": p[1], "out": int(p[3]), "ttft": float(p[4]), "tpot": float(p[6])})
    return out


fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
csv_rows = []
for i, (seed, arm, d) in enumerate(RUNS):
    rs = rows(d)
    short = [r for r in rs if not r["id"].startswith("en_sum/")]
    y = len(RUNS) - 1 - i
    for ax, key in ((a1, "ttft"), (a2, "tpot")):
        vals = [r[key] / (1 if key == "ttft" else 1000) for r in short]
        ax.scatter(vals, [y] * len(vals), s=22, color=COLORS[arm], edgecolor="black", linewidth=style.LW, zorder=3)
        m = sum(vals) / len(vals)
        ax.plot([m, m], [y - 0.28, y + 0.28], color="black", lw=1.4, zorder=4)
    for r in rs:
        csv_rows.append({"trace": seed, "arm": arm, "request": r["id"], "ttft_s": r["ttft"], "tpot_ms": r["tpot"], "out_tokens": r["out"]})
labels = [f"{s} · {'stock vLLM' if a == 'base' else a}" for s, a, _ in reversed(RUNS)]
for ax, title, xl in ((a1, "(a) TTFT of 10 short requests", "TTFT (s)"), (a2, "(b) TPOT of the same requests", "TPOT (s)")):
    ax.set_yticks(range(len(RUNS)), labels, fontsize=style.FS - 1)
    ax.set_axisbelow(True)
    ax.set_ylim(-0.6, len(RUNS) - 0.4)
    ax.set_title(title, fontsize=style.FS, loc="left")
    ax.set_xlabel(xl)
a1.set_xlim(0, 35)
a2.set_xlim(0, 2.4)
a2.axvline(0.23 * 10, color=style.C["fail"], lw=1.0, ls="--")
a2.text(0.23 * 10 - 0.03, len(RUNS) - 0.55, "10× single-run TPOT\n(dev GPU, ~0.23 s)", fontsize=style.FS - 1,
        color=style.C["fail"], ha="right", va="top")
a2.set_yticklabels([])
fig.text(0.01, 0.005, "Black tick = mean. 2 books interleaved, rate 0.3 req/s. RTX 5080 dev GPU, dev-only offload, eager mode. Not A100 numbers.",
         fontsize=style.FS - 1.5)
fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.6)
out = ROOT / "figures/fig3_s5_tradeoff"
for ext in ("pdf", "svg", "png"):
    fig.savefig(f"{out}.{ext}", dpi=300 if ext == "png" else None)
with open(ROOT / "figures/data/fig3_s5_tradeoff.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
    w.writeheader()
    w.writerows(csv_rows)
print("wrote figures/fig3_s5_tradeoff.{pdf,svg,png}")

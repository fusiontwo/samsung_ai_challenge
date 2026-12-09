#!/usr/bin/env python3
"""Figure 5: where W03 time goes in v1.2.2 (A100-SXM4-80GB, window 4-5 runs, Level-1 step trace, no profiler).
(a) exclusive makespan breakdown per run (critical_path.py classes); (b) KV pool use, running / waiting requests and
step class over time in the VALID v1.2.2 run; (c) decode-only step time vs total decoding context with the fitted
step model (decode_step_model.py) for the production and the split-KV launch-config (dec2) runs.
Inputs: profiling/analysis/<run>/{critical_path.json, steps.csv, decode_step_model.json}. Output: figures/fig5_*."""
import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import style  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
A = ROOT / "profiling/analysis"
# (run, label, VALID per gates.py against the BF16 reference; INVALID labels are red bold, rule 14)
RUNS = [("w03-v122oc", "v1.2.2", True), ("w03-v122-r2", "v1.2.2 repeat (INVALID)", False),
        ("w03-v122-dec2", "+ dec2 config (INVALID)", False), ("w03-v122oc-k6", "kappa 6", True),
        ("w03-v122oc-k4", "kappa 4 (INVALID)", False)]
CLASSES = ["prefill-only", "mixed", "decode-only, blocked, kv-full", "decode-only, blocked, kv-free",
           "decode-only, nothing waiting"]
LABEL = {"prefill-only": "prefill only", "mixed": "prefill + decode",
         "decode-only, blocked, kv-full": "decode only, prefill blocked (KV \u2265 90%)",
         "decode-only, blocked, kv-free": "decode only, prefill blocked (KV < 90%)",
         "decode-only, nothing waiting": "decode only, nothing waiting (tail)"}


def main():
    tnr = style.apply()
    fig = plt.figure(figsize=(7.0, 4.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0], width_ratios=[1.0, 1.0], hspace=0.62, wspace=0.48)

    # (a) breakdown
    ax = fig.add_subplot(gs[0, :])
    y = np.arange(len(RUNS))[::-1]
    for i, (run, lab, _) in enumerate(RUNS):
        cp = json.load(open(A / run / "critical_path.json"))
        left = 0.0
        for c in CLASSES:
            w = cp["classes"].get(c, {}).get("s", 0.0)
            ax.barh(y[i], w, left=left, height=0.62, color=style.C[c], edgecolor="black", lw=style.LW,
                    label=LABEL[c] if i == 0 else None)
            left += w
        ax.text(left + 1.5, y[i], f"{left:.0f} s", va="center", fontsize=style.FS - 0.5)
    ax.set_yticks(y, [lab for _, lab, _ in RUNS])
    for tl, (_, _, ok) in zip(ax.get_yticklabels(), RUNS):
        if not ok:
            tl.set_color(style.C["fail"])
            tl.set_fontweight("bold")
    ax.set_xlabel("W03 engine time (s)")
    ax.set_xlim(0, 272)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.0,
              borderaxespad=0.1, fontsize=style.FS - 1)
    ax.text(-0.13, 1.02, "(a)", transform=ax.transAxes, fontweight="bold")

    # (b) timeline of the VALID run
    ax = fig.add_subplot(gs[1, 0])
    rows = list(csv.DictReader(open(A / "w03-v122oc/steps.csv")))
    # class strip (same colors as (a)): consecutive steps of one class drawn as one span
    run_cls, t_start = None, 0.0
    for r in rows + [None]:
        c = r["cls"] if r else None
        if c != run_cls:
            if run_cls in style.C:
                ax.axvspan(t_start, float(prev["t1"]), ymin=0.0, ymax=0.06, color=style.C[run_cls], lw=0)
            run_cls, t_start = c, float(r["t0"]) if r else 0.0
        prev = r if r else prev
    t = [float(r["t1"]) for r in rows]
    kv = [float(r["kv_used"]) * 100 if r["kv_used"] not in ("", "None") else np.nan for r in rows]
    ax.plot(t, kv, color="black", lw=0.9, ls="-", label="KV pool used (%)")
    ax.set_ylim(0, 105)
    ax.set_ylabel("KV pool used (%)")
    ax.set_xlabel("Time since burst (s)")
    ax2 = ax.twinx()
    ax2.plot(t, [int(r["waiting"]) for r in rows], color="black", lw=0.8, ls="--", label="waiting requests")
    ax2.plot(t, [int(r["running"]) for r in rows], color="black", lw=0.8, ls=":", label="running requests")
    ax2.set_ylabel("Requests")
    ax2.spines["right"].set_visible(True)
    ax2.set_ylim(0, 62)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=style.FS - 1,
              handlelength=1.6, columnspacing=0.8, borderaxespad=0.1)
    ax.set_xlim(0, max(t))
    ax.text(-0.22, 1.1, "(b)", transform=ax.transAxes, fontweight="bold")

    # (c) decode step model
    ax = fig.add_subplot(gs[1, 1])
    for run, lab, col in (("w03-v122oc", "v1.2.2", style.C["v1.2.2"]),
                          ("w03-v122-dec2", "dec2 config", style.C["dec2"])):
        m = json.load(open(A / run / "decode_step_model.json"))
        req = list(csv.DictReader(open(A / run / "requests.csv")))
        live = [(float(q["first"]), float(q["done"]), int(q["inp"]), int(q["out"] or 0)) for q in req
                if q["first"] not in ("", "None")]
        xs, ys = [], []
        for r in csv.DictReader(open(A / run / "steps.csv")):
            if not r["cls"].startswith("decode-only") or float(r["dt"]) > 0.06:
                continue
            t0, t1 = float(r["t0"]), float(r["t1"])
            lv = [(a, b, i, o) for a, b, i, o in live if a <= t0 and b >= t1]
            if len(lv) != int(r["dec_req"]):
                continue
            xs.append(sum(i + o * (t0 - a) / max(1e-6, b - a) for a, b, i, o in lv) / 1e3)
            ys.append(float(r["dt"]) * 1e3)
        ax.scatter(xs[::4], ys[::4], s=2, color=col, alpha=0.35, lw=0)
        xx = np.linspace(50, 450, 10)
        ax.plot(xx, m["fixed_ms"] + m["ms_per_100k_ctx"] * xx / 100 + m["ms_per_seq"] * 2, color=col, lw=1.1,
                label=f"{lab}: {m['fixed_ms']:.1f} ms + {m['ms_per_100k_ctx']:.2f} ms/100K")
    ax.axhline(15.87e9 / 2.039e12 * 1e3, color=style.C["fail"], lw=1.0, ls="--")
    ax.text(452, 15.87e9 / 2.039e12 * 1e3 + 0.25, "weight-read floor (2.04 TB/s)", ha="right", fontsize=style.FS - 1,
            color=style.C["fail"])
    ax.set_xlim(40, 460)
    ax.set_ylim(6, 22)
    ax.set_xlabel("Decoding context, all requests (K tokens)")
    ax.set_ylabel("Decode-only step (ms)")
    ax.legend(loc="upper left", fontsize=style.FS - 1, handlelength=1.2, borderaxespad=0.1)
    ax.text(-0.22, 1.1, "(c)", transform=ax.transAxes, fontweight="bold")

    out = ROOT / "figures/fig5_profile_v122"
    for ext in ("pdf", "png", "svg"):
        fig.savefig(f"{out}.{ext}", dpi=300)
    print("saved", out, "TNR" if tnr else "TNR NOT FOUND (serif fallback)")


if __name__ == "__main__":
    main()

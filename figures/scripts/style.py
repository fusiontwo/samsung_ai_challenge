"""Common figure style (~/.research/paper-figure-rules.md): Times New Roman, black text, 0.8 pt black outlines, one
palette for the whole project (same system / component = same color in every figure), thin bars, small margins."""
from pathlib import Path

import matplotlib
from matplotlib import font_manager

_TNR = [Path("/media/yereum/1897C4D00B061E53/Windows/Fonts") / f for f in
        ("times.ttf", "timesbd.ttf", "timesi.ttf", "timesbi.ttf")]
TNR_OK = False
for f in _TNR:
    if f.exists():
        font_manager.fontManager.addfont(str(f))
        TNR_OK = True

LW = 0.8          # outline width (pt), all figures
FS = 8            # base font size (pt)

# execution classes (critical_path.py) and systems; Okabe-Ito based, distinguishable, color-blind safe
C = {
    "prefill-only": "#0072B2",
    "mixed": "#56B4E9",
    "decode-only, blocked, kv-full": "#D55E00",
    "decode-only, blocked, kv-free": "#E69F00",
    "decode-only, nothing waiting": "#009E73",
    "empty/idle": "#BBBBBB",
    # systems (same color in every figure); black = the production build
    "v1.2.2": "#000000",
    "dec2": "#882255",
    "stock vLLM": "#E69F00",
    "prefill cap": "#56B4E9",
    "S3": "#009E73",
    "S5": "#CC79A7",
    "HERMES v2 (S6)": "#0072B2",
    # memory configurations (fig. 1): one hue per KV dtype, darker = host embedding (rule 12)
    "BF16 KV": "#56B4E9", "BF16 KV + host embedding": "#0072B2",
    "FP8 KV": "#E69F00", "FP8 KV + host embedding": "#D55E00",
    "fail": "#C00000",          # failures (red bold text) and key reference lines
}


def apply():
    matplotlib.rcParams.update({
        "font.family": "Times New Roman" if TNR_OK else "serif",
        "font.size": FS, "axes.labelsize": FS, "xtick.labelsize": FS - 0.5, "ytick.labelsize": FS - 0.5,
        "legend.fontsize": FS - 0.5, "text.color": "black", "axes.labelcolor": "black", "xtick.color": "black",
        "ytick.color": "black", "axes.edgecolor": "black", "axes.linewidth": LW, "patch.linewidth": LW,
        "patch.edgecolor": "black", "lines.linewidth": 1.0, "xtick.major.width": LW, "ytick.major.width": LW,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42, "ps.fonttype": 42,
        "hatch.color": "white",
    })
    return TNR_OK

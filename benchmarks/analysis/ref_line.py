#!/usr/bin/env python3
"""Reference TPOT as a line in the context length, from a single-run result directory (requests.jsonl of
benchmarks/official/single_run.py or loadgen in closed loop, concurrency 1).

The SLO controller (S12, src/hermes/scheduler/slo_controller.py) paces decodes at a multiple of the REFERENCE's TPOT
of the request: REF_DEC0 + REF_DEC_CTX x context [Mtok], a timing property of the Baseline engine on the GPU
(official definition 2026-12-10: stock BF16, uncapped, every request alone and cold). This tool derives that line
from any reference run, so the constants baked into a config can be checked against the pod that runs the
validation and against task sets other than the public sample (held-out books).

Usage: ref_line.py RESULT_DIR [RESULT_DIR ...] [--config CONFIG.yaml] [--min-out 300]
Prints one line per directory: the fit, its range and residual, and (with --config) the configured line relative to
the measured one at both ends of the range (1.00 = equal; > 1 = the config believes the reference is slower than it
is here, i.e. the pacing is looser than intended by that factor)."""
import argparse
import json
import pathlib
import sys


def fit(rows, min_out):
    pts = [(r["input_tokens"] / 1e6, (r["e2e_s"] - r["ttft_s"]) / (r["output_tokens"] - 1))
           for r in rows if not r.get("error") and (r.get("output_tokens") or 0) >= min_out and r.get("ttft_s")]
    if len(pts) < 3:
        return None
    n = len(pts)
    mx, my = sum(p[0] for p in pts) / n, sum(p[1] for p in pts) / n
    sxx = sum((p[0] - mx) ** 2 for p in pts)
    if sxx <= 0:
        return None
    b = sum((p[0] - mx) * (p[1] - my) for p in pts) / sxx
    a = my - b * mx
    res = max(abs(a + b * c - y) / y for c, y in pts)
    return {"a": a, "b": b, "n": n, "c_min": min(p[0] for p in pts), "c_max": max(p[0] for p in pts), "max_rel_res": res}


def configured(path):
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "src"))
    from hermes.server import launch
    env = launch.feature_env(launch.load_config(path))
    a, b = float(env.get("HERMES_SLO_REF_DEC0", 0) or 0), float(env.get("HERMES_SLO_REF_DEC_CTX", 0) or 0)
    return (a, b) if a > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--config")
    ap.add_argument("--min-out", type=int, default=300)
    a = ap.parse_args()
    conf = configured(a.config) if a.config else None
    rc = 0
    for d in a.dirs:
        f = pathlib.Path(d) / "requests.jsonl"
        if not f.is_file():
            print(f"{d}: no requests.jsonl")
            rc = 1
            continue
        r = fit([json.loads(line) for line in f.read_text().splitlines() if line.strip()], a.min_out)
        if r is None:
            print(f"{d}: fewer than 3 answers of >= {a.min_out} tokens (or one context length): no line")
            rc = 1
            continue
        s = (f"{pathlib.Path(d).name}: ref TPOT = {r['a']:.5f} + {r['b']:.5f} x Mtok s ({r['n']} answers, "
             f"{1000 * r['c_min']:.0f}K-{1000 * r['c_max']:.0f}K tokens, max residual {100 * r['max_rel_res']:.1f}%)")
        if conf:
            q = [(conf[0] + conf[1] * c) / (r["a"] + r["b"] * c) for c in (r["c_min"], r["c_max"])]
            s += f"; configured {conf[0]:.5f} + {conf[1]:.5f} x Mtok = {q[0]:.3f}x / {q[1]:.3f}x of it at the ends"
        elif a.config:
            s += "; config has no reference line (S12 off)"
        print(s)
    return rc


if __name__ == "__main__":
    sys.exit(main())

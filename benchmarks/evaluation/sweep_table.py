#!/usr/bin/env python3
"""Table of an offered-load sweep dir (scripts/runpod/pod_sweep.sh): per run offered load, achieved QPS, errors,
accuracy ratios, worst TTFT/TPOT ratio vs the warm and the cold BF16 single-run reference, verdicts, peak memory."""
import json
import sys
from pathlib import Path


def main(d):
    d = Path(d)
    print("| run | offered | achieved QPS | errors | mean acc ratio | min acc ratio | worst TTFT x (warm/cold) |"
          " worst TPOT x (warm/cold) | verdict warm | verdict cold | peak GiB |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted(p for p in d.iterdir() if p.is_dir() and (p / "summary.json").exists() and not p.name.startswith("ref-")):
        o = json.load(open(r / "summary.json"))["overall"]
        g = {k: json.load(open(r / f"gates_{k}.json")) for k in ("warm", "cold") if (r / f"gates_{k}.json").exists()}
        t = json.load(open(r / "trace.json")) if (r / "trace.json").exists() else {}
        cfg = t.get("config", {})
        off = cfg.get("rate") if cfg.get("arrival") == "poisson" else cfg.get("arrival", "?")
        f = lambda k, key: (g[k].get(key) or [None])[0] if k in g else None  # noqa: E731
        gw, gc = g.get("warm", {}), g.get("cold", {})
        print(f"| {r.name} | {off} | {o['req_throughput']} | {o['num_errors']} | {gw.get('mean_ratio')} | "
              f"{gw.get('min_ratio')} | {f('warm', 'worst_ttft_ratio')} / {f('cold', 'worst_ttft_ratio')} | "
              f"{f('warm', 'worst_tpot_ratio')} / {f('cold', 'worst_tpot_ratio')} | {gw.get('verdict')} | "
              f"{gc.get('verdict')} | {gw.get('peak_gpu_GiB')} |")


if __name__ == "__main__":
    main(sys.argv[1])

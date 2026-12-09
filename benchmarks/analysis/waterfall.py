"""Build waterfall of one pod session from its ledger (read-only): one row per W03 run with both gate verdicts.

usage: python benchmarks/analysis/waterfall.py results/a100pod/20261210 [--md out.md] [--base w03-v122-l1]
Columns follow docs/research/bubble_1210 (section 29 of the plan): makespan, saved time vs the base run, raw QPS,
valid QPS (same-pod reference; '-' when INVALID; a second column judges memory on our own peak when the sampler
attributes the excess to a foreign process), accuracy mean / worst, SLO violations and worst ratios under both
references, peak memory, recomputed prefill tokens. Failed and invalid runs stay in the table.
"""
import argparse
import csv
import json
import pathlib
import re


def gate_fields(detail):
    m = re.search(r"qps ([0-9.]+) mean ([0-9.]+) min ([0-9.]+) viol (\d+) ttft_x \[([0-9.]+).*?tpot_x \[([0-9.]+).*?peak ([0-9.]+)", detail)
    if not m:
        return None
    f = re.search(r"failed=(\S+)", detail)
    return dict(qps=float(m.group(1)), mean=float(m.group(2)), min=float(m.group(3)), viol=int(m.group(4)),
                ttft=float(m.group(5)), tpot=float(m.group(6)), peak=float(m.group(7)), failed=f.group(1) if f else "")


def recomputed(run):
    try:
        steps = list(csv.DictReader(open(run / "critical_path" / "steps.csv")))
        done = sum(int(s["pf_tok"]) for s in steps)
        need = 0
        for line in open(run / "server.log", errors="replace"):
            if "[hermes] req {" in line:
                q = json.loads(line.split("[hermes] req ", 1)[1])
                if q["prompt"] > 10:
                    need += q["prompt"] - q["hit_gpu"] - q["hit_host"]
        return done - need
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("session")
    ap.add_argument("--md")
    ap.add_argument("--base", default="w03-v122-l1")
    ap.add_argument("--prefix", default="w03-")
    a = ap.parse_args()
    d = pathlib.Path(a.session)
    runs, order = {}, []
    for line in open(d / "ledger.tsv"):
        f = line.rstrip("\n").split("\t")
        if len(f) < 7:
            continue
        if f[1] == "run" and f[2].startswith(a.prefix):
            if f[2] not in runs:
                order.append(f[2])
            runs.setdefault(f[2], {})["run"] = (f[3], f[5], f[6])
        elif f[1] == "gate" and f[2].startswith(a.prefix) and f[5] == "GATED":
            g = gate_fields(f[6])
            if g:
                g["verdict"] = f[4]
                runs.setdefault(f[2], {})[f[3]] = g
    base = runs.get(a.base, {}).get("w03cold") or runs.get(a.base, {}).get("w03cold-pcie")
    base_ms = 60 / base["qps"] if base else None
    out = ["| run | config | makespan s | saved vs base s | raw QPS | valid QPS (same-pod ref, strict gate) | "
           "valid QPS (same-pod ref, own memory) | verdict SXM4 ref / same-pod ref | "
           "mean acc | worst acc | SLO viol (SXM4 / same-pod) | worst TTFT x (SXM4 / same-pod) | worst TPOT x (same-pod) | "
           "peak GiB (device / own) | recomputed tok |",
           "|---|---|---:|---:|---:|---:|---:|---|---:|---:|---|---|---:|---|---:|"]
    for name in order:
        r = runs[name]
        cfg, status, detail = r.get("run", ("?", "?", ""))
        s, p = r.get("w03cold"), r.get("w03cold-pcie")
        g = p or s
        if not g:
            out.append(f"| {name} | {cfg.split('/')[-1]} | - | - | - | - | run {status}: {detail[:60]} | - | - | - | - | - | - | - |")
            continue
        ms = 60 / g["qps"]
        rec = recomputed(d / name)
        # memory judged on our own peak: the device number minus what the sampler attributes to a foreign process
        own, xf = g["peak"], False
        try:
            mem = json.loads((d / name / "gpu_mem.json").read_text())
            if mem.get("foreign_events") and mem.get("peak_device_used_excl_foreign_GiB"):
                own = mem["peak_device_used_excl_foreign_GiB"]
                xf = bool(p) and p["verdict"] != "VALID" and p.get("failed") == "memory" and own <= 24.0
        except Exception:  # noqa: BLE001
            pass
        strict = ("%.4f" % p["qps"]) if p and p["verdict"] == "VALID" else "-"
        ownq = ("%.4f" % p["qps"]) if p and (p["verdict"] == "VALID" or xf) else "-"
        pv = (p["verdict"] + (" (memory: foreign blip)" if xf else "")) if p else "-"
        out.append(
            f"| {name} | {cfg.split('/')[-1].replace('.yaml', '')} | {ms:.1f} | {(base_ms - ms):+.1f} | {g['qps']:.4f} | "
            f"{strict} | {ownq} | "
            f"{s['verdict'] if s else '-'} / {pv} | {g['mean']:.4f} | {g['min']:.4f} | "
            f"{s['viol'] if s else '-'} / {p['viol'] if p else '-'} | {s['ttft'] if s else '-'} / {p['ttft'] if p else '-'} | "
            f"{p['tpot'] if p else '-'} | {g['peak']:.3f} / {own:.3f} | {rec if rec is not None else '-'} |")
    txt = "\n".join(out)
    print(txt)
    if a.md:
        pathlib.Path(a.md).write_text(txt + "\n")


if __name__ == "__main__":
    main()

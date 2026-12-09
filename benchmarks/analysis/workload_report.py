"""Workload characterization of one run (read-only): request-level distributions and prefix families.

Inputs: <run>/critical_path/requests.csv (client view: id, kind, book, inp, out, max_tokens, arrive, first, done) and
engine_requests.csv (engine view: prompt, out, hit_gpu, hit_host, computed, preempt, queue_s, prefill_s, decode_s).
Families are the workload's book ids, used here for OFFLINE analysis only; the runtime never sees them (it groups by
block hashes of the real prompt tokens, prefix_defer.find_inflight_owner).

usage: python benchmarks/analysis/workload_report.py <run dir> [--md out.md]
"""
import argparse
import csv
import pathlib
import statistics as st


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--md")
    a = ap.parse_args()
    d = pathlib.Path(a.run) / "critical_path"
    R = list(csv.DictReader(open(d / "requests.csv")))
    E = [e for e in csv.DictReader(open(d / "engine_requests.csv")) if int(e["prompt"]) > 1000]
    for r in R:
        for k in ("inp", "out", "max_tokens"):
            r[k] = int(r[k])
        for k in ("arrive", "first", "done"):
            r[k] = float(r[k])
    out = [f"# Workload characterization - {a.run}", ""]
    out += ["## Request level", "",
            "| group | n | input tok min / p50 / max | max_tokens | generated min / p50 / max | generated / max_tokens | TTFT s p50 / max | e2e s p50 / max |",
            "|---|---:|---|---:|---|---:|---|---|"]
    for name, sel in (("all", lambda r: True), ("long output (max_tokens >= 512)", lambda r: r["max_tokens"] >= 512),
                      ("short output", lambda r: r["max_tokens"] < 512)):
        g = [r for r in R if sel(r)]
        if not g:
            continue
        out.append(f"| {name} | {len(g)} | {min(r['inp'] for r in g)} / {q([r['inp'] for r in g], .5)} / {max(r['inp'] for r in g)} | "
                   f"{'/'.join(str(x) for x in sorted({r['max_tokens'] for r in g}))} | "
                   f"{min(r['out'] for r in g)} / {q([r['out'] for r in g], .5)} / {max(r['out'] for r in g)} | "
                   f"{sum(r['out'] for r in g) / sum(r['max_tokens'] for r in g):.2f} | "
                   f"{q([r['first'] - r['arrive'] for r in g], .5):.1f} / {max(r['first'] - r['arrive'] for r in g):.1f} | "
                   f"{q([r['done'] - r['arrive'] for r in g], .5):.1f} / {max(r['done'] - r['arrive'] for r in g):.1f} |")
    tot_in, tot_out = sum(r["inp"] for r in R), sum(r["out"] for r in R)
    comp = sum(int(e["computed"]) for e in E)
    hit = sum(int(e["hit_gpu"]) + int(e["hit_host"]) for e in E)
    out += ["", f"Input tokens {tot_in}, generated {tot_out} (prefill : decode = {tot_in / max(1, tot_out):.0f} : 1 by "
            f"tokens); engine: prefix hit {hit} tokens ({hit / max(1, tot_in):.1%} of the input, host tier "
            f"{sum(int(e['hit_host']) for e in E)}), computed in prefill {comp}, preempted requests "
            f"{sum(1 for e in E if int(e['preempt']))}.", ""]
    out += ["## Prefix families (offline grouping by book id)", "",
            "| family | requests | shared prefix tok (min prompt) | leader first token s | members first token s (min - max) | "
            "worst member wait after leader s | long-output generated | long-output done s |", "|---|---:|---:|---:|---|---:|---:|---:|"]
    fam = {}
    for r in R:
        fam.setdefault(r["book"], []).append(r)
    for b, g in sorted(fam.items(), key=lambda kv: min(r["first"] for r in kv[1])):
        lead = max(g, key=lambda r: r["max_tokens"])
        sib = [r for r in g if r is not lead]
        out.append(f"| {b} | {len(g)} | {min(r['inp'] for r in g)} | {lead['first']:.1f} | "
                   f"{min(r['first'] for r in sib):.1f} - {max(r['first'] for r in sib):.1f} | "
                   f"{max(r['first'] for r in sib) - lead['first']:.1f} | {lead['out']} | {lead['done']:.1f} |")
    txt = "\n".join(out)
    print(txt)
    if a.md:
        pathlib.Path(a.md).write_text(txt + "\n")


if __name__ == "__main__":
    main()

"""Bubble ranking of one W03 run from its HERMES_STEP_TRACE=2 server log + critical_path output (read-only).

Maps the exclusive step classes of benchmarks/analysis/critical_path.py to the bubble taxonomy of
docs/research/bubble_1210 (B01 arrival .. B12 serving) and adds what the step trace alone can measure:
  B11 redundant work  = recomputed prefill tokens (preempt_forensics) x this run's own prefill seconds/token
  B04/B05/B12 (bound) = decode-only steps x (step fixed cost - weight-read floor) from decode_step_model.json
Kernel-level bubbles (B07 intra-kernel, B08 CTA tail, B09 complementarity) need Nsight Compute: NOT MEASURED here.
Every second is wall time of the single GPU engine, i.e. critical-path time of the burst (one serial resource);
classes are exclusive, so the rows can be added. `removable` is a MODEL estimate, labelled as such.

usage: python benchmarks/analysis/bubble_report.py <run dir> [--md out.md]
"""
import argparse
import csv
import json
import pathlib
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--md")
    a = ap.parse_args()
    d = pathlib.Path(a.run)
    cp = d / "critical_path"
    steps = list(csv.DictReader(open(cp / "steps.csv")))
    cls = {}
    for s in steps:
        c = cls.setdefault(s["cls"], {"n": 0, "wall": 0.0, "pf": 0, "dec": 0})
        c["n"] += 1
        c["wall"] += float(s["dt"])
        c["pf"] += int(s["pf_tok"])
        c["dec"] += int(s["dec_tok"])
    span = sum(c["wall"] for c in cls.values())
    pf_tok = sum(c["pf"] for c in cls.values())
    pf_wall = sum(c["wall"] for k, c in cls.items() if k in ("mixed", "prefill-only"))
    s_per_tok = pf_wall / max(1, pf_tok)
    pj = d / "preempt.json"
    if not pj.exists():
        subprocess.run([sys.executable, str(pathlib.Path(__file__).with_name("preempt_forensics.py")), str(d),
                        "--json", str(pj)], stdout=subprocess.DEVNULL, check=False)
    pre = json.loads(pj.read_text()) if pj.exists() else {"events": [], "victims": []}
    # tokens actually recomputed: a victim's blocks at the preemption (a lone victim frees the whole pool: use the
    # prefill-side count, pool - free - outstanding is not in the trace, so take min(freed, prompt blocks))
    lost = 0
    for e in pre["events"]:
        lost += min(e["tokens_lost_est"], max((v["prompt"] for v in pre["victims"]), default=e["tokens_lost_est"]))
    dm = {}
    try:
        dm = json.loads((cp / "decode_step_model.json").read_text())
    except Exception:  # noqa: BLE001
        pass

    def w(*names):
        return sum(cls.get(n, {"wall": 0.0})["wall"] for n in cls if any(n.startswith(x) for x in names))

    def n(*names):
        return sum(cls.get(k, {"n": 0})["n"] for k in cls if any(k.startswith(x) for x in names))
    dec_only_n = n("decode-only")
    over_ms = dm.get("fixed_minus_floor_ms")
    rows = [
        ("B01", "Arrival", 0, 0.0, "burst: every request is queued at t0", "0 (not a server cost)"),
        ("B03", "Capacity (GPU busy: 1-3 summaries decode, admitted prefill waits for KV blocks)",
         n("decode-only, blocked, kv-paced", "decode-only, blocked, kv-admission"),
         w("decode-only, blocked, kv-paced", "decode-only, blocked, kv-admission"),
         "a decoding summary pins its whole book; pool = 330 pages", "MODEL: x(1 - n0/n) with n concurrent summaries"),
        ("B11", "Redundant work (prefill recomputed after preemption)", len(pre["events"]), lost * s_per_tok,
         f"{lost} tokens recomputed x {s_per_tok * 1e3:.3f} ms/token (this run)", "all (I-18)"),
        ("B10", "End-of-workload tail (last summary decodes alone)", n("decode-only, nothing waiting"),
         w("decode-only, nothing waiting"), "last book's summary: out tokens x decode step", "little (needs n>1 at the end)"),
        ("B02", "Scheduling (runnable siblings held / policy while decode-only)",
         n("decode-only, blocked, held", "decode-only, blocked, policy"),
         w("decode-only, blocked, held", "decode-only, blocked, policy"), "S3 hold behind an in-flight prefix, S6 budget",
         "part (family-aware admission)"),
        ("B04/05/12", "Launch + sync + serving inside decode-only steps (upper bound)", dec_only_n,
         (dec_only_n * over_ms / 1e3) if over_ms else float("nan"),
         f"{over_ms} ms/step above the weight-read floor" if over_ms else "decode_step_model.json missing",
         "overlaps B03/B10/B02 rows (not additive)"),
        ("idle", "GPU idle with work queued", n("empty/idle"), w("empty/idle"), "empty engine steps", "all"),
    ]
    out = [f"# Bubble ranking - {d}", "",
           f"Engine span {span:.1f} s; prefill-carrying steps {pf_wall:.1f} s for {pf_tok} tokens "
           f"({pf_tok / max(pf_wall, 1e-9):.0f} tok/s); decode-only steps {dec_only_n} "
           f"({w('decode-only'):.1f} s).", "",
           "| Bubble ID | Bubble Type | Count | Total Time s | Critical Path Cost s | Root Cause | Removable Time |",
           "|---|---|---:|---:|---:|---|---|"]
    for bid, typ, cnt, t, cause, rem in sorted(rows, key=lambda r: -(r[3] if r[3] == r[3] else 0)):
        out.append(f"| {bid} | {typ} | {cnt} | {t:.1f} | {t:.1f} | {cause} | {rem} |")
    out += ["", "Useful work for reference: prefill-carrying steps minus recomputation = "
            f"{pf_wall - lost * s_per_tok:.1f} s; B07-B09 (kernel-level) NOT MEASURED in this run."]
    txt = "\n".join(out)
    print(txt)
    if a.md:
        pathlib.Path(a.md).write_text(txt + "\n")


if __name__ == "__main__":
    main()

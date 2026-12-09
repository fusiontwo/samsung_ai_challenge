#!/usr/bin/env python3
"""Root-cause check for the KV-blocked decode-only phases (critical_path.py output): for every blocked phase of
>= 1 s, the request completion (client clock) closest to the phase end. The client and engine clocks differ by a
run-specific constant (anchor = first prefill step), estimated as the median end->completion offset; a phase counts as
"released by" a request when its end is within 0.25 s of that request's completion after the offset correction.
Usage: blocked_phases.py CRITICAL_PATH_DIR [...] -> blocked_phases.json in each dir"""
import csv
import json
import statistics
import sys
from pathlib import Path


def analyse(d: Path) -> dict:
    rows = list(csv.DictReader(open(d / "steps.csv")))
    req = list(csv.DictReader(open(d / "requests.csv")))
    done = [(float(q["done"]), q["id"], q["kind"], int(q["inp"])) for q in req if q["done"] not in ("", "None")]
    ph, cur = [], None
    for r in rows:
        if r["cls"].startswith("decode-only, blocked"):
            if cur is None:
                cur = {"t0": float(r["t0"]), "t1": float(r["t1"]), "cls": r["cls"].split(", ")[-1], "steps": 0}
            cur["t1"] = float(r["t1"])
            cur["steps"] += 1
        elif cur is not None:
            ph.append(cur)
            cur = None
    big = [p for p in ph if p["t1"] - p["t0"] >= 1.0]
    near = [min(done, key=lambda x: abs(x[0] - p["t1"])) for p in big]
    off = statistics.median([n[0] - p["t1"] for p, n in zip(big, near)]) if big else 0.0
    out = []
    for p in big:
        n = min(done, key=lambda x: abs(x[0] - off - p["t1"]))
        out.append(dict(p, dur=round(p["t1"] - p["t0"], 2), released_by=n[1], kind=n[2], book_tokens=n[3],
                        delta=round(n[0] - off - p["t1"], 3), matched=abs(n[0] - off - p["t1"]) <= 0.25))
    summ = {"phases": len(ph), "blocked_s": round(sum(p["t1"] - p["t0"] for p in ph), 2), "phases_ge_1s": len(big),
            "ge_1s_s": round(sum(p["t1"] - p["t0"] for p in big), 2), "clock_offset_s": round(off, 3),
            "released_by_summary_s": round(sum(o["dur"] for o in out if o["matched"] and o["kind"] == "en_sum"), 2),
            "released_by_short_s": round(sum(o["dur"] for o in out if o["matched"] and o["kind"] != "en_sum"), 2),
            "unmatched_s": round(sum(o["dur"] for o in out if not o["matched"]), 2), "detail": out}
    json.dump(summ, open(d / "blocked_phases.json", "w"), indent=1)
    return summ


if __name__ == "__main__":
    for a in sys.argv[1:]:
        s = analyse(Path(a))
        print(f"{a}: blocked {s['blocked_s']} s in {s['phases']} phases; >=1 s: {s['phases_ge_1s']} phases {s['ge_1s_s']} s"
              f" -> released by a summary (en_sum) completion {s['released_by_summary_s']} s, by a short request"
              f" {s['released_by_short_s']} s, unmatched {s['unmatched_s']} s (clock offset {s['clock_offset_s']} s)")

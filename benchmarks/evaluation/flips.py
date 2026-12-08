#!/usr/bin/env python3
"""Answer flips vs a reference run (same workload): per request, identical output / different output, with the
accuracy ratio; flags the requests whose ratio < 0.6 (the per-request rule). Usage: flips.py REF RUN [RUN ...]"""
import json
import sys


def load(d):
    return {json.loads(line)["id"]: json.loads(line) for line in open(f"{d}/requests.jsonl")}


def main(ref, runs, common=False):
    R0 = load(ref)
    for d in runs:
        try:
            C = load(d)
        except FileNotFoundError:
            print(d, "missing"); continue
        R = {i: r for i, r in R0.items() if i in C} if common else R0
        same = diff = 0
        bad = []
        for i, r in R.items():
            c = C.get(i)
            if c is None or c.get("error"):
                bad.append((i, "error")); continue
            if (c.get("output") or "") == (r.get("output") or ""):
                same += 1
            else:
                diff += 1
                ratio = (c["score"] or 0) / r["score"] if r["score"] else 1.0
                if ratio < 0.6:
                    bad.append((i, round(ratio, 3)))
        print(f"{d}: identical {same}, different {diff}, per-request < 0.6: {bad}")


if __name__ == "__main__" and "--common" in sys.argv:
    args = [x for x in sys.argv[1:] if x != "--common"]
    main(args[0], args[1:], common=True)
    sys.exit()
if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])

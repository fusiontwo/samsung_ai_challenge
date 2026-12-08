#!/usr/bin/env python3
"""A/B of runs of the SAME workload (official client or loadgen output dirs): duration, accuracy per task kind,
outputs identical to the reference, per-request accuracy ratio (mean of scores / min per request), and the TTFT of
each book's first request (in closed-loop concurrency-1 runs that is the cold prefill time of the book).

  benchmarks/evaluation/ab_compare.py REF_DIR CAND_DIR [CAND_DIR ...] [--json OUT]
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path


def load(d: Path) -> dict:
    reqs = {}
    for line in (d / "requests.jsonl").read_text().splitlines():
        r = json.loads(line)
        reqs[r["id"]] = r
    summ = json.loads((d / "summary.json").read_text())["overall"]
    return {"reqs": reqs, "summary": summ}


def compare(ref: dict, cand: dict) -> dict:
    out = {"duration_s": cand["summary"]["duration_s"], "accuracy": cand["summary"]["accuracy"],
           "errors": cand["summary"]["num_errors"], "ref_duration_s": ref["summary"]["duration_s"],
           "ref_accuracy": ref["summary"]["accuracy"]}
    kinds = collections.defaultdict(lambda: {"n": 0, "same": 0, "score": 0.0, "ref_score": 0.0})
    ratios = []
    first_seen, ttft = set(), []
    for rid, r in sorted(cand["reqs"].items(), key=lambda x: x[1].get("seq", 0)):
        q = ref["reqs"].get(rid)
        if q is None:
            continue
        k = kinds[r["kind"]]
        k["n"] += 1
        k["same"] += int(r.get("output") == q.get("output"))
        k["score"] += r.get("score") or 0.0
        k["ref_score"] += q.get("score") or 0.0
        rs, cs = q.get("score") or 0.0, r.get("score") or 0.0
        ratios.append((1.0 if rs == 0 else cs / rs, rid))
        book = r.get("ref")
        if book not in first_seen:
            first_seen.add(book)
            if r.get("ttft_s") is not None and q.get("ttft_s") is not None:
                ttft.append((book, r["input_tokens"], q["ttft_s"], r["ttft_s"]))
    tot = sum(k["score"] for k in kinds.values())
    rtot = sum(k["ref_score"] for k in kinds.values())
    out["mean_ratio"] = tot / rtot if rtot else 1.0
    out["min_ratio"], out["min_ratio_id"] = min(ratios) if ratios else (None, None)
    out["kinds"] = {n: {"n": k["n"], "identical": k["same"], "acc": k["score"] / k["n"],
                        "ref_acc": k["ref_score"] / k["n"]} for n, k in kinds.items()}
    out["first_ttft"] = [{"book": b, "tokens": n, "ref_s": a, "cand_s": c} for b, n, a, c in ttft]
    if ttft:
        out["first_ttft_sum_ratio"] = sum(c for *_, c in ttft) / sum(a for _, _, a, _ in ttft)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("cands", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    ref = load(Path(a.ref))
    res = {}
    for c in a.cands:
        r = res[c] = compare(ref, load(Path(c)))
        kinds = ", ".join(f"{n} {v['identical']}/{v['n']} same, acc {v['acc']:.4f} (ref {v['ref_acc']:.4f})"
                          for n, v in sorted(r["kinds"].items()))
        print(f"{Path(c).name}: errors {r['errors']}, duration {r['duration_s']:.0f}s (ref {r['ref_duration_s']:.0f}s), "
              f"acc {r['accuracy']:.4f} (ref {r['ref_accuracy']:.4f}), mean ratio {r['mean_ratio']:.4f}, "
              f"min ratio {r['min_ratio']:.3f} ({r['min_ratio_id']}), first-request TTFT sum x"
              f"{r.get('first_ttft_sum_ratio', float('nan')):.3f}\n    {kinds}")
    if a.json:
        Path(a.json).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

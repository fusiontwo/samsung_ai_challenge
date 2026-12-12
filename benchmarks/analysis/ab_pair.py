#!/usr/bin/env python3
"""Same-pod A/B of two stress runs of the same workload (e.g. golden vs candidate on T8).

Usage: ab_pair.py A_DIR B_DIR [--ref REF_DIR] [--json OUT]

Per request: output tokens, client TTFT, official TPOT = (e2e - ttft) / (n - 1), completion time (done_s, relative to
the first send), and, with --ref, the TTFT / TPOT ratios against the same-pod single-run reference.
Totals: makespan, QPS, generated tokens, engine steps, decode row-forwards, committed tokens per row-forward,
n-gram drafts / accepted, summed engine decode time. Only files the runs already wrote are read (requests.jsonl,
summary.json, metrics.prom); nothing is recomputed from traces.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def load_reqs(d: Path) -> dict:
    out = {}
    for line in (d / "requests.jsonl").read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["id"]] = r
    return out


def metrics(d: Path) -> dict:
    m = {}
    p = d / "metrics.prom"
    if not p.exists():
        return m
    for line in p.read_text().splitlines():
        if line.startswith("#"):
            continue
        mm = re.match(r"^(vllm:[a-z_]+)(\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
        if not mm:
            continue
        name, labels, val = mm.group(1), mm.group(2) or "", float(mm.group(3))
        if name.endswith("_created"):
            continue
        key = name + ("" if "finished_reason" not in labels else labels[labels.find("finished_reason"):].split(",")[0])
        m[key] = m.get(key, 0.0) + val
    return m


def tpot(r: dict) -> float | None:
    n = r.get("output_tokens") or 0
    if n < 2 or r.get("error"):
        return None
    return (r["e2e_s"] - r["ttft_s"]) / (n - 1)


def totals(d: Path, reqs: dict) -> dict:
    s = json.loads((d / "summary.json").read_text())["overall"]
    m = metrics(d)
    gen = m.get("vllm:generation_tokens_total", 0.0)
    rowf = m.get("vllm:inter_token_latency_seconds_count", 0.0)
    t0 = min(r.get("sent_s", 0.0) for r in reqs.values())
    nreq = len(reqs)
    return {
        "makespan_s": s["duration_s"], "qps": s["req_throughput"], "errors": s["num_errors"], "accuracy": s.get("accuracy"),
        "client_output_tokens": sum(r.get("output_tokens") or 0 for r in reqs.values()),
        "engine_generated_tokens": gen, "engine_steps": m.get("vllm:iteration_tokens_total_count"),
        "decode_row_forwards": rowf,
        "committed_per_row_forward": (gen - nreq) / rowf if rowf else None,
        "drafts": m.get("vllm:spec_decode_num_drafts_total"), "accepted": m.get("vllm:spec_decode_num_accepted_tokens_total"),
        "acceptance": (m.get("vllm:spec_decode_num_accepted_tokens_total", 0) / m["vllm:spec_decode_num_drafts_total"])
        if m.get("vllm:spec_decode_num_drafts_total") else None,
        "engine_decode_time_sum_s": m.get("vllm:request_decode_time_seconds_sum"),
        "engine_prefill_time_sum_s": m.get("vllm:request_prefill_time_seconds_sum"),
        "last_done_s": (max(r["done_s"] for r in reqs.values()) - t0) if all("done_s" in r for r in reqs.values()) else None,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--ref")
    ap.add_argument("--json")
    a = ap.parse_args()
    A, B = Path(a.a), Path(a.b)
    ra, rb = load_reqs(A), load_reqs(B)
    ref = load_reqs(Path(a.ref)) if a.ref else {}
    ta, tb = totals(A, ra), totals(B, rb)
    t0a = min(r.get("sent_s", 0.0) for r in ra.values())
    t0b = min(r.get("sent_s", 0.0) for r in rb.values())
    rows = []
    for rid in sorted(set(ra) & set(rb), key=lambda k: ra[k].get("seq", 0)):
        x, y = ra[rid], rb[rid]
        row = {"id": rid, "kind": x.get("kind", ""), "in": x["input_tokens"], "out_a": x["output_tokens"], "out_b": y["output_tokens"],
               "same_text": x.get("output") == y.get("output"),
               "ttft_a": x["ttft_s"], "ttft_b": y["ttft_s"], "tpot_a": tpot(x), "tpot_b": tpot(y),
               "done_a": x["done_s"] - t0a if "done_s" in x else None, "done_b": y["done_s"] - t0b if "done_s" in y else None, "score_a": x.get("score"), "score_b": y.get("score")}
        if rid in ref:
            rr = ref[rid]
            rt = tpot(rr)
            row["ttft_ratio_a"] = x["ttft_s"] / rr["ttft_s"]
            row["ttft_ratio_b"] = y["ttft_s"] / rr["ttft_s"]
            if rt:
                row["tpot_ratio_a"] = (row["tpot_a"] or 0) / rt
                row["tpot_ratio_b"] = (row["tpot_b"] or 0) / rt
        rows.append(row)
    print(f"A = {A}\nB = {B}" + (f"\nref = {a.ref}" if a.ref else ""))
    print(f"{'metric':28s} {'A':>12s} {'B':>12s} {'B/A-1':>8s}")
    for k in ta:
        va, vb = ta[k], tb[k]
        rel = f"{(vb / va - 1) * 100:+.1f}%" if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and va else ""
        fa = f"{va:.4f}" if isinstance(va, float) else str(va)
        fb = f"{vb:.4f}" if isinstance(vb, float) else str(vb)
        print(f"{k:28s} {fa:>12s} {fb:>12s} {rel:>8s}")
    hdr = "id kind in out_a out_b same ttft_a ttft_b tpot_a(ms) tpot_b(ms) done_a done_b" + (" ttftx_a ttftx_b tpotx_a tpotx_b" if ref else "")
    print("\n" + hdr)
    for r in rows:
        f = lambda v, s=1.0, p=2: "-" if v is None else f"{v * s:.{p}f}"  # noqa: E731
        line = (f"{r['id']} {r['kind']} {r['in']} {r['out_a']} {r['out_b']} {'=' if r['same_text'] else 'DIFF'} "
                f"{f(r['ttft_a'])} {f(r['ttft_b'])} {f(r['tpot_a'], 1e3)} {f(r['tpot_b'], 1e3)} {f(r['done_a'], p=1)} {f(r['done_b'], p=1)}")
        if ref:
            line += f" {f(r.get('ttft_ratio_a'))} {f(r.get('ttft_ratio_b'))} {f(r.get('tpot_ratio_a'))} {f(r.get('tpot_ratio_b'))}"
        print(line)
    if a.json:
        Path(a.json).write_text(json.dumps({"a": str(A), "b": str(B), "ref": a.ref, "totals_a": ta, "totals_b": tb, "requests": rows}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

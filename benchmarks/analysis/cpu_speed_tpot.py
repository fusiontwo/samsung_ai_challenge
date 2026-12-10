"""Official TPOT ratio of short answers against the CPU speed of the server host (MODEL on measured runs, read-only).

Mechanism (docs/forensics, EXP-080): the API process decodes the whole prompt when the first token of a request arrives
(tokenizers DecodeStream); tokens generated meanwhile leave together with the first one. So, for prompt length P,
    client span = max(eps, gen - S),   S = c * s1 * P,   TPOT = span / (n - 1)
with gen = time from first to last token in the engine and c = CPU time per token relative to the measured host (c > 1 =
slower CPU). gen is recovered from the measured span (gen = span + s1 P; for a fully merged answer the span carries no
information and gen is the decode-step line). The same c applies to the reference and to the candidate. Not a
measurement of another host: it shows how far a verdict depends on a property of the evaluator that is not published.

usage: cpu_speed_tpot.py --ref <run dir> [--s1 0.28] [--eps 1.5] <candidate run dir> ..."""
import argparse
import json
from pathlib import Path


def load(d):
    return {r["id"]: r for r in map(json.loads, (Path(d) / "requests.jsonl").open()) if not r.get("error")}


def gen_ms(r, s1, eps, line):
    span = 1000.0 * (r["e2e_s"] - r["ttft_s"])
    n, p = r["output_tokens"], r["input_tokens"] / 1000.0
    if span <= 2 * eps:                                     # merged: only a lower bound is known
        return min((n - 1) * (line[0] + line[1] * p / 100.0), s1 * p + span)
    return span + s1 * p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--s1", type=float, default=0.28, help="ms per 1,000 prompt tokens on the measured host")
    ap.add_argument("--eps", type=float, default=1.5, help="span of a fully merged answer, ms")
    ap.add_argument("--speed", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4])
    a = ap.parse_args()
    ref = load(a.ref)
    g0 = {i: gen_ms(r, a.s1, a.eps, (11.92, 1.953)) for i, r in ref.items() if r["output_tokens"] > 1}
    print("requests over 10x TPOT (worst ratio) by CPU time per token relative to the measured host\n")
    print("| run | " + " | ".join(f"c={c:g}" for c in a.speed) + " |\n|---|" + "---:|" * len(a.speed))
    for d in a.runs:
        cand, cells = load(d), []
        for c in a.speed:
            over, worst, n = 0, 0.0, 0
            for i, r in cand.items():
                if i not in g0 or r["output_tokens"] < 2:
                    continue
                n += 1
                s = c * a.s1 * r["input_tokens"] / 1000.0
                t = max(a.eps, gen_ms(r, a.s1, a.eps, (12.95, 1.665)) - s) / (r["output_tokens"] - 1)
                t0 = max(a.eps, g0[i] - s) / (ref[i]["output_tokens"] - 1)
                over += t / t0 > 10
                worst = max(worst, t / t0)
            cells.append(f"{over}/{n} ({worst:.1f})")
        print(f"| {Path(d).name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Missed-acceptance audit and candidate-ranking replay for same-request prompt lookup (k = 1), on recorded outputs.

Usage: lookup_oracle.py RUN_DIR [RUN_DIR ...] --out OUT.json [--nmax 6] [--nmin 1]

Offline only. The recorded output is used to SCORE proposals; every policy proposes from the committed prefix
(prompt + output[:pos]) of the same request, as the engine would. Per decode position (k = 1, one draft token):
  A  the rc10 proposal (longest n in [nmin, nmax], rightmost occurrence) is the next token
  B  rc10 is wrong, but some occurrence of the longest matched suffix continues with the next token (oracle_longest),
     or some shorter suffix does (oracle_any)
  C  no occurrence of any suffix n >= nmin continues with the next token (no ranking can fix it)
Policies (one candidate each):
  rc10       longest n, rightmost occurrence (vLLM 0.34 GPU n-gram scan: max over packed (n, pos))
  freq       longest n, most frequent continuation (ties -> most recent)
  outfirst   longest match inside the generated output if n >= 2 there, else rc10
  backoff    freq at the longest n when its top continuation holds >= 50 % of that n's occurrences, else the most
             frequent continuation summed over n = longest..nmin weighted by n
  online     per request: the rule (rc10 / freq / outfirst) with the most accepted drafts so far (ties -> rc10)
Forwards with k = 1: one per position; committed = 1 + accepted. Summaries and short answers are reported apart.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks/stress"))
sys.path.insert(0, str(ROOT / "third_party/official_challenge/2627/client"))


class Index:
    """n-gram (n = 1..nmax) -> list of continuation positions, built incrementally over the committed stream."""

    def __init__(self, nmax: int):
        self.nmax = nmax
        self.s: list[int] = []
        self.t: list[dict] = [dict() for _ in range(nmax + 1)]

    def push(self, tok: int) -> None:
        # register the n-grams that END at the current last token, continuing with `tok`
        s = self.s
        L = len(s)
        for n in range(1, self.nmax + 1):
            if L < n:
                break
            key = tuple(s[L - n:L])
            self.t[n].setdefault(key, []).append(L)      # position of the continuation token
        s.append(tok)

    def matches(self, n: int):
        s = self.s
        if len(s) < n:
            return None
        return self.t[n].get(tuple(s[len(s) - n:]))


def propose_all(ix: Index, nmin: int, out_start: int):
    s = ix.s
    longest = None
    for n in range(ix.nmax, nmin - 1, -1):
        m = ix.matches(n)
        if m:
            longest = (n, m)
            break
    if longest is None:
        last = s[-1]
        return {"rc10": last, "freq": last, "outfirst": last, "backoff": last}, None, set(), set()
    n, m = longest
    cont = [s[p] for p in m]
    rc10 = cont[-1]
    c = Counter(cont)
    top = max(c.values())
    freq = next(t for t in reversed(cont) if c[t] == top)
    outfirst = rc10
    for n2 in range(ix.nmax, 1, -1):
        m2 = ix.matches(n2)
        if m2:
            inside = [p for p in m2 if p >= out_start]
            if inside:
                outfirst = s[inside[-1]]
                break
    if top / len(cont) >= 0.5:
        back = freq
    else:
        w = Counter()
        for n3 in range(n, nmin - 1, -1):
            m3 = ix.matches(n3)
            if m3:
                cc = Counter(s[p] for p in m3)
                tot = sum(cc.values())
                for tkn, v in cc.items():
                    w[tkn] += n3 * v / tot
        back = max(w.items(), key=lambda kv: kv[1])[0]
    longest_set = set(cont)
    any_set = set()
    for n4 in range(nmin, ix.nmax + 1):
        m4 = ix.matches(n4)
        if m4:
            any_set.update(s[p] for p in m4)
    return {"rc10": rc10, "freq": freq, "outfirst": outfirst, "backoff": back}, n, longest_set, any_set


def chain(ix: Index, nmin: int, kmax_rule):
    """Multi-token draft from the longest match: most frequent continuation (ties -> most recent) and the tokens that
    follow that occurrence; k from the match length and the share of the chosen continuation (kmax_rule)."""
    s = ix.s
    for n in range(ix.nmax, nmin - 1, -1):
        m = ix.matches(n)
        if m:
            cont = [s[p] for p in m]
            c = Counter(cont)
            top = max(c.values())
            pick = next(p for p in reversed(m) if c[s[p]] == top)
            k = kmax_rule(n, top / len(cont), len(cont))
            return s[pick:pick + k], n
    return [s[-1]], 0


def k_conf(n, share, cnt):
    if n >= 4 and share >= 0.9:
        return 4
    if n >= 3 and share >= 0.75:
        return 2
    return 1


def k_conf8(n, share, cnt):
    if n >= 5 and share >= 0.95:
        return 8
    return k_conf(n, share, cnt)


def replay(prompt: list[int], output: list[int], nmin: int, nmax: int) -> dict:
    """Per policy, forwards are counted at its own proposal points: an accepted k = 1 draft also yields the bonus
    token, so the next proposal is two positions later. Rules are scored at every committed position (online
    information: the true token is known once committed)."""
    ix = Index(nmax)
    for t in prompt:
        ix.push(t)
    out_start = len(prompt)
    pol = ["rc10", "freq", "outfirst", "backoff", "online"]
    acc = Counter()
    fwd = Counter()
    nextp = {p: 1 for p in pol}
    cls = Counter()
    online_score = Counter()
    kpol = {"conf_k4": k_conf, "conf_k8": k_conf8}
    for kp in kpol:
        nextp[kp] = 1
    rows_verified = Counter()
    if output:
        ix.push(output[0])
    for pos in range(1, len(output)):
        nxt = output[pos]
        for kp, rule in kpol.items():
            if nextp[kp] == pos:
                draft, _ = chain(ix, nmin, rule)
                a = 0
                while a < len(draft) and pos + a < len(output) and draft[a] == output[pos + a]:
                    a += 1
                fwd[kp] += 1
                acc[kp] += a
                rows_verified[kp] += 1 + len(draft)
                nextp[kp] = pos + a + 1
        props, n, lset, aset = propose_all(ix, nmin, out_start)
        best_rule = max(("rc10", "freq", "outfirst"), key=lambda r: (online_score[r], r == "rc10"))
        props["online"] = props[best_rule]
        for p in pol:
            if nextp[p] == pos:
                fwd[p] += 1
                ok = props[p] == nxt and pos + 1 < len(output) + 1
                acc[p] += ok
                nextp[p] = pos + 2 if ok else pos + 1
        for r in ("rc10", "freq", "outfirst"):
            if props[r] == nxt:
                online_score[r] += 1
        if props["rc10"] == nxt:
            cls["A"] += 1
        elif nxt in lset:
            cls["B_longest"] += 1
        elif nxt in aset:
            cls["B_shorter"] += 1
        else:
            cls["C"] += 1
        ix.push(nxt)
    return {"positions": max(0, len(output) - 1), "forwards": dict(fwd), "accepted": dict(acc), "class": dict(cls),
            "query_rows": dict(rows_verified)}


def load_run(run: Path, tok):
    import bench
    import loadgen
    trace = run / "trace.json"
    if trace.exists():
        saved = json.loads(trace.read_text())
        _, tasks = loadgen.build(tok, argparse.Namespace(**saved["config"]))
        hashes = {r["id"]: r["prompt_sha256"] for r in saved["requests"]}
        for r in tasks:
            if hashlib.sha256(r["prompt"].encode()).hexdigest() != hashes[r["id"]]:
                raise ValueError("reconstructed prompt hash differs")
    else:
        tasks = bench.build_requests(tok, json.loads((run / "tasks.json").read_text())["seed"])
    return {r["id"]: r for r in tasks}


def main() -> int:
    from transformers import AutoTokenizer
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=Path.home() / "models/Qwen3.5-9B")
    ap.add_argument("--nmin", type=int, default=1)
    ap.add_argument("--nmax", type=int, default=6)
    a = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(a.model, local_files_only=True)
    result = {"nmin": a.nmin, "nmax": a.nmax, "runs": {}}
    for run in a.runs:
        tasks = load_run(run, tok)
        agg = {"summary": defaultdict(Counter), "short": defaultdict(Counter)}
        rows = []
        for line in (run / "requests.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("error"):
                continue
            task = tasks[r["id"]]
            p = tok.encode(task["prompt"], add_special_tokens=False)
            o = tok.encode(r["output"], add_special_tokens=False)
            res = replay(p, o, a.nmin, a.nmax)
            grp = "summary" if task["max_tokens"] > 128 else "short"
            agg[grp]["positions"]["n"] += res["positions"]
            agg[grp]["accepted"].update(res["accepted"])
            agg[grp]["forwards"].update(res["forwards"])
            agg[grp]["query_rows"].update(res["query_rows"])
            agg[grp]["class"].update(res["class"])
            rows.append({"id": r["id"], "group": grp, **res})
        summ = {}
        for g, d in agg.items():
            n = d["positions"]["n"]
            if not n:
                continue
            summ[g] = {"positions": n,
                       "forwards": dict(d["forwards"]),
                       "query_rows_per_forward": {k: round(v / d["forwards"][k], 3) for k, v in d["query_rows"].items()},
                       "acceptance_per_forward": {k: round(v / d["forwards"][k], 4) for k, v in d["accepted"].items()},
                       "tokens_per_forward": {k: round(n / d["forwards"][k], 4) for k in d["forwards"]},
                       "class_share": {k: round(v / n, 4) for k, v in d["class"].items()},
                       "oracle_longest_acceptance": round((d["class"]["A"] + d["class"]["B_longest"]) / n, 4),
                       "oracle_any_acceptance": round((d["class"]["A"] + d["class"]["B_longest"] + d["class"]["B_shorter"]) / n, 4)}
        result["runs"][str(run)] = {"summary": summ, "rows": rows}
        print(run)
        print(json.dumps(summ, indent=1))
    a.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

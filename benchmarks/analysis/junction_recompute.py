"""Official sample: per request, longest common prefix (tokens) with earlier siblings; recompute under the current
1088-token checkpoint floor vs a 64-token junction checkpoint (Marconi-style: the 2nd request of a prefix pays, later
ones resume at the junction). Cache retention assumed (upper bound on hits). MODEL: token counts only.
Usage: python benchmarks/analysis/junction_recompute.py PROMPTS.jsonl [--model-dir DIR] [--seed 20261201]
PROMPTS.jsonl holds the official sample prompts (raw prompts are data: kept out of git)."""
import argparse, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
import tokenizers
from hermes.engine import fe_tok
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("prompts", help="JSONL with id, prompt in the official sample order (seq 0..59)")
ap.add_argument("--model-dir", default=os.path.expanduser("~/models/Qwen3.5-9B"))
ap.add_argument("--seed", default="20261201")
args = ap.parse_args()
bt = tokenizers.Tokenizer.from_file(os.path.join(args.model_dir, "tokenizer.json"))
P = [json.loads(l) for l in open(args.prompts)]
ids = [fe_tok.encode_ids(bt, p["prompt"], 8) or bt.encode(p["prompt"]).ids for p in P]
arr = random.Random(f"{args.seed}:sample:arrival"); t = 0; off = []
for _ in P:
    t += arr.expovariate(0.1); off.append(t)
def lcp(a, b):
    n = min(len(a), len(b)); i = 0
    # fast: compare in blocks
    while i < n and a[i] == b[i]:
        i += 1
    return i
B, U = 1088, 64
states = []   # per earlier request: set of positions with a GDN state (cached)
tot_cur = tot_j = 0
rows = []
for i, x in enumerate(ids):
    L = len(x)
    best_cur = best_j = 0; J = 0
    for j in range(i):
        l = lcp(x, ids[j])
        if l == 0:
            continue
        J = max(J, l)
        # positions with states from request j (current): multiples of B up to len_j-1 (align mode)
        best_cur = max(best_cur, min(l, len(ids[j]) - 1) // B * B)
        # junction mode: states at multiples of B, at j's tail (floor U of len-1), and at j's junction
        cand = [min(l, len(ids[j]) - 1) // B * B]
        for p in states[j]:
            if p <= l and p < L:
                cand.append(p)
        best_j = max(best_j, max(cand))
    best_cur = min(best_cur, (L - 1) // B * B)
    best_j = min(best_j, L - 1)
    myst = set()
    if J > 0:
        myst.add(min(J, L - 1) // U * U)          # junction checkpoint of this request
    myst.add((L - 1) // U * U)                     # tail checkpoint (partial hits)
    states.append(myst)
    rc_cur, rc_j = L - best_cur, L - best_j
    tot_cur += rc_cur; tot_j += rc_j
    rows.append((i, P[i]["id"], round(off[i], 1), L, J, rc_cur, rc_j))
for r in rows[-12:]:
    print(r)
print("total recompute current %d, junction %d tokens; last request: %s" % (tot_cur, tot_j, rows[-1]))
hit_rows = [r for r in rows if r[4] > 1000]
print("requests with a >1K shared prefix:", len(hit_rows), "avg recompute cur %.0f junction %.0f" % (
    sum(r[5] for r in hit_rows) / len(hit_rows), sum(r[6] for r in hit_rows) / len(hit_rows)))

#!/usr/bin/env python3
"""Track G: independent audit of the W03 makespan (60 official requests in one burst) -- lower bounds and a calibrated
estimate model. Read-only; stdlib only; every number is recomputed from repo files (run dirs, ledgers, the model's
config/safetensors headers). No GPU, no network. Prints the tables used by
docs/research/overnight_1210/G_independent_audit.md.

Usage:  python benchmarks/analysis/w03_bound_audit.py [--run DIR] [--exact-trie] [--target-qps 0.7] ...
        (all paths have defaults relative to the repo root; see --help)

Labels in the output: MEASURED (read from a run record), DERIVED (computed here from MEASURED/ASSUMED inputs),
ASSUMED (a constant that is not a measurement of ours: the datasheet peak and the HBM bandwidths).
Request records are read for numeric fields only (ids, token counts, times); prompts/outputs/gold are never printed.
"""
import argparse
import glob
import json
import math
import os
import re
import struct
import sys

sys.dont_write_bytecode = True                           # read-only audit: leave no __pycache__ behind
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GiB = float(1 << 30)


# ----------------------------------------------------------------------------------------------------------- utils
def lstsq(rows, y):
    """Least squares by normal equations (few unknowns). rows: list of feature lists."""
    k = len(rows[0])
    A = [[0.0] * k for _ in range(k)]
    b = [0.0] * k
    for r, v in zip(rows, y):
        for i in range(k):
            b[i] += r[i] * v
            for j in range(k):
                A[i][j] += r[i] * r[j]
    for i in range(k):                                   # Gaussian elimination with partial pivoting
        p = max(range(i, k), key=lambda q: abs(A[q][i]))
        A[i], A[p] = A[p], A[i]
        b[i], b[p] = b[p], b[i]
        for q in range(i + 1, k):
            f = A[q][i] / A[i][i]
            b[q] -= f * b[i]
            for j in range(i, k):
                A[q][j] -= f * A[i][j]
    x = [0.0] * k
    for i in range(k - 1, -1, -1):
        x[i] = (b[i] - sum(A[i][j] * x[j] for j in range(i + 1, k))) / A[i][i]
    return x


def median(xs):
    s = sorted(xs)
    n = len(s)
    return 0.0 if not n else (s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2]))


def pct(xs, p):
    s = sorted(xs)
    return s[min(len(s) - 1, int(p / 100.0 * len(s)))] if s else 0.0


def rel(path):
    return os.path.relpath(path, ROOT)


def table(head, rows, fmt=None):
    w = [max(len(str(h)), *(len(str(r[i])) for r in rows)) if rows else len(str(h)) for i, h in enumerate(head)]
    print("| " + " | ".join(str(h).ljust(w[i]) for i, h in enumerate(head)) + " |")
    print("|" + "|".join("-" * (w[i] + 2) for i in range(len(head))) + "|")
    for r in rows:
        print("| " + " | ".join(str(c).ljust(w[i]) for i, c in enumerate(r)) + " |")


# --------------------------------------------------------------------------------------------------------- readers
def read_run(d):
    """Everything this audit needs from one run directory (numeric fields only)."""
    d = d if os.path.isabs(d) else os.path.join(ROOT, d)
    R = {"dir": d, "name": os.path.basename(d.rstrip("/")), "day": os.path.basename(os.path.dirname(d.rstrip("/"))),
         "steps": [], "feats": {}, "kv_dtype": None, "pool_tokens": None, "blk": None, "pool_blocks": None,
         "cfg": None, "gpu": None, "reqs": [], "dur": None, "qps": None, "errors": None, "metrics": {}}
    sl = os.path.join(d, "server.log")
    kvfrac = None
    if os.path.exists(sl):
        for line in open(sl, errors="replace"):
            i = line.find("[hermes] step ")
            if i >= 0:
                try:
                    v = [float(x) for x in line[i + 14:].strip().split(",")[:8]]
                    if len(v) == 8:
                        R["steps"].append(v + [kvfrac])
                except ValueError:
                    pass
                continue
            i = line.find("[hermes] memtrace ")
            if i >= 0:
                try:
                    m = json.loads(line[i + 18:])
                    if m.get("kv_blocks"):
                        kvfrac = m.get("kv_used_blocks", 0) / float(m["kv_blocks"])
                        R["pool_blocks"] = int(m["kv_blocks"])
                except ValueError:
                    pass
                continue
            if line.startswith("[hermes] features "):
                try:
                    R["feats"] = json.loads(line[len("[hermes] features "):])
                except ValueError:
                    pass
            m = re.search(r"\[hermes\] config=\S+ name=(\S+)", line)
            if m:
                R["cfg"] = m.group(1)
            m = re.search(r"--kv-cache-dtype (\S+)", line)
            if m and R["kv_dtype"] is None:
                R["kv_dtype"] = m.group(1)
            m = re.search(r"GPU KV cache size: ([\d,]+) tokens", line)
            if m:
                R["pool_tokens"] = int(m.group(1).replace(",", ""))
            m = re.search(r"kv lcm block sizes (\d+)", line)
            if m:
                R["blk"] = int(m.group(1))
    p = os.path.join(d, "pod.json")
    if os.path.exists(p):
        R["gpu"] = json.load(open(p)).get("gpu", "").split(",")[0].replace("NVIDIA ", "")
    p = os.path.join(d, "summary.json")
    if os.path.exists(p):
        s = json.load(open(p))["overall"]
        R["dur"], R["qps"], R["errors"] = s["duration_s"], s["req_throughput"], s["num_errors"]
    p = os.path.join(d, "requests.jsonl")
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            R["reqs"].append({"id": r["id"], "kind": r["kind"], "book": r["ref"], "inp": r["input_tokens"],
                              "out": r.get("output_tokens") or 0, "ttft": r.get("ttft_s"), "e2e": r.get("e2e_s"),
                              "err": r.get("error") is not None})
    p = os.path.join(d, "metrics.prom")
    if os.path.exists(p):
        for line in open(p):
            if line.startswith("vllm:prompt_tokens_by_source_total"):
                m = re.search(r'source="(\w+)"\}\s+(\S+)', line)
                if m:
                    R["metrics"][m.group(1)] = float(m.group(2))
            elif line.startswith("vllm:prompt_tokens_total"):
                R["metrics"]["prompt_total"] = float(line.split()[-1])
            elif line.startswith("vllm:num_preemptions_total"):
                R["metrics"]["preemptions"] = float(line.split()[-1])
            elif line.startswith("vllm:request_prompt_tokens_count"):
                R["metrics"]["requests"] = float(line.split()[-1])
    p = os.path.join(d, "gates_w03cold.json")
    R["gate"] = json.load(open(p)) if os.path.exists(p) else None
    return R


def family(R):
    f, kv = R["feats"], (R["kv_dtype"] or "")
    if f.get("HERMES_SLO", "0") != "1":
        return "STOCK"
    if kv == "int8_per_token_head" and f.get("HERMES_PTH_SEG") == "1":
        return "I14"
    if kv.startswith("fp8") and f.get("HERMES_SEG_FA2") == "1":
        return "FP8SEG"
    if kv.startswith("fp8"):
        return "FP8"
    return "OTHER"


def window(R):
    """Steps of the burst (the readiness probe before it is dropped). The first step's dt in the trace contains the idle
    gap since the probe; it is replaced by the second step's dt (same chunk size). Returns list of step rows."""
    st = R["steps"]
    k0 = next((i for i, r in enumerate(st) if r[2] > 100), None)
    if k0 is None:
        return []
    w = [list(r) for r in st[k0:]]
    if len(w) > 1:
        w[0][1] = w[1][1]
    return w


KV_FULL = [0.95]                                         # pool share above which a blocked step counts as a KV stall (--kv-full)


def classify(r):
    t, dt, pf, pr, dc, dr, run, wait, kv = r
    if pf > 0:
        return "pf"
    if dc > 0:
        if wait > 0:
            return "blk_full" if (kv is not None and kv >= KV_FULL[0]) else "blk_free"
        return "free"
    return "idle"


def books_of(R, prefix):
    """Per book: leader (the en_sum request), siblings, order of service (leader first token)."""
    by = {}
    for r in R["reqs"]:
        by.setdefault(r["book"], []).append(r)
    out = []
    for b, rs in by.items():
        lead = [r for r in rs if r["kind"] == "en_sum"]
        if not lead or lead[0]["ttft"] is None:
            continue
        lead = lead[0]
        P = prefix.get(b, min(r["inp"] for r in rs) - 27)
        out.append({"book": b, "L": lead["inp"], "N": lead["out"], "P": P, "ttft": lead["ttft"], "e2e": lead["e2e"],
                    "sib": [r for r in rs if r is not lead], "Lmax": max(r["inp"] for r in rs),
                    "inps": [r["inp"] for r in rs]})
    out.sort(key=lambda x: x["ttft"])
    return out


def account(R, prefix):
    """Phase accounting + depth tracking of one HERMES burst run."""
    w = window(R)
    if not w:
        return None
    blk = R["blk"] or 1088
    A = {k: 0.0 for k in ("pf", "blk_full", "blk_free", "free", "idle")}
    Nn = {k: 0 for k in A}
    Tk = {k: 0 for k in A}
    for r in w:
        c = classify(r)
        A[c] += r[1]
        Nn[c] += 1
        Tk[c] += int(r[4])
    # FIFO depth tracker: leader prompt from position 0, then its siblings' recompute from the block floor of the
    # shared prefix (S3 holds siblings until the leader is cached; a hit resumes at a GDN checkpoint = block boundary)
    bk = books_of(R, prefix)
    jobs = []
    for b in bk:
        fl = (b["P"] // blk) * blk
        jobs.append((b["L"], 0))
        jobs.append((sum(s["inp"] - fl for s in b["sib"] if not s["err"]), fl))
    ji, pos = 0, 0
    per = []                                   # per prefill step: (index in w, tokens, pairs, untracked)
    tracked = pairs_t = untracked = 0.0
    for i, r in enumerate(w):
        if r[2] <= 0:
            continue
        rem, pairs = r[2], 0.0
        while rem > 0 and ji < len(jobs):
            n, base = jobs[ji]
            take = min(rem, n - pos)
            pairs += take * (base + pos + take / 2.0)
            pos += take
            rem -= take
            if pos >= n:
                ji, pos = ji + 1, 0
        per.append((i, r[2], pairs, rem))
        tracked += r[2] - rem
        pairs_t += pairs
        untracked += rem
    # decode windows on the client clock; engine time is anchored at the end of the trace
    t_end = w[-1][0]
    dur = R["dur"] or sum(r[1] for r in w)
    win = [(q["ttft"], q["e2e"], q["inp"], q["out"]) for q in R["reqs"] if not q["err"] and q["ttft"] is not None]
    ctx = []
    for r in w:
        tm = r[0] - (t_end - dur) - r[1] / 2.0
        act = [x for x in win if x[0] - 0.02 <= tm <= x[1] + 0.02]
        ctx.append((len(act), sum(x[2] for x in act)))
    U = sum(r[2] for r in w)
    dbar = pairs_t / tracked if tracked else 0.0
    return {"w": w, "T": A, "n": Nn, "tok": Tk, "per": per, "ctx": ctx, "U_c": U, "pairs_tracked": pairs_t,
            "untracked": untracked, "pairs_c": pairs_t + untracked * dbar, "dbar": dbar,
            "SNL": sum(x[2] * x[3] for x in win), "out": sum(x[3] for x in win), "books": bk,
            "traced": sum(r[1] for r in w), "dur": dur}


def fit_first_book(acc):
    """Kernel line from the first book's prefill-only full chunks (no decode in the engine, one request):
    dt = a*n + b*n*(pos + n/2). The first two chunks (one-off warm-up) are skipped."""
    w = acc["w"]
    n0 = w[0][2]
    pts, pos = [], 0.0
    for r in w:
        if not (r[2] == n0 and r[3] == 1 and r[4] == 0):
            break
        pts.append((r[1], r[2], r[2] * (pos + r[2] / 2.0)))
        pos += r[2]
    use = pts[2:]
    if len(use) < 6:
        return None
    a, b = lstsq([[p[1], p[2]] for p in use], [p[0] for p in use])
    err = max(abs(p[0] - a * p[1] - b * p[2]) for p in use)
    warm = sum(p[0] - a * p[1] - b * p[2] for p in pts[:2])
    return {"a": a, "b": b, "n": len(use), "chunk": n0, "max_err": err, "warm": warm, "depth_max": pos}


def fit_decode(acc):
    """Decode-only steps: dt = d0 + d1 * (sum of context tokens of the decoding requests)/1e5. Steps where the number
    of decoding requests in the trace differs from the client-side windows, and outliers > 3x median, are excluded."""
    rows, y, alldt = [], [], []
    for r, (na, cx) in zip(acc["w"], acc["ctx"]):
        if r[2] > 0 or r[4] <= 0:
            continue
        alldt.append(r[1])
        if int(r[5]) == na:
            rows.append([1.0, cx / 1e5])
            y.append(r[1])
    if len(y) < 50:
        return None
    med = median(y)
    keep = [i for i, v in enumerate(y) if v < 3 * med]
    d0, d1 = lstsq([rows[i] for i in keep], [y[i] for i in keep])
    res = [abs(y[i] - d0 - d1 * rows[i][1]) for i in keep]
    return {"d0": d0, "d1": d1, "n": len(keep), "n_all": len(alldt), "p50": median(res), "p90": pct(res, 90),
            "mean_dt": sum(alldt) / len(alldt)}


def fit_prefill_all(acc, d1):
    """All tracked prefill steps of a run: dt - d1*ctx_dec = o + a*n + b*pairs (per-step overhead o)."""
    rows, y = [], []
    for k, (i, n, pairs, un) in enumerate(acc["per"]):
        dt = acc["w"][i][1]
        if k < 2 or un > 0 or dt > 3.0:
            continue
        rows.append([1.0, n, pairs])
        y.append(dt - d1 * acc["ctx"][i][1] / 1e5)
    o, a, b = lstsq(rows, y)
    res = [v - o - a * r[1] - b * r[2] for r, v in zip(rows, y)]
    rmse = math.sqrt(sum(v * v for v in res) / len(res))
    return {"o": o, "a": a, "b": b, "n": len(y), "rmse": rmse}


# ------------------------------------------------------------------------------------------------------ model dims
def model_dims(model_dir):
    """Dimensions from src/hermes/memory/budget.py, cross-checked against config.json and the safetensors headers of
    the local checkpoint when it is present (headers only, no weights read)."""
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from hermes.memory.budget import Qwen35Text
    m = Qwen35Text()
    src = "src/hermes/memory/budget.py defaults"
    checks = []
    cfgp = os.path.join(model_dir, "config.json")
    if os.path.exists(cfgp):
        m2 = Qwen35Text.from_hf(model_dir)
        checks.append(("config.json == budget.py defaults", m2 == m))
        m = m2
        src = "config.json of the local checkpoint (== budget.py defaults: %s)" % (m2 == Qwen35Text())
    h, I = m.hidden, m.intermediate
    mlp = 3 * h * I
    kd, vd = m.lin_k_heads * m.lin_k_dim, m.lin_v_heads * m.lin_v_dim
    gdn = h * (2 * kd + vd) + h * vd + 2 * h * m.lin_v_heads + vd * h          # in_proj_qkv, in_proj_z, a/b, out_proj
    q_out = m.n_heads * m.head_dim * (2 if m.attn_output_gate else 1)
    kv_proj = 2 * h * m.n_kv_heads * m.head_dim
    att = h * q_out + kv_proj + m.n_heads * m.head_dim * h
    D = {"m": m, "src": src, "mlp": mlp, "gdn_proj": gdn, "att_proj": att, "kv_proj": kv_proj,
         "dense_all": m.n_linear * (mlp + gdn) + m.n_full * (mlp + att), "lm_head": m.vocab * h,
         "pair_macs_per_layer": 2 * m.n_heads * m.head_dim, "last_is_full": m.layer_types[-1] == "full_attention"}
    # exact-minimum prefill MACs per prompt token that emits nothing: the last layer only has to produce its K and V
    last = (mlp + att) if D["last_is_full"] else (mlp + gdn)
    D["dense_min"] = D["dense_all"] - (last - kv_proj if D["last_is_full"] else 0)
    D["attn_layers_min"] = m.n_full - (1 if D["last_is_full"] else 0)
    D["kv_bytes_bf16"] = m.kv_bytes_per_token("bfloat16")
    # bytes read by one decode step: decoder layers + final norm + LM head (the embedding is a row lookup)
    W = None
    shapes = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hd = json.loads(fh.read(n))
        for k, v in hd.items():
            if k != "__metadata__":
                shapes[k] = (v["dtype"], v["shape"], v["data_offsets"][1] - v["data_offsets"][0])
    if shapes:
        W = sum(v[2] for k, v in shapes.items() if k.startswith("model.language_model.layers.")
                or k == "model.language_model.norm.weight" or k == "lm_head.weight")
        exp = {"layers.0.mlp.gate_proj.weight": [I, h], "layers.0.mlp.down_proj.weight": [h, I],
               "layers.0.linear_attn.in_proj_qkv.weight": [2 * kd + vd, h], "layers.0.linear_attn.in_proj_z.weight": [vd, h],
               "layers.0.linear_attn.out_proj.weight": [h, vd], "layers.3.self_attn.q_proj.weight": [q_out, h],
               "layers.3.self_attn.k_proj.weight": [m.n_kv_heads * m.head_dim, h],
               "layers.3.self_attn.o_proj.weight": [h, m.n_heads * m.head_dim]}
        ok = all(shapes.get("model.language_model." + k, (None, None))[1] == v for k, v in exp.items())
        ok = ok and shapes.get("lm_head.weight", (None, None))[1] == [m.vocab, h]
        checks.append(("safetensors tensor shapes == dims used here (%d tensors checked)" % (len(exp) + 1), ok))
        D["W_src"] = "safetensors headers of the local checkpoint"
    else:
        W = 2 * (m.params()["layers"] + m.params()["lm_head"] + h)
        D["W_src"] = "budget.py analytic parameter count x 2 bytes (checkpoint not present)"
    D["W"] = float(W)
    D["checks"] = checks
    return D


def exact_trie(model_dir, run_dir):
    """Optional (--exact-trie): rebuild the W03 prompts exactly as benchmarks/stress/loadgen.py does (seed and books
    from the run's trace.json), check their sha256 against the run's trace.json, and count the token trie.
    Needs the tokenizer files and the locally cached dataset; offline; token counts only, nothing is written."""
    import hashlib
    import random
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys.path.insert(0, os.path.join(ROOT, "third_party/official_challenge/2627/client"))
    import bench
    import sample_workloads as sw
    from transformers import AutoTokenizer
    tr = json.load(open(os.path.join(run_dir, "trace.json")))
    seed = tr["config"]["seed"]
    tok = AutoTokenizer.from_pretrained(model_dir)
    tasks = []
    for b in tr["books"]:
        tasks += sw.generate(tok, random.Random(f"{seed}:gen:{b}"), [b], bench.MAX_TOKENS, bench.SHORT_MAX_TOKENS,
                             bench.NEXT_PER_BOOK, bench.BLANK_PER_BOOK)
    same = len(tasks) == len(tr["requests"]) and all(
        hashlib.sha256(t["prompt"].encode()).hexdigest() == r["prompt_sha256"] for t, r in zip(tasks, tr["requests"]))
    ids = [tok.encode(t["prompt"], add_special_tokens=False) for t in tasks]

    def lcp(a, b):
        n, i = min(len(a), len(b)), 0
        while i < n and a[i:i + 4096] == b[i:i + 4096]:
            i += 4096
        i = min(i, n)
        while i < n and a[i] == b[i]:
            i += 1
        return i
    uniq = pairs = 0
    for i, x in enumerate(ids):
        m = max([lcp(x, ids[j]) for j in range(i) if tasks[j]["ref"] == tasks[i]["ref"]] or [0])
        L = len(x)
        uniq += L - m
        pairs += (L * (L + 1) - m * (m + 1)) // 2
    first = {}
    for t, x in zip(tasks, ids):
        first.setdefault(t["ref"], x)
    fl = list(first.values())
    xbook = max([lcp(fl[i], fl[j]) for i in range(len(fl)) for j in range(i)] or [0])
    return {"sha_ok": same, "unique": uniq, "pairs": pairs, "sum_input": sum(map(len, ids)), "xbook": xbook}


# ------------------------------------------------------------------------------------------------------- simulator
def simulate(books, c, cap_blocks, blk=1088, kappa=9.0, overcommit=True, sprint=32, max_chunk=7616, safety=0.85,
             overhead_blocks=0, pace=True, ride=True):
    """Step-level model of one burst: books are prefilled one after another in the given order (leader prompt, then
    its 5 siblings' recompute), every engine step emits one token for every running decode, prefill chunks are sized
    by the mean-TPOT invariant of src/hermes/scheduler/slo_controller.py (allowance = kappa * d_i * max(n_i-1,1) -
    elapsed_i, x safety), the KV pool holds cap_blocks blocks and a book's blocks are released when its last request
    finishes. cap_blocks=None removes the capacity constraint. Coefficients c: a, b, o (prefill), d0, d1 (decode).
    books: dicts with L, N (summary tokens), sib_tok, sib_depth, shorts (list of output tokens)."""
    t = 0.0
    run = []                                              # running decodes: dict(rem, ctx, f, n, book, tau, short)
    held = {}                                             # book -> blocks held
    live = {}                                             # book -> running requests
    S = {"P": 0.0, "n_pf": 0, "stall_mem": 0.0, "n_stall_mem": 0, "stall_pace": 0.0, "n_stall_pace": 0,
         "sprint": 0.0, "n_sprint": 0, "tail": 0.0, "n_tail": 0, "U": 0, "viol": 0, "first": {}}

    def kvms(rs):
        return c["d1"] * sum(r["ctx"] for r in rs) / 1e5

    def emit(rs, dt):
        nonlocal t
        t += dt
        for r in rs:
            r["n"] += 1
            r["rem"] -= 1
        for r in [r for r in rs if r["rem"] <= 0]:
            run.remove(r)
            if r["n"] > 1 and (t - r["f"]) / (r["n"] - 1) > 10.0 * r["d"]:
                S["viol"] += 1                            # final mean TPOT above 10x the model's own single-run step
            live[r["book"]] -= 1
            if live[r["book"]] == 0 and r["book"] in held and held[r["book"]][1]:
                del held[r["book"]]

    def decode_only(kind, rs=None):
        rs = run if rs is None else rs
        dt = c["d0"] + kvms(rs)
        S[kind] += dt
        S["n_" + kind] += 1
        emit(list(rs), dt)

    def allowance():
        if not run or not pace:
            return float("inf")
        return safety * min(kappa * r["d"] * max(r["n"] - 1, 1) - (t - r["f"]) for r in run)

    def prefill(n_tok, depth0):
        """Prefill n_tok tokens starting at depth depth0 (returns when done)."""
        pos = 0
        while pos < n_tok:
            if not ride and run:                          # ablation: no decode rides on prefill
                decode_only("stall_pace")
                continue
            alw = allowance()
            k = min(max_chunk, n_tok - pos)
            rs = list(run)
            while True:
                dt = c["o"] + c["a"] * k + c["b"] * k * (depth0 + pos + k / 2.0) + kvms(rs)
                if dt <= alw or k <= blk:
                    break
                k = max(blk, ((k - 1) // blk) * blk)
            if dt > alw and run:
                decode_only("stall_pace")
                continue
            S["P"] += dt
            S["n_pf"] += 1
            S["U"] += k
            pos += k
            emit(rs, dt)
            yield k

    for bi, b in enumerate(books):
        need = int(math.ceil(b["L"] / float(blk))) + overhead_blocks
        live[b["book"]] = 0
        got = 0
        gen = None
        pos = 0
        while pos < b["L"]:
            free = None if cap_blocks is None else cap_blocks - sum(v[0] for v in held.values())
            want = min(max_chunk, b["L"] - pos)
            wb = int(math.ceil((pos + want) / float(blk))) + overhead_blocks - got
            if free is not None:
                if (not overcommit and got == 0 and free < need) or (free < 1 and wb > 0):
                    if run:
                        decode_only("stall_mem")
                        continue
                    free = wb                              # nothing can release memory: the book is larger than the pool
                if wb > free:
                    want = max(1, (got + free - overhead_blocks) * blk - pos)
            # one prefill step of at most `want` tokens
            alw = allowance()
            k = want
            rs = list(run)
            while True:
                dt = c["o"] + c["a"] * k + c["b"] * k * (pos + k / 2.0) + kvms(rs)
                if dt <= alw or k <= blk:
                    break
                k = max(blk, ((k - 1) // blk) * blk)
            if dt > alw and run:
                decode_only("stall_pace")
                continue
            if bi == 0 and pos == 0:
                dt += c.get("warm", 0.0)
            S["P"] += dt
            S["n_pf"] += 1
            S["U"] += k
            pos += k
            got = int(math.ceil(pos / float(blk))) + overhead_blocks
            held[b["book"]] = [got, False]
            emit(rs, dt)
        S["first"][b["book"]] = t
        d_single = c["d0"] + c["d1"] * b["L"] / 1e5
        run.append({"rem": b["N"] - 1, "ctx": b["L"], "f": t, "n": 1, "book": b["book"], "d": d_single, "short": False})
        live[b["book"]] += 1
        # siblings: recompute from the block floor of the shared prefix, then decode
        for _ in prefill(b["sib_tok"], b["sib_depth"]):
            pass
        shorts = [{"rem": n - 1, "ctx": b["L"], "f": t, "n": 1, "book": b["book"], "d": d_single, "short": True}
                  for n in b["shorts"] if n > 0]
        for s in shorts:
            live[b["book"]] += 1
            run.append(s)
        held[b["book"]][1] = True
        for s in [s for s in shorts if s["rem"] <= 0]:
            run.remove(s)
            live[b["book"]] -= 1
        k = 0
        while sprint and k < sprint - 1:                  # sprint: only the short requests decode
            rs = [s for s in shorts if s in run]
            if not rs:
                break
            decode_only("sprint", rs)
            k += 1
    while run:
        decode_only("tail")
    S["T"] = t
    return S


def sim_books(acc, blk, n_override=None):
    out = []
    for b in acc["books"]:
        fl = (b["P"] // blk) * blk
        out.append({"book": b["book"], "L": b["L"], "N": max(1, (n_override or {}).get(b["book"], b["N"])),
                    "sib_tok": sum(s["inp"] - fl for s in b["sib"] if not s["err"]), "sib_depth": fl,
                    "shorts": [s["out"] for s in b["sib"] if not s["err"]]})
    return out


# ------------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="results/a100pod/20261209/w03-v122oc", help="main run (calibration, best valid)")
    ap.add_argument("--fp8-cal", default="results/a100pod/20261208/w03-v106", help="calibration run of the FP8 line")
    ap.add_argument("--bf16-run", default="results/a100pod/20261208/w03-b1", help="stock BF16-KV burst run (decode fit)")
    ap.add_argument("--ref-runs", default="results/a100pod/20261208/w03-ref,results/a100pod/20261208/ref-single,"
                    "results/a100pod/20261208/ref-single-cold", help="BF16/BF16 reference runs (one request at a time)")
    ap.add_argument("--ledgers", default="results/a100pod/*/ledger.tsv", help="comma list, globs allowed (gate lines tagged w03cold)")
    ap.add_argument("--workload", default="results/workload_analysis/official_sample.json")
    ap.add_argument("--model-dir", default=os.path.expanduser("~/models/Qwen3.5-9B"))
    ap.add_argument("--exact-trie", action="store_true", help="recount unique tokens from the prompts (tokenizer + cached dataset)")
    ap.add_argument("--peak-tflops", type=float, default=312.0, help="ASSUMED: A100 BF16 tensor-core peak (datasheet)")
    ap.add_argument("--bw-eval", type=float, default=1.555e12, help="ASSUMED: HBM bytes/s of the A100 40GB PCIe")
    ap.add_argument("--bw-pod", type=float, default=2.039e12, help="ASSUMED: HBM bytes/s of the A100-SXM4-80GB")
    ap.add_argument("--target-qps", type=float, default=0.7)
    ap.add_argument("--other-gpu-runs", default="results/a100pod/*/w03-*", help="glob; runs on another card than --run are added to [3]")
    ap.add_argument("--kv-full", type=float, default=0.95, help="pool share that counts as 'KV pool full' in the phase split")
    ap.add_argument("--existing-floor", default="benchmarks/analysis/w03_floor.py", help="existing estimate, only for section [9]")
    ap.add_argument("--existing-report", default="profiling/reports/bottleneck_root_causes.md", help="only for section [9]")
    a = ap.parse_args()
    KV_FULL[0] = a.kv_full
    NREQ = 60
    target = NREQ / a.target_qps
    peak = a.peak_tflops * 1e12

    # ---------------------------------------------------------------------------------------------- [1] model
    D = model_dims(a.model_dir)
    m = D["m"]
    print("=" * 110)
    print("[1] MODEL DIMENSIONS AND PER-TOKEN WORK   (source: %s)" % D["src"])
    for name, ok in D["checks"]:
        print("    check: %-70s %s" % (name, "OK" if ok else "MISMATCH"))
    print("    layers %d = %d Gated DeltaNet + %d full attention; last layer is %s" % (
        m.layers, m.n_linear, m.n_full, m.layer_types[-1]))
    print("    hidden %d, MLP %d, heads %d (KV heads %d) x head_dim %d, vocab %d" % (
        m.hidden, m.intermediate, m.n_heads, m.n_kv_heads, m.head_dim, m.vocab))
    rows = [
        ("MLP (gate, up, down), every layer", D["mlp"], m.layers),
        ("GDN projections (qkv, z, a/b, out)", D["gdn_proj"], m.n_linear),
        ("full-attention projections (q+gate, k, v, o)", D["att_proj"], m.n_full),
    ]
    table(["dense part (DERIVED)", "MACs / token / layer", "layers", "MACs / token"],
          [(n, "%d" % v, k, "%d" % (v * k)) for n, v, k in rows])
    print("    dense, all layers: %d MACs = %.3f GFLOP per token (2 FLOP per MAC)" % (D["dense_all"], 2 * D["dense_all"] / 1e9))
    print("    dense, exact minimum for a prompt token that emits nothing (last layer: only k_proj + v_proj): "
          "%d MACs = %.3f GFLOP" % (D["dense_min"], 2 * D["dense_min"] / 1e9))
    print("    LM head (only for rows that emit a token): %d MACs = %.3f GFLOP" % (D["lm_head"], 2 * D["lm_head"] / 1e9))
    print("    attention: %d MACs per (query, key) pair per layer (QK^T + PV, %d heads x %d) = %d FLOP;"
          " x %d layers = %d FLOP per pair (x %d layers when the last layer's rows are dead = %d FLOP)" % (
              D["pair_macs_per_layer"], m.n_heads, m.head_dim, 2 * D["pair_macs_per_layer"], m.n_full,
              2 * D["pair_macs_per_layer"] * m.n_full, D["attn_layers_min"],
              2 * D["pair_macs_per_layer"] * D["attn_layers_min"]))
    print("    GDN recurrence (fp32 state, %d heads x %dx%d): >= %d MACs/token/layer in the sequential form "
          "(3 state products) = %.2f%% of the dense MACs -- NOT counted in the floors (keeps them low)" % (
              m.lin_v_heads, m.lin_k_dim, m.lin_v_dim, 3 * m.lin_v_heads * m.lin_k_dim * m.lin_v_dim,
              100.0 * 3 * m.lin_v_heads * m.lin_k_dim * m.lin_v_dim * m.n_linear / D["dense_all"]))
    print("    bytes read per decode step (decoder layers + final norm + LM head, BF16): %.3f GiB = %.3f GB   (%s)" % (
        D["W"] / GiB, D["W"] / 1e9, D["W_src"]))
    print("    KV per token, BF16 (exact): %d B (%d full-attention layers x K,V x %d heads x %d x 2 B)" % (
        D["kv_bytes_bf16"], m.n_full, m.n_kv_heads, m.head_dim))
    F_dense_min, F_dense_all = 2.0 * D["dense_min"], 2.0 * D["dense_all"]
    F_pair_min = 2.0 * D["pair_macs_per_layer"] * D["attn_layers_min"]
    F_pair_all = 2.0 * D["pair_macs_per_layer"] * m.n_full
    F_lm = 2.0 * D["lm_head"]

    # ------------------------------------------------------------------------------------------- [2] workload
    prefix = {}
    wl = os.path.join(ROOT, a.workload)
    if os.path.exists(wl):
        pb = json.load(open(wl))["summary"]["per_book"]
        prefix = {int(k): v["shared_prefix"] for k, v in pb.items()}
    R0 = read_run(a.run)
    A0 = account(R0, prefix)
    blk0 = R0["blk"] or 1088
    print()
    print("=" * 110)
    print("[2] WORKLOAD COUNTS FROM THE RUN'S OWN RECORDS   (%s, GPU %s)" % (rel(R0["dir"]), R0["gpu"]))
    by = {}
    for r in R0["reqs"]:
        by.setdefault(r["book"], []).append(r)
    rows, U_lo, U_hi, P_lo, P_hi, sumP = [], 0, 0, 0, 0, 0
    consts = set()
    for b in sorted(by):
        inps = [r["inp"] for r in by[b]]
        lead = [r for r in by[b] if r["kind"] == "en_sum"][0]
        Lmax, Lmin = max(inps), min(inps)
        P = prefix.get(b)
        U_lo += Lmax
        P_lo += Lmax * (Lmax + 1) // 2
        if P is not None:
            consts.add(lead["inp"] - P)
            sumP += P
            U_hi += P + sum(x - P for x in inps)
            P_hi += P * (P + 1) // 2 + sum(x * (x + 1) // 2 - P * (P + 1) // 2 for x in inps)
        rows.append((b, len(inps), lead["inp"], Lmax, P if P is not None else "n/a", lead["out"],
                     sum(r["out"] for r in by[b] if r is not lead)))
    table(["book", "requests", "summary prompt tok", "longest prompt tok", "shared prefix tok", "summary out tok",
           "short out tok (5 req)"], rows)
    n_in = sum(r["inp"] for r in R0["reqs"])
    print("    requests %d, input tokens %d, output tokens %d   [MEASURED: requests.jsonl]" % (
        len(R0["reqs"]), n_in, sum(r["out"] for r in R0["reqs"])))
    print("    shared prefix per book from %s; summary prompt - shared prefix = %s tokens for every book (consistency)" % (
        a.workload, sorted(consts)))
    mt = R0["metrics"]
    probe = int(mt.get("prompt_total", 0)) - n_in
    print("    engine counters [MEASURED: metrics.prom]: prompt tokens %d (= requests + %d probe token), computed %d, "
          "GPU prefix hits %d, host-tier restores %d, preemptions %d" % (
              mt.get("prompt_total", 0), probe, mt.get("local_compute", 0), mt.get("local_cache_hit", 0),
              mt.get("external_kv_transfer", 0), mt.get("preemptions", 0)))
    refs = [read_run(x) for x in a.ref_runs.split(",") if os.path.exists(os.path.join(ROOT, x, "requests.jsonl"))]
    stock = next((r for r in refs if r["name"] == "w03-ref"), None)
    U_stock = None
    if stock and stock["metrics"]:
        U_stock = int(stock["metrics"]["local_compute"]) - (int(stock["metrics"]["prompt_total"]) -
                                                            sum(r["inp"] for r in stock["reqs"]))
    U_step = int(A0["U_c"])
    rows = [("sum over books of the longest prompt (strict lower bound of the trie)", U_lo, "DERIVED from requests.jsonl", "%d" % P_lo)]
    if U_hi:
        rows.append(("sum(inputs) - 5 x shared prefix (upper bound of the trie)", U_hi, "DERIVED, + " + a.workload, "%d" % P_hi))
    TR = None
    if a.exact_trie:
        TR = exact_trie(a.model_dir, R0["dir"])
        rows.append(("exact token trie of the 60 prompts (prompt sha256 == trace.json: %s)" % TR["sha_ok"], TR["unique"],
                     "DERIVED, --exact-trie", "%d" % TR["pairs"]))
    else:
        rows.append(("exact token trie", "NOT RUN", "re-run with --exact-trie", "NOT RUN"))
    if U_stock:
        rows.append(("stock BF16 engine, computed tokens (576-token blocks, w03-ref)", U_stock, "MEASURED metrics.prom", "-"))
    rows.append(("this run, computed tokens (1088-token blocks)", int(mt.get("local_compute", 0)) - probe, "MEASURED metrics.prom", "-"))
    rows.append(("this run, prefill tokens scheduled incl. recomputation", U_step, "MEASURED step trace",
                 "%.4g (tracked, DERIVED)" % A0["pairs_c"]))
    table(["tokens that go through the model in prefill", "tokens", "label / source", "causal (q,k) pairs per attention layer"], rows)
    if TR:
        U_x, PAIRS_x, U_label = TR["unique"], TR["pairs"], "exact trie"
        print("    exact trie: per book (prompts of one book share a prefix); longest prefix shared by two DIFFERENT books: %d"
              " tokens (template header; not deduplicated here: at most %d tokens = %.3f s at the peak rate)" % (
                  TR["xbook"], TR["xbook"] * 9, TR["xbook"] * 9 * 2.0 * D["dense_min"] / peak))
    else:
        U_x, PAIRS_x, U_label = U_lo, P_lo, "strict lower bound (longest prompt per book)"
    print("    used for the floors below: U = %d tokens, pairs = %d   (%s)" % (U_x, PAIRS_x, U_label))

    # -------------------------------------------------------------------------------- reference output lengths
    refN = {}
    for r in refs:
        for q in r["reqs"]:
            if q["kind"] == "en_sum" and not q["err"]:
                refN.setdefault(q["book"], {})[r["name"]] = q["out"]
    Nmin = {b: min(v.values()) for b, v in refN.items()}
    bookL = {b: [r for r in by[b] if r["kind"] == "en_sum"][0]["inp"] for b in by}
    print()
    print("    summary length under BF16/BF16 (stock engine, one request at a time) [MEASURED: requests.jsonl of %s]:" % a.ref_runs)
    names = [r["name"] for r in refs]
    table(["book"] + names + ["min", "this run"],
          [[b] + [refN[b].get(n, "-") for n in names] + [Nmin[b], [r for r in by[b] if r["kind"] == "en_sum"][0]["out"]]
           for b in sorted(refN)])
    cold = next((r for r in refs if r["name"] == "ref-single-cold"), None)
    if cold:
        cs = sum(q["ttft"] for q in cold["reqs"] if q["kind"] == "en_sum")
        print("    stock BF16 engine, cold single-request TTFT of the 10 summary prompts, summed: %.1f s  "
              "[MEASURED %s, %s] -- exact kernels as shipped by vLLM" % (cs, rel(cold["dir"]), cold["gpu"]))

    # ---------------------------------------------------------------------------------------------- [3] rates
    print()
    print("=" * 110)
    print("[3] RATES: HARDWARE PEAK vs WHAT THE MEASURED PREFILL STEPS REACH")
    print("    ASSUMED hardware constants: BF16 tensor-core peak %.0f TFLOPS (NVIDIA A100 datasheet; same constant as "
          "benchmarks/sim/hard_sim.py A100_PEAK_FLOPS); HBM %.3f TB/s (A100 40GB PCIe, evaluator), %.3f TB/s "
          "(A100-SXM4-80GB, pod)" % (a.peak_tflops, a.bw_eval / 1e12, a.bw_pod / 1e12))
    k0 = fit_first_book(A0)
    dec0 = fit_decode(A0)
    pfa0 = fit_prefill_all(A0, dec0["d1"])
    lines = []
    cal_runs = [R0]
    for extra in (a.fp8_cal, "results/a100pod/20261208/w03-v102", "results/a100pod/20261209/w03-v122-r2",
                  "results/a100pod/20261208/w03-v121b"):
        if os.path.exists(os.path.join(ROOT, extra, "server.log")):
            cal_runs.append(read_run(extra))
    # every W03 run recorded on a card other than the main run's (kept apart: a different GPU is a different rate)
    other_gpu = []
    for d in sorted(glob.glob(os.path.join(ROOT, a.other_gpu_runs))):
        pj = os.path.join(d, "pod.json")
        if os.path.isfile(pj) and os.path.exists(os.path.join(d, "server.log")) and os.path.exists(os.path.join(d, "requests.jsonl")):
            g = json.load(open(pj)).get("gpu", "").split(",")[0].replace("NVIDIA ", "")
            if g and g != R0["gpu"]:
                Rg = read_run(d)
                if Rg["steps"] and Rg["dur"]:
                    other_gpu.append(Rg)
    cal_runs += other_gpu
    ACC3, KL = {}, {}
    for R in cal_runs:
        A = A0 if R is R0 else account(R, prefix)
        ACC3[R["dir"]] = A
        k = fit_first_book(A)
        if not k:
            continue
        KL[R["dir"]] = k
        lines.append((R["name"], family(R) + ("+K3" if R["feats"].get("HERMES_KVC") == "1" else ""), R["gpu"], k["n"],
                      "%.2f" % (k["a"] * 1e6), "%.3e" % k["b"], "%.3f" % k["max_err"],
                      "%.1f" % (F_dense_min / k["a"] / 1e12), "%.1f" % (F_pair_min / k["b"] / 1e12),
                      "%.1f" % (F_pair_all / k["b"] / 1e12), "%.2f" % k["warm"]))
    table(["run", "kernel line", "GPU", "chunks", "a us/token", "b s/pair", "max err s", "dense TFLOPS (min-exact basis)",
           "attention TFLOPS (7-layer basis)", "(8-layer basis)", "warm-up excess s"], lines)
    print("    fit: first book, prefill-only steps of %d tokens, one request, no decode in the engine; dt = a*n + b*n*(pos+n/2);"
          " first two chunks skipped   [MEASURED step trace -> DERIVED]" % k0["chunk"])
    eff_d, eff_a = F_dense_min / k0["a"] / peak, F_pair_min / k0["b"] / peak
    print("    main run: dense %.1f%% of peak, attention %.1f%% of peak (min-exact FLOP basis)" % (100 * eff_d, 100 * eff_a))
    F_run_min = A0["U_c"] * F_dense_min + A0["pairs_c"] * F_pair_min
    print("    main run, all %d prefill steps: %.1f s for %d tokens / %.4g pairs -> %.1f TFLOPS on the min-exact basis"
          " = %.1f%% of peak   [MEASURED -> DERIVED]" % (A0["n"]["pf"], A0["T"]["pf"], A0["U_c"], A0["pairs_c"],
                                                          F_run_min / A0["T"]["pf"] / 1e12, 100 * F_run_min / A0["T"]["pf"] / peak))
    for Rg in other_gpu:
        Ag = ACC3[Rg["dir"]]
        Fg = Ag["U_c"] * F_dense_min + Ag["pairs_c"] * F_pair_min
        kg_ = KL.get(Rg["dir"])
        if kg_:
            print("    %s (%s) vs the main run (%s), first-book kernel line: dense rate %+.1f%%, attention rate %+.1f%%   [MEASURED -> DERIVED]"
                  % (Rg["name"], Rg["gpu"], R0["gpu"], 100 * (k0["a"] / kg_["a"] - 1), 100 * (k0["b"] / kg_["b"] - 1)))
        print("    %s on %s [MEASURED -> DERIVED], config %s: %d prefill steps, %.1f s for %d tokens / %.4g pairs -> %.1f TFLOPS = %.1f%%"
              " of peak; makespan %.1f s, %.4f QPS" % (Rg["name"], Rg["gpu"], Rg["cfg"] or "?", Ag["n"]["pf"], Ag["T"]["pf"], Ag["U_c"],
                                                         Ag["pairs_c"], Fg / Ag["T"]["pf"] / 1e12, 100 * Fg / Ag["T"]["pf"] / peak,
                                                         Rg["dur"], Rg["qps"]))
    print("    unprofiled cuBLAS GEMM ceiling on an A100 (benchmarks/micro/hw_ceiling.py): NOT AVAILABLE (never run on the pod)")
    print("    any number on the evaluator's A100 40GB PCIe: NOT AVAILABLE (no access); needs one run there")
    if other_gpu:
        print("    HBM bandwidth of the %s: NOT AVAILABLE in the repo (vendor datasheet)" % other_gpu[0]["gpu"])

    # decode
    print()
    print("    decode-only steps: dt = d0 + d1 * (context tokens of the decoding requests)/100K   [MEASURED -> DERIVED]")
    lines = []
    dec_runs = list(cal_runs)
    if os.path.exists(os.path.join(ROOT, a.bf16_run, "server.log")):
        dec_runs.append(read_run(a.bf16_run))
    DEC = {}
    for R in dec_runs:
        A = ACC3.get(R["dir"]) or account(R, prefix)
        f = fit_decode(A)
        if not f:
            continue
        DEC[R["name"]] = f
        kvb = {"int8_per_token_head": D["kv_bytes_bf16"] / 2, "fp8_e4m3": D["kv_bytes_bf16"] / 2}.get(R["kv_dtype"], D["kv_bytes_bf16"])
        lines.append((R["name"], R["kv_dtype"], R["gpu"], f["n"], "%.2f" % (1e3 * f["d0"]), "%.3f" % (1e3 * f["d1"]),
                      "%.2f" % (1e3 * f["p50"]), "%.1f%%" % (100 * D["W"] / a.bw_pod / f["d0"]),
                      "%.0f" % (kvb * 1e5 / f["d1"] / 1e9) if f["d1"] > 0 else "-"))
    table(["run", "KV dtype", "GPU", "steps", "d0 ms", "d1 ms/100K ctx", "resid p50 ms", "weight-read floor / d0",
           "KV read GB/s (K,V payload)"], lines)
    w_pod, w_eval = D["W"] / a.bw_pod, D["W"] / a.bw_eval
    print("    weight-read floor per decode step [DERIVED]: %.2f ms at %.3f TB/s (pod), %.2f ms at %.3f TB/s (evaluator)" % (
        1e3 * w_pod, a.bw_pod / 1e12, 1e3 * w_eval, a.bw_eval / 1e12))
    print("    BF16 KV read floor per decode step [DERIVED]: %.2f ms per 100K context tokens (pod), %.2f ms (evaluator)" % (
        1e3 * D["kv_bytes_bf16"] * 1e5 / a.bw_pod, 1e3 * D["kv_bytes_bf16"] * 1e5 / a.bw_eval))

    # --------------------------------------------------------------------------------------------- [4] floors
    print()
    print("=" * 110)
    print("[4] LOWER BOUNDS ON THE W03 MAKESPAN UNDER EXACT COMPUTATION")
    n_final = NREQ
    F_pf = U_x * F_dense_min + PAIRS_x * F_pair_min + n_final * ((F_dense_all - F_dense_min) + F_lm)
    order_books = sorted(bookL)
    Nref = Nmin
    G_other = sum(r["out"] for r in (stock["reqs"] if stock else R0["reqs"]))          # decode tokens (reference run)
    snl_src = stock if stock else R0
    SNL_ref = sum(q["inp"] * q["out"] for q in snl_src["reqs"] if not q["err"])
    F_dec_tok = F_dense_all + F_lm
    F_dec = G_other * F_dec_tok + SNL_ref * F_pair_all
    print("    prefill FLOPs (exact minimum): dense %.4e + attention %.4e + %d emitting rows %.2e = %.4e FLOP   [DERIVED]" % (
        U_x * F_dense_min, PAIRS_x * F_pair_min, n_final, n_final * ((F_dense_all - F_dense_min) + F_lm), F_pf))
    print("    dense share of the prefill FLOPs: %.1f%%; attention %.1f%%" % (
        100 * U_x * F_dense_min / F_pf, 100 * PAIRS_x * F_pair_min / F_pf))
    print("    decode FLOPs: %d tokens x %.2f GFLOP + %.4g token-context x %d FLOP = %.3e FLOP (%.1f%% of prefill)   [DERIVED;"
          " token counts MEASURED in %s]" % (G_other, F_dec_tok / 1e9, SNL_ref, F_pair_all, F_dec, 100 * F_dec / F_pf, snl_src["name"]))

    def jackson(p, q):
        """1 | delivery times | Cmax: serve in non-increasing q; returns (bound, last book, its tail)."""
        seq = sorted(p, key=lambda b: -q[b])
        t, best, arg = 0.0, 0.0, None
        for b in seq:
            t += p[b]
            if t + q[b] >= best:
                best, arg = t + q[b], b
        return best, arg, q[arg], t

    floors = []
    for gpu, bw in (("A100 40GB PCIe (evaluator)", a.bw_eval), ("A100-SXM4-80GB (pod)", a.bw_pod)):
        # H: strict. Leader chain: the summary of book b cannot start before its own prompt is prefilled, and all prompts
        # share one FLOP budget; after the last prompt, that book's summary still needs N steps of >= one weight read
        # + one read of its BF16 KV each. Everything else is assumed to cost no time (overlaps perfectly).
        p = {b: (bookL[b] * F_dense_min + bookL[b] * (bookL[b] + 1) / 2.0 * F_pair_min) / peak for b in order_books}
        q = {b: Nref[b] * (D["W"] + bookL[b] * D["kv_bytes_bf16"]) / bw for b in order_books}
        chain, last, tail, tp = jackson(p, q)
        flop_bound = (F_pf + F_dec) / peak
        H_strict = max(flop_bound, chain)
        # H+: kernels do not overlap (one stream): FLOP-bound work + bandwidth-bound work add up
        bw_work = (min(Nref.values()) * D["W"] + SNL_ref * D["kv_bytes_bf16"]) / bw
        H_serial = F_pf / peak + G_other * F_dec_tok / peak + bw_work
        floors.append((gpu, bw, F_pf / peak, flop_bound, chain, last, tail, H_strict, H_serial, bw_work, tp,
                       (D["W"] + bookL[last] * D["kv_bytes_bf16"]) / bw))
    rows = []
    for gpu, bw, tpf, fb, chain, last, tail, Hs, Hser, bww, tp10, tstep in floors:
        rows.append((gpu, "%.1f" % tpf, "%.1f" % fb, "%.1f (book %s last, tail %.1f s)" % (chain, last, tail),
                     "%.1f" % Hs, "%.3f" % (NREQ / Hs), "%.1f" % Hser, "%.3f" % (NREQ / Hser)))
    table(["GPU", "prefill FLOPs / peak s", "all FLOPs / peak s", "leader chain s (Jackson order)", "HARD FLOOR s",
           "QPS", "serial-kernel floor s", "QPS"], rows)
    print("    hard floor = max(all FLOPs / %.0f TFLOPS, best-order chain of [prefill of each summary prompt at the peak rate]"
          " + [decode chain of the last one: N steps x (weights + its BF16 KV) / HBM bandwidth]); N = shortest summary of"
          " that book over the BF16 reference runs" % a.peak_tflops)
    print("    serial-kernel floor = FLOPs / peak + (shortest summary x weights + every decode token's BF16 KV) / bandwidth:"
          " assumes FLOP-bound and bandwidth-bound kernels do not overlap in time (true for one CUDA stream; not physics)")
    H_eval = floors[0][7]
    tp10, tstep = floors[0][10], floors[0][11]
    last0 = floors[0][5]
    t_w_only = Nref[last0] * D["W"] / a.bw_eval
    print("    evaluator hard floor vs the %.2f QPS target (%.1f s): %+.1f%%; evaluator / pod bandwidth = %.1f%%" % (
        a.target_qps, target, 100 * (H_eval - target) / target, 100 * a.bw_eval / a.bw_pod))
    print("    evaluator card, weight read alone (KV bytes ignored, e.g. a compressed KV): tail %.1f s -> floor %.1f s (%.3f QPS)"
          % (t_w_only, tp10 + t_w_only, NREQ / (tp10 + t_w_only)))
    print("    evaluator card: the 10 summary prompts alone need %.1f s at the peak rate; a decode step of the last book costs"
          " >= %.2f ms; the floor stays above %.1f s as long as the last summary has more than %d tokens (shortest summary"
          " in any BF16 reference run: %d)" % (tp10, 1e3 * tstep, target, int((target - tp10) / tstep), min(Nref.values())))

    # practical floor: best measured kernel efficiency, perfect scheduling, unlimited KV memory
    print()
    b16 = DEC.get(os.path.basename(a.bf16_run.rstrip("/")))
    d0p, d1_int8 = dec0["d0"], dec0["d1"]
    d1_bf16 = b16["d1"] if b16 else 2 * d1_int8
    U_p, PAIRS_p = U_x, PAIRS_x
    kern = k0["a"] * U_p + k0["b"] * PAIRS_p
    rows = []
    PRACT, PRACT_parts = {}, {}
    cases = [
        ("pod card, int8 KV decode as measured (not exact)", k0, d0p, d1_int8, "MEASURED coefficients, %s" % R0["gpu"]),
        ("pod card, BF16 KV decode (exact; d1 of the stock run)", k0, d0p, d1_bf16, "MEASURED coefficients, %s" % R0["gpu"]),
        ("evaluator card, BF16 KV (exact), bandwidth-scaled decode", k0, d0p + (w_eval - w_pod), d1_bf16 * a.bw_pod / a.bw_eval,
         "DERIVED: weight-read part of d0 and d1 scaled by %.3f/%.3f; FLOP rate of the %s" % (a.bw_pod / 1e12, a.bw_eval / 1e12, R0["gpu"]))]
    # best measured kernel line on any other card (e.g. the A100 80GB PCIe pod), with that card's own decode fit
    og = [(KL[R["dir"]]["a"] * U_p + KL[R["dir"]]["b"] * PAIRS_p, R) for R in other_gpu if R["dir"] in KL and R["name"] in DEC]
    OG = None
    if og:
        _, Rb = min(og, key=lambda x: x[0])
        OG = (Rb, KL[Rb["dir"]], DEC[Rb["name"]])
        cases.append(("%s (%s), int8 KV decode as measured (not exact)" % (Rb["gpu"], Rb["name"]), OG[1], OG[2]["d0"], OG[2]["d1"],
                      "MEASURED coefficients, %s" % Rb["gpu"]))
        cases.append(("evaluator card, BF16 KV (exact): kernel line of the %s, bandwidth-scaled decode" % Rb["gpu"], OG[1],
                      d0p + (w_eval - w_pod), d1_bf16 * a.bw_pod / a.bw_eval,
                      "DERIVED: FLOP rate of the %s (%s); decode as in the row above it for the evaluator" % (Rb["gpu"], Rb["name"])))
    for label, kx, d0x, d1x, scale_note in cases:
        p = {b: kx["a"] * bookL[b] + kx["b"] * bookL[b] * (bookL[b] + 1) / 2.0 for b in order_books}
        q = {b: Nref[b] * (d0x + d1x * bookL[b] / 1e5) for b in order_books}
        chain, last, tail, tp = jackson(p, q)
        kv_other = d1x * (SNL_ref - Nref[last] * bookL[last]) / 1e5
        kern_x = kx["a"] * U_p + kx["b"] * PAIRS_p
        T = kern_x + tail + kv_other
        PRACT[label] = T
        PRACT_parts[label] = (tail, kv_other)
        rows.append((label, "%.1f" % kern_x, "%.1f (book %s, %d tok)" % (tail, last, Nref[last]), "%.1f" % kv_other,
                     "%.1f" % T, "%.3f" % (NREQ / T), scale_note))
    P_eval_pcie = PRACT[cases[-1][0]] if og else None
    table(["PRACTICAL FLOOR (best measured kernels, no stall, no recompute)", "prefill kernel s", "last summary chain s",
           "KV reads of all other decode tokens s", "makespan s", "QPS", "label"], rows)
    print("    prefill kernel = a*U + b*pairs on U = %d, pairs = %d; rows that name no other card use the main run's first-book"
          " line (a %.2f us, b %.3e)" % (U_p, PAIRS_p, k0["a"] * 1e6, k0["b"]))
    print("    no per-step overhead, no sprint/pacing steps, no warm-up, no API latency are included: this is a floor for the"
          " measured kernels, not a forecast")
    P_pod_exact = PRACT["pod card, BF16 KV decode (exact; d1 of the stock run)"]
    P_eval_exact = PRACT["evaluator card, BF16 KV (exact), bandwidth-scaled decode"]
    if OG:
        print("    'pod card' = %s (main run). Rows with the %s use that card's own first-book line (a %.2f us, b %.3e) and decode"
              " fit (d0 %.2f ms, d1 %.3f ms); its BF16 KV decode slope and its HBM bandwidth are NOT AVAILABLE" % (
                  R0["gpu"], OG[0]["gpu"], OG[1]["a"] * 1e6, OG[1]["b"], 1e3 * OG[2]["d0"], 1e3 * OG[2]["d1"]))
        print("    evaluator card: %.1f s (%.3f QPS) if it reaches the FLOP rate of the %s, %.1f s (%.3f QPS) with the FLOP rate"
              " measured on the %s; neither is a measurement of the evaluator card" % (
                  P_eval_exact, NREQ / P_eval_exact, R0["gpu"], P_eval_pcie, NREQ / P_eval_pcie, OG[0]["gpu"]))

    # ---------------------------------------------------------------------------------- [5] accounting model
    print()
    print("=" * 110)
    print("[5] ESTIMATE MODEL A (accounting): T = a*U_c + b*Pairs_c + o*n_pf + d0*n_do + d1*sum(N*L)/1e5 + w")
    print("    U_c prefill tokens incl. recomputation, Pairs_c their (q,k) pairs, n_pf prefill steps, n_do decode-only steps,")
    print("    sum(N*L) = output tokens x context of every request (each decode token reads its KV once, wherever it is emitted).")
    # ledger runs
    led = {}
    for lp in sorted(x for pat in a.ledgers.split(",") for x in glob.glob(os.path.join(ROOT, pat))):
        day = os.path.basename(os.path.dirname(lp))
        for line in open(lp):
            f = line.rstrip("\n").split("\t")
            if len(f) >= 7 and f[1] == "gate" and f[3] == "w03cold":
                led[(day, f[2])] = (f[4], f[5], f[6])
    cand = {}
    for (day, name), v in led.items():
        cand[(day, name)] = v
    for d in sorted(glob.glob(os.path.join(ROOT, "results/a100pod/*/*/gates_w03cold.json"))):
        key = (os.path.basename(os.path.dirname(os.path.dirname(d))), os.path.basename(os.path.dirname(d)))
        if key not in cand:
            g = json.load(open(d))
            cand[key] = (g.get("verdict", "?"), "NO LEDGER LINE", "gates_w03cold.json in the run dir")
    runs = []
    for (day, name), v in sorted(cand.items()):
        d = os.path.join(ROOT, "results/a100pod", day, name)
        R = read_run(d) if os.path.isdir(d) else None
        runs.append((day, name, v, R))

    def coeffs(R, A):
        """Totals-calibrated coefficients: a, b from the least squares over the tracked prefill steps, d1 from the
        decode-only fit; o_eff and d0_eff are then set so that the prefill-step total and the decode-only total of the
        calibration run are reproduced exactly (outlier steps and the warm-up are folded into them)."""
        dec = fit_decode(A)
        pf = fit_prefill_all(A, dec["d1"])
        k = fit_first_book(A)
        n_do = A["n"]["blk_full"] + A["n"]["blk_free"] + A["n"]["free"]
        d_meas = A["T"]["blk_full"] + A["T"]["blk_free"] + A["T"]["free"]
        ctx_do = sum(cx for r, (na, cx) in zip(A["w"], A["ctx"]) if r[2] <= 0 and r[4] > 0)
        d0e = (d_meas - dec["d1"] * ctx_do / 1e5) / n_do
        oe = (A["T"]["pf"] - pf["a"] * A["U_c"] - pf["b"] * A["pairs_c"] - dec["d1"] * (A["SNL"] - ctx_do) / 1e5) / A["n"]["pf"]
        return {"a": pf["a"], "b": pf["b"], "o_fit": pf["o"], "o": oe, "d0_fit": dec["d0"], "d0": d0e, "d1": dec["d1"],
                "w": R["dur"] - d_meas - A["T"]["pf"], "rmse": pf["rmse"], "n": pf["n"],
                "ka": k["a"] if k else pf["a"], "kb": k["b"] if k else pf["b"]}

    def kgen(R):
        fam = family(R)
        if fam == "I14" and R["feats"].get("HERMES_PTH_LLDCE") != "1":
            fam = "I14old"
        if R["gpu"] and R["gpu"] != R0["gpu"]:
            fam += " @ " + R["gpu"]                       # coefficients are per card: another GPU is another class
        return fam

    C = {"I14": coeffs(R0, A0)}
    fp8 = read_run(a.fp8_cal) if os.path.exists(os.path.join(ROOT, a.fp8_cal, "server.log")) else None
    if fp8:
        C["FP8SEG"] = coeffs(fp8, account(fp8, prefix))
    cal_name = {"I14": R0["name"], "FP8SEG": fp8["name"] if fp8 else None}
    table(["family", "calibration run", "a us/tok", "b s/pair", "o ms/prefill step (fit -> totals)", "d0 ms (fit -> totals)",
           "d1 ms/100K", "w s", "prefill-step rmse s", "steps"],
          [(f, cal_name[f], "%.2f" % (c["a"] * 1e6), "%.3e" % c["b"], "%.1f -> %.1f" % (c["o_fit"] * 1e3, c["o"] * 1e3),
            "%.2f -> %.2f" % (c["d0_fit"] * 1e3, c["d0"] * 1e3), "%.3f" % (c["d1"] * 1e3), "%.2f" % c["w"], "%.3f" % c["rmse"],
            c["n"]) for f, c in C.items()])
    print("    a, b, o(fit): least squares over the tracked prefill steps of the calibration run (dt - d1*ctx_dec = o + a*n + b*pairs);")
    print("    d0(fit), d1: decode-only steps without outliers. 'totals': o and d0 re-set so that the calibration run's prefill-step")
    print("    and decode-only totals are reproduced (so the calibration run is exact by construction); w = client makespan - step time.")

    def predict(c, A, n_do=None, level="expected"):
        if n_do is None:
            n_do = A["n"]["blk_full"] + A["n"]["blk_free"] + A["n"]["free"]
        if level == "optimistic":                         # kernel line of the first book, no per-step overhead, robust d0
            return c["ka"] * A["U_c"] + c["kb"] * A["pairs_c"] + c["d0_fit"] * n_do + c["d1"] * A["SNL"] / 1e5
        return (c["a"] * A["U_c"] + c["b"] * A["pairs_c"] + c["o"] * A["n"]["pf"] + c["d0"] * n_do
                + c["d1"] * A["SNL"] / 1e5 + c["w"])

    rows, errs = [], {}
    ACC = {}
    for day, name, v, R in runs:
        tag = "%s/%s" % (day[4:], name)
        if R is None or R["dur"] is None:
            rows.append((tag, "-", "-", v[0] if v[1] != "GATE_ERROR" else "GATE_ERROR", "-", "-", "-", "-", "-", "-", "-", "-",
                         "NOT AVAILABLE: no result files (%s)" % v[2][:40]))
            continue
        fam, kg = family(R), kgen(R)
        k3 = "+K3" if R["feats"].get("HERMES_KVC") == "1" else ""
        A = account(R, prefix) if R["steps"] else None
        if A is None:
            rows.append((tag, kg + k3, R["gpu"], v[0], "%.4f" % R["qps"], "%.1f" % R["dur"], "-", "-", "-", "-", "-", "-",
                         "NOT AVAILABLE: no step trace in server.log"))
            continue
        ACC[(day, name)] = (R, A)
        n_do = A["n"]["blk_full"] + A["n"]["blk_free"] + A["n"]["free"]
        base = (tag, kg + k3, R["gpu"], v[0], "%.4f" % R["qps"], "%.1f" % R["dur"], "%.0fK" % (A["U_c"] / 1e3),
                A["n"]["pf"], n_do, "%.1f" % A["T"]["pf"], "%.1f" % (A["T"]["blk_full"] + A["T"]["blk_free"]))
        if fam in C and R["errors"] == 0:
            T = predict(C[fam], A)
            e = 100.0 * (T - R["dur"]) / R["dur"]
            note = "calibration run (exact by construction)" if name == cal_name[fam] else ""
            if name != cal_name[fam]:
                errs.setdefault(kg, []).append((tag, e))
            if kg.startswith("I14old"):
                note += " older kernels (no LL-DCE on the I-14 path)"
            if "@" in kg:
                note += " other GPU: coefficients are from the %s" % R0["gpu"]
            if A["untracked"] > 0.05 * A["U_c"]:
                note += " recompute %.0fK tok, depth unknown" % (A["untracked"] / 1e3)
            rows.append(base + ("%.1f (%+.1f%%)" % (T, e), note.strip()))
        elif fam == "FP8" and R["errors"] == 0 and "FP8SEG" in C:
            cs = coeffs(R, A)                               # its own prefill kernel (single run of that kernel line)
            cs.update({k: C["FP8SEG"][k] for k in ("d0", "d1", "w")})
            T = predict(cs, A)
            e = 100.0 * (T - R["dur"]) / R["dur"]
            errs.setdefault("FP8 (no SEG-FA2, no K3)", []).append((tag, e))
            rows.append(base + ("%.1f (%+.1f%%)" % (T, e), "prefill coefficients from this run itself (only run of its "
                                "kernel line); d0, d1, w from the FP8SEG row: tests the decode/stall terms only"))
        else:
            why = {"STOCK": "stock engine (no S3/S6: concurrent prefill, the depth tracker is not valid)",
                   "OTHER": "only run of its kernel line"}.get(fam, "errors in the run")
            rows.append(base + ("NOT MODELLED", why + ("; %d failed requests" % R["errors"] if R["errors"] else "")))
    table(["run", "kernels", "GPU", "gate", "QPS", "makespan s", "U_c", "n_pf", "n_do", "prefill-step s", "blocked s",
           "model A s (error)", "note"], rows)
    band = {}
    for kg in sorted(errs):
        es = [abs(e) for _, e in errs[kg]]
        worst = max(errs[kg], key=lambda x: abs(x[1]))
        band[kg] = (min(e for _, e in errs[kg]), max(e for _, e in errs[kg]))
        print("    model A, %-24s out-of-sample %2d runs: mean |error| %4.1f%%, median %4.1f%%, worst %+5.1f%% (%s), bias %+5.1f%%" % (
            kg, len(es), sum(es) / len(es), median(es), worst[1], worst[0], sum(e for _, e in errs[kg]) / len(es)))
    print("    GPU column = pod.json of each run (24 GiB launcher cap on all); none is on the evaluator's A100 40GB PCIe.")
    print("    blocked s = decode-only steps while requests wait. Failed/INVALID runs are kept; gate = verdict against w03cold.")
    lo, hi = band.get("I14", (0.0, 0.0))
    c14 = C["I14"]
    exp0 = predict(c14, A0)
    print("    three levels of model A for the main run's parameters: optimistic %.1f s (first-book kernel line a %.2f us,"
          " b %.3e, no per-step overhead, d0 %.2f ms) | expected %.1f s | conservative %.1f s (expected / (1 - worst"
          " under-prediction %.1f%% on the same kernels))" % (predict(c14, A0, level="optimistic"), c14["ka"] * 1e6, c14["kb"],
                                                              c14["d0_fit"] * 1e3, exp0, exp0 / (1 + min(lo, 0.0) / 100.0), -min(lo, 0.0)))

    # --------------------------------------------------------------------------------------- [6] simulator
    print()
    print("=" * 110)
    print("[6] ESTIMATE MODEL B (step simulator: KV-pool capacity + TPOT pacing + sprint), I-14 runs")
    c0 = dict(c14)
    print("    coefficients = model A's I14 row (totals-calibrated); pool blocks from the run's log; kappa, overcommit, sprint")
    print("    from the run's feature flags; book order and output lengths = the run's own [MEASURED]. Recomputation beyond the")
    print("    block-granular minimum is an INPUT (U_c measured - simulated, priced at a + b x mean depth); nothing else is tuned.")
    rows, serr = [], {}

    def run_sim(R, A, cap="log", **over):
        f = R["feats"]
        blk = R["blk"] or 1088
        capb = (R["pool_blocks"] or int((R["pool_tokens"] or 350232) / blk)) if cap == "log" else cap
        kw = dict(blk=blk, kappa=float(f.get("HERMES_SLO_KAPPA", 4.5)), overcommit=f.get("HERMES_SLO_OVERCOMMIT") == "1",
                  sprint=int(f.get("HERMES_SLO_SPRINT", 0)), max_chunk=A["w"][0][2])
        kw.update(over)
        S = simulate(sim_books(A, blk), c0, capb, **kw)
        dU = max(0.0, A["U_c"] - S["U"])
        S["rec"] = dU * (c0["a"] + c0["b"] * A["dbar"])
        S["Ttot"] = S["T"] + c0["w"] + S["rec"]
        S["cap"] = capb
        return S

    for (day, name), (R, A) in sorted(ACC.items()):
        if family(R) != "I14" or R["errors"] != 0:
            continue
        f = R["feats"]
        S = run_sim(R, A)
        e = 100.0 * (S["Ttot"] - R["dur"]) / R["dur"]
        if name != R0["name"]:
            serr.setdefault(kgen(R), []).append((name, e))
        n_do = A["n"]["blk_full"] + A["n"]["blk_free"] + A["n"]["free"]
        rows.append(("%s/%s" % (day[4:], name), kgen(R), f.get("HERMES_SLO_KAPPA"),
                     "on" if f.get("HERMES_SLO_OVERCOMMIT") == "1" else "off", S["cap"], "%.1f" % R["dur"],
                     "%.1f (%+.1f%%)" % (S["Ttot"], e), "%d / %d" % (A["n"]["pf"], S["n_pf"]),
                     "%d / %d" % (n_do, S["n_stall_mem"] + S["n_stall_pace"] + S["n_sprint"] + S["n_tail"]),
                     "%.1f / %.1f" % (A["T"]["pf"], S["P"] + S["rec"]),
                     "%.1f / %.1f" % (A["T"]["blk_full"] + A["T"]["blk_free"], S["stall_mem"] + S["stall_pace"] + S["sprint"]),
                     "%.1f / %.1f" % (A["T"]["free"], S["tail"]), "%.0fK" % ((A["U_c"] - S["U"]) / 1e3)))
    table(["run", "kernels", "kappa", "overcommit", "pool blocks", "measured s", "model B s (error)", "n_pf meas/sim",
           "n_do meas/sim", "prefill s meas/sim", "blocked s meas/sim", "tail s meas/sim", "recompute input"], rows)
    sband = 0.0
    for kg in sorted(serr):
        es = [abs(e) for _, e in serr[kg]]
        worst = max(serr[kg], key=lambda x: abs(x[1]))
        if kg == "I14":
            sband = max(es)
        print("    model B, %-24s out-of-sample %d runs: mean |error| %.1f%%, worst %+.1f%% (%s), bias %+.1f%%" % (
            kg, len(es), sum(es) / len(es), worst[1], worst[0], sum(e for _, e in serr[kg]) / len(es)))
    print("    the calibration run (%s) is NOT exact for model B (the schedule is simulated): its error is in its row." % R0["name"])
    print("    TTFT validity is not modelled; TPOT validity only as the final mean TPOT against 10x the model's own single step.")

    # ----------------------------------------------------------------------------- [7] KV stall removed
    print()
    print("=" * 110)
    print("[7] SCENARIO: THE KV-CAPACITY STALL IS REMOVED, EVERYTHING ELSE STAYS   (main run: %s, %.2f s, %.4f QPS)" % (
        R0["name"], R0["dur"], R0["qps"]))
    T0, n0, tk0 = A0["T"], A0["n"], A0["tok"]
    rest = R0["dur"] - T0["pf"] - T0["blk_full"] - T0["blk_free"] - T0["free"]
    table(["phase of the main run [MEASURED step trace]", "steps", "wall s", "share", "prefill tok", "decode tok"],
          [("steps with prefill", n0["pf"], "%.1f" % T0["pf"], "%.1f%%" % (100 * T0["pf"] / R0["dur"]), int(A0["U_c"]), tk0["pf"]),
           ("decode-only, requests waiting, pool >= %.0f%% full (KV stall)" % (100 * KV_FULL[0]), n0["blk_full"], "%.1f" % T0["blk_full"],
            "%.1f%%" % (100 * T0["blk_full"] / R0["dur"]), 0, tk0["blk_full"]),
           ("decode-only, requests waiting, pool < %.0f%% (sprint / pacing / restore)" % (100 * KV_FULL[0]), n0["blk_free"], "%.1f" % T0["blk_free"],
            "%.1f%%" % (100 * T0["blk_free"] / R0["dur"]), 0, tk0["blk_free"]),
           ("decode-only, nothing waiting (tail)", n0["free"], "%.1f" % T0["free"], "%.1f%%" % (100 * T0["free"] / R0["dur"]), 0, tk0["free"]),
           ("not in the step trace (API, client)", "-", "%.1f" % rest, "%.1f%%" % (100 * rest / R0["dur"]), 0, 0)])
    ctx_full = sum(cx for r, (na, cx) in zip(A0["w"], A0["ctx"]) if classify(r) == "blk_full")
    print("    the %d KV-stall steps emitted %d tokens (%.2f per step); those tokens still have to be emitted and to read their"
          " KV (%.1f s at d1); what can disappear is the per-step cost, %.1f s, if they ride in steps that exist anyway" % (
              n0["blk_full"], tk0["blk_full"], tk0["blk_full"] / max(1, n0["blk_full"]), c14["d1"] * ctx_full / 1e5,
              c14["d0"] * n0["blk_full"]))
    n_do0 = n0["blk_full"] + n0["blk_free"] + n0["free"]
    A1 = predict(c14, A0, n_do=n_do0 - n0["blk_full"])
    A2 = predict(c14, A0, n_do=n0["free"])
    S_cap = run_sim(R0, A0)
    S_inf = run_sim(R0, A0, cap=None)
    S_np = run_sim(R0, A0, cap=None, pace=False)
    B1 = R0["dur"] * S_inf["Ttot"] / S_cap["Ttot"]
    B2 = R0["dur"] * S_np["Ttot"] / S_cap["Ttot"]
    table(["variant", "makespan s", "QPS"], [
        ("A1 model A: n_do minus the %d KV-stall steps (their tokens ride in existing steps); other blocked steps stay" % n0["blk_full"],
         "%.1f" % A1, "%.3f" % (NREQ / A1)),
        ("A2 model A: n_do = tail only (every blocked decode-only step absorbed)", "%.1f" % A2, "%.3f" % (NREQ / A2)),
        ("B1 model B: pool unlimited, same controller (kappa pacing, sprint); x measured/simulated base (%.1f/%.1f)" % (
            R0["dur"], S_cap["Ttot"]), "%.1f" % B1, "%.3f" % (NREQ / B1)),
        ("B2 model B: pool unlimited, no TPOT pacing (always full chunks); same scaling", "%.1f" % B2, "%.3f" % (NREQ / B2))])
    for nm, S in (("base (pool %s blocks)" % S_cap["cap"], S_cap), ("pool unlimited", S_inf), ("pool unlimited, no pacing", S_np)):
        print("    model B %-26s %.1f s unscaled: prefill %.1f s in %d steps, memory stall %.1f, pacing stall %.1f, sprint %.1f,"
              " tail %.1f (%d steps); requests whose final TPOT exceeds 10x the single-run step: %d" % (
                  nm + ":", S["Ttot"], S["P"], S["n_pf"], S["stall_mem"], S["stall_pace"], S["sprint"], S["tail"], S["n_tail"], S["viol"]))
    lv = {"optimistic": min(A2, B2), "expected": 0.5 * (A1 + B1), "conservative": min(R0["dur"], max(A1, B1) * (1 + sband / 100.0))}
    table(["KV STALL REMOVED -- level", "makespan s", "QPS", "vs measured", "definition"],
          [("optimistic", "%.1f" % lv["optimistic"], "%.3f" % (NREQ / lv["optimistic"]), "%+.0f%% QPS" % (100 * (R0["dur"] / lv["optimistic"] - 1)),
            "min(A2, B2); B2 has %d requests over the 10x TPOT line in the model: an upper limit of the gain, not a VALID schedule" % S_np["viol"]),
           ("expected", "%.1f" % lv["expected"], "%.3f" % (NREQ / lv["expected"]), "%+.0f%% QPS" % (100 * (R0["dur"] / lv["expected"] - 1)), "mean(A1, B1)"),
           ("conservative", "%.1f" % lv["conservative"], "%.3f" % (NREQ / lv["conservative"]), "%+.0f%% QPS" % (100 * (R0["dur"] / lv["conservative"] - 1)),
            "max(A1, B1) x (1 + %.1f%%: worst out-of-sample |error| of model B on the same kernels), capped at the measured run" % sband)])
    print("    the unlimited-pool case keeps every summary's KV resident: NOT feasible under 24 GiB with exact KV; it is the"
          " hypothetical the question asks for. Runs with K3 (approximate KV eviction, FP8 line) still show 36-47 s of blocked"
          " decode-only time (table in [5]).")

    # ------------------------------------------------------------------------------------ [8] what for target
    print()
    print("=" * 110)
    print("[8] WHAT WOULD HAVE TO BE TRUE FOR %.2f QPS (makespan <= %.1f s)" % (a.target_qps, target))
    gpu, bw, tpf, fb, chain, last, tail, Hs, Hser, bww, tp10, tstep = floors[0]
    need_rate = tp10 * peak / max(1e-9, target - tail)
    print("    evaluator card, exact: the last summary's chain needs >= %.1f s after the last summary prompt -> the 10 summary"
          " prompts must be prefilled in %.1f s -> %.0f TFLOPS sustained = %.1f%% of the %.0f TFLOPS peak (measured over the"
          " main run's prefill steps: %.0f TFLOPS, %.1f%%)" % (
              tail, target - tail, need_rate / 1e12, 100 * need_rate / peak, a.peak_tflops,
              F_run_min / A0["T"]["pf"] / 1e12, 100 * F_run_min / A0["T"]["pf"] / peak))
    print("    hard floor %.1f s = %.3f QPS; practical floor (pod card, exact KV) %.1f s = %.3f QPS; (evaluator card, scaled)"
          " %.1f s = %.3f QPS" % (H_eval, NREQ / H_eval, P_pod_exact, NREQ / P_pod_exact, P_eval_exact, NREQ / P_eval_exact))
    print("    the target is %.2fx the practical ceiling of the pod card, %.2fx that of the evaluator card%s, %.2fx the measured"
          " best valid run" % (a.target_qps * P_pod_exact / NREQ, a.target_qps * P_eval_exact / NREQ,
                               " (%.2fx with the FLOP rate of the %s)" % (a.target_qps * P_eval_pcie / NREQ, OG[0]["gpu"]) if OG else "",
                               a.target_qps / R0["qps"]))
    # at measured kernel efficiency: how much of the exact prefill work would have to disappear
    fixed = P_pod_exact - kern                           # chain tail + KV reads at the practical floor (pod card)
    fixed_eval = P_eval_exact - kern
    frac = (target - fixed) / kern
    dense_only = k0["a"] * U_p
    print("    at the measured kernel line (pod): prefill kernel %.1f s (dense %.1f + attention %.1f); with the practical-floor"
          " decode cost (%.1f s) the kernel time must drop to %.1f s = %.0f%% of today's, i.e. %.0f%% of the exact prefill work"
          " must not be executed" % (kern, dense_only, kern - dense_only, fixed, target - fixed, 100 * frac, 100 * (1 - frac)))
    print("    removing ALL prefill attention (not exact) leaves dense %.1f s + %.1f s = %.1f s -> %s the target" % (
        dense_only, fixed, dense_only + fixed, "meets" if dense_only + fixed <= target else "still misses"))
    eff_need = F_pf / (target - fixed) / peak
    print("    or, keeping all exact FLOPs: kernels at %.0f%% of the tensor-core peak for dense AND attention together"
          " (today %.1f%% / %.1f%%)" % (100 * eff_need, 100 * eff_d, 100 * eff_a))
    e_run = F_run_min / A0["T"]["pf"] / peak
    e_line = F_pf / kern / peak
    rows = []
    erows = [("whole run today, %s (%.1f%%)" % (R0["gpu"], 100 * e_run), e_run),
             ("first-book kernel line today, %s (%.1f%%)" % (R0["gpu"], 100 * e_line), e_line)]
    if OG:
        Ag = ACC3[OG[0]["dir"]]
        e_og = (Ag["U_c"] * F_dense_min + Ag["pairs_c"] * F_pair_min) / Ag["T"]["pf"] / peak
        e_ogl = F_pf / (OG[1]["a"] * U_p + OG[1]["b"] * PAIRS_p) / peak
        erows = [("whole run, %s, %s (%.1f%%)" % (OG[0]["gpu"], OG[0]["name"], 100 * e_og), e_og),
                 ("first-book kernel line, %s (%.1f%%)" % (OG[0]["gpu"], 100 * e_ogl), e_ogl)] + erows
    for lab, e in erows + [("80%", 0.8), ("90%", 0.9), ("100% (datasheet peak, never idle)", 1.0)]:
        cells = []
        for fx in (tail, fixed, fixed_eval):
            f = 1.0 - (target - fx) * e * peak / F_pf
            cells.append("%.0f%%" % (100 * f) if f > 0 else "0 (target met)")
        rows.append((lab, "%.0f" % (e * a.peak_tflops)) + tuple(cells))
    table(["sustained prefill rate (share of %.0f TFLOPS)" % a.peak_tflops, "TFLOPS",
           "share of the exact prefill FLOPs that must NOT be executed: decode cost = hard minimum (%.1f s, evaluator)" % tail,
           "decode cost = practical, pod card (%.1f s)" % fixed, "decode cost = practical, evaluator-scaled (%.1f s)" % fixed_eval], rows)
    print("    [DERIVED] share f solves (1 - f) x F_prefill / rate + decode cost = %.1f s, F_prefill = %.4e FLOP (exact minimum)" % (target, F_pf))

    # ----------------------------------------------------------------------- [9] vs the existing estimate
    print()
    print("=" * 110)
    print("[9] DIFFERENCES VS THE EXISTING ESTIMATE (read only after [1]-[8] were fixed)")

    def dpc(mine, theirs):
        return "%+.1f%%" % (100.0 * (mine - theirs) / theirs) if theirs else "-"

    ex = {}
    ex_path = os.path.join(ROOT, a.existing_floor)
    if os.path.exists(ex_path):
        try:
            import subprocess
            out = subprocess.run([sys.executable, ex_path, os.path.join(ROOT, a.run), "--model", a.model_dir],
                                 capture_output=True, text=True, timeout=300).stdout
            m = re.search(r"engine-prefilled tokens ([\d.]+)M", out)
            ex["tok"] = float(m.group(1)) * 1e6 if m else None
            m = re.search(r"attention q-k pairs ([\d.]+)G", out)
            ex["pairs"] = float(m.group(1)) * 1e9 if m else None
            m = re.search(r"FLOPs: dense projections\+MLP ([\d.]+) PF, full attention ([\d.]+) PF \(([\d.]+) with LL-DCE\), GDN core ~([\d.]+) PF", out)
            if m:
                ex["F_dense"], ex["F_attn8"], ex["F_attn"], ex["F_gdn"] = [float(x) * 1e15 for x in m.groups()]
            m = re.search(r"lower bound \(prefill\): dense ([\d.]+) s \+ attention ([\d.]+) s \+ GDN ([\d.]+) s = ([\d.]+) s", out)
            if m:
                ex["t_dense"], ex["t_attn"], ex["t_gdn"], ex["t_pf"] = [float(x) for x in m.groups()]
            m = re.search(r"longest output (\d+) tokens -> sequential decode floor ([\d.]+) s", out)
            if m:
                ex["N_long"], ex["t_dec"] = int(m.group(1)), float(m.group(2))
        except Exception as e:                            # the comparison is optional; the audit above does not depend on it
            print("    existing floor script could not be run: %s" % e)
    rep = {}
    rp = os.path.join(ROOT, a.existing_report)
    if os.path.exists(rp):
        txt = open(rp, errors="replace").read()
        m = re.search(r"\*\*~(\d+) s \(~([\d.]+) req/s\) is the exact-computation floor", txt)
        if m:
            rep["pract"], rep["pract_qps"] = float(m.group(1)), float(m.group(2))
        m = re.search(r"([\d.]+) s with the pool >= (\d+) % used \+ ([\d.]+) s below", txt)
        if m:
            rep["full"], rep["th"], rep["free"] = float(m.group(1)), float(m.group(2)) / 100.0, float(m.group(3))

    def jload(p):
        p = os.path.join(ROOT, p)
        return json.load(open(p)) if os.path.exists(p) else None

    name0 = R0["name"]
    pcm = (jload("profiling/analysis/prefill_chunk_model.json") or {}).get(name0)
    dsm = jload("profiling/analysis/%s/decode_step_model.json" % name0)
    simc = jload("profiling/analysis/sim_calibration.json")
    rows = []
    na = "NOT AVAILABLE"
    if ex.get("t_pf"):
        mine_pf = F_pf / peak
        rows.append(("prefill at %.0f TFLOPS, s" % a.peak_tflops, "%.1f" % ex["t_pf"], "%.1f" % mine_pf, dpc(mine_pf, ex["t_pf"]),
                     "existing = work THIS run executed (incl. recomputation, all 32 layers for every row); mine = minimum exact work"))
        rows.append(("  prefill tokens", "%.4fM" % (ex["tok"] / 1e6), "%.4fM" % (U_x / 1e6), dpc(U_x, ex["tok"]),
                     "existing: step-trace total incl. block-granular recompute; mine: %s" % U_label))
        if ex.get("F_dense") and ex.get("tok"):
            rows.append(("  dense GFLOP per prompt token", "%.3f" % (ex["F_dense"] / ex["tok"] / 1e9), "%.3f" % (F_dense_min / 1e9),
                         dpc(F_dense_min, ex["F_dense"] / ex["tok"]),
                         "mine drops the last layer's MLP, q/o projections for rows that emit nothing (exact, = LL-DCE)"))
            rows.append(("  dense PFLOP", "%.2f" % (ex["F_dense"] / 1e15), "%.2f" % (U_x * F_dense_min / 1e15),
                         dpc(U_x * F_dense_min, ex["F_dense"]), "product of the two rows above"))
        if ex.get("pairs"):
            rows.append(("  causal (q,k) pairs per layer", "%.2fG" % (ex["pairs"] / 1e9), "%.2fG" % (PAIRS_x / 1e9), dpc(PAIRS_x, ex["pairs"]),
                         "existing apportions what the engine recomputed (%.0f tok per follow-up, block-granular) at full depth; "
                         "this audit's count has %.0f tok per follow-up" % ((ex["tok"] - sum(bookL.values())) / float(NREQ - len(bookL)),
                                                                             (U_x - sum(bookL.values())) / float(NREQ - len(bookL)))))
        if ex.get("F_attn"):
            rows.append(("  attention PFLOP (7 of 8 layers)", "%.2f" % (ex["F_attn"] / 1e15), "%.2f" % (PAIRS_x * F_pair_min / 1e15),
                         dpc(PAIRS_x * F_pair_min, ex["F_attn"]), "same FLOP per pair (%d); difference = pairs" % F_pair_min))
        if ex.get("F_gdn") is not None:
            rows.append(("  GDN recurrence PFLOP", "%.3f" % (ex["F_gdn"] / 1e15), "0 (not counted)", "-",
                         "existing adds a chunked-delta-rule estimate (%.1f s); mine leaves it out to keep the bound low" % ex.get("t_gdn", 0.0)))
        rows.append(("hard floor incl. the decode chain, s (evaluator card)",
                     "not combined (prefill %.1f; longest output %s x weights / 2.039 TB/s = %s s printed separately)" % (
                         ex["t_pf"], ex.get("N_long", "?"), ex.get("t_dec", "?")),
                     "%.1f" % H_eval, dpc(H_eval, ex["t_pf"]),
                     "mine: best-order chain, shortest BF16-reference summary (%d tok), weights + BF16 KV per step at 1.555 TB/s" % Nref[last]))
    else:
        rows.append(("prefill at peak (existing script)", na, "%.1f" % (F_pf / peak), "-", "existing script not found or not parsed"))
    if rep.get("pract"):
        rows.append(("floor at this build's kernels, s (pod card)", "~%.0f (%.2f req/s)" % (rep["pract"], rep["pract_qps"]),
                     "%.1f int8 KV / %.1f BF16 KV" % (PRACT["pod card, int8 KV decode as measured (not exact)"], P_pod_exact),
                     "%s / %s" % (dpc(PRACT["pod card, int8 KV decode as measured (not exact)"], rep["pract"]), dpc(P_pod_exact, rep["pract"])),
                     "existing: ~125-128 s prefill + 15-18 s last summary; mine: %.1f s prefill + %.1f s shortest last summary + "
                     "KV reads of the other decode tokens" % (kern, PRACT_parts["pod card, int8 KV decode as measured (not exact)"][0])))
        rows.append(("same on the evaluator card, s", "not stated", "%.1f" % P_eval_exact, dpc(P_eval_exact, rep["pract"]),
                     "mine scales the weight read and the KV read by 2.039/1.555 (decode is bandwidth-bound); FLOP rate assumed equal"))
    if pcm:
        rows.append(("prefill kernel rate, context-independent part, TFLOPS", "%.1f" % pcm["linear_TFLOPS_incl_gdn"], "%.1f" % (F_dense_min / k0["a"] / 1e12),
                     dpc(F_dense_min / k0["a"] / 1e12, pcm["linear_TFLOPS_incl_gdn"]),
                     "existing: all-layer dense FLOPs, chunk constant includes the in-chunk attention; mine: min-exact FLOPs, in-chunk pairs in b"))
        rows.append(("prefill kernel rate, attention, TFLOPS (7 layers)", "%.1f" % pcm["attn_TFLOPS_7of8_layers"], "%.1f" % (F_pair_min / k0["b"] / 1e12),
                     dpc(F_pair_min / k0["b"] / 1e12, pcm["attn_TFLOPS_7of8_layers"]), "same data, same slope"))
    if dsm:
        rows.append(("decode-only step, fixed part ms", "%.2f" % dsm["fixed_ms"], "%.2f" % (1e3 * dec0["d0"]), dpc(1e3 * dec0["d0"], dsm["fixed_ms"]),
                     "existing fits a third term (%.3f ms per decoding request), collinear with context" % dsm.get("ms_per_seq", 0.0)))
        rows.append(("decode-only step, ms per 100K context", "%.3f" % dsm["ms_per_100k_ctx"], "%.3f" % (1e3 * dec0["d1"]),
                     dpc(1e3 * dec0["d1"], dsm["ms_per_100k_ctx"]), "see the check below: both reproduce the measured step means"))
        for n, v in sorted((dsm.get("by_n") or {}).items()):
            if v["steps"] < 100:
                continue
            th = dsm["fixed_ms"] + dsm["ms_per_100k_ctx"] * v["mean_ctx_k"] / 100.0 + dsm.get("ms_per_seq", 0.0) * int(n)
            mi = 1e3 * (dec0["d0"] + dec0["d1"] * v["mean_ctx_k"] / 100.0)
            rows.append(("  step ms at n=%s, ctx %.0fK (measured mean %.2f)" % (n, v["mean_ctx_k"], v["mean_ms"]), "%.2f" % th, "%.2f" % mi, dpc(mi, th), "prediction check"))
    if rep.get("full"):
        def split(th):
            f = sum(r[1] for r in A0["w"] if r[2] <= 0 and r[4] > 0 and r[7] > 0 and r[8] is not None and r[8] >= th)
            return f, T0["blk_full"] + T0["blk_free"] - f
        f_m, g_m = split(KV_FULL[0])
        f_t, g_t = split(rep["th"])
        rows.append(("blocked decode-only time, pool full / not full, s", "%.1f / %.1f (pool >= %.0f%%)" % (rep["full"], rep["free"], 100 * rep["th"]),
                     "%.1f / %.1f (pool >= %.0f%%)" % (f_m, g_m, 100 * KV_FULL[0]), "%s / %s" % (dpc(f_m, rep["full"]), dpc(g_m, rep["free"])),
                     "threshold only: at %.0f%% my classifier gives %.1f / %.1f; the total %.1f s is the same" % (
                         100 * rep["th"], f_t, g_t, T0["blk_full"] + T0["blk_free"])))
    if simc:
        wi = simc.get("whatif", {})
        px2 = next((v for k, v in wi.items() if k.startswith("pool x2")), None)
        if px2:
            rows.append(("KV capacity what-if, s", "%.1f (pool x2; blocked %.1f s left)" % (px2["span"], px2["blocked"]),
                         "%.1f (pool unlimited, same controller = B1); expected level %.1f" % (B1, lv["expected"]),
                         "%s / %s" % (dpc(B1, px2["span"]), dpc(lv["expected"], px2["span"])),
                         "different what-ifs (x2 vs unlimited); existing has no 'stall fully removed' case; both keep kappa pacing"))
        ck = (simc.get("check") or {}).get("w03-v122oc-k4")
        mine_k4 = next((e for n, e in serr.get("I14", []) if n == "w03-v122oc-k4"), None)
        if ck and ck.get("sim_span") and mine_k4 is not None:
            rows.append(("simulator error on the kappa-4 run", "%+.1f%%" % (100 * (ck["sim_span"] - ck["meas_span"]) / ck["meas_span"]),
                         "%+.1f%%" % mine_k4, "-", "both simulators under-predict the cost of tighter pacing (same weakness)"))
    table(["quantity", "existing estimate", "this audit", "difference", "reason"], rows)
    print("    existing = %s (run now on the same run dir), %s, profiling/analysis/{prefill_chunk_model,sim_calibration}.json,"
          " profiling/analysis/%s/decode_step_model.json" % (a.existing_floor, a.existing_report, name0))

    print()
    print("SUMMARY: hard floor %.1f s (%.3f QPS) | practical floor %.1f s pod / %.1f s evaluator-scaled (%.3f / %.3f QPS)%s |"
          " KV stall removed: %.0f / %.0f / %.0f s (%.3f / %.3f / %.3f QPS) | measured best valid %.2f s (%.4f QPS, %s)" % (
              H_eval, NREQ / H_eval, P_pod_exact, P_eval_exact, NREQ / P_pod_exact, NREQ / P_eval_exact,
              " / %.1f s (%.3f QPS) evaluator with the %s FLOP rate" % (P_eval_pcie, NREQ / P_eval_pcie, OG[0]["gpu"]) if OG else "",
              lv["optimistic"], lv["expected"], lv["conservative"], NREQ / lv["optimistic"], NREQ / lv["expected"],
              NREQ / lv["conservative"], R0["dur"], R0["qps"], R0["gpu"]))


if __name__ == "__main__":
    main()

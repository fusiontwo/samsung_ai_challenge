#!/usr/bin/env python3
"""Fluid model of a W03 burst (the 60 official requests at t = 0) on the MEASURED costs of the staged v1.3.0
(A100 80GB PCIe, 2026-12-10): how much can the ORDER in which the books are prefilled change the makespan when every
first token has to meet its TTFT limit (10x the cold single-run reference)?

Model: prefill is serial (7,616-token chunks, 0.588 s + 0.516 s per 100K tokens of context); a decode-only step is
15.7 ms for any number of rows; the KV pool holds P tokens and a summary keeps its book resident until it ends; while a
prefill runs every active summary gets a token every L seconds (banking) and the prefill gets the rest of the time;
when the next chunk cannot get blocks the engine decodes at full rate until a summary ends; each book costs SHORT
seconds of decode-only steps for its five short answers. SHORT is calibrated on the measured order (model 226 s,
measured 237-242 s: the model is ~6% optimistic; use differences between orders, not absolute values).

Exhaustive over the 10! orders (about 5 minutes of one core). Output: the measured order, the best feasible order,
and the best order that keeps 15% of every TTFT limit as slack. A MODEL, never a measurement.

Usage: order_model.py [POOL_TOKENS] [L_SECONDS] > result.json
Result of 2026-12-10 (results/sim/order_model/w03_pool291k.json): best feasible order -6.8 s (-3.0%) with 2.4 s of
TTFT slack left; -4.3 s (-1.9%) with 15% slack. Reordering the books is not a lever worth building."""
import itertools, json, random, sys

CH = 7616
A, B = 0.588, 0.516e-5            # s per chunk, s per chunk per context token
TD = 0.0157                        # decode-only step
SHORT = 3.0                        # s per book for its 5 short answers (tails + whole-answer sprint); calibrated so that
                                   # the measured order gives the measured makespan (240 s)

def chunk_time(ctx):
    return A + B * ctx

def simulate(order, books, P, L, verbose=False):
    """books[i] = (size, out_tokens, ttft_limit). Returns (makespan, worst TTFT slack, single-row decode seconds)."""
    t = 0.0
    active = {}                    # book -> remaining summary tokens (resident)
    single = 0.0
    worst = 1e9
    worst85 = 1e9
    used = 0
    def decode_until(n_free_needed=None, until_empty=False):
        nonlocal t, used, single
        # full-rate decode-only steps until enough pool is free (or all summaries done)
        while active and (until_empty or (P - used) < n_free_needed):
            k = min(active, key=lambda b: active[b])
            steps = active[k]
            dt = steps * TD
            if len(active) == 1:
                single += dt
            t += dt
            for b in list(active):
                active[b] -= steps
                if active[b] <= 1e-9:
                    used -= books[b][0]
                    del active[b]
    for b in order:
        size, out, lim = books[b]
        done = 0
        while done < size:
            n = min(CH, size - done)
            if P - used < n:
                if not active:
                    return None            # does not fit at all
                decode_until(n)
                continue
            T = chunk_time(done) * n / CH
            if active:
                # pacing: n_d decode-only steps per chunk so that every summary gets a token every <= L seconds
                nd = max(0.0, (T - L) / (L - TD))
                wall = T + nd * TD
                tok = nd + 1.0
                # a summary may end inside the chunk: handled by clamping (fluid)
                t += wall
                for k in list(active):
                    active[k] -= tok
                    if active[k] <= 0:
                        used -= books[k][0]
                        del active[k]
            else:
                t += T
            used += n
            done += n
        worst = min(worst, lim - t)
        worst85 = min(worst85, 0.85 * lim - t)
        # short answers of the book: decode-only steps shared with the active summaries
        steps = SHORT / TD
        t += SHORT
        for k in list(active):
            active[k] -= steps
            if active[k] <= 0:
                used -= books[k][0]
                del active[k]
        active[b] = out - steps
        if verbose:
            print(f"   book {size:7d}: first token {t - SHORT:6.1f} s (limit {lim:6.1f})  active {len(active)}")
    decode_until(until_empty=True)
    return t, worst, single, worst85

if __name__ == "__main__":
    # sizes / summary tokens from w03-x5-1 (engine request lines); TTFT limits = 10x the SXM4 cold single-run reference
    books = [(71051, 1060, 70.0), (73727, 933, 73.6), (76139, 813, 76.8), (100010, 963, 111.3), (105032, 679, 119.2),
             (117536, 810, 140.3), (120648, 958, 145.6), (144667, 900, 189.2), (179868, 794, 264.1), (208473, 936, 332.1)]
    P = int(sys.argv[1]) if len(sys.argv) > 1 else 290799
    L = float(sys.argv[2]) if len(sys.argv) > 2 else 0.130
    out = {"pool": P, "L": L, "short_s": SHORT}
    meas = [7, 0, 1, 2, 3, 4, 5, 6, 8, 9]          # the measured order: the 144K book first (first arrival), then by size
    r = simulate(meas, books, P, L)
    out["measured_order"] = dict(makespan=round(r[0], 1), ttft_slack=round(r[1], 1), single_row_s=round(r[2], 1))
    best = best85 = None
    n_ok = n_ok85 = 0
    for perm in itertools.permutations(range(10)):
        r = simulate(perm, books, P, L)
        if r is None or r[1] < 0:
            continue
        n_ok += 1
        if best is None or r[0] < best[0][0]:
            best = (r, perm)
        if r[3] >= 0:
            n_ok85 += 1
            if best85 is None or r[0] < best85[0][0]:
                best85 = (r, perm)
    for name, b, n in (("best_feasible", best, n_ok), ("best_with_15pct_ttft_slack", best85, n_ok85)):
        if b is None:
            out[name] = None
            continue
        (mk, slack, single, s85), perm = b
        out[name] = dict(makespan=round(mk, 1), ttft_slack=round(slack, 1), single_row_s=round(single, 1),
                         order_K=[books[i][0] // 1000 for i in perm], feasible_orders=n)
    print(json.dumps(out, indent=1))

"""A100 microbench 2: structural variants of the split-KV int8 decode kernel (hermes.kernels.pth_decode) on W03-like
decode shapes (1-3 long sequences dominate the decode-only steps). Reports time per layer call and the achieved KV
read bandwidth (int8 K+V + fp32 scales); every variant is checked against the production launch config (max abs
difference of the outputs). Writes JSON + the best overall config as env lines. Run on an idle GPU only."""
import argparse
import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "correctness"))
from test_pth_decode import D, HQ, _setup  # noqa: E402

import hermes.kernels.pth_decode as P  # noqa: E402

HKV = 4


def tm(f, n=40):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    e0.record()
    for _ in range(n):
        f()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    # long shapes (W03 decode-only steps) + short ones that expose the fixed cost of many splits (dec2: +0.6 ms per
    # step fixed part vs production in W03 although its long-context slope was lower)
    shapes = ([200000], [120000], [150000, 120000], [150000, 80000, 20000], [100000] * 4, [60000] * 8,
              [1000], [4000, 4000], [2000] * 4)
    prod = (64, 4, 2, 8, 256, False, False)
    if a.quick:
        cfgs = [prod, (64, 4, 2, 32, 256, True, True), (64, 8, 2, 32, 512, True, True)]
    else:
        cfgs = [prod] + [(64, w, st, wv, ms, ps, ev) for ps, ev, w, st, wv, ms in
                         itertools.product((False, True), (False, True), (4, 8), (1, 2, 3), (8, 16, 32), (256, 512))]
        cfgs += [(32, w, st, 32, 512, True, True) for w in (2, 4) for st in (2, 3)]
    res = {str(c): {"t": [], "gbps": [], "err": 0.0} for c in cfgs}
    for lens in shapes:
        im, kc, vc, bt, sl, q = _setup(lens, page=1088)
        n = len(lens)
        kv_bytes = sum(lens) * HKV * 2 * (D + 4)
        ref = torch.empty_like(q)
        P.PthDecode(max_seqs=n, device=q.device, tile=64, warps=4, stages=2, waves=8)(
            q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, ref, D ** -0.5, n)
        line = []
        for c in cfgs:
            tile, w, st, wv, ms, ps, ev = c
            out = torch.empty_like(q)
            try:
                dec = P.PthDecode(max_seqs=n, device=q.device, tile=tile, warps=w, stages=st, waves=wv, max_splits=ms,
                                  page_scalar=ps, early_v=ev)
                f = lambda: dec(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, n)  # noqa
                t = tm(f)
                err = (out.float() - ref.float()).abs().max().item()
            except Exception as e:  # noqa: BLE001
                t, err = float("inf"), float("inf")
                print("FAIL", c, type(e).__name__, str(e)[:200], flush=True)
            r = res[str(c)]
            r["t"].append(t)
            r["gbps"].append(kv_bytes / (t * 1e-3) / 1e9 if t < float("inf") else 0.0)
            r["err"] = max(r["err"], err)
            line.append((t, c))
        line.sort()
        tp = res[str(prod)]["t"][-1]
        print("%-26s KV %6.1f MB  prod %.3f ms (%5.0f GB/s)  best %.3f ms (%5.0f GB/s) %s" % (
            str(lens[:3]) + "x%d" % n, kv_bytes / 1e6, tp, kv_bytes / (tp * 1e-3) / 1e9, line[0][0],
            kv_bytes / (line[0][0] * 1e-3) / 1e9, line[0][1]), flush=True)
        del kc, vc
        torch.cuda.empty_cache()
    tot = {k: sum(v["t"]) for k, v in res.items()}
    best = min(tot, key=tot.get)
    print("sum over shapes: prod %.3f ms, best %s %.3f ms (max abs diff vs prod %.2e)" % (
        tot[str(prod)], best, tot[best], res[best]["err"]))
    for k in sorted(tot, key=tot.get)[:8]:
        print("  %-48s %.3f ms  err %.1e  GB/s %s" % (k, tot[k], res[k]["err"], [round(x) for x in res[k]["gbps"]]))
    Path(a.out).write_text(json.dumps({"shapes": [str(s) for s in shapes], "prod": str(prod), "res": res,
                                       "best": best}, indent=1))
    c = eval(best)  # noqa: S307 - our own tuple repr
    Path(a.out).with_suffix(".env").write_text(
        "HERMES_PTH_DEC_TILE=%d\nHERMES_PTH_DEC_WARPS=%d\nHERMES_PTH_DEC_STAGES=%d\nHERMES_PTH_DEC_WAVES=%d\n"
        "HERMES_PTH_DEC_MAX_SPLITS=%d\nHERMES_PTH_DEC_PAGE_SCALAR=%d\nHERMES_PTH_DEC_EARLY_V=%d\n" % (
            c[0], c[1], c[2], c[3], c[4], int(c[5]), int(c[6])))


if __name__ == "__main__":
    main()

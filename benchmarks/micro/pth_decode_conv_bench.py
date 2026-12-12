"""A100 micro: pth_decode CONV=0 (production, int8 -> bf16 through I2F) vs CONV=1 (byte permutes + packed FMA,
bit-identical) at the decode shapes of a no-reuse long-document load (T8: 1-2 rows of 70K-210K cached tokens, most
rows carrying 1 prompt-lookup draft token = the multi-query kernel with QT=2). Reports ms per layer call (x 8 layers
= per decode step), achieved KV read bandwidth, SM clock / board power during the loop, and whether the outputs are
equal (torch.equal). Production launch config of v1.3.5 (tile 64, warps 4, stages 2, waves 8). Idle GPU only."""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "correctness"))
from test_pth_decode import D, _setup  # noqa: E402

import hermes.kernels.pth_decode as P  # noqa: E402

HKV = 4


class Nvml:
    def __init__(self):
        self.ok = False
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv, self.h, self.ok = pynvml, pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device()), True
        except Exception:  # noqa: BLE001
            pass

    def sample(self, stop, out):
        while not stop.is_set():
            try:
                out.append((self.nv.nvmlDeviceGetClockInfo(self.h, self.nv.NVML_CLOCK_SM),
                            self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0))
            except Exception:  # noqa: BLE001
                return
            time.sleep(0.02)


def timed(f, nv, min_s):
    for _ in range(5):
        f()
    torch.cuda.synchronize()
    samples, stop = [], threading.Event()
    th = threading.Thread(target=nv.sample, args=(stop, samples), daemon=True) if nv.ok else None
    if th:
        th.start()
    e0, e1 = torch.cuda.Event(True), torch.cuda.Event(True)
    n, t0 = 0, time.time()
    e0.record()
    while True:
        for _ in range(20):
            f()
        n += 20
        torch.cuda.synchronize()
        if time.time() - t0 >= min_s:
            break
    e1.record()
    torch.cuda.synchronize()
    stop.set()
    if th:
        th.join()
    ms = e0.elapsed_time(e1) / n
    mhz = round(sum(s[0] for s in samples) / len(samples)) if samples else None
    w = round(sum(s[1] for s in samples) / len(samples), 1) if samples else None
    return ms, n, mhz, w


def sweep(a):
    nv = Nvml()
    rows = []
    cfgs = [(t, w, st, wv, ps, ev, c) for t in (64, 128) for w in (4, 8) for st in (2, 3, 4) for wv in (8, 16)
            for ps in (False,) for ev in (False,) for c in (0, 1)]
    cfgs += [(64, 4, 2, 8, True, False, 1), (64, 4, 2, 8, False, True, 1), (64, 4, 2, 8, True, True, 1),
             (64, 4, 3, 8, True, True, 1), (64, 8, 3, 16, True, True, 1)]
    cfgs = [c + (0,) for c in cfgs] + [(64, 4, 2, 8, False, False, c, db) for c in (0, 1) for db in (32, 64, 128)]
    if a.merge_only:
        cfgs = [(64, 4, 2, wv, False, False, c, db) for wv in (8, 4) for c in (0, 1) for db in (0, 32, 64, 128)]
    for lens, qt in (([125000], 2), ([150000, 120000], 2), ([70000], 2)):
        im, kc, vc, bt, sl, q1 = _setup(lens, page=1088)
        n = len(lens)
        q = q1.repeat_interleave(qt, 0).contiguous()
        kv_bytes = sum(lens) * HKV * 2 * (D + 4)
        ref, p0 = None, None
        for (t, w, st, wv, ps, ev, c, db) in [(64, 4, 2, 8, False, False, 0, 0)] + cfgs:
            out = torch.empty_like(q)
            try:
                dec = P.PthDecode(max_seqs=n, device=q.device, tile=t, warps=w, stages=st, waves=wv, max_qt=qt,
                                  conv=c, page_scalar=ps, early_v=ev, merge_db=db)
                f = lambda: dec.mq(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, n, qt)  # noqa
                ms, calls, mhz, wt = timed(f, nv, a.min_s)
                f()
                torch.cuda.synchronize()
            except Exception as e:  # noqa: BLE001 - a configuration that does not compile / fit is reported, not fatal
                print(json.dumps({"lens": lens, "cfg": [t, w, st, wv, ps, ev, c, db], "error": f"{type(e).__name__}"[:80]}),
                      flush=True)
                continue
            if ref is None:
                ref, p0 = out.clone(), ms
            r = {"lens": lens, "qt": qt, "tile": t, "warps": w, "stages": st, "waves": wv, "page_scalar": ps,
                 "early_v": ev, "conv": c, "merge_db": db, "ms_per_layer": round(ms, 4), "speedup_vs_prod": round(p0 / ms, 3),
                 "kv_GBps": round(kv_bytes / (ms * 1e-3) / 1e9, 1), "equal_to_prod": torch.equal(out, ref),
                 "max_abs_diff": float((out.float() - ref.float()).abs().max()), "sm_mhz": mhz, "power_w": wt}
            rows.append(r)
            print(json.dumps(r), flush=True)
        del im, kc, vc, bt, sl, q, q1, ref
        torch.cuda.empty_cache()
    with open(a.out, "w") as f:
        json.dump(rows, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-s", type=float, default=1.0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--merge-only", action="store_true", help="with --sweep: only CONV x merge tiling x waves 8/4")
    ap.add_argument("--sweep", action="store_true",
                    help="launch configurations (tile, warps, stages, waves, page scalar, early V) x CONV 0/1 on the "
                         "production record layout, against production (64/4/2/8, CONV 0); equal = bit-identical")
    a = ap.parse_args()
    if a.sweep:
        return sweep(a)
    cases = [([125000], 1), ([125000], 2), ([70000], 2), ([200000], 2), ([150000, 120000], 2), ([150000, 120000], 1),
             ([90000, 3000], 2), ([2000], 2)]
    if a.quick:
        cases = cases[:2]
    nv = Nvml()
    rows = []
    for lens, qt in cases:
        im, kc, vc, bt, sl, q1 = _setup(lens, page=1088)
        n = len(lens)
        q = q1.repeat_interleave(qt, 0).contiguous() if qt > 1 else q1
        kv_bytes = sum(lens) * HKV * 2 * (D + 4)
        # layout "rec": vLLM's int8_per_token_head record (520 B per token-head: K 256 | scale | V 256 | scale; K rows
        # 8-B, V rows 4-B aligned). layout "soa": the same values copied into separate K, V, scale arrays (rows 256 B,
        # 16-B aligned) = what a redesigned cache would hold; same bytes per token, so same pool capacity.
        caches = {"rec": (kc, vc, im._k_scale_cache, im._v_scale_cache),
                  "soa": (kc.contiguous(), vc.contiguous(), im._k_scale_cache.contiguous(), im._v_scale_cache.contiguous())}
        outs, res = {}, {}
        for lay in ("rec", "soa"):
            K, V, KS, VS = caches[lay]
            for conv in (0, 1):
                out = torch.empty_like(q)
                dec = P.PthDecode(max_seqs=n, device=q.device, tile=64, warps=4, stages=2, waves=8, max_qt=qt,
                                  conv=conv, page_scalar=(lay == "soa"))
                if qt > 1:
                    f = lambda: dec.mq(q, K, V, KS, VS, bt, sl, out, D ** -0.5, n, qt)  # noqa
                else:
                    f = lambda: dec(q, K, V, KS, VS, bt, sl, out, D ** -0.5, n)  # noqa
                ms, calls, mhz, w = timed(f, nv, a.min_s)
                f()
                torch.cuda.synchronize()
                outs[(lay, conv)] = out.clone()
                r = {"lens": lens, "qt": qt, "layout": lay, "conv": conv, "k_align": P.row_align(K),
                     "v_align": P.row_align(V), "ms_per_layer": round(ms, 4), "ms_per_step_8_layers": round(8 * ms, 3),
                     "kv_GBps": round(kv_bytes / (ms * 1e-3) / 1e9, 1), "calls": calls, "sm_mhz": mhz, "power_w": w,
                     "equal_to_prod": torch.equal(out, outs[("rec", 0)])}
                rows.append(r)
                res[(lay, conv)] = r
        p0 = res[("rec", 0)]["ms_per_layer"]
        print(json.dumps({"lens": lens, "qt": qt, "prod_ms": p0,
                          **{f"{l}{c}": [res[(l, c)]["ms_per_layer"], round(p0 / res[(l, c)]["ms_per_layer"], 3),
                                         res[(l, c)]["kv_GBps"], res[(l, c)]["equal_to_prod"]]
                             for (l, c) in res}}), flush=True)
        del im, kc, vc, bt, sl, q, q1, outs, caches
        torch.cuda.empty_cache()
    Path(a.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(), "rows": rows}, indent=1))


if __name__ == "__main__":
    main()

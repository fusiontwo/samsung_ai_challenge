"""Rows of 1 + k query tokens (speculative decoding) over int8 KV: one layer's attention on three paths.

    stock   vLLM's Triton unified kernel (the path without HERMES_PTH_DEC_SPEC)
    pseudo  the single-token split-KV kernel on 1 + k pseudo-rows (every KV tile is read 1 + k times)
    mq      the multi-query kernel (every KV tile is read once for the row's 1 + k tokens)
    single  the single-token kernel on one token per row: what a step without speculation pays

"Sharing" here is between the query tokens of ONE request. Every row has its own KV pages, no prefix is shared between
rows. Prints time per layer call (CUDA events, idle GPU). Under Nsight Compute (--ncu) every case is called --calls
times inside an NVTX range, after the kernels are compiled, so that the counters belong to one case."""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "correctness"))
from test_pth_decode import D, HQ, _pseudo, _ref_mq, _setup  # noqa: E402

from hermes.kernels.pth_decode import PthDecode  # noqa: E402

HKV = 4


def ms(f, n):
    for _ in range(3):
        f()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(n):
        f()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--qt", type=int, default=3)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--calls", type=int, default=2)
    ap.add_argument("--ncu", action="store_true")
    ap.add_argument("--warps", type=int, default=4)
    ap.add_argument("--stages", type=int, default=2)
    ap.add_argument("--waves", type=int, default=8)
    a = ap.parse_args()
    res = []
    for lens in ([200000], [120000], [70000], [100000, 70000], [40000] * 4):
        n, qt = len(lens), a.qt
        im, kc, vc, bt, sl, q1 = _setup(lens, page=1088)
        q = torch.randn(n * qt, HQ, D, device=q1.device, dtype=torch.bfloat16)
        dec = PthDecode(max_seqs=n * qt, device=q.device, tile=64, warps=a.warps, stages=a.stages, waves=a.waves, max_qt=qt)
        args = (kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl)
        out, o1 = torch.empty_like(q), torch.empty_like(q1)
        cases = {"stock": lambda: _ref_mq(im, kc, vc, bt, sl, q, qt),
                 "pseudo": lambda: _pseudo(dec, im, kc, vc, bt, sl, q, qt),
                 "mq": lambda: dec.mq(q, *args, out, D ** -0.5, n, qt),
                 "single": lambda: dec(q1, *args, o1, D ** -0.5, n)}
        kv_mb = sum(lens) * HKV * 2 * (D + 4) / 1e6
        row = {"lens": lens, "qt": qt, "kv_MB_once": round(kv_mb, 1)}
        for name, f in cases.items():
            if a.ncu:
                f()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_push(f"{name}|{sum(lens)}x{n}")
                for _ in range(a.calls):
                    f()
                torch.cuda.synchronize()
                torch.cuda.nvtx.range_pop()
            else:
                row[name + "_ms"] = round(ms(f, a.n), 4)
        res.append(row)
        print(json.dumps(row), flush=True)
        del kc, vc, im, cases, args
        torch.cuda.empty_cache()
    if a.out:
        Path(a.out).write_text(json.dumps({"gpu": torch.cuda.get_device_name(0), "rows": res}, indent=1))


if __name__ == "__main__":
    main()

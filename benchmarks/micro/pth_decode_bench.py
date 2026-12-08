"""A100 microbench: int8 per-token-head decode attention, vLLM unified kernel (16 / 64 segments) vs
hermes.kernels.pth_decode launch configs. Prints a table and writes the best config (env lines) to --out.
Run on an idle GPU only (never while a measured run is serving)."""
import argparse
import itertools
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests" / "correctness"))
from test_pth_decode import D, HQ, _setup  # noqa: E402
from vllm.v1.attention.ops.triton_unified_attention import unified_attention  # noqa: E402

import hermes.kernels.pth_decode as P  # noqa: E402


def tm(f, n=30):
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
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    shapes = ([120000], [100000] * 4, [60000] * 8, [30000] * 16, [150000, 80000, 20000])
    cfgs = list(itertools.product((32, 64), (2, 4), (1, 2), (8, 16, 32)))
    tot = {c: 0.0 for c in cfgs}
    stock = {16: 0.0, 64: 0.0}
    print("%-28s %10s %10s %10s %s" % ("shape", "unified16", "unified64", "hermes", "best cfg (tile,warps,stages,waves)"))
    for lens in shapes:
        im, kc, vc, bt, sl, q = _setup(lens, page=1088)
        n = len(lens)
        out = torch.empty_like(q)
        cu = torch.arange(n + 1, device="cuda", dtype=torch.int32)
        st = {}
        for nseg in (16, 64):
            so = torch.empty(max(n, 8), HQ, nseg, D, device="cuda")
            smx = torch.empty(max(n, 8), HQ, nseg, device="cuda")
            se = torch.empty_like(smx)
            st[nseg] = tm(lambda: unified_attention(
                q=q, k=kc, v=vc, out=out, cu_seqlens_q=cu, max_seqlen_q=1, seqused_k=sl, max_seqlen_k=int(sl.max()),
                softmax_scale=D ** -0.5, causal=True, alibi_slopes=None, window_size=(-1, -1), block_table=bt,
                softcap=0, q_descale=None, k_descale=None, v_descale=None, seq_threshold_3D=32,
                num_par_softmax_segments=nseg, softmax_segm_output=so, softmax_segm_max=smx,
                softmax_segm_expsum=se, kv_quant_mode=im._kv_quant_mode, k_scale_cache=im._k_scale_cache,
                v_scale_cache=im._v_scale_cache))
            stock[nseg] += st[nseg]
        best = None
        for c in cfgs:
            dec = P.PthDecode(max_seqs=n, device=q.device, tile=c[0], warps=c[1], stages=c[2], waves=c[3])
            try:
                t = tm(lambda: dec(q, kc, vc, im._k_scale_cache, im._v_scale_cache, bt, sl, out, D ** -0.5, n))
            except Exception:  # noqa: BLE001
                t = 1e9
            tot[c] += t
            if best is None or t < best[0]:
                best = (t, c)
        print("%-28s %10.3f %10.3f %10.3f %s" % (str(lens[:3]) + ("x%d" % n), st[16], st[64], best[0], best[1]))
        del kc, vc
        torch.cuda.empty_cache()
    c = min(tot, key=tot.get)
    print("sum over shapes: unified16 %.3f ms, unified64 %.3f ms, hermes best overall %s %.3f ms" % (
        stock[16], stock[64], c, tot[c]))
    if a.out:
        Path(a.out).write_text("HERMES_PTH_DEC_TILE=%d\nHERMES_PTH_DEC_WARPS=%d\nHERMES_PTH_DEC_STAGES=%d\n"
                               "HERMES_PTH_DEC_WAVES=%d\n" % c)


if __name__ == "__main__":
    main()

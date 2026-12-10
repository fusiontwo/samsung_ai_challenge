"""GPU: after hermes.engine.kernel_warm no decode, prefill or draft call compiles or loads a kernel (vLLM's JIT monitor)."""
import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
import test_mtp_window_attend as ring  # noqa: E402
from test_pth_decode import D, H, HQ, _setup  # noqa: E402

from hermes.engine import kernel_warm  # noqa: E402
from hermes.kernels import seg_fa2  # noqa: E402
from hermes.kernels.pth_decode import PthDecode  # noqa: E402

PAGE, DQ = 1088, 3


@torch.inference_mode()          # as vLLM runs the model
def test_no_kernel_compiles_after_the_warm_up():
    from triton import knobs
    dev = torch.device("cuda")
    im, kc, vc, bt, sl, _ = _setup([40000, 9000, 30000], page=PAGE)
    im.scale, im.num_kv_heads, im.head_size = D ** -0.5, H, D
    seg = seg_fa2.SegFA2(H, D, seg_tokens=16384, max_chunk=7616, device=dev, q_chunk=7616)
    shared = {"seg": seg, "spec_k": DQ - 1, "spec_mq": True,
              "acc": torch.empty(7616, HQ, D, device=dev, dtype=torch.float32),
              "lse": torch.empty(HQ, 7616, device=dev, dtype=torch.float32),
              "seg_out": torch.empty(7616, HQ, D, device=dev, dtype=torch.bfloat16),
              "dec": PthDecode(max_seqs=64, device=dev, tile=64, warps=2, stages=1, waves=8, max_qt=DQ)}
    ring._run([2500], 2000, 4)                                  # the draft's KV write and the stock reference kernel
    assert kernel_warm.run(shared, im, PAGE, HQ, D, 0.02, dev, print)
    missed = []
    old = knobs.runtime.jit_post_compile_hook
    knobs.runtime.jit_post_compile_hook = lambda **kw: missed.append("%s %s" % (getattr(kw.get("fn"), "name", "?"), str((kw.get("compile") or {}).get("key", kw.get("repr")))[:600]))
    try:
        caches = (kc, vc, im._k_scale_cache, im._v_scale_cache)
        dec = shared["dec"]
        for width in (bt.shape[1], 48, 241):
            b = bt[:, torch.arange(width, device=dev) % bt.shape[1]].contiguous()
            for n in (1, 2, 3):
                for qt in (1, 2, 3):
                    q = torch.randn(n * qt, HQ, D, device=dev, dtype=torch.bfloat16)
                    if qt == 1:
                        dec(q, *caches, b[:n], sl[:n], torch.empty_like(q), im.scale, n)
                    else:
                        dec.mq(q, *caches, b[:n], sl[:n], torch.empty_like(q), im.scale, n, qt)
        kp, vp = kc.permute(0, 2, 1, 3)[..., :D], vc.permute(0, 2, 1, 3)[..., :D]
        for ctx, c in ((0, 7616), (7616, 7616), (21760, 7616), (21760, 4321), (21760, 333), (21760, 48), (21760, 5), (32640, 7000)):
            q = torch.randn(c, HQ, D, device=dev, dtype=torch.bfloat16)
            seg.run_one(q, kp, vp, bt[0], ctx, c, im.scale, caches[2], caches[3], torch.empty_like(q), acc=shared["acc"][:c],
                        lse_acc=shared["lse"][:, :c], seg_out=shared["seg_out"][:c])
        ring._run([9000, 700], 7616, 12)
    finally:
        knobs.runtime.jit_post_compile_hook = old
    assert not missed, "\n".join(missed)

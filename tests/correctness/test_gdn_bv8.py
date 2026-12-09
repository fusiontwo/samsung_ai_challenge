"""GDN-BV8 (vLLM PR #68576 backport, src/hermes/engine/gdn_bv8.py): the patch applies to v0.34's source, and the
SM80 tile (BV 8) gives bit-identical outputs and states vs the default (BV 32) on Qwen3.5-9B shapes (K = V = 128,
H = 16, HV = 32, FP32 state, BF16 qkv), over 3 consecutive steps. On an SM80 GPU (A100: the only place the branch is
live) the reference is the stock BV 32 path, forced with a platform stand-in that denies SM80; on any other GPU the SM80
branch is forced instead, so the kernel variant itself is compared.
  docker run --rm [--gpus all] -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 hermes:v1.2.2 \
      -m pytest -q tests/correctness/test_gdn_bv8.py"""
import importlib
import inspect

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from hermes.engine import gdn_bv8  # noqa: E402

_installed = {}


QGDN = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"   # calls the decode function by module name


def _mod():
    mod = importlib.import_module(gdn_bv8.MOD)
    if "ok" not in _installed:
        try:    # production order: the model's GDN layer module is already imported when the plugin patches
            importlib.import_module(QGDN)
        except Exception:  # noqa: BLE001
            pass
        _installed["ok"] = gdn_bv8.install(log=lambda *a: None)
    return mod


def test_patched_source_compiles():
    mod = importlib.import_module(gdn_bv8.MOD)
    fn = getattr(mod, gdn_bv8.FN)
    if getattr(fn, "_hermes_gdn_bv8", False):
        pytest.skip("already patched in this process")
    src = gdn_bv8.patched_source(inspect.getsource(fn))
    assert "is_device_capability(80" in src and "BV = 8" in src
    compile(src, "gdn_bv8", "exec")


def test_install_rebinds():
    mod = _mod()
    assert _installed["ok"]
    assert getattr(getattr(mod, gdn_bv8.FN), "_hermes_gdn_bv8", False)
    ops = importlib.import_module("vllm.third_party.flash_linear_attention.ops")
    assert getattr(getattr(ops, gdn_bv8.FN), "_hermes_gdn_bv8", False)
    try:
        q = importlib.import_module(QGDN)
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"{QGDN} not importable here: {type(e).__name__}")
    assert getattr(getattr(q, gdn_bv8.FN), "_hermes_gdn_bv8", False)   # the reference vLLM's decode path calls


class _SM80:
    def __init__(self, real):
        self.real = real

    def is_cuda(self):
        return True

    def is_device_capability_family(self, *a, **k):
        return False

    def is_device_capability(self, cap, device_id=None):
        return cap == 80

    def __getattr__(self, k):
        return getattr(self.real, k)


class _NotSM80:
    """Denies SM80 only: on an A100 the stock BV 32 path runs (the reference for the live BV 8 branch)."""

    def __init__(self, real):
        self.real = real

    def is_device_capability(self, cap, *args, **kwargs):
        if cap in (80, (8, 0)):
            return False
        return self.real.is_device_capability(cap, *args, **kwargs)    # forwards exactly what the caller passed

    def __getattr__(self, k):
        return getattr(self.real, k)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("B", [1, 4, 16, 61])
def test_bv8_bitwise(B):
    mod = _mod()
    fn = getattr(mod, gdn_bv8.FN)
    H, HV, K, V = 16, 32, 128, 128
    g = torch.Generator(device="cuda").manual_seed(B)
    N = B + 3
    qkv = torch.randn(3, B, 2 * H * K + HV * V, device="cuda", generator=g).to(torch.bfloat16)
    a = torch.randn(3, B, HV, device="cuda", generator=g).to(torch.bfloat16)
    b = torch.randn(3, B, HV, device="cuda", generator=g).to(torch.bfloat16)
    A_log = torch.randn(HV, device="cuda", generator=g)
    dt_bias = torch.randn(HV, device="cuda", generator=g)
    s0 = 0.1 * torch.randn(N, HV, V, K, device="cuda", generator=g)
    idx = torch.randperm(N, device="cuda", generator=g)[:B].to(torch.int32)

    def run(stand_in):
        st = s0.clone()
        outs = []
        real = mod.current_platform
        if stand_in is not None:
            mod.current_platform = stand_in(real)
        try:
            for t in range(3):
                out = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)
                fn(mixed_qkv=qkv[t], a=a[t], b=b[t], A_log=A_log, dt_bias=dt_bias, scale=K ** -0.5,
                   initial_state=st, out=out, ssm_state_indices=idx, use_qk_l2norm_in_kernel=True)
                outs.append((out.clone(), st.clone()))
        finally:
            mod.current_platform = real
        torch.cuda.synchronize()
        return outs

    if torch.cuda.get_device_capability() == (8, 0):
        ref, new = run(_NotSM80), run(None)      # stock BV 32 vs the live SM80 branch (BV 8)
    else:
        ref, new = run(None), run(_SM80)         # stock tile of this GPU vs the SM80 branch forced
        for (o1, s1), (o2, s2) in zip(ref, run(_NotSM80)):   # the A100 reference stand-in is inert off SM80
            assert torch.equal(o1.view(torch.int16), o2.view(torch.int16))
            assert torch.equal(s1.view(torch.int32), s2.view(torch.int32))
    for (o1, s1), (o2, s2) in zip(ref, new):
        assert torch.equal(o1.view(torch.int16), o2.view(torch.int16))
        assert torch.equal(s1.view(torch.int32), s2.view(torch.int32))

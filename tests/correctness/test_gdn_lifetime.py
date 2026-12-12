"""GDN-LIFETIME (src/hermes/engine/gdn_lifetime.py): the source rewrites apply to v0.34, and C4 (FLA A / w / u released
early) gives bit-identical outputs and final states with a lower allocator peak on Qwen3.5-9B shapes (H = 16 key
heads expanded to HV = 32, K = V = 128, FP32 state, BF16 q/k/v, one 8192-token sequence and a mixed varlen batch).
C1 / C2 (inside the layer's _forward_core) are checked end to end by a server A/B (allocated-at-peak line, outputs).
  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 hermes:v1.3.6-rc11-ws \
      -m pytest -q tests/correctness/test_gdn_lifetime.py"""
import importlib
import inspect

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")

from hermes.engine import gdn_lifetime  # noqa: E402


def test_rewrites_apply_and_compile():
    gdn = importlib.import_module(gdn_lifetime.GDN_MOD)
    fla = importlib.import_module(gdn_lifetime.FLA_MOD)
    core = getattr(gdn, gdn_lifetime.GDN_CLS).__dict__["_forward_core"]
    fn = getattr(fla, gdn_lifetime.FLA_FN)
    if getattr(core, "_hermes_gdn_lifetime", False) or getattr(fn, "_hermes_gdn_lifetime", False):
        pytest.skip("already patched in this process")
    a = gdn_lifetime.core_source(inspect.getsource(core))
    b = gdn_lifetime.fla_source(inspect.getsource(fn))
    compile(a, "core", "exec")
    compile(b, "fla", "exec")
    assert a.count("GDN-LIFETIME") == 2 and b.count("GDN-LIFETIME") == 2


def _inputs(lens, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    T, H, HV, K, V = sum(lens), 16, 32, 128, 128
    q = torch.randn(1, T, HV, K, device="cuda", dtype=torch.bfloat16, generator=g)
    k = torch.nn.functional.normalize(torch.randn(1, T, HV, K, device="cuda", generator=g), dim=-1).bfloat16()
    q = torch.nn.functional.normalize(q.float(), dim=-1).bfloat16()
    v = torch.randn(1, T, HV, V, device="cuda", dtype=torch.bfloat16, generator=g)
    gl = -torch.rand(1, T, HV, device="cuda", generator=g) * 0.1
    beta = torch.rand(1, T, HV, device="cuda", generator=g).bfloat16()
    h0 = torch.randn(len(lens), HV, V, K, device="cuda", generator=g) * 0.01
    cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    return q, k, v, gl, beta, h0, cu


def _run(fla, args):
    q, k, v, gl, beta, h0, cu = args
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    o, st = fla.chunk_gated_delta_rule(q, k, v, gl, beta, scale=128 ** -0.5, initial_state=h0.clone(),
                                       output_final_state=True, cu_seqlens=cu)
    torch.cuda.synchronize()
    return o, st, torch.cuda.max_memory_allocated() - base


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
@pytest.mark.parametrize("lens", [[8192], [7000, 1100, 92]])
def test_c4_bit_identical_lower_peak(lens):
    fla_ops = importlib.import_module("vllm.third_party.flash_linear_attention.ops.chunk")
    stock = fla_ops.__dict__[gdn_lifetime.FLA_FN]
    if getattr(stock, "_hermes_gdn_lifetime", False):
        pytest.skip("already patched in this process")
    args = _inputs(lens, 7)
    _run(fla_ops, args)                                    # autotune / compile outside the measurement
    o0, s0, p0 = _run(fla_ops, args)
    new_src = gdn_lifetime.fla_source(inspect.getsource(stock))
    exec(compile(new_src, fla_ops.__file__, "exec"), fla_ops.__dict__)
    try:
        o1, s1, p1 = _run(fla_ops, args)
    finally:
        fla_ops.__dict__[gdn_lifetime.FLA_FN] = stock
    assert torch.equal(o0, o1) and torch.equal(s0, s1)
    print(f"lens {lens}: peak {p0 / 2**20:.1f} -> {p1 / 2**20:.1f} MiB")
    assert p1 < p0

"""SPA (sparse prefill attention, GRAY) kernels and patch. Needs a GPU + the vLLM image:
  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 vllm/vllm-openai:v0.34.0 \
      -m pytest -q tests/correctness/test_spa.py
Checks: (1) block LSE kernel == torch; (2) the executor is exact for a given per-head selection (fp32 masked
reference); (3) keep-everything == dense; (4) concentrated attention: few blocks kept, output ~= dense; (5) through the
FlashInfer wrapper: tail rows and shallow requests stay dense, sparse rows close; (6) any SPA error -> dense, no raise."""
import importlib

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("vllm")

HQ, HKV, D, PAGE, G = 16, 4, 256, 64, 4


def _cache(n_tok, seed=0, needles=None, scale=0.5):
    """FP8 paged K/V for one request of n_tok tokens, shuffled pages. needles: {kv_head: [block ids]} get keys along a
    per-head direction u[h] (returned) so that queries along u attend them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    npg = (n_tok + PAGE - 1) // PAGE + 3
    kv = torch.randn(npg, HKV, PAGE, 2 * D, device="cuda", generator=g) * scale
    u = torch.nn.functional.normalize(torch.randn(HKV, D, device="cuda", generator=g), dim=-1)
    perm = torch.randperm(npg, device="cuda", generator=g).to(torch.int32)
    if needles:
        for h, blocks in needles.items():                      # PAGE == selection block (64 tokens)
            for b in blocks:
                p = int(perm[b])
                kv[p, h, :, :D] = kv[p, h, :, :D] * 0.2 + u[h] * 4.0
    kv = kv.to(torch.float8_e4m3fn)
    k, v = kv.split(D, dim=-1)
    return k, v, perm, u


def _dense_kv(cache, pages, n, scale):
    idx = torch.arange(n, device="cuda")
    pg = pages[idx // PAGE].long()
    return cache[pg, :, idx % PAGE, :].float() * scale          # [n, H, D]


def _ref_attn(q, K, V, P, sm_scale, allowed=None):
    """fp32 reference: rows = first c rows of a chunk at P; allowed: [H, P] bool mask over the context (None = all)."""
    c = q.shape[0]
    n = P + c
    qf = q.float().view(c, HKV, G, D)
    logits = torch.einsum("chgd,nhd->hgcn", qf, K[:n]) * sm_scale          # [H, G, c, n]
    pos_q = P + torch.arange(c, device="cuda")
    mask = torch.arange(n, device="cuda")[None, :] <= pos_q[:, None]       # causal [c, n]
    mask = mask[None, None].expand(HKV, G, c, n).clone()
    if allowed is not None:
        mask[..., :P] &= allowed[:, None, None, :]
    logits = logits.masked_fill(~mask, float("-inf"))
    p = torch.softmax(logits, -1)
    o = torch.einsum("hgcn,nhd->chgd", p, V[:n])
    return o.reshape(c, HQ, D)


def _rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).norm() / b.norm()).item()


def _spa(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    import hermes.kernels.spa as s
    return importlib.reload(s)


def _seg():
    from hermes.kernels.seg_fa2 import SegFA2
    return SegFA2(HKV, D, seg_tokens=16384, max_chunk=8192, device=torch.device("cuda"), q_chunk=8192)


def test_block_lse_matches_torch(monkeypatch):
    s = _spa(monkeypatch)
    n = 9000
    k, v, pages, _ = _cache(n, seed=1)
    nb = 8192 // 64
    q = torch.randn(64, HQ, D, device="cuda", dtype=torch.bfloat16)
    buf = torch.empty(HQ * 64 * nb, device="cuda")
    out = s.block_lse(q, k, pages, nb, 0.0625 * 0.9, buf)
    K = _dense_kv(k, pages, nb * 64, 0.9)
    logits = torch.einsum("rhd,nhd->hrn", q.float(), K.repeat_interleave(G, dim=1)) * 0.0625   # [HQ, R, n]
    ref = torch.logsumexp(logits.view(HQ, 64, nb, 64), -1)
    assert (out - ref).abs().max().item() < 5e-2      # bf16 K/Q inside the kernel


def test_executor_exact_for_given_selection(monkeypatch):
    s = _spa(monkeypatch)
    P, c = 40_000, 700
    k, v, pages, _ = _cache(P + c, seed=2)
    q = torch.randn(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    sp, seg = s.SPA(HQ, HKV, D, torch.device("cuda")), _seg()
    p_loc = (P - s.WINDOW) // 64 * 64
    nb = p_loc // 64
    g = torch.Generator(device="cuda").manual_seed(3)
    kk = 300                                       # > one scratch segment (256 blocks) -> 2 gather segments
    sel = torch.stack([torch.randperm(nb, device="cuda", generator=g)[:kk].sort().values for _ in range(HKV)])
    sel = sel.to(torch.int32).contiguous()
    out = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    acc = torch.empty(c, HQ, D, device="cuda"); lse = torch.empty(HQ, c, device="cuda")
    so = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    sp.attend(seg, q, k, v, pages, P, sel, kk, p_loc, D ** -0.5, 0.9, 1.1, out, acc, lse, so)
    allowed = torch.zeros(HKV, P, dtype=torch.bool, device="cuda")
    allowed[:, p_loc:] = True
    for h in range(HKV):
        for b in sel[h].tolist():
            allowed[h, b * 64:(b + 1) * 64] = True
    ref = _ref_attn(q, _dense_kv(k, pages, P + c, 0.9), _dense_kv(v, pages, P + c, 1.1), P, D ** -0.5, allowed)
    assert _rel(out, ref) < 1e-2


def test_keep_everything_equals_dense(monkeypatch):
    s = _spa(monkeypatch, HERMES_SPA_TAU=1.0, HERMES_SPA_RHO_MAX=1.0)
    P, c = 36_000, 512
    k, v, pages, _ = _cache(P + c, seed=4)
    q = torch.randn(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    sp, seg = s.SPA(HQ, HKV, D, torch.device("cuda")), _seg()
    out = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    acc = torch.empty(c, HQ, D, device="cuda"); lse = torch.empty(HQ, c, device="cuda")
    so = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    kept, nb, cov = sp.run_rows(seg, q, k, v, pages, P, D ** -0.5, 0.9, 1.1, out, acc, lse, so)
    assert kept == nb
    dense = torch.empty_like(out)
    seg.run_one(q, k, v, pages, P, c, D ** -0.5, 0.9, 1.1, dense)
    assert _rel(out, dense) < 1e-2


def test_concentrated_attention_keeps_few_blocks(monkeypatch):
    s = _spa(monkeypatch, HERMES_SPA_TAU=0.95, HERMES_SPA_RHO_MIN=0.0)
    P, c = 60_000, 1024
    needles = {h: [100 + 37 * h, 400 + 11 * h, 700 + 5 * h] for h in range(HKV)}
    k, v, pages, u = _cache(P + c, seed=5, needles=needles, scale=0.3)
    g = torch.Generator(device="cuda").manual_seed(6)
    q = (torch.randn(c, HQ, D, device="cuda", generator=g) * 0.3).view(c, HKV, G, D)
    q = (q + u[None, :, None, :] * 60.0).view(c, HQ, D).to(torch.bfloat16)
    sp, seg = s.SPA(HQ, HKV, D, torch.device("cuda")), _seg()
    out = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    acc = torch.empty(c, HQ, D, device="cuda"); lse = torch.empty(HQ, c, device="cuda")
    so = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    kept, nb, cov = sp.run_rows(seg, q, k, v, pages, P, D ** -0.5, 0.9, 1.1, out, acc, lse, so)
    dense = torch.empty_like(out)
    seg.run_one(q, k, v, pages, P, c, D ** -0.5, 0.9, 1.1, dense)
    assert kept <= 0.1 * nb, (kept, nb)
    assert cov >= 0.95
    assert _rel(out, dense) < 3e-2, _rel(out, dense)


def _patch(monkeypatch, **env):
    env = {"HERMES_SEG_FA2_AUTOTUNE": 0, "HERMES_SPA": "1", **env}
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    from vllm.v1.attention.backends import flashinfer as fib
    import flashinfer
    monkeypatch.setattr(fib, "BatchPrefillWithPagedKVCacheWrapper", flashinfer.BatchPrefillWithPagedKVCacheWrapper)
    import hermes.kernels.spa as sk
    importlib.reload(sk)
    import hermes.engine.spa_patch as sp
    sp = importlib.reload(sp)
    import hermes.engine.seg_fa2_patch as p
    p = importlib.reload(p)
    logs = []
    p.install(log=logs.append)
    sp.STATE.update(log=logs.append, n_layers=32, layer=3)
    p._SPA = sp
    return fib.BatchPrefillWithPagedKVCacheWrapper, p, sp, sk, logs


def _batch(reqs, seed=0):
    from test_seg_fa2_patch import _batch as b
    return b(reqs, seed)


def _ref(q, kvt, plan):
    from test_seg_fa2_patch import _ref as r
    return r(q, kvt, plan)


def test_patch_sparse_rows_and_dense_tail(monkeypatch):
    W, p, sp, sk, logs = _patch(monkeypatch)
    reqs = [(40_000, 3000), (777, 1088)]          # one deep chunk (sparse head rows), one shallow (dense)
    q, kvt, plan = _batch(reqs)
    ref = _ref(q, kvt, plan)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    w.plan(**plan)
    out = w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    cs = 3000 - sk.TAIL
    assert sk.STATS["calls"] == 1 and p._STATS["spa_calls"] == 1, logs
    assert (out[cs:3000].float() - ref[cs:3000].float()).abs().max().item() < 2e-2     # dense tail rows
    assert (out[3000:].float() - ref[3000:].float()).abs().max().item() < 2e-2         # shallow request
    # random keys: attention is uniform, the output is a mean of noise and half the keys give an unrelated mean, so
    # only finiteness is checked here; sparse-row accuracy is covered by the executor / concentrated tests above
    assert torch.isfinite(out[:cs].float()).all()
    # last layer and dense-listed layers stay dense
    sp.STATE["layer"] = 31
    w.plan(**plan)
    out2 = w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert sk.STATS["calls"] == 1
    assert (out2.float() - ref.float()).abs().max().item() < 2e-2


def test_patch_error_falls_back_dense(monkeypatch):
    W, p, sp, sk, logs = _patch(monkeypatch)
    q, kvt, plan = _batch([(40_000, 3000)])
    ref = _ref(q, kvt, plan)

    def boom(*a, **k):
        raise RuntimeError("injected")
    monkeypatch.setattr(sk.SPA, "select", boom)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    w.plan(**plan)
    out = w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert (out.float() - ref.float()).abs().max().item() < 2e-2
    assert any("spa: DISABLED" in m for m in logs), logs
    assert not sp.STATE["enabled"] and p._STATS["errors"] == 0      # SEG-FA2 itself stays on


def test_shadow_mode_output_is_dense(monkeypatch):
    W, p, sp, sk, logs = _patch(monkeypatch, HERMES_SPA="shadow")
    sp.STATE["shadow"] = True
    q, kvt, plan = _batch([(40_000, 3000)])
    ref = _ref(q, kvt, plan)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    w.plan(**plan)
    out = w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert (out.float() - ref.float()).abs().max().item() < 2e-2
    assert sk.STATS["calls"] == 1 and sp.SHADOW[3][0] == 1


def test_patch_tail_mid_zero_on_non_final_chunk(monkeypatch):
    """TAIL_MID 0: a non-final chunk (K3's map says the prompt is longer) has no dense tail rows; must not call FA2
    with an empty query (EXP-039a: CUDA invalid argument -> SPA disabled)."""
    W, p, sp, sk, logs = _patch(monkeypatch, HERMES_SPA_TAIL_MID=0)

    class _K:
        STATE = {"enabled": True, "prefill_rows": ["r0"]}
        REQ = {"r0": {"prompt_len": 200_000}}

        @staticmethod
        def score_final_chunk(*a, **k):
            return None
    p._KVC = _K
    q, kvt, plan = _batch([(40_000, 3000)])
    ref = _ref(q, kvt, plan)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    w.plan(**plan)
    out = w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert sp.STATE["enabled"], logs
    assert sk.STATS["calls"] == 1 and p._STATS["spa_calls"] == 1
    assert torch.isfinite(out.float()).all()
    assert (out.float() - ref.float()).abs().max().item() > 1e-3      # every row went sparse (no dense tail)

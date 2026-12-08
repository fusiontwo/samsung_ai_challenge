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
    sp.attend(seg, q, k, v, pages, P, sel.unsqueeze(0), kk, p_loc, D ** -0.5, 0.9, 1.1, out, acc, lse, so)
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
    assert (out[cs:3000].float() - ref[cs:3000].float()).abs().max().item() < 3e-2     # dense tail rows
    assert (out[3000:].float() - ref[3000:].float()).abs().max().item() < 3e-2         # shallow request
    # random keys: attention is uniform, the output is a mean of noise and half the keys give an unrelated mean, so
    # only finiteness is checked here; sparse-row accuracy is covered by the executor / concentrated tests above
    assert torch.isfinite(out[:cs].float()).all()
    # last layer and dense-listed layers stay dense
    sp.STATE["layer"] = 31
    w.plan(**plan)
    out2 = w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert sk.STATS["calls"] == 1
    assert (out2.float() - ref.float()).abs().max().item() < 3e-2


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
    assert (out.float() - ref.float()).abs().max().item() < 3e-2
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
    assert (out.float() - ref.float()).abs().max().item() < 3e-2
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


def test_executor_exact_per_row_group(monkeypatch):
    """ng row groups, each its own per-head selection: every group exact vs the fp32 masked reference (causal chunk
    part per group: bottom-right aligned)."""
    s = _spa(monkeypatch)
    P, c, ng, kk = 40_000, 900, 4, 120
    k, v, pages, _ = _cache(P + c, seed=7)
    q = torch.randn(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    sp, seg = s.SPA(HQ, HKV, D, torch.device("cuda")), _seg()
    p_loc = (P - s.WINDOW) // 64 * 64
    nb = p_loc // 64
    g = torch.Generator(device="cuda").manual_seed(8)
    sel = torch.stack([torch.stack([torch.randperm(nb, device="cuda", generator=g)[:kk].sort().values
                                    for _ in range(HKV)]) for _ in range(ng)]).to(torch.int32).contiguous()
    out = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    acc = torch.empty(c, HQ, D, device="cuda"); lse = torch.empty(HQ, c, device="cuda")
    so = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    sp.attend(seg, q, k, v, pages, P, sel, kk, p_loc, D ** -0.5, 0.9, 1.1, out, acc, lse, so)
    K, V = _dense_kv(k, pages, P + c, 0.9), _dense_kv(v, pages, P + c, 1.1)
    for gi, (g0, g1) in enumerate(sp.bounds(c, ng)):
        allowed = torch.zeros(HKV, P, dtype=torch.bool, device="cuda")
        allowed[:, p_loc:] = True
        for h in range(HKV):
            for b in sel[gi, h].tolist():
                allowed[h, b * 64:(b + 1) * 64] = True
        ref = _ref_attn(q, K, V, P, D ** -0.5, allowed)[g0:g1]
        assert _rel(out[g0:g1], ref) < 1e-2, gi


def test_row_groups_select_per_group(monkeypatch):
    """Two halves of a chunk attend different needles: with 2 groups each half keeps its own needle blocks."""
    s = _spa(monkeypatch, HERMES_SPA_TAU=0.9, HERMES_SPA_RHO_MIN=0.0, HERMES_SPA_RHO_MAX=0.5, HERMES_SPA_GROUPS=2)
    P, c = 60_000, 1024
    na = {h: [150 + 7 * h] for h in range(HKV)}
    nbk = {h: [600 + 3 * h] for h in range(HKV)}
    k, v, pages, u = _cache(P + c, seed=9, needles={h: na[h] + nbk[h] for h in range(HKV)})
    # needle keys share direction u[h]; make the two needle sets distinguishable: second set along -u
    from hermes.kernels import spa as _unused  # noqa: F401
    kf = k.float()
    for h in range(HKV):
        p = int(pages[nbk[h][0]])
        kf[p, h] = -kf[p, h]
    k = kf.to(torch.float8_e4m3fn)
    q = torch.randn(c, HQ, D, device="cuda") * 0.3
    for h in range(HKV):
        q[:c // 2, h * G:(h + 1) * G] += u[h] * 60.0
        q[c // 2:, h * G:(h + 1) * G] -= u[h] * 60.0
    q = q.to(torch.bfloat16)
    sp = s.SPA(HQ, HKV, D, torch.device("cuda"))
    sel, kept, p_loc, cov = sp.select(q, k, pages, P, D ** -0.5, 1.0)
    assert sel.shape[0] == 2
    for h in range(HKV):
        assert na[h][0] in sel[0, h].tolist() and nbk[h][0] in sel[1, h].tolist()


def test_far_dense_kernel_matches_torch(monkeypatch):
    """One pass: block LSE of every block (== block_lse) + exact attention of the sampled rows over the far blocks."""
    s = _spa(monkeypatch)
    n = 20_000
    k, v, pages, _ = _cache(n, seed=11)
    nb_all, nb_far = n // 64, (n - 4096) // 64
    q = torch.randn(64, HQ, D, device="cuda", dtype=torch.bfloat16)
    blse_buf = torch.empty(HQ * 64 * nb_all, device="cuda")
    o_part = torch.empty(s.SPLITS * HQ * 64 * D, device="cuda")
    l_part = torch.empty(s.SPLITS * HQ * 64, device="cuda")
    blse, o_far, l_far = s.far_dense(q, k, v, pages, nb_all, nb_far, 0.0625 * 0.9, blse_buf, o_part, l_part)
    ref_b = s.block_lse(q, k, pages, nb_all, 0.0625 * 0.9, torch.empty(HQ * 64 * nb_all, device="cuda")).clone()
    assert (blse - ref_b).abs().max().item() < 1e-2
    K = _dense_kv(k, pages, nb_far * 64, 0.9).repeat_interleave(G, dim=1)
    V = _dense_kv(v, pages, nb_far * 64, 1.0).repeat_interleave(G, dim=1)
    logits = torch.einsum("rhd,nhd->hrn", q.float(), K) * 0.0625
    ref_l = torch.logsumexp(logits, -1)
    ref_o = torch.einsum("hrn,nhd->rhd", torch.softmax(logits, -1), V)
    assert (l_far - ref_l).abs().max().item() < 3e-2
    assert _rel(o_far, ref_o) < 2e-2


def test_delta_makes_sampled_rows_exact(monkeypatch):
    """Delta on (2 row groups, fixed keep 10%): the sampled rows equal dense attention; all rows finite; error vs
    dense not larger than without Delta."""
    s = _spa(monkeypatch, HERMES_SPA_TAU=1.1, HERMES_SPA_RHO_MIN=0.1, HERMES_SPA_RHO_MAX=0.1)
    P, c = 50_000, 1500
    k, v, pages, _ = _cache(P + c, seed=12)
    g = torch.Generator(device="cuda").manual_seed(13)
    base = torch.randn(1, HQ, D, device="cuda", generator=g) * 2.0      # correlated rows (as in real chunks)
    q = (base + 0.5 * torch.randn(c, HQ, D, device="cuda", generator=g)).to(torch.bfloat16)
    sp, seg = s.SPA(HQ, HKV, D, torch.device("cuda"), groups=2), _seg()
    bufs = lambda: (torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16), torch.empty(c, HQ, D, device="cuda"),
                    torch.empty(HQ, c, device="cuda"), torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16))
    out_d, acc, lse, so = bufs()
    sp.run_rows(seg, q, k, v, pages, P, D ** -0.5, 0.9, 1.1, out_d, acc, lse, so, delta=True)
    out_n, acc, lse, so = bufs()
    sp.run_rows(seg, q, k, v, pages, P, D ** -0.5, 0.9, 1.1, out_n, acc, lse, so, delta=False)
    dense = torch.empty_like(out_d)
    seg.run_one(q, k, v, pages, P, c, D ** -0.5, 0.9, 1.1, dense)
    rows = sp._row_index(c, 2)
    assert torch.isfinite(out_d.float()).all()
    assert _rel(out_d[rows], dense[rows]) < 2e-2
    assert _rel(out_d, dense) <= _rel(out_n, dense) + 1e-3


def test_delta_mean_mode_runs(monkeypatch):
    """mean-Delta (one shared correction per row group): finite; the rows' MEAN output error is not larger."""
    s = _spa(monkeypatch, HERMES_SPA_TAU=1.1, HERMES_SPA_RHO_MIN=0.1, HERMES_SPA_RHO_MAX=0.1)
    P, c = 50_000, 1500
    k, v, pages, _ = _cache(P + c, seed=14)
    g = torch.Generator(device="cuda").manual_seed(15)
    base = torch.randn(1, HQ, D, device="cuda", generator=g) * 2.0
    q = (base + 0.5 * torch.randn(c, HQ, D, device="cuda", generator=g)).to(torch.bfloat16)
    sp, seg = s.SPA(HQ, HKV, D, torch.device("cuda"), groups=2), _seg()
    res = {}
    for mode in ("mean", False):
        out = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
        acc = torch.empty(c, HQ, D, device="cuda"); lse = torch.empty(HQ, c, device="cuda")
        so = torch.empty(c, HQ, D, device="cuda", dtype=torch.bfloat16)
        sp.run_rows(seg, q, k, v, pages, P, D ** -0.5, 0.9, 1.1, out, acc, lse, so, delta=mode)
        res[mode] = out
    dense = torch.empty_like(res[False])
    seg.run_one(q, k, v, pages, P, c, D ** -0.5, 0.9, 1.1, dense)
    assert torch.isfinite(res["mean"].float()).all()
    bias = lambda o: ((o.float() - dense.float()).mean(0).norm() / dense.float().mean(0).norm()).item()
    assert bias(res["mean"]) <= bias(res[False]) + 1e-3

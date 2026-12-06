"""SEG-FA2 patch, exercised the way vLLM v0.34's FlashInfer backend calls it (needs a GPU + the vLLM image):
  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 vllm/vllm-openai:v0.34.0 \
      -m pytest -q tests/correctness/test_seg_fa2_patch.py
Checks: (1) same output as the FlashInfer path for a mixed batch of prefill requests (with and without cached
context, unaligned lengths), with the HND views vLLM passes; (2) the online A/B decides and logs; (3) any error in
the SEG path falls back to FlashInfer for the call and for good, without raising (zero-error rule)."""
import importlib
import os

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("vllm")

HQ, HKV, D, PAGE = 16, 4, 256, 64


def _install(monkeypatch, **env):
    for k, v in env.items():
        monkeypatch.setenv(k, str(v))
    from vllm.v1.attention.backends import flashinfer as fib
    import flashinfer
    monkeypatch.setattr(fib, "BatchPrefillWithPagedKVCacheWrapper", flashinfer.BatchPrefillWithPagedKVCacheWrapper)
    import hermes.engine.seg_fa2_patch as p
    p = importlib.reload(p)
    logs = []
    p.install(log=logs.append)
    return fib.BatchPrefillWithPagedKVCacheWrapper, p, logs


def _batch(reqs, seed=0):
    """reqs: list of (ctx, chunk). Returns q, kv views, plan kwargs (vLLM-style: global indices, CPU indptr)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    pages_per = [(c + n + PAGE - 1) // PAGE for c, n in reqs]
    total_pages = sum(pages_per) + 5
    kv = (torch.randn(total_pages, HKV, PAGE, 2 * D, device="cuda", generator=g) * 0.5).to(torch.float8_e4m3fn)
    k, v = kv.split(D, dim=-1)
    perm = torch.randperm(total_pages, device="cuda", generator=g).to(torch.int32)
    qo, ip, last = [0], [3], []          # indptr does not start at 0 (vLLM slices a global array)
    for (c, n), npg in zip(reqs, pages_per):
        qo.append(qo[-1] + n)
        ip.append(ip[-1] + npg)
        last.append(c + n - (npg - 1) * PAGE)
    indices = torch.cat([perm[:3], perm[: sum(pages_per)]])  # 3 dummy decode pages first
    q = torch.randn(qo[-1], HQ, D, device="cuda", dtype=torch.bfloat16, generator=g)
    plan = dict(qo_indptr=torch.tensor(qo, dtype=torch.int32), paged_kv_indptr=torch.tensor(ip, dtype=torch.int32),
                paged_kv_indices=indices, paged_kv_last_page_len=torch.tensor(last, dtype=torch.int32),
                num_qo_heads=HQ, num_kv_heads=HKV, head_dim_qk=D, page_size=PAGE, causal=True,
                sm_scale=D ** -0.5, window_left=-1, logits_soft_cap=None, q_data_type=torch.bfloat16,
                kv_data_type=torch.float8_e4m3fn, o_data_type=torch.bfloat16)
    return q, (k, v), plan


def _ref(q, kvt, plan):
    import flashinfer
    w = flashinfer.BatchPrefillWithPagedKVCacheWrapper(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    w.plan(**plan)
    return w.run(q, kvt, k_scale=0.9, v_scale=1.1)


@pytest.mark.parametrize("autotune", [0, 1])
def test_matches_flashinfer_mixed_batch(monkeypatch, autotune):
    W, p, logs = _install(monkeypatch, HERMES_SEG_FA2_AUTOTUNE=autotune, HERMES_SEG_FA2_TRIAL_SAMPLES=2,
                          HERMES_SEG_FA2_TRIAL_MIN_CTX=1000)
    reqs = [(0, 1500), (20_000, 3001), (777, 1088)]
    q, kvt, plan = _batch(reqs)
    ref = _ref(q, kvt, plan)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    for it in range(4):
        w.plan(**plan)
        out = torch.empty(q.shape[0], HQ * D, device="cuda", dtype=torch.bfloat16)   # vLLM passes 2-D views too
        w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=out.view(-1, HQ, D))
        torch.cuda.synchronize()
        assert (out.view(-1, HQ, D).float() - ref.float()).abs().max().item() < 2e-2
    assert p._STATS["seg_calls"] >= 1 and p._STATS["errors"] == 0, logs
    if autotune:
        assert any("online A/B" in m for m in logs), logs


def test_error_falls_back_without_raising(monkeypatch):
    W, p, logs = _install(monkeypatch, HERMES_SEG_FA2_AUTOTUNE=0)
    q, kvt, plan = _batch([(5000, 2000)])
    ref = _ref(q, kvt, plan)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    w.plan(**plan)
    import hermes.kernels.seg_fa2 as kmod

    def boom(*a, **k):
        raise RuntimeError("injected")
    monkeypatch.setattr(kmod.SegFA2, "run_one", boom)
    out = w.run(q, kvt, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert (out.float() - ref.float()).abs().max().item() < 2e-2
    assert any("DISABLED" in m for m in logs)
    # next step: plain FlashInfer, SEG never called again
    w.plan(**plan)
    out2 = w.run(q, kvt, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert (out2.float() - ref.float()).abs().max().item() < 2e-2
    assert p._STATS["errors"] == 1

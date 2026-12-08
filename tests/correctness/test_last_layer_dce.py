"""LL-DCE (src/hermes/engine/last_layer_dce.py) on the SEG-FA2 path (needs a GPU + the vLLM image):
  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 vllm/vllm-openai:v0.34.0 \
      -m pytest -q tests/correctness/test_last_layer_dce.py
Checks: on a last-layer call only the last R rows of each prefill request are computed, they are BIT-IDENTICAL to the
full SEG-FA2 call (same key segmentation and merge order), including the query sub-chunk path; dead rows are zero;
the A/B 'fi' decision does not stop LL-DCE; an error falls back to FlashInfer with full rows."""
import importlib
import types

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
pytest.importorskip("vllm")

from test_seg_fa2_patch import HQ, D, _batch, _install, _ref  # noqa: E402


def _fake_lldce(active=True):
    import collections
    m = types.SimpleNamespace(STATS=collections.Counter())
    m.flag = active
    m.active = lambda: m.flag
    return m


@pytest.mark.parametrize("qchunk", [8192, 1024])
def test_rows_bit_identical(monkeypatch, qchunk):
    W, p, logs = _install(monkeypatch, HERMES_SEG_FA2_AUTOTUNE=0, HERMES_SEG_FA2_QCHUNK=qchunk,
                          HERMES_SEG_FA2_SEG=4096)
    reqs = [(0, 1500), (20_000, 3001), (777, 1088), (9000, 1)]
    q, kvt, plan = _batch(reqs, seed=3)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    w.plan(**plan)
    full = torch.empty_like(q)
    w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=full)
    fake = _fake_lldce()
    p._LLDCE = fake
    w.plan(**plan)
    dce = torch.full_like(q, float("nan"))
    w.run(q, kvt, q_scale=1.0, k_scale=0.9, v_scale=1.1, out=dce)
    torch.cuda.synchronize()
    qo = plan["qo_indptr"].tolist()
    for a, b in zip(qo[:-1], qo[1:]):
        r = min(b - a, 2)                   # default HERMES_LLDCE_ROWS=2 (1 row takes FA2's GQA-packed path: 1 ulp off)
        x, y = dce[b - r:b].float(), full[b - r:b].float()
        if torch.cuda.get_device_capability() >= (8, 9):
            assert torch.equal(x, y), (a, b)
        else:   # A100 (SM80): FA2 picks another tiling for 2 rows at q_chunk 1024 -> at most 1 bf16 ulp apart
            assert ((x - y).abs() <= y.abs() * 2 ** -7 + 1e-6).all(), (a, b)
        assert torch.count_nonzero(dce[a:b - r]) == 0
    assert fake.STATS["calls"] == 1 and fake.STATS["rows_skipped"] == sum(n - min(n, 2) for _, n in reqs)
    assert p._STATS["errors"] == 0, logs
    ref = _ref(q, kvt, plan)
    for b in qo[1:]:
        assert (dce[b - 1].float() - ref[b - 1].float()).abs().max().item() < 2e-2


def test_runs_after_ab_chose_flashinfer(monkeypatch):
    W, p, logs = _install(monkeypatch, HERMES_SEG_FA2_AUTOTUNE=1, HERMES_SEG_FA2_TRIAL_SAMPLES=1,
                          HERMES_SEG_FA2_TRIAL_MIN_CTX=1000, HERMES_SEG_FA2_MIN_GAIN=0.99)  # SEG can never win
    fake = _fake_lldce(active=False)
    p._LLDCE = fake
    q, kvt, plan = _batch([(5000, 2000)], seed=4)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    for _ in range(3):                      # trial call, then decision on the next run
        w.plan(**plan)
        w.run(q, kvt, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
        torch.cuda.synchronize()
    assert any("using FlashInfer" in m for m in logs), logs
    fake.flag = True
    w.plan(**plan)
    out = w.run(q, kvt, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert fake.STATS["calls"] == 1 and torch.count_nonzero(out[:-2]) == 0
    ref = _ref(q, kvt, plan)
    assert (out[-1].float() - ref[-1].float()).abs().max().item() < 2e-2


def test_error_falls_back_full_rows(monkeypatch):
    W, p, logs = _install(monkeypatch, HERMES_SEG_FA2_AUTOTUNE=0)
    p._LLDCE = _fake_lldce()
    q, kvt, plan = _batch([(5000, 2000)], seed=5)
    ref = _ref(q, kvt, plan)
    w = W(torch.empty(256 << 20, dtype=torch.uint8, device="cuda"), "HND")
    w.plan(**plan)
    import hermes.kernels.seg_fa2 as kmod
    monkeypatch.setattr(kmod.SegFA2, "run_one", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("injected")))
    out = w.run(q, kvt, k_scale=0.9, v_scale=1.1, out=torch.empty_like(q))
    torch.cuda.synchronize()
    assert (out.float() - ref.float()).abs().max().item() < 2e-2      # every row computed by FlashInfer
    assert any("DISABLED" in m for m in logs)

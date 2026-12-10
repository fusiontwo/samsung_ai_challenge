"""GPU: the draft layer's attention from its ring equals plain attention over exactly the window (int8 per-token-head KV)."""
import types

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
from test_pth_decode import D, H, HQ, _ref  # noqa: E402
from test_pth_seg import _impl  # noqa: E402
from vllm.v1.attention.ops.triton_reshape_and_cache_flash import (  # noqa: E402
    triton_reshape_and_cache_flash_per_token_head_quant as put)

from hermes.engine import mtp_window as mw  # noqa: E402
from hermes.kernels.pth_decode import PthDecode  # noqa: E402

PAGE, DQ, SLOTS = 1088, 3, 4


def _run(prompts, chunk, answers):
    """Requests on different slots: prefill in chunks, then joint decode rows; every call checked against the stock kernel on a
    linear copy of the same K/V."""
    torch.manual_seed(0)
    dev = torch.device("cuda")
    im = _impl()
    im.scale = D ** -0.5
    win = mw.Windows(PAGE, 2 * PAGE, 4)
    r = 5
    mw.STATE.update(win=win, off=None, ring=dict(kv=torch.zeros(SLOTS * r, H, PAGE, 2 * (D + 4), device=dev, dtype=torch.int8),
                                                 r=r, page=PAGE, slots=SLOTS, impl=None))
    dec = PthDecode(max_seqs=16, device=dev, tile=64, warps=2, stages=1, waves=8, max_qt=DQ)
    shared = {"dec": dec, "spec_k": DQ - 1, "spec_mq": True}
    n = len(prompts)
    total = max(prompts) + 3 * answers + 8
    K, V = (torch.randn(n, total, H, D, device=dev, dtype=torch.bfloat16) for _ in range(2))
    npg = -(-total // PAGE)
    lin = torch.zeros(n * npg, H, PAGE, 2 * (D + 4), device=dev, dtype=torch.int8)
    li = _impl()
    lk, lv = li._pth_key_value_caches(lin)
    put(K.view(-1, H, D), V.view(-1, H, D), lk, lv, li._k_scale_cache, li._v_scale_cache,
        (torch.arange(n, device=dev)[:, None] * npg * PAGE + torch.arange(total, device=dev)).view(-1),
        kv_quant_mode=li._kv_quant_mode)
    slots = [(2 * i + 1) % SLOTS for i in range(n)]
    for s in slots:
        win.add_request(s)
    worst = 0.0

    def call(rows_c, lens, pf):
        """As mtp_window._run_model: the draft layer runs on the kept tokens only."""
        nonlocal worst
        full = [0]
        for c in rows_c:
            full.append(full[-1] + c)
        left = [t - x if p else 0 for t, x, p in zip(prompts, lens, pf)]
        rows = win.rows(slots, rows_c, lens, pf, left)
        _, red = mw.kept_rows(full, n, win.w, pf, left)
        rows_c = [red[i + 1] - red[i] for i in range(n)]
        if red[n] == 0:
            return
        qsl = [0]
        for c in rows_c:
            qsl.append(qsl[-1] + c)
        k = torch.cat([K[i, x - c:x] for i, (c, x) in enumerate(zip(rows_c, lens))])
        v = torch.cat([V[i, x - c:x] for i, (c, x) in enumerate(zip(rows_c, lens))])
        q = torch.randn(qsl[-1], HQ, D, device=dev, dtype=torch.bfloat16)
        out = torch.full_like(q, 7.0)
        mw.STATE["step"] = dict(slots=slots, lens=lens, rows=rows, qsl=qsl)
        md = types.SimpleNamespace(hermes_qsl=torch.tensor(qsl, dtype=torch.int32),
                                   seq_lens=torch.tensor(lens, device=dev, dtype=torch.int32))
        mw.attend(im, shared, q, k, v, md, out, HQ, H, D)
        for i, j, off in mw.query_rows(qsl, 0, n, DQ):
            keys = lens[i] - off - rows[i] * PAGE
            bt = torch.arange(i * npg + rows[i], (i + 1) * npg, device=dev, dtype=torch.int32)[None]
            ref = _ref(li, lk, lv, bt, torch.tensor([keys], device=dev, dtype=torch.int32), q[j:j + 1])
            worst = max(worst, ((out[j].float() - ref[0].float()).norm() / ref.float().norm()).item())

    pos = [0] * n
    while any(p < t for p, t in zip(pos, prompts)):
        c = [min(chunk, t - p) if p < t else 1 for p, t in zip(pos, prompts)]
        pf = [p < t for p, t in zip(pos, prompts)]
        call(c, [p + x for p, x in zip(pos, c)], pf)
        pos = [p + x for p, x in zip(pos, c)]
    for s in range(answers):
        c = [DQ] * n if s % 3 else [1 + (i + s) % DQ for i in range(n)]
        call(c, [p + x for p, x in zip(pos, c)], [False] * n)
        pos = [p + 1 + (s + i) % x for i, (p, x) in enumerate(zip(pos, c))]
        call([1] * n, [p + 1 for p in pos], [False] * n)          # the second draft step
    mw.STATE.update(win=None, ring=None, step=None)
    return worst


def test_two_requests_chunks_and_drafts():
    assert _run([20021, 9000], 7616, 40) < 0.01


def test_long_answer_wraps_the_ring():
    assert _run([3000], 1000, 2500) < 0.01

"""GPU: the draft layer's windowed attention equals plain attention over exactly the window (int8 per-token-head KV)."""
import types

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a GPU", allow_module_level=True)
from test_pth_decode import D, HQ, _ref, _setup  # noqa: E402

from hermes.engine import mtp_window as mw  # noqa: E402
from hermes.kernels.pth_decode import PthDecode  # noqa: E402

PAGE, DQ = 1088, 3


def _case(qlens, lens, rows):
    im, kc, vc, bt, sl, _ = _setup(lens, page=PAGE)
    q = torch.randn(sum(qlens), HQ, D, device=kc.device, dtype=torch.bfloat16)
    dec = PthDecode(max_seqs=16, device=q.device, tile=64, warps=2, stages=1, waves=8, max_qt=DQ)
    qsl = torch.tensor([0] + list(torch.tensor(qlens).cumsum(0)), dtype=torch.int32)
    md = types.SimpleNamespace(hermes_qsl=qsl, seq_lens=sl, block_table=bt)
    mw.STATE.update(win=mw.Windows(PAGE, 2 * PAGE), rows=rows, lens=lens, dev=None)
    out = torch.full_like(q, 7.0)
    impl = types.SimpleNamespace(scale=D ** -0.5)
    caches = (kc, vc, im._k_scale_cache, im._v_scale_cache)
    assert mw.attend(impl, {"dec": dec, "spec_k": DQ - 1, "spec_mq": True}, caches, q, md, out, HQ, D)
    mw.STATE.update(rows=None, lens=None, dev=None)
    return im, kc, vc, bt, q, out, qsl.tolist()


def _check(qlens, lens, rows):
    im, kc, vc, bt, q, out, qsl = _case(qlens, lens, rows)
    for i, (n, c, b) in enumerate(zip(lens, qlens, rows)):
        want = [qsl[i + 1] - 1] if c > DQ else range(qsl[i], qsl[i + 1])
        for j in range(qsl[i], qsl[i + 1]):
            if j not in want:
                assert out[j].abs().max() == 0        # dead rows: zeros, never uninitialized memory
                continue
            keys = n - (qsl[i + 1] - 1 - j) - b * PAGE
            ref = _ref(im, kc, vc, bt[i:i + 1, b:], torch.tensor([keys], device=q.device, dtype=torch.int32), q[j:j + 1])
            assert (out[j].float() - ref.view(HQ, D).float()).abs().max() < 2e-2, (i, j)


def test_uniform_speculative_rows():
    _check([3, 3], [20021, 9000], [17, 6])


def test_chunk_next_to_speculative_rows():
    _check([3, 3, 4000], [20021, 9000, 30000], [17, 6, 26])


def test_rows_without_drafts_and_short_tails():
    _check([1, 2, 500], [20021, 9000, 7028], [17, 6, 6])


def test_one_token_rows():
    _check([1, 1], [20021, 9000], [17, 6])

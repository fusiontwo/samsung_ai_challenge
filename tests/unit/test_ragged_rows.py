"""Pseudo-rows of speculative decode rows with different numbers of drafts (hermes.engine.pth_seg_patch.ragged_rows)."""
from hermes.engine.pth_seg_patch import ragged_rows


def test_every_token_once_with_its_own_key_count():
    qsl = [0, 3, 4, 6, 9]
    rows = ragged_rows(qsl, 4)
    assert [j for _, j, _ in rows] == list(range(9))
    for i, j, off in rows:
        assert qsl[i] <= j < qsl[i + 1]
        assert off == qsl[i + 1] - 1 - j          # the row's last token sees every key, the one before one less


def test_only_the_decode_rows_in_front():
    assert ragged_rows([0, 1, 3, 4000], 2) == [(0, 0, 0), (1, 1, 1), (1, 2, 0)]

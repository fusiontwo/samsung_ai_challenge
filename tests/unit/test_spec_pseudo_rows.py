"""Speculative decode rows (1 + k query tokens) as one-token pseudo-rows (hermes.engine.pth_seg_patch.spec_pseudo_rows).

The decode kernel attends one query token to the first `len` keys of a block table. A row of dq query tokens whose
length (query tokens included) is L is causal attention of token j over L - (dq - 1 - j) keys: the test checks the
index arithmetic and, on a small dense example, that the pseudo-rows reproduce causal multi-token attention."""
import numpy as np

from hermes.engine.pth_seg_patch import spec_pseudo_rows


def _tables(nmax, dq):
    return np.repeat(np.arange(nmax), dq), np.tile(np.arange(dq - 1, -1, -1), nmax)


def test_lengths_and_block_tables():
    dq, nreq = 3, 3
    row, off = _tables(8, dq)
    seq = np.array([10, 7, 100, 999, 999], dtype=np.int32)             # padded entries are ignored
    bt = np.arange(5 * 4, dtype=np.int32).reshape(5, 4)
    pbt, lens = spec_pseudo_rows(seq, bt, row, off, nreq, dq)
    assert lens.tolist() == [8, 9, 10, 5, 6, 7, 98, 99, 100]
    assert pbt.shape == (9, 4)
    for r in range(nreq):
        for j in range(dq):
            assert pbt[r * dq + j].tolist() == bt[r].tolist()


def test_k_equals_one_and_single_row():
    row, off = _tables(4, 2)
    pbt, lens = spec_pseudo_rows(np.array([5], dtype=np.int32), np.array([[7, 8]], dtype=np.int32), row, off, 1, 2)
    assert lens.tolist() == [4, 5] and pbt.tolist() == [[7, 8], [7, 8]]


def test_pseudo_rows_equal_causal_attention():
    rng = np.random.default_rng(0)
    dq, d = 3, 8
    lens_full = [11, 6]                                                  # two requests, dq query tokens each
    row, off = _tables(4, dq)
    # one "page" per request holding its keys / values (the cache already contains the query tokens' K/V)
    K = [rng.standard_normal((L, d)) for L in lens_full]
    V = [rng.standard_normal((L, d)) for L in lens_full]
    Q = [rng.standard_normal((dq, d)) for _ in lens_full]

    def attend(q, k, v):
        s = k @ q
        p = np.exp(s - s.max())
        return (p / p.sum()) @ v

    # reference: causal attention of the dq tokens of each row (token j is at position L - dq + j)
    ref = [attend(Q[r][j], K[r][: L - dq + j + 1], V[r][: L - dq + j + 1])
           for r, L in enumerate(lens_full) for j in range(dq)]
    pbt, plens = spec_pseudo_rows(np.array(lens_full), np.arange(2).reshape(2, 1), row, off, 2, dq)
    got = [attend(Q[p // dq][p % dq], K[int(pbt[p, 0])][: plens[p]], V[int(pbt[p, 0])][: plens[p]])
           for p in range(2 * dq)]
    for a, b in zip(ref, got):
        assert np.allclose(a, b)

"""Failure 10: speculative decoding + rejected drafts -> a row attends to the wrong keys (CPU part: the row arithmetic
the split-KV decode path uses, against a paged cache that still holds the K/V of rejected drafts).

Record: AGENTS.md 2026-12-10 22:30 (EXP-075 run 4, dev GPU, hermes:v1.3.2-rc8, MTP k=2 with the full 1 + k budget):
every answer was wrong, ended after 2-29 tokens with finish reason "stop": rows of 1 + k query tokens went through the
split attention path with capture-time / upper-bound lengths (vLLM's host lengths assume every draft was accepted).
Fixed in 9a9bcde (ancestor of golden): such steps take the stock kernel; the split-KV path (HERMES_PTH_DEC_SPEC=2,
HERMES_PTH_DEC_RAGGED=1, production) takes the DEVICE lengths of THIS step and expands each row into one-token
pseudo-rows: `hermes.engine.pth_seg_patch.spec_pseudo_rows` (rows of exactly 1 + k tokens) and `ragged_rows` (rows with
fewer drafts). A runtime error switches the path off and logs it (feature_check: DEGRADED).

Invariant tested (randomised, seeds / k / acceptance / lengths varied, no fixed example): whatever drafts were
rejected in earlier steps, every query token of the current step sees exactly the keys of its causal prefix: the
accepted history plus the query tokens before it, never a stale key of a rejected draft (left in the cache beyond the
accepted length) and never a later query token. Equal to dense causal attention to 1e-12.

NOT covered on CPU: the GPU kernels, the stock-kernel routing of full-graph speculative steps (inline in
pth_seg_patch.install's forward, no seam), and GDN / conv state rollback after a rejection
(tests/correctness/test_gdn_mtp_rollback.py exists: GPU part NOT RUN here).
"""
import numpy as np
import pytest

from benchmarks.evaluation import feature_check as fc
from hermes.engine.pth_seg_patch import ragged_rows, spec_pseudo_rows

import detector_lib as dl

PAGE, D = 16, 8
STALE = np.nan       # K/V of a rejected draft: any read of one turns the output into NaN


def _attend(q, k, v):
    s = k @ q
    p = np.exp(s - s.max())
    return (p / p.sum()) @ v


class PagedCache:
    """Per request: pages in a shared pool (block table = page ids, shuffled), K/V written at absolute positions."""

    def __init__(self, rng, nreq, cap):
        self.rng, self.npages = rng, -(-cap // PAGE)
        ids = rng.permutation(nreq * self.npages)
        self.bt = ids.reshape(nreq, self.npages)
        self.K = rng.standard_normal((nreq * self.npages * PAGE, D))
        self.V = rng.standard_normal((nreq * self.npages * PAGE, D))

    def slot(self, r, pos):
        return self.bt[r, pos // PAGE] * PAGE + pos % PAGE

    def keys(self, bt_row, n):
        """The first n keys of a block-table row: what the decode kernel reads for length n."""
        idx = [bt_row[p // PAGE] * PAGE + p % PAGE for p in range(n)]
        return self.K[idx], self.V[idx]


def _simulate(seed, nreq, k, steps, ragged):
    """Speculative decoding of nreq requests for `steps` steps. Each step every request writes its query tokens
    (1 + drafts) at its accepted length, attention runs over the pseudo-rows, then a random number of its drafts is
    accepted; the K/V of rejected ones stay in the cache (marked stale) until overwritten. Returns the largest
    difference between the pseudo-row attention and dense causal attention over the true sequence."""
    rng = np.random.default_rng(seed)
    dq_max = 1 + k
    acc = rng.integers(200, 3000, nreq)                         # accepted (true) history length per request
    cache = PagedCache(rng, nreq, int(acc.max()) + steps * dq_max + PAGE)
    true = [list(range(int(a))) for a in acc]                    # true sequence = positions with valid K/V
    worst = 0.0
    row_t, off_t = np.repeat(np.arange(nreq), dq_max), np.tile(np.arange(dq_max - 1, -1, -1), nreq)
    for _ in range(steps):
        drafts = rng.integers(0, k + 1, nreq) if ragged else np.full(nreq, k)
        qlen = 1 + drafts
        qsl = np.concatenate([[0], np.cumsum(qlen)])
        Q = rng.standard_normal((int(qsl[-1]), D))
        for r in range(nreq):                                    # the step writes K/V of its query tokens
            for j in range(int(qlen[r])):
                s = cache.slot(r, int(acc[r]) + j)
                cache.K[s], cache.V[s] = rng.standard_normal(D), rng.standard_normal(D)
        seq_lens = acc + qlen                                     # DEVICE length of this step: history + query
        if ragged:
            rows = ragged_rows(qsl.tolist(), nreq)
            assert sorted(j for _, j, _ in rows) == list(range(int(qsl[-1])))      # every query token exactly once
            pseudo = [(i, j, int(seq_lens[i]) - o) for i, j, o in rows]
        else:
            bt, lens = spec_pseudo_rows(seq_lens, cache.bt, row_t, off_t, nreq, dq_max)
            assert bt.shape[0] == lens.shape[0] == nreq * dq_max
            for p in range(nreq * dq_max):
                assert (bt[p] == cache.bt[p // dq_max]).all()
            pseudo = [(p // dq_max, p, int(lens[p])) for p in range(nreq * dq_max)]
        for i, j, n in pseudo:
            pos = int(acc[i]) + (j - int(qsl[i]))                # absolute position of query token j
            assert n == pos + 1                                   # causal: itself and everything before it
            got = _attend(Q[j], *cache.keys(cache.bt[i], n))
            assert np.isfinite(got).all(), f"request {i} token {j} read a stale key (length {n})"
            idx = [cache.slot(i, p) for p in true[i] + list(range(int(acc[i]), pos + 1))]
            want = _attend(Q[j], cache.K[idx], cache.V[idx])
            worst = max(worst, float(np.abs(got - want).max()))
        for r in range(nreq):                                     # verification: accept a prefix of the drafts
            a = int(rng.integers(0, int(drafts[r]) + 1))
            true[r] += list(range(int(acc[r]), int(acc[r]) + a + 1))
            for p in range(int(acc[r]) + a + 1, int(acc[r]) + int(qlen[r])):          # rejected: stale K/V stays
                s = cache.slot(r, p)
                cache.K[s], cache.V[s] = STALE, STALE
            acc[r] += a + 1
    return worst


@pytest.mark.parametrize("seed, nreq, k", [(1, 3, 1), (2, 5, 1), (3, 4, 2), (4, 1, 2), (5, 6, 3)])
def test_uniform_rows_never_see_rejected_drafts_or_later_tokens(seed, nreq, k):
    assert _simulate(seed, nreq, k, steps=6, ragged=False) < 1e-12


@pytest.mark.parametrize("seed, nreq, k", [(11, 4, 1), (12, 6, 2), (13, 3, 3), (14, 8, 2)])
def test_ragged_rows_never_see_rejected_drafts_or_later_tokens(seed, nreq, k):
    assert _simulate(seed, nreq, k, steps=6, ragged=True) < 1e-12


def test_the_model_detects_a_length_that_assumes_every_draft_was_accepted():
    """Guard of the test itself: with vLLM's optimistic host length (every earlier draft accepted) a row reads stale
    keys of rejected drafts and the output is far off."""
    rng = np.random.default_rng(7)
    cache = PagedCache(rng, 1, 600)
    acc, k = 300, 2
    for p in range(acc + 1, acc + 1 + k):                        # the k rejected drafts behind the new token
        s = cache.slot(0, p)
        cache.K[s], cache.V[s] = STALE, STALE
    q = rng.standard_normal(D)
    assert np.isfinite(_attend(q, *cache.keys(cache.bt[0], acc + 1))).all()
    assert not np.isfinite(_attend(q, *cache.keys(cache.bt[0], acc + 1 + k))).any()


@pytest.mark.parametrize("line, flag", [
    ("pth_seg: speculative split-KV decode DISABLED, stock kernel for speculative rows from now on: RuntimeError: x",
     "HERMES_PTH_DEC_SPEC"),
    ("pth_seg: ragged speculative decode DISABLED, stock kernel for these rows from now on: RuntimeError: x",
     "HERMES_PTH_DEC_RAGGED")])
def test_a_speculative_decode_path_that_switched_itself_off_is_a_mismatch(line, flag):
    r = fc.check(dl.production_log(extra=[line]))
    assert fc.verdict(r) == "MISMATCH" and {x["flag"]: x["status"] for x in r["not_active"]}.get(flag) == "DEGRADED"

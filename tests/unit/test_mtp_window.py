"""Host bookkeeping of the draft window (hermes.engine.mtp_window): only positions whose target hidden state was computed
and whose K/V the request itself wrote may be inside a window."""
import random

from hermes.engine.mtp_window import Windows, kept_rows, query_rows, ring_blocks, write_rows

P = 1088


def _simulate(w, prompt, cached, chunk, answer, k=2, seed=0):
    """One request on slot 3: prefill in chunks, then decode rows of 1 + k tokens with rejections. Yields (window start,
    true length, rows, valid positions)."""
    rnd = random.Random(seed)
    w.add_request(3)
    valid, pos = set(), cached
    while pos < prompt:
        c = min(chunk, prompt - pos)
        if pos + c < prompt:
            c = (pos + c) // P * P - pos or c
        pos += c
        valid |= set(range(max(pos - c, pos - w.w), pos))      # LL-DCE computes the last w.w rows of a chunk
        yield w.rows([3], [c], [pos], [True])[0] * P, pos, c, valid
    done = 0
    while done < answer:
        ub = pos + 1 + k                                        # drafts optimistic on the host
        got = rnd.randint(1, 1 + k)
        valid |= set(range(pos, ub))
        yield w.rows([3], [1 + k], [ub], [False])[0] * P, ub, 1 + k, valid
        pos += got
        done += got


def test_window_holds_only_valid_positions():
    for prompt, cached in ((208571, 0), (20021, 0), (9000, 6 * P), (6 * P + 40, 6 * P), (6 * P + 2, 6 * P), (500, 0)):
        for chunk in (7616, 3264):
            w = Windows(P, 2 * P)
            for start, length, rows, valid in _simulate(w, prompt, cached, chunk, 3000):
                assert start <= length - (1 if rows > 3 else rows)      # every queried token is inside
                assert all(p in valid for p in range(start, length)), (prompt, cached, start, length)


def test_window_is_at_least_one_block_after_a_long_prompt_and_bounded():
    w = Windows(P, 2 * P, max_blocks=4)
    seen = list(_simulate(w, 100000, 0, 7616, 9000))
    for start, length, rows, _ in seen:
        assert length - start <= max(2 * P, 4 * P) + P
    last_prefill = [x for x in seen if x[2] > 3][-1]
    assert last_prefill[1] - last_prefill[0] >= min(P, last_prefill[2])


def test_a_reused_slot_starts_again():
    w = Windows(P, 2 * P)
    w.rows([3], [7616], [7616 * 5], [True])
    w.add_request(3)
    assert w.rows([3], [40], [6 * P + 40], [True]) == [6]


def test_small_w_is_raised_to_two_blocks():
    assert Windows(P, 16).w == 2 * P


def test_ring_never_serves_a_stale_or_foreign_position():
    """Replay of the ring with the true (device) lengths: every position a query may read was written for that position."""
    for prompt, cached, chunk in ((208571, 0, 7616), (9000, 6 * P, 7616), (6 * P + 40, 6 * P, 7616), (20000, 0, 900), (500, 0, 7616)):
        for seed in range(3):
            rnd, w, r, slot = random.Random(seed), Windows(P, 2 * P, 4), 5, 3
            w.add_request(slot)
            cell = {}                                   # (ring block, offset) -> position

            def step(c, true_len, host_len, pf, left=0):
                b = w.rows([slot], [c], [host_len], [pf], [left])[0]
                keep, qsl = kept_rows([0, c], 1, w.w, [pf], [left])
                assert qsl == [0, len(keep)] and keep == list(range(c - len(keep), c))     # a suffix of the row
                if left >= w.w:
                    assert not keep
                    return
                tok, _, back = write_rows(qsl, 1, w.w)
                for bk in back:
                    pos = true_len - bk
                    cell[slot * r + (pos // P) % r, pos % P] = pos
                blocks = ring_blocks(slot, b, r, r)
                for _, j, off in query_rows(qsl, 0, 1, 3):
                    last = true_len - 1 - off
                    assert b * P <= last
                    for pos in (b * P, (b * P + last) // 2, last, *range(max(b * P, last - 5), last)):
                        assert cell[blocks[pos // P - b], pos % P] == pos, (prompt, chunk, pos, true_len)
            pos = cached
            while pos < prompt:
                c = min(chunk, prompt - pos)
                pos += c
                step(c, pos, pos, True, prompt - pos)
            if prompt - cached >= 2 * P:                # the skipped chunks cost no window: at least one full block is left
                assert prompt - w.rows([slot], [3], [prompt + 3], [False])[0] * P >= P
            for _ in range(3000):
                late = rnd.randint(0, 2)                # rejected drafts the host does not know of yet
                step(3, pos + 3, pos + 3 + late, False)
                pos += rnd.randint(1, 3)

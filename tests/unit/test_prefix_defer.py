from types import SimpleNamespace as NS

from hermes.scheduler.prefix_defer import find_inflight_owner, shared_hash_blocks


def req(hashes, computed=0, prompt=None, spb=0, rid="r"):
    return NS(block_hashes=hashes, num_computed_tokens=computed, num_prompt_tokens=prompt or len(hashes) * 16,
              shared_prefix_boundary=spb, request_id=rid)


def sched(running, block=64, hbs=16):
    return NS(running=running, hash_block_size=hbs, cache_config=NS(block_size=block))


def test_shared_blocks():
    assert shared_hash_blocks([1, 2, 3], [1, 2, 4]) == 2 and shared_hash_blocks([], [1]) == 0


def test_hold_while_owner_prefills_shared_part():
    book = list(range(100))  # 100 hash blocks of 16 tokens = 1600 tokens
    r = req(book + [900, 901], computed=320)
    b = req(book + [500], rid="b")
    owner, j = find_inflight_owner(sched([r]), b)
    assert owner is r and j == 1600 // 64 * 64


def test_no_hold_when_owner_passed_junction_or_decoding():
    book = list(range(100))
    assert find_inflight_owner(sched([req(book + [9], computed=1600)]), req(book + [5]))[0] is None
    dec = req(book + [9], computed=1616, prompt=1616)
    assert find_inflight_owner(sched([dec]), req(book + [5]))[0] is None


def test_no_hold_for_short_shared_prefix():
    r = req([1, 2, 3, 4, 5, 6, 7, 8, 9], computed=0)
    assert find_inflight_owner(sched([r]), req([1, 2, 3, 99]))[0] is None  # 48 tokens < 2 blocks of 64

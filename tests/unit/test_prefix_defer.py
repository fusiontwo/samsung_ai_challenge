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


# ---- junction pin (I-16) ----
import hermes.scheduler.prefix_defer as PD  # noqa: E402


class Blk:
    def __init__(self, ref=0, null=False):
        self.ref_cnt, self.is_null = ref, null


class Pool:
    def __init__(self, n=100):
        self.num_gpu_blocks, self.free = n, set()

    def get_num_free_blocks(self):
        return 7

    def touch(self, blocks):
        for b in blocks:
            b.ref_cnt += 1

    def free_blocks(self, blocks, evict_first=False):
        for b in blocks:
            b.ref_cnt -= 1


def pin_sched(reqs, hit_blocks, hit=4352, n=100):
    pool = Pool(n)
    kvm = NS(block_pool=pool, get_computed_blocks=lambda r: (NS(blocks=hit_blocks), hit, 0))
    return NS(requests={r.request_id: r for r in reqs}, running=[], waiting=list(reqs), kv_cache_manager=kvm,
              cache_config=NS(block_size=1088))


def _reset():
    PD._PINS.clear()
    PD._HELD.clear()
    for k in PD.STATS:
        PD.STATS[k] = 0


def test_pin_holds_hit_pages_until_scheduled():
    _reset()
    attn = [Blk(1), Blk(1), Blk(0), Blk(0)]          # 2 still held by the running owner, 2 evictable
    state = [Blk(null=True), Blk(null=True), Blk(null=True), Blk(0)]   # GDN state page at the junction
    b = req([1], rid="b")
    s = pin_sched([b], (attn, state))
    PD.pin_hit(s, b)
    assert [x.ref_cnt for x in attn] == [2, 2, 1, 1] and state[3].ref_cnt == 1
    assert PD._PINS["b"][2] == 3                      # pages that were evictable
    PD.unpin_due(s)                                   # not scheduled yet: kept
    assert state[3].ref_cnt == 1
    b.num_computed_tokens = 4352                      # scheduled with the full hit
    PD.unpin_due(s)
    assert [x.ref_cnt for x in attn] == [1, 1, 0, 0] and state[3].ref_cnt == 0
    assert not PD._PINS and PD.STATS["unpin_scheduled"] == 1 and PD.STATS["sched_hit_short"] == 0


def test_pin_released_when_request_leaves_or_times_out(monkeypatch):
    _reset()
    blk = [Blk(0)]
    b = req([1], rid="b")
    s = pin_sched([b], ([blk[0]],))
    PD.pin_hit(s, b)
    del s.requests["b"]                               # aborted while waiting
    PD.unpin_due(s)
    assert blk[0].ref_cnt == 0 and PD.STATS["unpin_gone"] == 1
    c = req([1], rid="c")
    s = pin_sched([c], ([blk[0]],))
    PD.pin_hit(s, c)
    monkeypatch.setattr(PD, "PIN_MAX_S", -1.0)
    PD.unpin_due(s)
    assert blk[0].ref_cnt == 0 and PD.STATS["unpin_timeout"] == 1


def test_pin_respects_pool_fraction_cap():
    _reset()
    many = [Blk(0) for _ in range(20)]               # 20 evictable pages > 15% of 100
    b = req([1], rid="b")
    s = pin_sched([b], (many,), n=100)
    PD.pin_hit(s, b)
    assert all(x.ref_cnt == 0 for x in many) and PD.STATS["pin_skipped_cap"] == 1


def test_held_request_pinned_right_after_owner_passes_junction():
    _reset()
    owner = req(list(range(10)), computed=0, rid="r")
    b = req(list(range(10)), rid="b")
    st = [Blk(0)]
    s = pin_sched([b, owner], ([st[0]],))
    s.running = [owner]
    PD._HELD["b"] = (b, owner, 2176)
    PD.unpin_due(s)                                   # owner not there yet: no pin
    assert st[0].ref_cnt == 0 and "b" in PD._HELD
    owner.num_computed_tokens = 2176
    PD.unpin_due(s)
    assert st[0].ref_cnt == 1 and "b" in PD._PINS and "b" not in PD._HELD

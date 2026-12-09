"""K3 decode-time block selection (src/hermes/engine/kv_compress.py). Runs in the vLLM image:
  docker run --rm --gpus all -v $PWD:/w -w /w -e PYTHONPATH=src --entrypoint python3 vllm/vllm-openai:v0.34.0 \
      -m pytest -q tests/correctness/test_kv_compress.py
Checks: (1) the compacted block table / seq_len select exactly the kept blocks + tail, so attention over the compacted
view equals reference attention over that key subset (positions untouched); (2) scoring picks the blocks the window
queries attend to; (3) non-eligible rows and prefill rows are never touched."""
import dataclasses

import pytest

torch = pytest.importorskip("torch")

from hermes.engine import kv_compress as K  # noqa: E402

BLOCK = K.BLOCK


@dataclasses.dataclass
class Common:
    num_reqs: int
    block_table_tensor: "torch.Tensor"
    seq_lens: "torch.Tensor"
    seq_lens_cpu_upper_bound: "torch.Tensor"
    query_start_loc_cpu: "torch.Tensor" = None
    slot_mapping: "torch.Tensor" = None


def _setup(monkeypatch, lens, qlens, eligible_rows, page):
    K.REQ.clear()
    monkeypatch.setattr(K, "TRIGGER", "always")
    K.STATE.update(enabled=True, rows=[f"r{i}" for i in range(len(lens))], qlens=qlens)
    for i, L in enumerate(lens):
        K.REQ[f"r{i}"] = {"max_tokens": 1200 if i in eligible_rows else 128, "prompt_len": L - 1,
                          "scores": None, "keep": None}
    per = BLOCK // page
    maxp = max((L + page - 1) // page for L in lens)
    bt = torch.arange(len(lens) * maxp, dtype=torch.int32).view(len(lens), maxp) + 1000
    qsl = torch.tensor([0] + list(__import__("itertools").accumulate(qlens)), dtype=torch.int32)
    # slot of each scheduled token = its true position through the original table
    slots = []
    for i, (L, q) in enumerate(zip(lens, qlens)):
        for pos in range(L - q, L):
            slots.append(int(bt[i, pos // page]) * page + pos % page)
    return Common(len(lens), bt, torch.tensor(lens, dtype=torch.int32), torch.tensor(lens, dtype=torch.int32),
                  qsl, torch.tensor(slots, dtype=torch.int64)), per


@pytest.mark.parametrize("page", [BLOCK, 64])
def test_compact_selects_kept_blocks_and_tail(monkeypatch, page):
    monkeypatch.setattr(K, "KEEP_MIN", 10 * BLOCK)
    monkeypatch.setattr(K, "KEEP_FRAC", 0.0)
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    L0 = 100 * BLOCK + 37 + 1          # prompt 100 blocks + 37 tokens, 1 generated token
    common, per = _setup(monkeypatch, [L0, 5000, 70_000], [1, 1, 300], {0, 2}, page)
    sc = torch.zeros(101)
    hot = [3, 17, 50, 51, 52, 80, 90]
    sc[hot] = 1.0
    K.REQ["r0"]["scores"] = sc
    K.REQ["r2"]["scores"] = torch.ones(65)
    cm, changed = K.compact(common, page)
    assert changed
    keep = K.REQ["r0"]["keep"]
    tail0 = 100 - K.RECENT
    budget = 10 - 1 - K.RECENT
    assert keep[-1] == tail0 and keep[0] == 0 and len(keep) - 2 == budget
    assert set(hot) <= set(keep[:-1])
    cols = [b * per + j for b in keep[:-1] for j in range(per)] + list(range(tail0 * per, (L0 + page - 1) // page))
    assert torch.equal(cm.block_table_tensor[0, :len(cols)], common.block_table_tensor[0, cols])
    removed = (tail0 - (len(keep) - 1)) * BLOCK
    assert int(cm.seq_lens[0]) == L0 - removed and int(cm.seq_lens_cpu_upper_bound[0]) == L0 - removed
    # row 1: not eligible (short prompt / short output); row 2: prefill row -> untouched
    assert torch.equal(cm.block_table_tensor[1:], common.block_table_tensor[1:])
    assert cm.seq_lens[1:].tolist() == common.seq_lens[1:].tolist()
    assert K.REQ["r2"]["keep"] is None


def test_compacted_view_equals_attention_over_key_subset(monkeypatch):
    """Positions are carried by the (already rotated) keys, so dropping blocks = masking those keys."""
    monkeypatch.setattr(K, "KEEP_MIN", 6 * BLOCK)
    monkeypatch.setattr(K, "KEEP_FRAC", 0.0)
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    g = torch.Generator().manual_seed(0)
    L = 20 * BLOCK + 11
    common, per = _setup(monkeypatch, [L], [1], {0}, BLOCK)
    K.REQ["r0"]["scores"] = torch.rand(21, generator=g)
    cm, _ = K.compact(common, BLOCK)
    pool = torch.randn(2000, BLOCK, 8, generator=g)             # page id -> keys
    kfull = pool[common.block_table_tensor[0].long() - 1000].reshape(-1, 8)[:L]
    n = int(cm.seq_lens[0])
    kview = pool[cm.block_table_tensor[0].long() - 1000].reshape(-1, 8)[:n]
    keep = K.REQ["r0"]["keep"]
    mask = torch.zeros(L, dtype=torch.bool)
    for b in keep[:-1]:
        mask[b * BLOCK:(b + 1) * BLOCK] = True
    mask[keep[-1] * BLOCK:] = True
    assert torch.equal(kview, kfull[mask])
    before = K.STATS["audit_slot_mismatch"]
    K._audit(common, cm.block_table_tensor, cm.seq_lens, BLOCK, 1, {0})       # new token = last read position
    assert K.STATS["audit_slot_mismatch"] == before and K.STATS["audit_stale_read"] == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Triton gather)")
def test_scores_find_attended_blocks(monkeypatch):
    from hermes.kernels.seg_fa2 import gather_dequant
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    HQ, HKV, D, PAGE = 16, 4, 256, 64
    L, c = 12 * BLOCK, 512
    n_pages = L // PAGE
    k_cache = (torch.randn(n_pages, HKV, PAGE, D, device="cuda") * 0.1).to(torch.float8_e4m3fn)
    pages = torch.arange(n_pages, device="cuda", dtype=torch.int32)
    q = torch.zeros(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    # make the window queries match the keys of block 7 strongly
    kb = k_cache.float()[7 * BLOCK // PAGE:(8 * BLOCK) // PAGE].permute(0, 2, 1, 3).reshape(-1, HKV, D)
    q[-K.WINDOW:] = (kb.mean(0).repeat_interleave(HQ // HKV, 0) * 400).to(torch.bfloat16)
    scale = D ** -0.5
    kf = k_cache.float().permute(0, 2, 1, 3).reshape(-1, HKV, D).repeat_interleave(HQ // HKV, 1)
    logits = torch.einsum("qhd,khd->hqk", q.float(), kf) * scale
    lse = torch.logsumexp(logits, -1)                            # [HQ, c] (full non-causal rows: test only)
    K.REQ.clear()
    K.STATE.update(enabled=True, prefill_rows=["r0"])
    K.REQ["r0"] = {"max_tokens": 1200, "prompt_len": L, "scores": None, "keep": None}
    kbuf = torch.empty(L, HKV, D, device="cuda", dtype=torch.bfloat16)
    K.score_final_chunk(0, q, k_cache, pages, L, c, scale, 1.0, lse, gather_dequant, kbuf, 4096)
    sc = K.REQ["r0"]["scores"]
    assert K.STATS["errors"] == 0
    assert int(sc.argmax()) == 7
    assert abs(float(sc.sum()) - HQ * K.WINDOW) / (HQ * K.WINDOW) < 0.02   # probabilities sum to 1 per row


def test_free_dropped_nulls_exactly_the_dropped_blocks(monkeypatch):
    import types

    class Blk:
        def __init__(self, i, null=False):
            self.block_id, self.is_null = i, null

    class Pool:
        def __init__(self):
            self.freed = []

        def free_blocks(self, bl):
            self.freed += list(bl)

        def get_num_free_blocks(self):
            return len(self.freed)

    class FullAttentionManager:
        block_size = BLOCK

    null = Blk(0, True)
    m = FullAttentionManager()
    m._null_block, m.block_pool = null, Pool()
    m.req_to_blocks = {"r0": [Blk(i + 1) for i in range(30)], "r1": [Blk(i + 100) for i in range(30)]}
    sched = types.SimpleNamespace(running=[types.SimpleNamespace(request_id="r0", num_computed_tokens=28 * BLOCK),
                                           types.SimpleNamespace(request_id="r1", num_computed_tokens=28 * BLOCK)],
                                  waiting=[],
                                  kv_cache_manager=types.SimpleNamespace(coordinator=types.SimpleNamespace(
                                      single_type_managers=(object(), m))))
    K.REQ.clear()
    K.STATE.update(enabled=True, attn_mgr=None)
    K.REQ["r0"] = {"keep": [0, 4, 9, 25], "keep_t": 0.0, "prompt_len": 27 * BLOCK, "compacted_steps": 1}
    K.REQ["r1"] = {"keep": [], "keep_t": 0.0, "prompt_len": 27 * BLOCK}       # not compacted
    K.free_dropped(sched)
    assert not m.block_pool.freed, "must not free before the worker compacted the request on >= 2 steps"
    K.REQ["r0"]["compacted_steps"] = 2
    K.free_dropped(sched)
    b = m.req_to_blocks["r0"]
    dropped = [i for i in range(1, 25) if i not in (4, 9)]
    assert all(b[i] is null for i in dropped)
    assert all(b[i] is not null for i in [0, 4, 9] + list(range(25, 30)))
    assert sorted(x.block_id for x in m.block_pool.freed) == sorted(i + 1 for i in dropped)
    assert all(x is not null for x in m.req_to_blocks["r1"])
    K.free_dropped(sched)                       # idempotent
    assert len(m.block_pool.freed) == len(dropped)


def test_compaction_persists_on_every_decode_step(monkeypatch):
    """FAIL-0008 regression: the keep set must be applied on every decode step, not only on the first one."""
    monkeypatch.setattr(K, "KEEP_MIN", 10 * BLOCK)
    monkeypatch.setattr(K, "KEEP_FRAC", 0.0)
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    L0 = 60 * BLOCK + 5
    common, _ = _setup(monkeypatch, [L0], [1], {0}, BLOCK)
    K.REQ["r0"]["scores"] = torch.rand(61)
    _, ch1 = K.compact(common, BLOCK)
    keep = K.REQ["r0"]["keep"]
    removed = (keep[-1] - (len(keep) - 1)) * BLOCK
    for step in range(1, 4):                 # later steps: the sequence grew, the scores are gone
        L = L0 + step
        c = Common(1, common_bt(L), torch.tensor([L], dtype=torch.int32), torch.tensor([L], dtype=torch.int32),
                   torch.tensor([0, 1], dtype=torch.int32),
                   torch.tensor([int(common_bt(L)[0, (L - 1) // BLOCK]) * BLOCK + (L - 1) % BLOCK]))
        later, ch = K.compact(c, BLOCK)
        assert ch, f"compaction must stay on at decode step {step + 1}"
        assert int(later.seq_lens[0]) == L - removed
    assert ch1 and K.REQ["r0"]["compacted_steps"] == 4


def common_bt(L, page=BLOCK):
    maxp = (L + page - 1) // page
    return (torch.arange(maxp, dtype=torch.int32) + 1000).view(1, maxp)


def test_rows_must_match_query_lengths(monkeypatch):
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    common, _ = _setup(monkeypatch, [40 * BLOCK, 50 * BLOCK], [1, 1], {0, 1}, BLOCK)
    K.REQ["r0"]["scores"] = torch.rand(41)
    K.STATE["qlens"] = [1, 7]                 # stale row info (e.g. a dummy run): must not compact
    _, changed = K.compact(common, BLOCK)
    assert not changed and K.STATS["skipped_unmapped"] >= 1


def test_audit_detects_stale_read_of_reallocated_block(monkeypatch):
    """Simulates the FAIL-0008 situation: row 0 (freed, uncompacted) reads a page that row 1 writes."""
    monkeypatch.setattr(K, "MIN_PROMPT", 10 ** 9)          # nothing eligible -> no compaction
    common, _ = _setup(monkeypatch, [5 * BLOCK, 3 * BLOCK], [1, 1], set(), BLOCK)
    stolen = int(common.block_table_tensor[0, 2])            # a block row 0 still has in its table ...
    common.block_table_tensor[1, 2] = stolen                 # ... was reallocated to row 1, which writes into it
    common.slot_mapping[1] = stolen * BLOCK + (3 * BLOCK - 1) % BLOCK
    K.REQ["r0"]["freed"] = True
    before = dict(K.STATS)
    K.STATE["enabled"] = True
    K._audit(common, common.block_table_tensor, common.seq_lens, BLOCK, 2, set())
    assert K.STATS["audit_stale_read"] > before.get("audit_stale_read", 0)
    assert K.STATS["audit_freed_uncompacted"] > before.get("audit_freed_uncompacted", 0)


def test_mixed_selection_covers_document_and_respects_budget(monkeypatch):
    monkeypatch.setattr(K, "KEEP_MIN", 20 * BLOCK)
    monkeypatch.setattr(K, "KEEP_FRAC", 0.0)
    monkeypatch.setattr(K, "MIX", 0.5)
    r = {"prompt_len": 100 * BLOCK + 3, "scores": torch.zeros(101)}
    r["scores"][[5, 6, 7]] = 1.0
    keep = K._select(r)
    kept, tail0 = keep[:-1], keep[-1]
    assert len(kept) == 20 - (100 - tail0) and {5, 6, 7} <= set(kept)
    assert max(kept[1:]) > 80 and min(kept[1:]) < 20          # spread over the whole document
    assert len(set(kept)) == len(kept)


def test_full_cudagraph_padded_batch_compacts_real_rows_only(monkeypatch):
    """FULL CUDA graphs pass num_reqs_after_padding (inactive rows after the real ones). The real rows must still be
    compacted (A100 production path) and the padded rows left untouched; a freed request must never trigger the
    'row mapping unavailable' fallback because of padding."""
    monkeypatch.setattr(K, "KEEP_MIN", 10 * BLOCK)
    monkeypatch.setattr(K, "KEEP_FRAC", 0.0)
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    monkeypatch.setattr(K, "AUDIT", True)
    L0 = 60 * BLOCK + 5
    common, _ = _setup(monkeypatch, [L0, 3000], [1, 1], {0}, BLOCK)
    K.REQ["r0"]["scores"] = torch.rand(61)
    K.REQ["r0"]["freed"] = True                  # worst case: dropped blocks already released
    pad = 2                                      # padded to a captured batch size of 4
    bt = torch.cat([common.block_table_tensor, torch.zeros(pad, common.block_table_tensor.shape[1], dtype=torch.int32)])
    sl = torch.cat([common.seq_lens, torch.zeros(pad, dtype=torch.int32)])
    qsl = torch.cat([common.query_start_loc_cpu, common.query_start_loc_cpu[-1:] + torch.arange(1, pad + 1)])
    slots = torch.cat([common.slot_mapping, torch.full((pad,), -1, dtype=torch.int64)])
    padded = Common(4, bt, sl, sl.clone(), qsl.to(torch.int32), slots)
    before = dict(K.STATS)
    cm, changed = K.compact(padded, BLOCK)
    assert changed and K.STATE["enabled"]
    keep = K.REQ["r0"]["keep"]
    removed = (keep[-1] - (len(keep) - 1)) * BLOCK
    assert int(cm.seq_lens[0]) == L0 - removed
    assert cm.seq_lens[1:].tolist() == sl[1:].tolist() and torch.equal(cm.block_table_tensor[1:], bt[1:])
    for k in ("audit_stale_read", "audit_slot_mismatch", "audit_freed_uncompacted", "skipped_unmapped"):
        assert K.STATS.get(k, 0) == before.get(k, 0), k
    assert not K.STATE.get("must_preempt")


def test_metadata_with_fewer_rows_than_scheduled_is_rejected(monkeypatch):
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    common, _ = _setup(monkeypatch, [40 * BLOCK, 50 * BLOCK], [1, 1], {0, 1}, BLOCK)
    K.REQ["r0"]["scores"] = torch.rand(41)
    short = dataclasses.replace(common, num_reqs=1)
    _, changed = K.compact(short, BLOCK)
    assert not changed and K.STATS["skipped_unmapped"] >= 1


def test_small_release_is_not_worth_compressing(monkeypatch):
    """EXP-028 S4: ~70K-token books with a 64K floor released 10-18% only; below MIN_DROP_FRAC nothing is dropped."""
    monkeypatch.setattr(K, "KEEP_MIN", 65536)
    monkeypatch.setattr(K, "KEEP_FRAC", 0.5)
    monkeypatch.setattr(K, "MIN_DROP_FRAC", 0.25)
    assert K._select({"prompt_len": 70_000, "scores": torch.rand(65)}) == []
    keep = K._select({"prompt_len": 150_000, "scores": torch.rand(138)})
    assert keep and (keep[-1] - (len(keep) - 1)) * BLOCK >= 0.25 * 150_000


class _Req:
    def __init__(self, n):
        self.num_prompt_tokens = n


class _Mgr:
    def __init__(self, free_blocks):
        import types
        self.block_pool = types.SimpleNamespace(get_num_free_blocks=lambda: free_blocks)

    def get_num_cached_tokens(self, req):
        return getattr(req, "cached", 0)


class _Sched:
    def __init__(self, waiting_tokens, free_blocks):
        self.waiting, self.kv_cache_manager = [_Req(n) for n in waiting_tokens], _Mgr(free_blocks)


def test_pressure_trigger_defers_selection_until_memory_is_short(monkeypatch):
    """TRIGGER=pressure: no compaction (full-context decode) while memory suffices; scores are kept and the keep set is
    decided on the first decode step under pressure; once decided it persists after the pressure ends."""
    monkeypatch.setattr(K, "KEEP_MIN", 10 * BLOCK)
    monkeypatch.setattr(K, "KEEP_FRAC", 0.0)
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    L0 = 60 * BLOCK + 5
    common, _ = _setup(monkeypatch, [L0], [1], {0}, BLOCK)
    monkeypatch.setattr(K, "TRIGGER", "pressure")
    monkeypatch.setitem(__import__("sys").modules, "hermes.scheduler.slo_controller", None)   # plain cache probe
    K.REQ["r0"]["scores"] = torch.rand(61)
    for waiting, free in (([], 0), ([50 * BLOCK], 60)):  # nobody waits / the waiting request fits
        K._update_pressure(_Sched(waiting, free))
        assert not K.STATE["pressure"]
        _, changed = K.compact(common, BLOCK)
        assert not changed and K.REQ["r0"]["keep"] is None and K.REQ["r0"]["scores"] is not None
    K._update_pressure(_Sched([10 * BLOCK, 80 * BLOCK], 60))      # the second one does not fit
    assert K.STATE["pressure"]
    _, changed = K.compact(common, BLOCK)
    assert changed and K.REQ["r0"]["keep"]
    K._update_pressure(_Sched([], 0))
    _, changed = K.compact(common, BLOCK)
    assert changed, "a decided keep set must stay applied (its blocks may already be released)"


# ------------------------------------------------------------------------------------------------ K3-I14 (Triton path)
def _persistent_setup(monkeypatch, page=BLOCK):
    monkeypatch.setattr(K, "KEEP_MIN", 10 * BLOCK)
    monkeypatch.setattr(K, "KEEP_FRAC", 0.0)
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    L0 = 100 * BLOCK + 37 + 1
    common, per = _setup(monkeypatch, [L0, 5000, 70_000], [1, 1, 300], {0, 2}, page)
    sc = torch.zeros(101)
    sc[[3, 17, 50, 51, 52, 80, 90]] = 1.0
    K.REQ["r0"]["scores"] = sc
    K.REQ["r2"]["scores"] = torch.ones(65)
    return common, per, L0


@pytest.mark.parametrize("page", [BLOCK, 64])
def test_persistent_view_matches_copy_view_and_keeps_addresses(monkeypatch, page):
    """compact_persistent == compact (same rows, same kept blocks, same seq_lens), through buffers whose addresses
    never change (FULL CUDA graphs replay the captured pointers), and the runner's tensors stay untouched."""
    common, per, L0 = _persistent_setup(monkeypatch, page)
    bt_orig, sl_orig = common.block_table_tensor.clone(), common.seq_lens.clone()
    st = {}
    cm, changed = K.compact_persistent(common, page, st, 8)
    assert changed and st["bt"].shape == (8, common.block_table_tensor.shape[1])
    assert torch.equal(common.block_table_tensor, bt_orig) and torch.equal(common.seq_lens, sl_orig)
    keep = K.REQ["r0"]["keep"]
    # reference: the copy-based view with the same keep set
    K.REQ["r0"]["compacted_steps"] = 0
    ref, changed_ref = K.compact(common, page)
    assert changed_ref
    n0 = int(ref.seq_lens[0])
    npg = (n0 + page - 1) // page
    assert torch.equal(cm.block_table_tensor[0, :npg], ref.block_table_tensor[0, :npg])
    assert cm.seq_lens.tolist() == ref.seq_lens.tolist()
    assert cm.seq_lens_cpu_upper_bound.tolist() == ref.seq_lens_cpu_upper_bound.tolist()
    assert torch.equal(cm.block_table_tensor[1:], common.block_table_tensor[1:])      # other rows: plain copies
    # second step (one more token): same buffers, same addresses, compaction applied again from the fresh tables
    p_bt, p_sl = cm.block_table_tensor.data_ptr(), cm.seq_lens.data_ptr()
    common.seq_lens[0] += 1
    common.seq_lens_cpu_upper_bound[0] += 1
    cm2, changed2 = K.compact_persistent(common, page, st, 8)
    assert changed2 and cm2.block_table_tensor.data_ptr() == p_bt and cm2.seq_lens.data_ptr() == p_sl
    assert int(cm2.seq_lens[0]) == n0 + 1 and K.REQ["r0"]["keep"] == keep
    assert K.STATS["errors"] == 0 or K.STATE["enabled"]


def test_persistent_view_is_substituted_even_when_nothing_is_compacted(monkeypatch):
    """A graph captured with the view must see every later step's tables: the view is refreshed and returned on every
    build, also with no request registered, K3 disabled, or a batch that cannot be mapped."""
    common, per, L0 = _persistent_setup(monkeypatch)
    st = {}
    K.REQ.clear()
    cm, changed = K.compact_persistent(common, BLOCK, st, 4)
    assert not changed and cm.block_table_tensor.data_ptr() == st["bt"].data_ptr()
    assert torch.equal(cm.block_table_tensor, common.block_table_tensor) and cm.seq_lens.tolist() == common.seq_lens.tolist()
    common2, _, _ = _persistent_setup(monkeypatch)
    common2.block_table_tensor += 7
    K.STATE["enabled"] = False                       # disabled before any keep set was decided
    cm2, changed2 = K.compact_persistent(common2, BLOCK, st, 4)
    assert not changed2 and cm2.block_table_tensor.data_ptr() == st["bt"].data_ptr()
    assert torch.equal(cm2.block_table_tensor, common2.block_table_tensor)
    K.STATE["enabled"] = True
    K.STATE["qlens"] = None                          # unmapped batch
    cm3, changed3 = K.compact_persistent(common2, BLOCK, st, 4)
    assert not changed3 and torch.equal(cm3.block_table_tensor, common2.block_table_tensor)


def test_persistent_view_padded_batch_and_error_path(monkeypatch):
    """FULL graphs pad the batch (rows after the real ones); an error while compacting restores the full-context view
    and marks freed requests for preemption instead of letting them read their original table."""
    common, per, L0 = _persistent_setup(monkeypatch)
    pad = Common(5, torch.cat([common.block_table_tensor, torch.zeros(2, common.block_table_tensor.shape[1],
                                                                       dtype=torch.int32)]),
                 torch.cat([common.seq_lens, torch.zeros(2, dtype=torch.int32)]),
                 torch.cat([common.seq_lens_cpu_upper_bound, torch.zeros(2, dtype=torch.int32)]),
                 common.query_start_loc_cpu, common.slot_mapping)
    st = {}
    cm, changed = K.compact_persistent(pad, BLOCK, st, 8)
    assert changed and cm.block_table_tensor.shape[0] == 5 and cm.seq_lens.shape[0] == 5
    assert cm.seq_lens[3:].tolist() == [0, 0] and int(cm.seq_lens[0]) < L0
    # error path: a keep set that no longer fits the table
    K.REQ["r0"]["freed"] = True
    K.REQ["r0"]["keep"] = [0, 5000]                  # tail beyond the row -> negative tail length
    K.REQ["r0"].pop("_idx", None)
    K.STATE.pop("must_preempt", None)
    cm2, changed2 = K.compact_persistent(pad, BLOCK, st, 8)
    assert not changed2 and not K.STATE["enabled"]
    assert torch.equal(cm2.block_table_tensor, pad.block_table_tensor) and cm2.seq_lens.tolist() == pad.seq_lens.tolist()
    assert "r0" in K.STATE["must_preempt"]
    K.STATE["enabled"] = True
    K.STATE.pop("must_preempt", None)


def test_persistent_view_never_reallocates(monkeypatch):
    """A table that does not fit the buffers (cannot happen with vLLM's fixed input tables) is served from the
    runner's tensors with K3 off; the buffers keep their address."""
    common, per, L0 = _persistent_setup(monkeypatch)
    st = {}
    K.compact_persistent(common, BLOCK, st, 2)       # buffers sized for max(2, 3 rows) = 3 rows
    p = st["bt"].data_ptr()
    big = Common(4, torch.zeros(4, common.block_table_tensor.shape[1], dtype=torch.int32),
                 torch.zeros(4, dtype=torch.int32), torch.zeros(4, dtype=torch.int32),
                 torch.zeros(5, dtype=torch.int32), None)
    cm, changed = K.compact_persistent(big, BLOCK, st, 2)
    assert not changed and cm is big and st["bt"].data_ptr() == p and not K.STATE["enabled"]
    K.STATE["enabled"] = True


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Triton gather)")
def test_scores_find_attended_blocks_per_token_head_int8(monkeypatch):
    """K3-I14 scoring: int8 keys with one fp32 scale per token and KV head (vLLM int8_per_token_head layout:
    cache [blocks, H, N, D], scales [blocks, N, H])."""
    from hermes.kernels.seg_fa2 import gather_dequant
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    HQ, HKV, D, PAGE = 16, 4, 256, BLOCK
    L, c = 12 * BLOCK, 512
    n_pages = L // PAGE
    g = torch.Generator(device="cuda").manual_seed(1)
    kf = torch.randn(n_pages, HKV, PAGE, D, device="cuda", generator=g) * 0.1
    sc_ = kf.abs().amax(-1).clamp_min(1e-8) / 127.0                     # [blocks, H, N]
    k_cache = torch.round(kf / sc_[..., None]).clamp(-127, 127).to(torch.int8)
    scales = sc_.permute(0, 2, 1).contiguous()                          # [blocks, N, H]
    kdq = k_cache.float() * sc_[..., None]
    pages = torch.arange(n_pages, device="cuda", dtype=torch.int32)
    q = torch.zeros(c, HQ, D, device="cuda", dtype=torch.bfloat16)
    kb = kdq[7].permute(1, 0, 2)                                         # block 7: [N, H, D]
    q[-K.WINDOW:] = (kb.mean(0).repeat_interleave(HQ // HKV, 0) * 400).to(torch.bfloat16)
    scale = D ** -0.5
    kfl = kdq.permute(0, 2, 1, 3).reshape(-1, HKV, D).repeat_interleave(HQ // HKV, 1)
    logits = torch.einsum("qhd,khd->hqk", q.float(), kfl) * scale
    lse = torch.logsumexp(logits, -1)
    K.REQ.clear()
    K.STATE.update(enabled=True, prefill_rows=["r0"])
    K.REQ["r0"] = {"max_tokens": 1200, "prompt_len": L, "scores": None, "keep": None}
    kbuf = torch.empty(L, HKV, D, device="cuda", dtype=torch.bfloat16)
    errs = K.STATS["errors"]
    K.score_final_chunk(0, q, k_cache, pages, L, c, scale, scales, lse, gather_dequant, kbuf, 4096)
    sc = K.REQ["r0"]["scores"]
    assert K.STATS["errors"] == errs and K.STATE["enabled"]
    assert int(sc.argmax()) == 7
    assert abs(float(sc.sum()) - HQ * K.WINDOW) / (HQ * K.WINDOW) < 0.03


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU (Triton gather)")
def test_scores_with_a_final_chunk_shorter_than_the_window(monkeypatch):
    """A summary that did not lead its book has only its question suffix left to prefill: fewer rows than WINDOW.
    It is scored with the rows it has (>= MIN_WINDOW) instead of never being compacted."""
    from hermes.kernels.seg_fa2 import gather_dequant
    monkeypatch.setattr(K, "MIN_PROMPT", 1000)
    HQ, HKV, D, PAGE = 16, 4, 256, BLOCK
    L, c = 12 * BLOCK, 24                                               # 24 < WINDOW (64)
    n_pages = L // PAGE
    g = torch.Generator(device="cuda").manual_seed(2)
    kf = torch.randn(n_pages, HKV, PAGE, D, device="cuda", generator=g) * 0.1
    sc_ = kf.abs().amax(-1).clamp_min(1e-8) / 127.0
    k_cache = torch.round(kf / sc_[..., None]).clamp(-127, 127).to(torch.int8)
    scales = sc_.permute(0, 2, 1).contiguous()
    kdq = k_cache.float() * sc_[..., None]
    pages = torch.arange(n_pages, device="cuda", dtype=torch.int32)
    q = (kdq[5].permute(1, 0, 2).mean(0).repeat_interleave(HQ // HKV, 0) * 400).to(torch.bfloat16).expand(c, HQ, D).contiguous()
    scale = D ** -0.5
    kfl = kdq.permute(0, 2, 1, 3).reshape(-1, HKV, D).repeat_interleave(HQ // HKV, 1)
    lse = torch.logsumexp(torch.einsum("qhd,khd->hqk", q.float(), kfl) * scale, -1)
    K.REQ.clear()
    K.STATE.update(enabled=True, prefill_rows=["r0", "r1"])
    K.REQ["r0"] = {"max_tokens": 1200, "prompt_len": L, "scores": None, "keep": None}
    K.REQ["r1"] = {"max_tokens": 1200, "prompt_len": L, "scores": None, "keep": None}
    kbuf = torch.empty(L, HKV, D, device="cuda", dtype=torch.bfloat16)
    errs, short = K.STATS["errors"], K.STATS["scored_short_window"]
    K.score_final_chunk(0, q, k_cache, pages, L, c, scale, scales, lse, gather_dequant, kbuf, 4096)
    sc = K.REQ["r0"]["scores"]
    assert K.STATS["errors"] == errs and K.STATE["enabled"] and K.STATS["scored_short_window"] == short + 1
    assert int(sc.argmax()) == 5
    assert abs(float(sc.sum()) - HQ * c) / (HQ * c) < 0.03
    # fewer rows than MIN_WINDOW: not scored
    K.score_final_chunk(1, q[:2], k_cache, pages, L, 2, scale, scales, lse[:, :2], gather_dequant, kbuf, 4096)
    assert K.REQ["r1"]["scores"] is None


def test_free_dropped_waits_for_a_waiting_sibling_of_the_same_document(monkeypatch):
    """The dropped blocks stay cached while a request of the same document has not started (its GPU prefix hit would
    be evicted), for at most SIB_WAIT_S."""
    import time
    import types

    class Blk:
        def __init__(self, i, null=False):
            self.block_id, self.is_null = i, null

    class Pool:
        def __init__(self):
            self.freed = []

        def free_blocks(self, bl):
            self.freed += list(bl)

        def get_num_free_blocks(self):
            return len(self.freed)

    class FullAttentionManager:
        block_size = BLOCK

    m = FullAttentionManager()
    m._null_block, m.block_pool = Blk(0, True), Pool()
    m.req_to_blocks = {"r0": [Blk(i + 1) for i in range(30)]}
    book = list(range(1000, 1027))
    leader = types.SimpleNamespace(request_id="r0", num_computed_tokens=28 * BLOCK, block_hashes=book + [7])
    sib = types.SimpleNamespace(request_id="s1", num_computed_tokens=0, block_hashes=book + [8])
    other = types.SimpleNamespace(request_id="o1", num_computed_tokens=0, block_hashes=list(range(5000, 5030)))
    sched = types.SimpleNamespace(running=[leader], waiting=[other, sib],
                                  kv_cache_manager=types.SimpleNamespace(coordinator=types.SimpleNamespace(
                                      single_type_managers=(object(), m))))
    monkeypatch.setattr(K, "TRIGGER", "always")
    K.REQ.clear()
    K.STATE.update(enabled=True, attn_mgr=None)
    now = time.monotonic()
    K.REQ["r0"] = {"keep": [0, 4, 9, 25], "keep_t": now - K.FREE_DELAY_S - 1, "prompt_len": 27 * BLOCK,
                   "compacted_steps": 5}
    before = K.STATS["free_deferred_sibling_steps"]
    K.free_dropped(sched)
    assert not m.block_pool.freed and K.STATS["free_deferred_sibling_steps"] == before + 1
    sched.waiting = [other]                                   # the sibling was admitted: release
    K.free_dropped(sched)
    assert len(m.block_pool.freed) == 22
    # bounded: after SIB_WAIT_S the blocks are released even if the sibling still waits
    m2 = FullAttentionManager()
    m2._null_block, m2.block_pool = Blk(0, True), Pool()
    m2.req_to_blocks = {"r0": [Blk(i + 1) for i in range(30)]}
    sched2 = types.SimpleNamespace(running=[leader], waiting=[sib],
                                   kv_cache_manager=types.SimpleNamespace(coordinator=types.SimpleNamespace(
                                       single_type_managers=(object(), m2))))
    K.STATE.update(enabled=True, attn_mgr=None)
    K.REQ["r0"] = {"keep": [0, 4, 9, 25], "keep_t": now - K.SIB_WAIT_S - 1, "prompt_len": 27 * BLOCK,
                   "compacted_steps": 5}
    K.free_dropped(sched2)
    assert len(m2.block_pool.freed) == 22

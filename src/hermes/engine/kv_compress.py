"""HERMES K3: decode-time KV block selection for long-output requests (flag HERMES_KVC=1).

Why: [model] the KV pool is mostly held by *decoding* summaries (1000+ tokens, each holding a 70-260K-token book
for 60+ s); decode-only stalls are ~25% of a saturated makespan and lossless scheduling recovers <= 3%
(docs/design/hermes_v3_design.md section 7). The rules allow KV-cache management including eviction "provided the
accuracy condition holds". This module is phase 1: it changes only what decode attention *reads* (an accuracy
probe and decode-time saving); phase 2 frees the unselected blocks in the scheduler.

Mechanism (SnapKV-style observation window, block granularity because vLLM's block table is shared by all heads
and layers of the attention group):
1. Scoring, once per request, inside the SEG-FA2 prefill wrapper on the request's *final* prompt chunk: for the
   last W prompt queries (the instruction + assistant header), every layer adds the softmax probability mass each
   1088-token manager block receives (exact row LSE from the segmented kernel, summed over heads and window).
2. Selection at the first decode step: block 0 (attention sink), the last RECENT blocks of the prompt, and the
   highest-mass blocks until KEEP tokens are reached.
3. Decode: the FlashInfer metadata builder gets, for those requests only, a block table with the kept blocks in
   order followed by the tail, and the matching shorter seq_len. Keys are stored after RoPE, so positions stay
   exact; the new token's KV is written through the unchanged slot mapping. Prefill and GDN layers are untouched.
Only requests with prompt >= MIN_PROMPT tokens and max_tokens >= MIN_MAX_TOKENS are affected (the summaries).
Any error disables the feature for good and the step runs unmodified (zero-error rule).

K3-I14 (2026-12-10): the same mechanism on the I-14 path (vLLM Triton backend, int8_per_token_head KV):
`install_triton()`. Scoring runs in the pth_seg prefill wrapper (same SEG-FA2 row LSE, keys dequantized with their
per-token-head scales). The decode view cannot be a per-step copy there: the Triton kernels (and our split-KV decode
kernel) read the block table / seq_lens tensors by address and FULL CUDA graphs replay the captured addresses, so the
attention group always reads through two K3-owned persistent buffers that every build refreshes from the runner's
tensors and compacts in place (`compact_persistent`). The runner's own tensors are never modified (the GDN group and
the slot mapping read them).
"""
from __future__ import annotations

import collections
import dataclasses
import os

MIN_PROMPT = int(os.environ.get("HERMES_KVC_MIN_PROMPT", "32768"))
MIN_MAX_TOKENS = int(os.environ.get("HERMES_KVC_MIN_MAX_TOKENS", "512"))
KEEP_FRAC = float(os.environ.get("HERMES_KVC_KEEP_FRAC", "0.5"))      # kept fraction of the prompt blocks ...
KEEP_MIN = int(os.environ.get("HERMES_KVC_KEEP_MIN", "65536"))        # ... but never fewer tokens than this
RECENT = int(os.environ.get("HERMES_KVC_RECENT_BLOCKS", "2"))         # prompt-tail blocks always kept
WINDOW = int(os.environ.get("HERMES_KVC_WINDOW", "64"))
# a request whose own final chunk is shorter than WINDOW (a sibling computed the shared prefix first, so only the
# question suffix is left) is scored with the rows it has, down to this many (dev EXP-056: 2 of 4 long requests had
# such a short final chunk and were never scored, i.e. never compacted)
MIN_WINDOW = int(os.environ.get("HERMES_KVC_MIN_WINDOW", "4"))
# when to decide the keep set: "always" (first decode step) or "pressure" (only while a waiting request does not fit:
# its uncached prompt needs more blocks than are free). Scores are kept until then and the decode reads the full
# context meanwhile; without memory pressure compression buys nothing and costs accuracy (EXP-026/027: books 5, 86).
# A100 model: same QPS as "always" within 0.5% on burst scenarios, no request compressed at the official rate.
TRIGGER = os.environ.get("HERMES_KVC_TRIGGER", "pressure")
PRESSURE_PROBE = int(os.environ.get("HERMES_KVC_PRESSURE_PROBE", "8"))   # waiting requests examined per step
# also pressure: running prefills (admitted by the I-13 overcommit credit) still need more blocks than are free
PRESSURE_RUNNING = os.environ.get("HERMES_KVC_PRESSURE_RUNNING", "1") == "1"
MIN_DROP_FRAC = float(os.environ.get("HERMES_KVC_MIN_DROP_FRAC", "0.25"))  # compress only if >= this is released
MIX = float(os.environ.get("HERMES_KVC_MIX", "0"))     # fraction of the block budget spread uniformly (coverage)
BLOCK = int(os.environ.get("HERMES_KVC_BLOCK", "1088"))                # manager block (hybrid align mode)
FREE = os.environ.get("HERMES_KVC_FREE", "0") == "1"                   # phase 2: release the dropped blocks
FREE_DELAY_S = float(os.environ.get("HERMES_KVC_FREE_DELAY_S", "3"))   # let pending host-tier stores finish first
# a compacted request's dropped blocks are not released while a request of the same document still waits without
# having started (its GPU prefix hit would be evicted and it would have to wait for a whole book of free blocks:
# A100 80GB PCIe 2026-12-10, siblings of books 32 / 48 started 90 s / 38 s late), for at most this long
SIB_WAIT_S = float(os.environ.get("HERMES_KVC_SIB_WAIT_S", "15"))

KVX = None      # hermes.engine.kvx when HERMES_KVX=1 (K3-exact: released blocks attended on the CPU)
STATS = collections.Counter()
STATE = {"enabled": True, "rows": [], "qlens": None, "prefill_rows": [], "log": print}
REQ: dict[str, dict] = {}      # req_id -> {"max_tokens", "prompt_len", "scores", "keep"}


def _disable(where, e):
    if STATE["enabled"]:
        STATE["enabled"] = False
        STATS["errors"] += 1
        STATE["log"](f"kvc: DISABLED after {where}: {type(e).__name__}: {e}")


def eligible(rid) -> dict | None:
    r = REQ.get(rid)
    if not r or r["prompt_len"] < MIN_PROMPT or (r["max_tokens"] or 0) < MIN_MAX_TOKENS:
        return None
    return r


# ------------------------------------------------------------------------------------------------ scoring
def score_final_chunk(i_prefill, q3, k_cache, pages, L, c, scale, k_scale, lse, gather_dequant, k_buf, seg_tokens):
    """Called by the SEG-FA2 wrapper for prefill request i (batch order) of one attention layer after its output
    and row LSE (lse: [HQ, c], natural log of scaled logits) are final."""
    if not STATE["enabled"]:
        return
    try:
        rows = STATE["prefill_rows"]
        if i_prefill >= len(rows):
            return
        rid = rows[i_prefill]
        r = eligible(rid)
        w = min(WINDOW, c)
        if r is None or L != r["prompt_len"] or w < min(MIN_WINDOW, WINDOW) or r.get("keep") is not None:
            return
        import torch
        hq, d = q3.shape[1], q3.shape[2]
        hkv = k_cache.shape[1]
        g = hq // hkv
        qw = q3[c - w:c].reshape(w, hkv, g, d).permute(1, 2, 0, 3).reshape(hkv, g * w, d)
        lw = lse[:, c - w:c].float().reshape(hkv, g * w, 1)
        nblk = (L + BLOCK - 1) // BLOCK
        sc = r.get("scores")
        if sc is None or sc.numel() != nblk:
            sc = r["scores"] = torch.zeros(nblk, device=q3.device, dtype=torch.float32)
        for a in range(0, L, seg_tokens):
            n = min(seg_tokens, L - a)
            kk = gather_dequant(k_cache, pages, a, n, k_scale, k_buf)          # [n, hkv, d] bf16
            for s0 in range(0, n, 4096):                                      # bounded transient (16 MiB fp32)
                s1 = min(n, s0 + 4096)
                logits = torch.bmm(qw, kk[s0:s1].permute(1, 2, 0)).float()    # [hkv, g*W, s1-s0]
                mass = torch.exp(logits * scale - lw).sum(dim=(0, 1))         # [s1-s0]
                blk = torch.arange(a + s0, a + s1, device=q3.device) // BLOCK
                sc.index_add_(0, blk, mass)
        STATS["scored_layers"] += 1
        if w < WINDOW:
            STATS["scored_short_window"] += 1
    except Exception as e:  # noqa: BLE001 - never break serving
        _disable("score", e)


def _select(r) -> list[int]:
    import torch
    L = r["prompt_len"]
    n_full = L // BLOCK                       # blocks fully inside the prompt
    tail0 = max(1, n_full - RECENT)           # blocks >= tail0 are always kept (with everything after the prompt)
    keep_tok = max(KEEP_MIN, int(KEEP_FRAC * L))
    budget = keep_tok // BLOCK - 1 - (n_full - tail0)
    cand = list(range(1, tail0))
    if budget >= len(cand) or r.get("scores") is None:
        return []                            # nothing to drop
    sc = r["scores"][1:tail0].float().cpu()
    n_uni = int(round(MIX * budget))
    uni = set()
    if n_uni > 0:                              # evenly spaced blocks: every part of the document stays visible
        step = len(cand) / n_uni
        uni = {cand[min(len(cand) - 1, int((k + 0.5) * step))] for k in range(n_uni)}
    sc2 = sc.clone()
    for b in uni:
        sc2[b - 1] = -1.0
    n_top = max(budget - len(uni), 0)
    top = torch.topk(sc2, n_top).indices.add(1).tolist() if n_top > 0 else []
    kept = sorted({0} | uni | set(top))
    if (tail0 - len(kept)) * BLOCK < MIN_DROP_FRAC * L:
        return []                             # too little to release for the risk (EXP-028 S4: ~70K books)
    return kept + [tail0]                     # tail0 marks "from here on, everything"


# ------------------------------------------------------------------------------------------------ decode view
# Lifecycle of a compacted request r (REQ[rid]):
#   scores (final prompt chunk) -> keep (first decode step, decided once) -> compacted on EVERY later decode step
#   -> after COMPACT_STEPS_BEFORE_FREE compacted steps and FREE_DELAY_S, the scheduler frees the dropped blocks
#   (r["freed"] = True). Invariant: a freed request is never read through its original block table. If the worker
#   cannot compact it any more (error), it is put on STATE["must_preempt"] and the scheduler preempts it (recompute
#   from prefix cache / host tier) instead of letting it read reallocated blocks.
# FAIL-0008 (2026-12-05): the first version gated compaction on r["scores"], which it deleted after the first decode
# step, so only the first step was compacted; once the scheduler freed the dropped blocks, decode read reallocated
# blocks (5/10 summaries degenerated after ~80 tokens).
AUDIT = os.environ.get("HERMES_KVC_AUDIT", "0") == "1"
COMPACT_STEPS_BEFORE_FREE = int(os.environ.get("HERMES_KVC_STEPS_BEFORE_FREE", "2"))


def _rows_consistent(common, qlens, n) -> bool:
    """Row i of the metadata must be the request STATE["rows"][i]: the per-row query lengths must agree."""
    qsl = getattr(common, "query_start_loc_cpu", None)
    if qsl is None:
        return False
    d = (qsl[1:n + 1] - qsl[:n]).tolist()
    return d == list(qlens[:n])


def _audit(common, bt_read, sl_read, page_size, n, compacted_rows):
    """Audit mode (costs host syncs): for every row, the pages the kernel will read are bt_read[i, :ceil(sl/page)].
    Violations counted: (a) a page another row writes this step lies in a row's read range (stale reference to a
    reallocated block); (b) a freed request read through an uncompacted table; (c) the new token's slot is not the
    last read position of its row (seq_lens / slot_mapping / block table disagreement)."""
    import torch
    sl = sl_read[:n].tolist()
    bt = bt_read[:n].cpu()
    slot = common.slot_mapping.cpu()
    qsl = common.query_start_loc_cpu[:n + 1].tolist()
    reads, writes = [], []
    for i in range(n):
        npg = (int(sl[i]) + page_size - 1) // page_size
        reads.append(set(bt[i, :npg].tolist()))
        sm = slot[qsl[i]:qsl[i + 1]]
        sm = sm[sm >= 0]
        writes.append(set((sm // page_size).tolist()))
        if i in compacted_rows and sm.numel() == 1:
            p_last = int(bt[i, (int(sl[i]) - 1) // page_size])
            if int(sm[0]) // page_size != p_last or int(sm[0]) % page_size != (int(sl[i]) - 1) % page_size:
                STATS["audit_slot_mismatch"] += 1
        r = REQ.get(STATE["rows"][i])
        if r is not None and r.get("freed") and i not in compacted_rows and STATE["qlens"][i] == 1:
            STATS["audit_freed_uncompacted"] += 1
    for i in range(n):
        for j in range(n):
            if i != j and reads[i] & writes[j]:
                STATS["audit_stale_read"] += 1
                if STATS["audit_stale_read"] <= 3:
                    STATE["log"](f"kvc: AUDIT stale read: row {i} ({STATE['rows'][i][:12]}) reads pages written by "
                                 f"row {j} ({STATE['rows'][j][:12]}): {sorted(reads[i] & writes[j])[:4]}")
    STATS["audit_steps"] += 1


def _audit_plan(builder, cm):
    """Native FlashInfer decode (SM80/A100): plan() copies the builder's paged_kv_indptr / last_page_len (computed from
    the metadata it was given) into the decode wrapper's buffers, which a FULL CUDA graph replays. Check that they
    describe the compacted rows: page count and last-page length must follow the compacted seq_len."""
    ip, lp = getattr(builder, "paged_kv_indptr", None), getattr(builder, "paged_kv_last_page_len", None)
    if ip is None or lp is None or getattr(builder, "use_trtllm_decode_attention", False):
        return
    ps = builder.page_size
    n_real = len(STATE["rows"])
    sl = (cm.seq_lens_cpu_upper_bound if cm.seq_lens_cpu_upper_bound is not None else cm.seq_lens.cpu())[:n_real]
    for i in range(n_real):
        L = int(sl[i])
        pages = int(ip.np[i + 1] - ip.np[i])
        last = int(lp.np[i])
        if pages != (L + ps - 1) // ps or (L and last != (L - 1) % ps + 1):
            STATS["audit_plan_mismatch"] += 1
    STATS["audit_plan_checked"] += 1


def _plan(common, page_size):
    """Rows to compact this step. Returns None when the batch cannot be mapped to requests (the step runs
    unmodified; raises if a freed request is in it), else (changes, n, n_real) with changes = [(row, REQ entry)].
    Decides the keep set of an eligible decode row once (first decode step, or the first one under pressure)."""
    rows, qlens = STATE["rows"], STATE["qlens"]
    n = common.num_reqs                     # FULL CUDA graphs: padded batch (inactive rows after the real ones)
    n_real = len(rows)                      # rows the model runner scheduled this step (input_batch.num_reqs)
    if qlens is None or n < n_real or not _rows_consistent(common, qlens, n_real):
        if any(REQ.get(rid, {}).get("freed") for rid in rows):
            raise RuntimeError("row mapping unavailable for a batch with freed requests")
        STATS["skipped_unmapped"] += 1
        return None
    per = BLOCK // page_size
    if per * page_size != BLOCK:
        raise ValueError(f"block {BLOCK} not a multiple of kernel page {page_size}")
    if n > n_real:
        STATS["padded_batches"] += 1
    changes = []
    for i in range(n_real):
        if qlens[i] != 1:
            continue
        r = eligible(rows[i])
        if r is None:
            continue
        if r.get("keep") is None and KVX is not None:
            # K3-exact: once triggered, the host copy proceeds regardless of later pressure changes
            if not STATE["enabled"] or (r.get("kvx") is None and TRIGGER == "pressure"
                                        and not STATE.get("pressure")):
                continue
            L = r["prompt_len"]
            tail0 = max(1, L // BLOCK - RECENT)
            if r.get("kvx") is None and (tail0 - 1) * BLOCK < MIN_DROP_FRAC * L:
                r["keep"] = []
                continue
            k = KVX.select(rows[i], r, i, common, page_size, BLOCK, tail0)
            if k is None:
                continue                  # host copy pending / armed: full-context decode this step
            r["keep"] = k
            r.pop("scores", None)
            if k:
                import time
                r["keep_t"] = time.monotonic()
                STATS["requests_compacted"] += 1
        elif r.get("keep") is None:
            if r.get("scores") is None or not STATE["enabled"]:
                continue
            if TRIGGER == "pressure" and not STATE.get("pressure"):
                continue
            r["keep"] = _select(r)
            r.pop("scores", None)
            if r["keep"]:
                import time
                r["keep_t"] = time.monotonic()
                STATS["requests_compacted"] += 1
                STATE["log"](f"kvc: {rows[i][:16]} prompt {r['prompt_len']} keeps "
                             f"{len(r['keep']) - 1} + tail of {r['prompt_len'] // BLOCK} prompt blocks")
        if r["keep"]:
            changes.append((i, r))
    return changes, n, n_real


def compact(common, page_size):
    """Return a CommonAttentionMetadata whose decode rows of compacted requests read only their kept blocks."""
    if KVX is not None:
        KVX.STATE["rows"] = []
    if not REQ:
        return common, False
    rows = STATE["rows"]
    try:
        import torch
        plan = _plan(common, page_size)
        if plan is None:
            return common, False
        changes, n, n_real = plan
        per = BLOCK // page_size
        if not changes:
            if AUDIT:
                _audit(common, common.block_table_tensor, common.seq_lens.cpu(), page_size, n_real, set())
            return common, False
        bt = common.block_table_tensor.clone()
        ub = common.seq_lens_cpu_upper_bound
        sl_ub = (ub if ub is not None else common.seq_lens.cpu()).clone()   # upper bound (async scheduling)
        removed = torch.zeros(n, dtype=common.seq_lens.dtype)
        for i, r in changes:
            kept, tail0 = r["keep"][:-1], r["keep"][-1]
            n_pages = (int(sl_ub[i]) + page_size - 1) // page_size
            cols = [b * per + j for b in kept for j in range(per)] + list(range(tail0 * per, n_pages))
            idx = torch.tensor(cols, device=bt.device, dtype=torch.long)
            bt[i, :len(cols)] = common.block_table_tensor[i, idx]
            removed[i] = (tail0 - len(kept)) * BLOCK
            r["compacted_steps"] = r.get("compacted_steps", 0) + 1
        STATS["compacted_rows"] += len(changes)
        seq_lens = common.seq_lens[:n] - removed.to(common.seq_lens.device, non_blocking=True)
        kw = dict(block_table_tensor=bt, seq_lens=seq_lens)
        if ub is not None:
            kw["seq_lens_cpu_upper_bound"] = sl_ub - removed
        if AUDIT:
            _audit(common, bt, seq_lens.cpu(), page_size, n_real, {i for i, _ in changes})
        if KVX is not None:
            KVX.set_step_rows(changes, common)
        return dataclasses.replace(common, **kw), True
    except Exception as e:  # noqa: BLE001
        _disable("compact", e)
        # freed requests must not read their original table: the scheduler preempts them (recompute)
        for rid in rows:
            if REQ.get(rid, {}).get("freed"):
                STATE.setdefault("must_preempt", set()).add(rid)
        return common, False


def compact_persistent(common, page_size, st, max_rows):
    """Graph-safe decode view (vLLM Triton backend, K3-I14). The attention group reads the block table and seq_lens
    through two persistent buffers owned by K3 (`st["bt"]`: [max_rows, max_blocks], `st["sl"]`: [max_rows]; allocated
    once so the addresses captured by FULL CUDA graphs stay valid). Every call copies the step's rows from the
    runner's tensors and then compacts the selected decode rows in the copies; the runner's tensors are untouched.
    The buffers are substituted on EVERY call (also with K3 disabled or nothing to compact): a graph captured with
    them must keep seeing the current step's tables. Returns (common', changed)."""
    import torch
    bt0, sl0 = common.block_table_tensor, common.seq_lens
    n_rows = bt0.shape[0]
    buf = st.get("bt")
    if buf is None:
        # Allocation is attempted on the builder's FIRST build only (before any CUDA graph is captured). If it
        # fails, the group reads the runner's tensors for the life of the process and K3 stays off: a view that
        # appears after graphs were captured would not be the one they replay.
        if st.get("dead"):
            return common, False
        try:
            rows = max(int(max_rows), n_rows, sl0.shape[0])
            st["sl"] = torch.zeros(rows, dtype=sl0.dtype, device=sl0.device)
            st["rm"] = torch.zeros(rows, dtype=sl0.dtype, device=sl0.device)
            buf = st["bt"] = torch.zeros((rows, bt0.shape[1]), dtype=bt0.dtype, device=bt0.device)
        except Exception as e:  # noqa: BLE001
            st["dead"] = True
            st.pop("bt", None)
            _disable("persistent view allocation", e)
            return common, False
        STATE["log"](f"kvc: persistent decode view allocated ({rows} x {bt0.shape[1]} block ids)")
    sl_buf = st["sl"]
    if (n_rows > buf.shape[0] or bt0.shape[1] != buf.shape[1] or sl0.shape[0] > sl_buf.shape[0]
            or bt0.dtype != buf.dtype or sl0.dtype != sl_buf.dtype):
        # cannot happen with vLLM's persistent input tables (fixed [max_num_reqs, max_blocks]); never reallocate (a
        # captured graph would keep the old address): serve this call from the runner's tensors, K3 off for good
        _disable("persistent view", RuntimeError(
            f"table {tuple(bt0.shape)}/{bt0.dtype}, seq_lens {tuple(sl0.shape)} vs buffers {tuple(buf.shape)}"))
        for rid in STATE["rows"]:
            if REQ.get(rid, {}).get("freed"):
                STATE.setdefault("must_preempt", set()).add(rid)
        return common, False
    bt, sl = buf[:n_rows], sl_buf[:sl0.shape[0]]
    bt.copy_(bt0)
    sl.copy_(sl0)
    out = dataclasses.replace(common, block_table_tensor=bt, seq_lens=sl)
    if not REQ:
        return out, False
    rows = STATE["rows"]
    try:
        plan = _plan(common, page_size)
        if plan is None:
            return out, False
        changes, n, n_real = plan
        if not changes:
            if AUDIT:
                _audit(common, bt, sl.cpu(), page_size, n_real, set())
            return out, False
        per = BLOCK // page_size
        ub = common.seq_lens_cpu_upper_bound
        sl_ub = (ub if ub is not None else sl0.cpu())
        removed = torch.zeros(sl0.shape[0], dtype=sl0.dtype)
        for i, r in changes:
            kept, tail0 = r["keep"][:-1], r["keep"][-1]
            n_pages = (int(sl_ub[i]) + page_size - 1) // page_size
            idx = r.get("_idx")
            if idx is None or idx.device != bt.device:
                # kept prompt blocks -> table columns: fixed for the request's life (cached on the device)
                idx = r["_idx"] = torch.tensor([b * per + j for b in kept for j in range(per)], dtype=torch.long,
                                               device=bt.device)
            nk = idx.numel()
            n_tail = n_pages - tail0 * per
            if n_tail < 0 or nk + n_tail > bt.shape[1]:
                raise RuntimeError(f"row {i}: {n_pages} pages, tail starts at page {tail0 * per}")
            bt[i, :nk] = bt0[i].index_select(0, idx)
            if n_tail:
                bt[i, nk:nk + n_tail] = bt0[i, tail0 * per:n_pages]
            removed[i] = (tail0 - len(kept)) * BLOCK
            r["compacted_steps"] = r.get("compacted_steps", 0) + 1
        STATS["compacted_rows"] += len(changes)
        rm = st["rm"][:sl0.shape[0]]
        rm.copy_(removed, non_blocking=True)
        sl.sub_(rm)
        kw = {}
        if ub is not None:
            kw["seq_lens_cpu_upper_bound"] = ub - removed.to(ub.dtype)
        if AUDIT:
            _audit(common, bt, sl.cpu(), page_size, n_real, {i for i, _ in changes})
        return (dataclasses.replace(out, **kw) if kw else out), True
    except Exception as e:  # noqa: BLE001
        _disable("compact", e)
        bt.copy_(bt0)                       # undo partial edits: full-context view for every row
        sl.copy_(sl0)
        # freed requests must not read their original table: the scheduler preempts them (recompute)
        for rid in rows:
            if REQ.get(rid, {}).get("freed"):
                STATE.setdefault("must_preempt", set()).add(rid)
        return out, False


# ------------------------------------------------------------------------------------------------ phase 2: free
def _preempt_unsafe(sched):
    ids = STATE.get("must_preempt")
    if not ids:
        return
    import time
    for req in list(sched.running):
        if req.request_id in ids:
            sched.running.remove(req)
            sched._preempt_request(req, time.monotonic())
            REQ.pop(req.request_id, None)
            STATS["safety_preemptions"] += 1
            STATE["log"](f"kvc: preempted {req.request_id[:16]} (freed blocks, compaction unavailable)")
    ids.clear()


def _update_pressure(sched):
    """Memory pressure = one of the first PRESSURE_PROBE waiting requests does not fit: its prompt minus its expected
    cache hit (GPU prefix cache, or the junction an in-flight prefill of the same document will leave, as the SLO
    controller computes it) needs more blocks than are free (prefix-cached free blocks count as free: evictable)."""
    import itertools
    p = False
    if TRIGGER == "pressure":
        try:
            from hermes.scheduler.slo_controller import expected_hit
        except Exception:  # noqa: BLE001
            def expected_hit(s, req):
                return s.kv_cache_manager.get_num_cached_tokens(req)
        free = None
        queue = itertools.chain(sched.waiting, getattr(sched, "skipped_waiting", ()) or ())
        for req in itertools.islice(queue, PRESSURE_PROBE):
            if free is None:
                free = sched.kv_cache_manager.block_pool.get_num_free_blocks()
            need = req.num_prompt_tokens - expected_hit(sched, req)
            if need > 0 and -(-need // BLOCK) + 1 > free:          # +1: the request's GDN state block
                p = True
                break
        if not p and PRESSURE_RUNNING:
            # I-13 overcommit admits a document before it fits and paces its prefill to the free blocks: the
            # pressure then sits in a RUNNING prefill (it never shows up as a waiting request that does not fit)
            try:
                from hermes.scheduler.slo_controller import _outstanding_blocks
                out = sum(_outstanding_blocks(sched, r) for r in sched.running
                          if r.num_computed_tokens < r.num_prompt_tokens)
                if out > 0:
                    if free is None:
                        free = sched.kv_cache_manager.block_pool.get_num_free_blocks()
                    p = out > free
            except Exception:  # noqa: BLE001
                STATS["pressure_running_errors"] += 1
    if p and not STATE.get("pressure"):
        STATS["pressure_onsets"] += 1
    STATE["pressure"] = p


def _has_waiting_sibling(sched, req) -> bool:
    """A waiting, not yet started request shares at least half of req's prompt (block hashes are chained: equal
    hashes at one index mean equal prefixes up to it, so one comparison per waiting request is enough)."""
    import itertools
    h = getattr(req, "block_hashes", None)
    if not h:
        return False
    k = len(h) // 2
    queue = itertools.chain(sched.waiting, getattr(sched, "skipped_waiting", ()) or ())
    for w in itertools.islice(queue, 64):
        wh = getattr(w, "block_hashes", None)
        if wh and not w.num_computed_tokens and len(wh) > k and wh[k] == h[k]:
            return True
    return False


def free_dropped(sched):
    """Scheduler side (same process as the worker with one GPU): replace the dropped blocks of compacted running
    requests by the null block in the attention group's block list and free them, like vLLM's sliding-window
    managers do. Preconditions: the request was compacted on >= COMPACT_STEPS_BEFORE_FREE decode steps (so the
    worker reads it only through the compacted table) and FREE_DELAY_S passed since the selection (pending
    host-tier stores of those blocks finish first). The tail (where new tokens are written) is kept; freed blocks
    keep their prefix-cache hash until reused. A request resumed after a preemption has its dropped positions
    re-allocated; they are freed again."""
    try:
        _preempt_unsafe(sched)
    except Exception as e:  # noqa: BLE001
        _disable("preempt", e)
    if not STATE["enabled"] or not REQ:
        return
    try:
        _update_pressure(sched)
    except Exception as e:  # noqa: BLE001
        STATE["pressure"] = TRIGGER != "pressure"
        _disable("pressure", e)
        return
    try:
        import time
        now = time.monotonic()
        mgr = STATE.get("attn_mgr")
        if mgr is None:
            ms = [m for m in sched.kv_cache_manager.coordinator.single_type_managers
                  if type(m).__name__ == "FullAttentionManager"]
            if len(ms) != 1:
                raise RuntimeError(f"expected one full-attention manager, got {len(ms)}")
            mgr = STATE["attn_mgr"] = ms[0]
            if mgr.block_size != BLOCK:
                raise RuntimeError(f"attention block size {mgr.block_size} != {BLOCK}")
        for req in sched.running:
            r = REQ.get(req.request_id)
            if not r or not r.get("keep") or now - r.get("keep_t", now) < FREE_DELAY_S \
                    or r.get("compacted_steps", 0) < COMPACT_STEPS_BEFORE_FREE \
                    or req.num_computed_tokens < r["prompt_len"]:
                continue
            if not r.get("freed") and now - r.get("keep_t", now) < SIB_WAIT_S and _has_waiting_sibling(sched, req):
                STATS["free_deferred_sibling_steps"] += 1
                continue
            blocks = mgr.req_to_blocks.get(req.request_id)
            if not blocks:
                continue
            kept, tail0 = set(r["keep"][:-1]), r["keep"][-1]
            freed = []
            for b in range(1, min(tail0, len(blocks))):
                if b not in kept and not blocks[b].is_null:
                    freed.append(blocks[b])
                    blocks[b] = mgr._null_block
            if not freed:
                continue
            mgr.block_pool.free_blocks(freed)
            r["freed"] = True
            STATS["blocks_freed"] += len(freed)
            STATE["log"](f"kvc: freed {len(freed)} blocks ({len(freed) * BLOCK} tokens) of {req.request_id[:16]}; "
                         f"free blocks now {mgr.block_pool.get_num_free_blocks()}")
    except Exception as e:  # noqa: BLE001
        _disable("free", e)


# ------------------------------------------------------------------------------------------------ install
def _install_model_state(log) -> None:
    """Request bookkeeping shared by both backends: prompt length / max_tokens per request and the step's row order."""
    STATE["log"] = log
    from vllm.v1.worker.gpu.model_states import mamba_hybrid as mh

    MS = mh.MambaHybridModelState
    if getattr(MS.prepare_attn, "_hermes_kvc", False):
        return
    orig_add, orig_prep = MS.add_request, MS.prepare_attn

    def add_request(self, req_index, new_req_data):
        try:
            sp = getattr(new_req_data, "sampling_params", None)
            toks = getattr(new_req_data, "prompt_token_ids", None)
            plen = len(toks) if toks is not None else None
            if plen is None:
                pe = getattr(new_req_data, "prompt_embeds", None)
                plen = int(pe.shape[0]) if pe is not None else 0
            if len(REQ) > 4096:
                REQ.clear()
            REQ[new_req_data.req_id] = {"max_tokens": getattr(sp, "max_tokens", 0) if sp else 0,
                                        "prompt_len": plen, "scores": None, "keep": None}
        except Exception as e:  # noqa: BLE001
            _disable("add_request", e)
        return orig_add(self, req_index, new_req_data)

    def prepare_attn(self, input_batch, *a, **kw):
        try:
            n = input_batch.num_reqs
            rows = list(input_batch.req_ids[:n])
            ql = [int(x) for x in input_batch.num_scheduled_tokens[:n]]
            STATE["rows"], STATE["qlens"] = rows, ql
            STATE["prefill_rows"] = [rid for rid, q in zip(rows, ql) if q > 1]
        except Exception as e:  # noqa: BLE001
            STATE["rows"], STATE["qlens"] = [], None
            _disable("prepare_attn", e)
        return orig_prep(self, input_batch, *a, **kw)

    prepare_attn._hermes_kvc = True
    MS.add_request, MS.prepare_attn = add_request, prepare_attn


def _install_scheduler(log) -> None:
    """Phase 2 (HERMES_KVC_FREE=1): the scheduler frees the dropped blocks of compacted requests."""
    if not FREE:
        return
    from vllm.v1.core.sched.scheduler import Scheduler
    if getattr(Scheduler.schedule, "_hermes_kvc", False):
        return
    orig_sched = Scheduler.schedule

    def schedule(self, *a, **kw):
        free_dropped(self)
        import time
        now = time.monotonic()
        if now - STATE.get("stats_t", 0) > 60 and STATS:
            STATE["stats_t"] = now
            STATE["log"](f"kvc: stats {dict(STATS)}")
            if KVX is not None:
                lib = KVX._RT.get("lib")
                extra = (f", cpu jobs {lib.kvx_jobs()}, cpu busy {lib.kvx_busy_ns() / 1e9:.1f} s, "
                         f"errors {lib.kvx_errors()}") if lib is not None else ""
                STATE["log"](f"kvx: stats {dict(KVX.STATS)}, live {KVX.STATE['live']}{extra}")
        return orig_sched(self, *a, **kw)

    schedule._hermes_kvc = True
    Scheduler.schedule = schedule


def _log_installed(log, backend) -> None:
    log(f"kvc: trigger {TRIGGER} (a waiting request does not fit, first {PRESSURE_PROBE} probed"
        f"{'; or running prefills need more than the free blocks' if PRESSURE_RUNNING else ''}), "
        f"min drop {MIN_DROP_FRAC}")
    log(f"kvc: installed on {backend} (min prompt {MIN_PROMPT}, min max_tokens {MIN_MAX_TOKENS}, keep max({KEEP_MIN}, "
        f"{KEEP_FRAC:.2f} x prompt), mix {MIX}, recent {RECENT} blocks, window {WINDOW}, block {BLOCK}, free {FREE})")


def install(log=print) -> None:
    _install_model_state(log)
    from vllm.v1.attention.backends import flashinfer as fib

    B = fib.FlashInferMetadataBuilder
    orig_build = B.build

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        if (STATE["enabled"] and getattr(self, "use_trtllm_decode_attention", False)
                and getattr(self, "enable_cuda_graph", False) and not REQ):
            # trtllm/XQA decode keeps the block table / seq_lens tensors by reference and a FULL graph replays the
            # captured addresses: a compacted copy would be ignored. A100 (SM80) uses the native decode wrapper,
            # which copies both into its own buffers on every plan(); anything else runs without K3.
            _disable("build", RuntimeError("trtllm/XQA decode with FULL CUDA graphs: K3 needs the native decode "
                                           "wrapper (SM80) or eager mode"))
        cm, changed = compact(common_attn_metadata, self.page_size)
        md = orig_build(self, 0 if changed else common_prefix_len, cm, fast_build)
        if AUDIT and changed:
            _audit_plan(self, cm)
        return md

    B.build = build
    _install_scheduler(log)
    _log_installed(log, "FlashInfer")


def install_triton(log=print) -> None:
    """K3-I14: K3 on vLLM's Triton backend (int8_per_token_head KV, HERMES_PTH_SEG=1). Must be installed AFTER
    pth_seg_patch (its build wrapper then receives the K3 view). Scoring is called from pth_seg_patch._split_forward
    (pth_seg_patch._KVC = this module)."""
    _install_model_state(log)
    from vllm.v1.attention.backends import triton_attn as ta

    B = ta.TritonAttentionMetadataBuilder
    orig_build = B.build
    if getattr(orig_build, "_hermes_kvc", False):
        return
    views: dict = {}     # one persistent view per builder (= per attention KV-cache group)

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        try:
            st = views.setdefault(id(self), {})
            try:
                max_rows = int(self.vllm_config.scheduler_config.max_num_seqs)
            except Exception:  # noqa: BLE001
                max_rows = 64
            cm, _ = compact_persistent(common_attn_metadata, self.block_size, st, max_rows)
        except Exception as e:  # noqa: BLE001
            _disable("triton build", e)
            cm = common_attn_metadata
            for rid in STATE["rows"]:
                if REQ.get(rid, {}).get("freed"):
                    STATE.setdefault("must_preempt", set()).add(rid)
            st = views.get(id(self)) or {}
            if "bt" in st:
                # graphs captured with the persistent view keep replaying it: it must still carry this step's
                # (uncompacted) tables
                try:
                    bt0, sl0 = cm.block_table_tensor, cm.seq_lens
                    bt, sl = st["bt"][:bt0.shape[0]], st["sl"][:sl0.shape[0]]
                    bt.copy_(bt0)
                    sl.copy_(sl0)
                    cm = dataclasses.replace(cm, block_table_tensor=bt, seq_lens=sl)
                except Exception:  # noqa: BLE001
                    cm = common_attn_metadata
        return orig_build(self, common_prefix_len, cm, fast_build)

    build._hermes_kvc = True
    B.build = build
    _install_scheduler(log)
    _log_installed(log, "Triton (int8 per-token-head KV, persistent decode view)")

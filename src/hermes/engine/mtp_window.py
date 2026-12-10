"""MTP-W: the native MTP head drafts from the end of the prompt only (flags HERMES_MTP_W, HERMES_MTP_VOCAB; default off).

Why (MEASURED, A100 80GB PCIe, 2026-12-11, burst of 60, docs/research/hx_1211): native MTP (k = 2) halves the decode-only
steps (5,140 -> 2,746) and still gains 1.6% QPS only. Every prefill chunk becomes 12.8 ms + 19.1 ms per 10K tokens of
context slower: the MTP layer attends from every prompt token to the whole prompt, and LL-DCE (the target's last layer
computed for the sampled rows only) has to be off because the MTP layer reads the target's last hidden state of every
prompt token. Together ~22 s of the 233 s.

What changes, in the DRAFT only. Every proposed token is still verified by the full target model, so an answer is what
the target decodes; a worse draft costs speed, never a token.
  1. The MTP head is one layer: its K/V at a position come from the target's hidden state there, not from its own
     attention. For a prompt chunk only the last row's attention output is read (the first draft token). All other
     rows are dead: their attention is not computed.
  2. Drafts attend to a window that starts in the last W tokens of the prompt (block aligned) and grows with the answer
     (at most MAX_BLOCKS blocks). The target's last layer then only has to be computed for the last W rows of a chunk:
     LL-DCE is on again with W rows.
  3. HERMES_MTP_VOCAB = N: draft logits over token ids < N and the end-of-text ids instead of the whole output matrix
     (1.9 GiB read per draft token).

     Chunks with at least W prompt tokens still to come need nothing of it: the draft layer does not run for them and the
     target's last layer keeps its 2 rows. A chunk inside the last W tokens runs the draft layer on those tokens only.
  4. The draft layer has no KV in the block pool. Its window lives in a ring of its own: MAX_BLOCKS + 1 blocks per running
     request, allocated once with the model (A100 plan: 0.17 GiB instead of 0.55 GiB, i.e. ~20 more blocks for prompts).
     vLLM's KV-sharing hook (kv_sharing_target_layer_name) gives the layer its metadata without an allocation.

The window of a request holds only positions whose target hidden state was computed and that this request wrote itself:
  chunk of C >= W rows ending at L   -> [L - W, L), rounded up to a block boundary
  shorter chunk, same request before -> the old start (the previous chunk's last W rows are contiguous with it)
  shorter chunk, first of a request  -> its own start (cached prefixes end at a block boundary)"""
from __future__ import annotations

import collections
import os

W = int(os.environ.get("HERMES_MTP_W", "0") or 0)
VOCAB = int(os.environ.get("HERMES_MTP_VOCAB", "0") or 0)
MAX_BLOCKS = int(os.environ.get("HERMES_MTP_W_BLOCKS", "4") or 4)
STATS: collections.Counter = collections.Counter()


class Windows:
    """First block of the draft window per request-state slot. Pure host bookkeeping (unit-tested without a GPU)."""

    def __init__(self, page: int, w: int, max_blocks: int = 4):
        if w < 2 * page:            # a chunk may end anywhere: rounding W up to a block must leave at least one block
            w = 2 * page
        self.page, self.w, self.max_blocks = page, w, max_blocks
        self.start: dict[int, int] = {}          # slot -> first valid token position

    def add_request(self, slot: int) -> None:
        self.start.pop(int(slot), None)

    def rows(self, slots, scheduled, lens, prefilling, remaining=None) -> list[int]:
        """One step: update the slots, return the first block of every row's window. lens: length including the
        scheduled tokens (exact for prefill rows; for decode rows with drafts an upper bound, at most k too long).
        remaining: prompt tokens after this chunk; >= w = the draft layer skips the chunk, its window starts later."""
        out = []
        for i, (s, c, n, pf) in enumerate(zip(slots, scheduled, lens, prefilling)):
            s, c, n = int(s), int(c), int(n)
            if pf and remaining is not None and remaining[i] >= self.w:
                self.start.pop(s, None)
                out.append((n - 1) // self.page)
                continue
            if pf and c >= self.w:
                self.start[s] = n - self.w
            w0 = self.start.setdefault(s, max(0, n - c))
            b = -(-w0 // self.page)
            # the ring keeps max_blocks + 1 blocks: a long answer (or a run of short chunks) drops its oldest blocks
            b = max(b, -(-n // self.page) - self.max_blocks)
            # the queried tokens are always inside: the last one of a chunk, all of a decode row (c = 1 + k, n up to k too long)
            out.append(min(b, (n - 1 if pf else max(0, n - 2 * c + 1)) // self.page))
        return out


STATE: dict = {"win": None, "step": None, "need": None, "ring": None, "off": None, "log": print}


def enabled() -> bool:
    return W > 0


def lldce_rows() -> int:
    """Rows of the target's last layer a prefill chunk must compute for the draft window."""
    return STATE["win"].w if STATE["win"] is not None else W


def kept_rows(qsl, n: int, w: int, prefilling, remaining):
    """Tokens the draft layer runs on: every token of a decode row, the last w of a chunk near the end of its prompt, none of
    an earlier chunk. Returns (token indices, row offsets of the reduced batch)."""
    keep, out = [], [0]
    for i in range(n):
        a, b = qsl[i], qsl[i + 1]
        if prefilling[i]:
            a = b if remaining[i] >= w else max(a, b - w)
        keep.extend(range(a, b))
        out.append(len(keep))
    return keep, out


def needs_window(i: int, n: int) -> bool:
    """Target side (LL-DCE): does the draft window need the last W rows of batch row i in this step?"""
    need = STATE["need"]
    return need is None or len(need) != n or need[i]


def ring_blocks(slot: int, first: int, m: int, r: int) -> list[int]:
    """Ring blocks of the window blocks first .. first + m - 1 of a request slot (r blocks per slot)."""
    return [slot * r + (first + j) % r for j in range(m)]


def write_rows(qsl, n: int, w: int):
    """Tokens whose K/V go into the ring: the last w of every row. Returns (token index, row, distance to the row's end)."""
    tok, row, back = [], [], []
    for i in range(n):
        b = qsl[i + 1]
        a = max(qsl[i], b - w)
        tok.extend(range(a, b))
        row.extend([i] * (b - a))
        back.extend(range(b - a, 0, -1))
    return tok, row, back


def query_rows(qsl, nd: int, n: int, dq: int):
    """Rows nd .. n - 1 as one-token pseudo-rows: a prompt chunk needs its last row only, a short decode row all of them.
    Returns (row, query index, keys missing at its end)."""
    out = []
    for i in range(nd, n):
        a, b = qsl[i], qsl[i + 1]
        out += [(i, j, b - 1 - j) for j in ([b - 1] if b - a > dq else range(a, b))]
    return out


def attach(speculator, page: int, slots: int, hkv: int, d: int, device) -> None:
    """Before vLLM sizes the KV pool: ring buffer, no pool KV for the draft layer."""
    import torch
    ctx = speculator.vllm_config.compilation_config.static_forward_context
    draft = sorted(speculator.draft_attn_layer_names)
    target = next(k for k, x in ctx.items() if k not in speculator.draft_attn_layer_names
                  and getattr(getattr(x, "impl", None), "_is_per_token_head_quant", False))
    assert len(draft) == 1, draft
    win = Windows(page, W, MAX_BLOCKS)
    r = MAX_BLOCKS + 1
    assert win.w <= (r - 1) * page, (win.w, r)
    kv = torch.zeros(slots * r, hkv, page, 2 * (d + 4), device=device, dtype=torch.int8)
    STATE.update(win=win, ring=dict(kv=kv, r=r, page=page, slots=slots, impl=None))
    ctx[draft[0]].kv_sharing_target_layer_name = target
    STATE["log"]("mtp_window: draft window on (W=%d tokens, at most %d blocks of %d, ring %d x %d blocks = %.2f GiB, no pool "
                 "KV for %s, draft vocabulary %s)" % (win.w, MAX_BLOCKS, page, slots, r, kv.numel() / 2 ** 30, draft[0],
                                                      VOCAB or "full"))


def _dev(x, dtype, device):
    import torch
    return torch.tensor(x, dtype=dtype).pin_memory().to(device, non_blocking=True)


def attend(impl, shared, query, key, value, md, output, hq: int, hkv: int, d: int) -> None:
    """One call of the draft layer: K/V of this step into the ring, attention over the windows. Any failure leaves zeros:
    a useless draft, which the target rejects."""
    import copy

    import torch
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash_per_token_head_quant
    ring, st, dec = STATE["ring"], STATE["step"], shared.get("dec")
    # no metadata: vLLM's dummy passes that skip attention
    if md is None or STATE["off"] is not None or ring is None or st is None or dec is None or getattr(md, "hermes_qsl", None) is None:
        output.zero_()
        return
    dev, page, r, dq = query.device, ring["page"], ring["r"], 1 + shared.get("spec_k", 0)
    if ring["impl"] is None:
        im = copy.copy(impl)
        im._k_scale_cache = im._v_scale_cache = None
        kc, vc = im._pth_key_value_caches(ring["kv"])
        ring.update(impl=im, caches=(kc, vc, im._k_scale_cache, im._v_scale_cache))
    caches, rows, lens, slots = ring["caches"], st["rows"], st["lens"], st["slots"]
    n = len(rows)
    qsl = st.get("qsl") or md.hermes_qsl.tolist()[: n + 1]        # "qsl": the reduced batch of the first call
    if "base" not in st:
        st["base"] = _dev([s * r for s in slots], torch.int64, dev)
        st["b0"] = _dev([b * page for b in rows], torch.int64, dev)
        # always r columns: one argument class for the kernels (a 1-column table is a compile of its own)
        st["bt"] = _dev([ring_blocks(s, b, r, r) for s, b in zip(slots, rows)], torch.int32, dev)
    uniform = qsl == list(range(n + 1))                                        # draft steps 2..k, or a step without drafts
    if uniform:
        pos = md.seq_lens[:n].long() - 1
        base, k, v = st["base"], key[:n], value[:n]
    else:
        t = _dev(write_rows(qsl, n, STATE["win"].w), torch.int64, dev)
        pos = md.seq_lens[t[1]].long() - t[2]
        base, k, v = st["base"][t[1]], key[t[0]], value[t[0]]
    blk = torch.div(pos, page, rounding_mode="floor")
    slot_map = (base + blk % r) * page + pos - blk * page
    triton_reshape_and_cache_flash_per_token_head_quant(k.reshape(-1, hkv, d), v.reshape(-1, hkv, d), *caches, slot_map,
                                                        kv_quant_mode=ring["impl"]._kv_quant_mode)
    sl = (md.seq_lens[:n] - st["b0"]).to(md.seq_lens.dtype)
    q3, o3, bt = query.view(-1, hq, d), output.view(-1, hq, d), st["bt"]
    if uniform:
        dec(q3[:n], *caches, bt, sl, o3[:n], impl.scale, n)
        STATS["draft_steps"] += 1
        return
    nd = 0
    while shared.get("spec_mq") and dq <= dec.max_qt and nd < n and qsl[nd + 1] - qsl[nd] == dq:
        nd += 1
    pr = query_rows(qsl, nd, n, dq)
    o3[nd * dq:].zero_()
    if nd:
        dec.mq(q3[:nd * dq], *caches, bt[:nd], sl[:nd], o3[:nd * dq], impl.scale, nd, dq)
    for a in range(0, len(pr), dec.max_seqs):
        t = _dev(pr[a:a + dec.max_seqs], torch.int64, dev).t()
        out = torch.empty(t.shape[1], hq, d, dtype=o3.dtype, device=dev)
        dec(q3[t[1]], *caches, bt[t[0]], (sl[t[0]] - t[2]).to(sl.dtype), out, impl.scale, t.shape[1])
        o3[t[1]] = out
    STATS["draft_prefills"] += 1


def disable(why: str) -> None:
    if STATE["off"] is None:
        STATE["off"] = why
        STATE["log"]("mtp_window: DISABLED, no useful drafts from now on (%s)" % why)


def _left(b) -> list[int]:
    """Prompt tokens of every batch row that are still to come after this step (0 for decode rows)."""
    n = b.num_reqs
    left = b.prefill_len_np[:n] - b.num_computed_tokens_np[:n] - b.num_scheduled_tokens[:n]
    return [max(0, int(x)) if p else 0 for x, p in zip(left, b.is_prefilling_np[:n])]


def install(log=print) -> None:
    import types

    import torch
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator as M
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator as T
    STATE["log"] = log
    if W > 0:
        orig_propose, orig_add = M.propose, M.add_request

        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as Runner
        orig_spec = Runner.get_kv_cache_spec

        def get_kv_cache_spec(self):
            # first moment with the final block size, and still before the memory profiling; the ring is booked with the
            # weights because the profiling only sees allocations made during its own pass
            if STATE["ring"] is None and isinstance(self.speculator, M):
                vc = self.vllm_config
                impl = vc.compilation_config.static_forward_context[sorted(self.speculator.draft_attn_layer_names)[0]].impl
                attach(self.speculator, int(vc.cache_config.block_size), int(vc.scheduler_config.max_num_seqs),
                       impl.num_kv_heads, impl.head_size, self.device)
                self.model_memory_usage += STATE["ring"]["kv"].numel()
            return orig_spec(self)
        Runner.get_kv_cache_spec = get_kv_cache_spec

        def propose(self, input_batch, *a, **kw):
            n, win, ring = input_batch.num_reqs, STATE["win"], STATE["ring"]
            lens = input_batch.seq_lens_cpu_upper_bound[:n].tolist()
            # dummy batches (profiling, warm-up) name no real slot
            slots = [int(x) % ring["slots"] for x in input_batch.idx_mapping_np[:n]]
            pf, left = input_batch.is_prefilling_np[:n].tolist(), _left(input_batch)
            STATE["step"] = dict(slots=slots, lens=lens, pf=pf, left=left, full=input_batch.query_start_loc_np[:n + 1].tolist(),
                                 rows=win.rows(slots, input_batch.num_scheduled_tokens[:n], lens, pf, left))
            try:
                return orig_propose(self, input_batch, *a, **kw)
            finally:
                STATE["step"] = None

        orig_run, orig_prepare = M._run_model, Runner.prepare_inputs

        def _run_model(self, num_tokens, *a, **kw):
            st = STATE["step"]
            if st is None or num_tokens != st["full"][-1] or not any(st["pf"]):
                return orig_run(self, num_tokens, *a, **kw)
            n = len(st["pf"])
            keep, qsl = kept_rows(st["full"], n, STATE["win"].w, st["pf"], st["left"])
            STATS["draft_rows_skipped"] += num_tokens - len(keep)
            if len(keep) == num_tokens:
                return orig_run(self, num_tokens, *a, **kw)
            ib, hs = self.input_buffers, self.hidden_states
            full = torch.zeros_like(hs[:num_tokens])
            if not keep:
                return full, full
            k = _dev(keep, torch.int64, hs.device)
            st["qsl"] = qsl
            self.input_buffers = types.SimpleNamespace(input_ids=ib.input_ids[k], positions=ib.positions[k])
            self.hidden_states = hs[k]
            try:
                last, hid = orig_run(self, len(keep), *a, **kw)
            finally:
                self.input_buffers, self.hidden_states = ib, hs
                st.pop("qsl")
            full[k] = last
            return full, (full if hid is last else torch.zeros_like(full).index_copy_(0, k, hid))
        M._run_model = _run_model

        def prepare_inputs(self, *a, **kw):
            b = orig_prepare(self, *a, **kw)
            w = lldce_rows()
            STATE["need"] = [x < w for x in _left(b)]
            return b
        Runner.prepare_inputs = prepare_inputs

        def add_request(self, req_index):
            STATE["win"].add_request(req_index)
            return orig_add(self, req_index)
        assert issubclass(M, T)
        M.propose, M.add_request = propose, add_request
        log("mtp_window: installed (W=%d)" % W)
    if VOCAB > 0:
        orig_sample = M.sample_draft
        head: dict = {}

        def sample_draft(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds, draft_step,
                         draft_logits, *a, **kw):
            # greedy proposals only (the official requests have temperature 0; drafts are verified in any case)
            if draft_logits is not None or self.acceptance_estimator is not None or head.get("off"):
                return orig_sample(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds,
                                   draft_step, draft_logits, *a, **kw)
            if not head:
                w = self.model.lm_head.weight
                # ids below VOCAB plus the special tokens, which Qwen puts behind the text vocabulary (config.json: the
                # first one is end-of-text, <|im_end|> is two further): an answer's end can be drafted
                eos = getattr(self.vllm_config.model_config.hf_text_config, "eos_token_id", None)
                tail = min(eos) if isinstance(eos, (list, tuple)) else eos
                if getattr(self.model.lm_head, "bias", None) is not None or tail is None or not VOCAB < tail < w.shape[0]:
                    head["off"] = True
                    log("mtp_window: draft vocabulary NOT reduced (head %s)" % (tuple(w.shape),))
                    return orig_sample(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds,
                                       draft_step, draft_logits, *a, **kw)
                head.update(w=w[:VOCAB], x=w[tail:], shift=int(tail) - VOCAB)         # views: no memory
                log("mtp_window: draft vocabulary %d of %d ids + the %d special ids from %d"
                    % (VOCAB, w.shape[0], w.shape[0] - tail, tail))
            lin = torch.nn.functional.linear
            top = torch.cat([lin(hidden_states, head["w"]), lin(hidden_states, head["x"])], dim=-1).argmax(dim=-1)
            return torch.where(top < VOCAB, top, top + head["shift"])
        M.sample_draft = sample_draft
        log("mtp_window: reduced draft vocabulary installed (%d)" % VOCAB)

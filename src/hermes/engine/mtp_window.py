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

The window of a request holds only positions whose target hidden state was computed AND whose K/V this request wrote:
  chunk of C >= W rows ending at L   -> [L - W, L), rounded up to a block boundary
  shorter chunk, same request before -> the old start (the previous chunk's last W rows are contiguous with it)
  shorter chunk, first of a request  -> its own start (cached prefixes end at a block boundary; blocks of other
                                        requests or of the host tier are never read by the draft)"""
from __future__ import annotations

import collections
import os

W = int(os.environ.get("HERMES_MTP_W", "0") or 0)
VOCAB = int(os.environ.get("HERMES_MTP_VOCAB", "0") or 0)
MAX_BLOCKS = int(os.environ.get("HERMES_MTP_W_BLOCKS", "8") or 8)
STATS: collections.Counter = collections.Counter()


class Windows:
    """First block of the draft window per request-state slot. Pure host bookkeeping (unit-tested without a GPU)."""

    def __init__(self, page: int, w: int, max_blocks: int = 8):
        if w < 2 * page:            # a chunk may end anywhere: rounding W up to a block must leave at least one block
            w = 2 * page
        self.page, self.w, self.max_blocks = page, w, max_blocks
        self.start: dict[int, int] = {}          # slot -> first valid token position

    def add_request(self, slot: int) -> None:
        self.start.pop(int(slot), None)

    def rows(self, slots, scheduled, lens, prefilling) -> list[int]:
        """One step: update the slots, return the first block of every row's window. lens: length including the
        scheduled tokens (exact for prefill rows; for decode rows with drafts an upper bound, at most k too long)."""
        out = []
        for s, c, n, pf in zip(slots, scheduled, lens, prefilling):
            s, c, n = int(s), int(c), int(n)
            if pf and c >= self.w:
                self.start[s] = n - self.w
            w0 = self.start.setdefault(s, max(0, n - c))
            b = -(-w0 // self.page)
            if not pf:              # everything behind the prompt is valid: a long answer drops its oldest blocks
                b = max(b, -(-n // self.page) - self.max_blocks)
            # the queried tokens are always inside: the last one of a chunk, all of a decode row (c = 1 + k, n up to k too long)
            out.append(min(b, (n - 1 if pf else max(0, n - 2 * c + 1)) // self.page))
        return out


STATE: dict = {"win": None, "rows": None, "lens": None, "dev": None, "off": None, "log": print}


def enabled() -> bool:
    return W > 0 and STATE["off"] is None


def lldce_rows() -> int:
    """Rows of the target's last layer a prefill chunk must compute for the draft window."""
    return STATE["win"].w if STATE["win"] is not None else max(W, 2 * 1088)


def disable(why: str) -> None:
    """The draft layer goes back to full attention. Its K/V are then wrong where LL-DCE skipped the target's rows: worse
    drafts, same answers."""
    if STATE["off"] is None:
        STATE["off"] = why
        STATE["log"]("mtp_window: DISABLED (%s)" % why)


def attend(impl, shared, caches, query, md, output, hq: int, d: int) -> bool:
    """Attention of the draft layer over the windows of this step. True = output written."""
    import torch
    page = caches[0].shape[1]
    if STATE["win"] is None:
        STATE["win"] = Windows(page, W, MAX_BLOCKS)
        STATE["log"]("mtp_window: draft window on (W=%d tokens, block %d, at most %d blocks, draft vocabulary %s)"
                     % (STATE["win"].w, page, MAX_BLOCKS, VOCAB or "full"))
    rows, lens = STATE["rows"], STATE["lens"]
    dec = shared.get("dec")
    if rows is None or dec is None or md.hermes_qsl is None:
        return False
    n = len(rows)
    qsl = md.hermes_qsl.tolist()[: n + 1]
    if len(qsl) < n + 1 or md.seq_lens.shape[0] < n:
        return False
    dq = 1 + shared.get("spec_k", 0)
    dev = query.device
    if STATE["dev"] is None:
        STATE["dev"] = torch.tensor(rows, dtype=torch.int64).pin_memory().to(dev, non_blocking=True)
    b0 = STATE["dev"]
    width = md.block_table.shape[1]
    m = max(1, max(-(-(x + dq) // page) - b for x, b in zip(lens, rows)))
    idx = (b0[:, None] + torch.arange(m, device=dev)).clamp_(max=width - 1)
    bt = md.block_table[:n].gather(1, idx)
    sl = (md.seq_lens[:n] - b0 * page).to(md.seq_lens.dtype)
    q3, o3 = query.view(-1, hq, d), output.view(-1, hq, d)
    qlen = [qsl[i + 1] - qsl[i] for i in range(n)]
    if max(qlen) == 1:                                           # draft steps 2..k, or rows without drafts
        dec(q3[:n], *caches, bt, sl, o3[:n], impl.scale, n)
        STATS["draft_steps"] += 1
        return True
    nd = 0
    while nd < n and qlen[nd] == dq:
        nd += 1
    if not (shared.get("spec_mq") and dq <= dec.max_qt):
        nd = 0
    # the other rows as one-token pseudo-rows: a prompt chunk needs its last row only, a short decode row all of them
    pr, pq, po = [], [], []
    for i in range(nd, n):
        a, b = qsl[i], qsl[i + 1]
        for j in ([b - 1] if qlen[i] > dq else range(a, b)):
            pr.append(i)
            pq.append(j)
            po.append(b - 1 - j)
    if len(pr) > dec.max_seqs:
        return False
    if qsl[n] > nd * dq:
        o3[nd * dq:qsl[n]].zero_()
    if nd:
        dec.mq(q3[:nd * dq], *caches, bt[:nd], sl[:nd], o3[:nd * dq], impl.scale, nd, dq)
    if pr:
        t = torch.tensor([pr, pq, po], dtype=torch.int64).pin_memory().to(dev, non_blocking=True)
        out = torch.empty(len(pr), hq, d, dtype=o3.dtype, device=dev)
        dec(q3[t[1]], *caches, bt[t[0]], (sl[t[0]] - t[2]).to(sl.dtype), out, impl.scale, len(pr))
        o3[t[1]] = out
    STATS["draft_prefills"] += 1
    STATS["dead_rows_skipped"] += qsl[n] - nd * dq - len(pr)
    return True


def install(log=print) -> None:
    import torch
    from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator as M
    from vllm.v1.worker.gpu.spec_decode.target_dependent_ar.speculator import TargetDependentARSpeculator as T
    STATE["log"] = log
    if W > 0:
        orig_propose, orig_add = M.propose, M.add_request

        def propose(self, input_batch, *a, **kw):
            n = input_batch.num_reqs
            STATE["dev"] = None
            if STATE["win"] is not None and STATE["off"] is None:
                lens = input_batch.seq_lens_cpu_upper_bound[:n].tolist()
                STATE["rows"] = STATE["win"].rows(input_batch.idx_mapping_np[:n], input_batch.num_scheduled_tokens[:n],
                                                  lens, input_batch.is_prefilling_np[:n])
                STATE["lens"] = lens
            try:
                return orig_propose(self, input_batch, *a, **kw)
            finally:
                STATE["rows"] = STATE["lens"] = STATE["dev"] = None

        def add_request(self, req_index):
            if STATE["win"] is not None:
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
                mc = self.vllm_config.model_config
                eos = (mc.try_get_generation_config() or {}).get("eos_token_id") or getattr(mc.hf_text_config, "eos_token_id", None)
                eos = sorted({int(e) for e in (eos if isinstance(eos, (list, tuple)) else [eos]) if e is not None})
                extra = [e for e in eos if VOCAB <= e < w.shape[0]]
                if getattr(self.model.lm_head, "bias", None) is not None or VOCAB >= w.shape[0]:
                    head["off"] = True
                    log("mtp_window: draft vocabulary NOT reduced (head %s)" % (tuple(w.shape),))
                    return orig_sample(self, hidden_states, sample_src_positions, idx_mapping, temperature, seeds,
                                       draft_step, draft_logits, *a, **kw)
                head["w"] = w[:VOCAB]                                    # a view: no memory
                head["ids"] = torch.cat([torch.arange(VOCAB, device=w.device),
                                         torch.tensor(extra, device=w.device, dtype=torch.int64)])
                head["x"] = w[torch.tensor(extra, device=w.device, dtype=torch.int64)].clone()
                log("mtp_window: draft vocabulary %d of %d ids + end-of-text %s" % (VOCAB, w.shape[0], extra))
            h = hidden_states
            lg = torch.cat([torch.nn.functional.linear(h, head["w"]), torch.nn.functional.linear(h, head["x"])], dim=-1)
            return head["ids"][lg.argmax(dim=-1)]
        M.sample_draft = sample_draft
        log("mtp_window: reduced draft vocabulary installed (%d)" % VOCAB)

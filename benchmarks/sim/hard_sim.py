#!/usr/bin/env python3
"""Saturation / hard-scenario simulator for one A100 (MODEL, not a measurement).

Why a second simulator: `a100_sim.py` replays the public sample (Poisson 0.1 req/s), where QPS is arrival-bound. The
private scenarios are undisclosed and presumably heavier. This one adds what matters when the GPU is the bottleneck:
  * scenario generator: book lengths drawn from the real InfiniteBench longbook_sum_eng distribution (Qwen3.5
    tokenizer, `results/workload_analysis/longbook_lengths.json`), 6 requests per book like the official generator,
    Poisson at any rate, bursts, book-major or interleaved order;
  * a GPU KV pool with capacity (tokens), per-book resident prefixes, LRU eviction, an optional host tier with PCIe
    restore time, and recompute when a prefix is lost;
  * policies: vLLM-like FCFS (stock), and parametrised HERMES policies (chunk size, prefill order, TPOT guard);
  * a cost model whose attention part can be scaled (backend efficiency, FP8 penalty, sparse keep-fraction).
Everything is an estimate; use it for relative comparisons and for finding failure modes, never as an A100 result.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import pathlib
import random
import statistics
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from a100_sim import Cost  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parents[2]
BLOCK = 1088
SYS_TOKENS = 120            # system prompt + instruction around the book (official template, approx.)
MAX_LEN = 262_144


# ----------------------------------------------------------------------------------------------- cost model
@dataclasses.dataclass
class CostX(Cost):
    attn_keep: float = 1.0          # fraction of prefill attention FLOPs actually computed (sparse prefill < 1)
    attn_keep_min_ctx: int = 32_768  # sparse path only for chunks whose context exceeds this
    # LL-DCE (src/hermes/engine/last_layer_dce.py): prefill attention runs in attn_layers of the 8 attention layers
    # (7: the last layer computes only sampled rows); p_lin_dead_frac: linear-layer params whose prefill rows are dead
    # too (layer 31 q/o/MLP: 0.029 of p_lin; NOT implemented, 0 by default)
    attn_layers: float = 8.0
    p_lin_dead_frac: float = 0.0
    # SPA (sparse prefill attention), default off. For a prefill piece (s = context before the chunk, n = chunk tokens)
    # with s >= spa_min_ctx, in each of the attn_layers full-row layers: the last r_d = min(n, spa_tail) rows are dense
    # (s + their causal chunk part); the other r_s = n - r_d rows attend sink + window + spa_rho * (s - sink - window)
    # context keys + their causal chunk part (avg r_s/2), at spa_eta of the dense kernel's efficiency. Selector:
    # spa_sel_rows sampled rows x s keys, QK only (half the attention FLOPs), at spa_sel_eff * f_attn, plus spa_sync_s
    # host sync per (piece, layer). Pieces below spa_min_ctx (or with r_s == 0) take the old dense formula unchanged.
    # spa_tail_mid (HERMES_SPA_TAIL_MID): dense tail rows on a chunk that is NOT the final chunk of its prompt (only
    # the final chunk's last rows produce the first token); None = spa_tail. Pieces are (s, n) or (s, n, final);
    # a 2-tuple counts as final (conservative).
    spa: bool = False
    spa_rho: float = 0.10
    spa_min_ctx: int = 32_768
    spa_tail: int = 1024
    spa_tail_mid: int | None = None
    spa_sink: int = 1024
    spa_window: int = 4096
    spa_eta: float = 0.92
    spa_sel_rows: int = 64
    spa_sel_eff: float = 0.3
    spa_sync_s: float = 60e-6
    # FA2 occupancy of short pieces (attn_sms > 0 turns it on): FA2 runs ceil(n/64) x 16 CTAs (one per SM at head_dim
    # 256) per call, so a short suffix prefill (n = 256 -> 64 CTAs on 108 SMs) runs at the wave efficiency
    # ctas / (waves x SMs), relative to a full chunk (f_attn is calibrated on full chunks). attn_pack: SEG-FA2 KV
    # packing (HERMES_SEG_FA2_PACK_ROWS) picks p <= 8 sub-segments per call (p * n <= 2048) with the best efficiency.
    # Dev check (RTX 5080, 84 SMs): predicted x1.25 / x1.14 at n = 256 / 1024, measured x1.17 / x1.14-1.25.
    attn_sms: int = 0
    attn_pack: bool = False
    # per-step cost of each prefill piece proportional to its context (SEG-FA2 dequantizes the whole cached prefix
    # of the request into BF16 segments every step, plus its per-segment launches): seconds per context token
    pf_piece_s_per_ctx: float = 0.0

    def occ(self, s, n):
        if not self.attn_sms or n <= 0:
            return 1.0
        sms = self.attn_sms

        def eff(ctas):
            return ctas / (-(-ctas // sms) * sms)
        ctas = -(-n // 64) * 16
        e = eff(ctas)
        if self.attn_pack and s > 0:
            e0 = e
            for p in range(2, max(1, min(8, 2048 // n, s // 2048)) + 1):
                e = max(e, eff(ctas * p))
            e = min(e, 3.2 * e0)     # tiny pieces: gather/merge overheads cap the gain (dev: x3.2 at n <= 64)
        return e / eff(-(-7616 // 64) * 16)

    @staticmethod
    def _pieces(prefill):
        for pc in prefill:
            yield (pc[0], pc[1], pc[2] if len(pc) > 2 else True)

    def tail_rows(self, final=True):
        return self.spa_tail if final or self.spa_tail_mid is None else self.spa_tail_mid

    def spa_applies(self, s, n, final=True):
        return self.spa and s >= self.spa_min_ctx and n > self.tail_rows(final)

    def spa_piece(self, s, n, final=True):
        """SPA attention time of one piece (seconds, all full-row layers) split into (dense_tail, sparse_rows,
        selector, sync). Only meaningful when spa_applies(s, n, final)."""
        L, pen = self.attn_layers, self.fp8_attn_penalty
        r_d = min(n, self.tail_rows(final))
        r_s = n - r_d
        sw = self.spa_sink + self.spa_window
        ctx = min(s, sw + self.spa_rho * max(0, s - sw))
        tail = 16384.0 * L * r_d * (s + (n + r_s) / 2) / self.f_attn * pen
        sparse = 16384.0 * L * r_s * (ctx + r_s / 2) / (self.f_attn * self.spa_eta) * pen
        sel = 8192.0 * L * self.spa_sel_rows * s / (self.spa_sel_eff * self.f_attn) * pen
        return tail, sparse, sel, self.spa_sync_s * L

    def attn_time(self, prefill):
        t = sum(16384.0 * self.attn_layers * n * (s + n / 2) / self.occ(s, n) for s, n, f in self._pieces(prefill)
                if not self.spa_applies(s, n, f)) / self.f_attn * self.fp8_attn_penalty
        return t + sum(sum(self.spa_piece(s, n, f)) for s, n, f in self._pieces(prefill) if self.spa_applies(s, n, f))

    def components(self, prefill, decode_ctx):
        """Step time split by component (sums to step()). Keys: overhead, linear, attn_dense, spa_tail, spa_sparse,
        spa_selector, spa_sync, gdn, decode_kv."""
        n_pf = sum(pc[1] for pc in prefill)
        n_tok = n_pf + len(decode_ctx)
        c = dict.fromkeys(("overhead", "linear", "attn_dense", "spa_tail", "spa_sparse", "spa_selector", "spa_sync",
                           "gdn", "decode_kv"), 0.0)
        if n_tok == 0:
            return c
        c["overhead"] = (self.t0_prefill if n_pf else self.t0_decode) + self.pf_piece_s_per_ctx * sum(
            pc[0] for pc in prefill)
        lin_tok = n_tok - n_pf * self.p_lin_dead_frac
        c["linear"] = max(self.weight_bytes / self.bw, 2 * self.p_lin * lin_tok / self.f_gemm)
        attn = 0.0
        for s, n, f in self._pieces(prefill):
            if self.spa_applies(s, n, f):
                for k, v in zip(("spa_tail", "spa_sparse", "spa_selector", "spa_sync"), self.spa_piece(s, n, f)):
                    c[k] += v
                continue
            a = 16384.0 * self.attn_layers * n * (s + n / 2) / self.occ(s, n)
            attn += a * (self.attn_keep if s + n > self.attn_keep_min_ctx else 1.0)
        c["attn_dense"] = attn / self.f_attn * self.fp8_attn_penalty
        c["gdn"] = n_pf * self.gdn_us_per_token * 1e-6
        c["decode_kv"] = sum(decode_ctx) * self.kv_bytes_per_token / self.bw
        return c

    def step(self, prefill, decode_ctx):
        n_pf = sum(pc[1] for pc in prefill)
        n_tok = n_pf + len(decode_ctx)
        if n_tok == 0:
            return 0.0
        t = self.t0_prefill if n_pf else self.t0_decode
        t += self.pf_piece_s_per_ctx * sum(pc[0] for pc in prefill)
        lin_tok = n_tok - n_pf * self.p_lin_dead_frac
        t += max(self.weight_bytes / self.bw, 2 * self.p_lin * lin_tok / self.f_gemm)
        attn = 0.0
        spa_t = 0.0
        for s, n, f in self._pieces(prefill):
            if self.spa_applies(s, n, f):
                spa_t += sum(self.spa_piece(s, n, f))
                continue
            a = 16384.0 * self.attn_layers * n * (s + n / 2) / self.occ(s, n)
            attn += a * (self.attn_keep if s + n > self.attn_keep_min_ctx else 1.0)
        t += attn / self.f_attn * self.fp8_attn_penalty
        if spa_t:
            t += spa_t
        t += n_pf * self.gdn_us_per_token * 1e-6
        t += sum(decode_ctx) * self.kv_bytes_per_token / self.bw
        return t


def reference_cost() -> Cost:
    """Organizer baseline for the single run: BF16 weights + BF16 KV (FA2), stock chunking. Estimate."""
    return Cost(kv_bytes_per_token=32768, weight_bytes=17.8e9)


# ----------------------------------------------------------------------------------------------- scenarios
@dataclasses.dataclass
class Req:
    rid: int
    book: int
    arrival: float
    prompt: int
    shared: int      # prefix shared with the other requests of the same book (system prompt + book)
    out: int
    max_tokens: int
    # runtime
    state: str = "pending"   # pending, waiting, restoring, prefill, decode, done
    computed: int = 0
    produced: int = 0
    first: float | None = None
    done: float | None = None
    ready_at: float = 0.0
    reserved: int = 0
    owner: bool = False
    kept: int | None = None      # K3: prompt tokens the decode still reads (None = all)
    kvc_release_at: float = math.inf


def book_lengths():
    d = json.load(open(ROOT / "results/workload_analysis/longbook_lengths.json"))
    return {b["id"]: b["tokens"] for b in d["books"] if b["tokens"] + SYS_TOKENS + 1500 <= MAX_LEN}


def official_sample(rate_scale=1.0, summary_out=900, short_out=22):
    d = json.load(open(ROOT / "results/workload_analysis/official_sample.json"))
    shared = {int(k): v["shared_prefix"] for k, v in d["summary"]["per_book"].items()}
    reqs = []
    for r in d["requests"]:
        out = min(summary_out if r["kind"] == "en_sum" else short_out, r["max_tokens"])
        reqs.append(Req(r["seq"], r["ref"], r["offset_s"] / rate_scale, r["input_tokens"], shared[r["ref"]],
                        out, r["max_tokens"]))
    return reqs


def synthetic(n_books, rate, arrival="poisson", order="book", seed=0, summary_out=900, short_out=22,
              min_len=0, books=None, n_summary=1, n_short=5, one_per_book=False):
    """6 requests per book (1 summary@1200 + 5 short@128) like the official generator, lengths from the real
    longbook_sum_eng distribution. arrival: poisson (rate req/s) or burst (all at t=0).
    Hard-suite extensions (defaults reproduce the original sequences exactly): n_summary / n_short requests per book
    (extra summaries get a different instruction length); one_per_book: a single request per book, every 6th book a
    summary and the others a short question (official 1:5 kind ratio, no prefix reuse)."""
    rng = random.Random(seed)
    lens = book_lengths()
    pool = sorted(b for b, n in lens.items() if n >= min_len)
    chosen = books or rng.sample(pool, n_books)
    per_book = []
    for i, b in enumerate(chosen):
        shared = lens[b] + SYS_TOKENS
        if one_per_book:
            if i % 6 == 0:
                per_book.append([(b, shared + 40, shared, summary_out, 1200)])
            else:
                per_book.append([(b, shared + rng.randint(60, 400), shared, short_out, 128)])
            continue
        items = [(b, shared + 40, shared, summary_out, 1200)] if n_summary >= 1 else []
        items += [(b, shared + rng.randint(20, 120), shared, summary_out, 1200) for _ in range(n_summary - 1)]
        items += [(b, shared + rng.randint(60, 400), shared, short_out, 128) for _ in range(n_short)]
        per_book.append(items)
    if order == "book":
        seq = [x for items in per_book for x in items]
    else:  # round-robin across books
        seq = [items[i] for i in range(max(map(len, per_book))) for items in per_book if i < len(items)]
    t, reqs = 0.0, []
    for i, (b, p, s, o, m) in enumerate(seq):
        if arrival == "poisson":
            t += rng.expovariate(rate)
        reqs.append(Req(i, b, t, p, s, min(o, m), m))
    return reqs


def _longest_books(k):
    lens = book_lengths()
    return sorted(lens, key=lambda b: (-lens[b], b))[:k]


def _mixed_books(k, seed, short_max=80_000, long_min=180_000):
    """k short (< short_max) and k long (> long_min) books, alternating short/long."""
    rng = random.Random(seed)
    lens = book_lengths()
    short = rng.sample(sorted(b for b, n in lens.items() if n < short_max), k)
    long_ = rng.sample(sorted(b for b, n in lens.items() if n > long_min), k)
    return [b for pair in zip(short, long_) for b in pair]


# ----------------------------------------------------------------------------------------------- single run
def single_run(reqs, cost: Cost, chunk=8192):
    """Interference-free cold single run per request on the reference system (no prefix cache)."""
    out = {}
    for r in reqs:
        t, pos = 0.0, 0
        while pos < r.prompt:
            n = min(chunk, r.prompt - pos)
            t += cost.step([(pos, n)], [])
            pos += n
        out[r.rid] = {"ttft": t, "tpot": cost.step([], [r.prompt + r.out // 2])}
    return out


# ----------------------------------------------------------------------------------------------- engine
@dataclasses.dataclass
class Policy:
    name: str = "stock"
    chunk: int = 8192            # max_num_batched_tokens
    order: str = "fcfs"          # fcfs | srpt | edf  (order of prefills, running and waiting)
    defer: bool = False          # S3: followers wait for their book's prefix instead of recomputing it
    tpot_kappa: float | None = None   # TPOT guard: shrink prefill so every decode keeps mean TPOT <= kappa*own step
    max_prefills: int = 64       # prefills per step (vLLM: as many as the budget allows)
    host_tier_tokens: int = 0    # host KV tier capacity (tokens of prefix incl. GDN checkpoints)
    # I-16 junction pin (HERMES_PREFIX_PIN, src/hermes/scheduler/prefix_defer.py): a book prefix released while a
    # sibling of the book still waits stays unevictable until a sibling is admitted, none waits, or pin_age s passed
    # since the release; pins are taken in release order up to pin_cap of the pool
    pin: bool = False
    pin_cap: float = 0.15
    pin_age: float = 30.0
    # spatial multiplexing (decode on its own stream/SM partition, concurrently with prefill steps). EST constants:
    spatial: bool = False
    sp_prefill_slow: float = 0.15   # prefill step slowdown while decodes run beside it
    sp_decode_slow: float = 1.6     # decode step time beside a prefill, relative to a solo decode step
    # incremental admission ("pause, don't preempt"; vLLM --no-scheduler-reserve-full-isl + controller): a cold
    # document is admitted when its first chunk fits; its prefix KV is allocated chunk by chunk and it pauses while
    # memory is full. At most `max_paused` partially-prefilled cold documents beyond the first (deadlock guard).
    incremental: bool = False
    max_partial: int = 2
    # DSP (decode swap for prefill): when a cold document cannot be admitted and the step would be decode-only, pause a
    # decoding request that alone holds its book (KV already in the host tier), prefill the document, then restore the
    # book prefix over PCIe and continue decoding. Lossless; costs TPOT slack only.
    dsp: bool = False
    dsp_kappa: float = 7.0       # paused requests must keep mean TPOT <= dsp_kappa * single-run TPOT (projected)
    # K3 (implemented, src/hermes/engine/kv_compress.py): long-output requests decode over max(kvc_min, kvc_frac*L)
    # prompt tokens; once the request is the only holder of its book prefix (and kvc_delay s after its first token)
    # the dropped blocks are released. The book's GPU prefix is then fragmented: later requests of the book restore it
    # from the host tier or recompute it (conservative: the kept head blocks are not counted as hits).
    kvc: bool = False
    kvc_frac: float = 0.5
    kvc_min: int = 65_536
    kvc_delay: float = 3.0
    kvc_min_prompt: int = 32_768
    kvc_min_maxtok: int = 512
    kvc_min_drop: float = 0.25   # compress only if at least this fraction of the prompt is released
    kvc_trigger: str = "always"  # always | pressure (decide only while requests wait and the pool is >= kvc_pressure full)
    kvc_pressure: float = 0.85
    # KVX = K3-exact (src/hermes/engine/kvx.py): kept = block 0 + 2 tail blocks; the released tokens are attended on
    # the CPU at kvx_gbps (host DRAM bytes/s for FP8 KV, 16 KiB/token over 8 layers). Per step the CPU time is hidden
    # behind the step's prefill attention (same layer) and exposed otherwise, + kvx_sync_s per step for the 8 hand-offs.
    kvx: bool = False
    kvx_gbps: float = 120.0
    kvx_sync_s: float = 8 * 60e-6
    kvx_cap_tokens: int = 10**9     # max released tokens attended on the CPU at once (others are not compressed)
    # short-tail sprint (I-12, HERMES_SLO_SPRINT / _SPRINT_T / _SHORT_MAX): while a short request (max_tokens <=
    # sprint_short_max) has produced 1..sprint_n-1 tokens and started <= sprint_t s ago, steps decode ONLY the
    # sprinting requests (no prefill, other decodes pause). 0 = off.
    sprint_n: int = 0
    sprint_t: float = 0.4
    sprint_short_max: int = 128


class Engine:
    def __init__(self, reqs, cost: CostX, pol: Policy, pool_tokens=474_000, single=None, pcie_bw=22e9,
                 gdn_seq_tokens=3_000):
        self.reqs = sorted(reqs, key=lambda r: r.arrival)
        self.c, self.p = cost, pol
        self.pool = pool_tokens
        self.single = single or {}
        self.pcie_bw = pcie_bw
        self.gdn_seq = gdn_seq_tokens          # GDN state of a running sequence in FP8-KV token units
        self.t = 0.0
        self.gpu_prefix: dict[int, int] = {}   # book -> resident prefix tokens (block-floored)
        self.lru: dict[int, float] = {}
        self.refs: dict[int, int] = {}
        self.host: dict[int, int] = {}         # book -> prefix tokens in the host tier
        self.host_lru: dict[int, float] = {}
        self.owner_of: dict[int, Req] = {}     # book -> request currently computing its prefix
        self.released_at: dict[int, float] = {}   # book -> time its last running request finished (pin)
        self.pcie_free_at = 0.0
        self.prefill_tokens = 0
        self.recomputed = 0
        self.restored = 0
        self.steps = 0
        self.busy = 0.0
        self._kappa0 = pol.dsp_kappa

    @staticmethod
    def _pc(r, n):
        """Prefill piece (context, tokens, final chunk of the prompt?)."""
        return (r.computed, n, r.computed + n >= r.prompt)

    @staticmethod
    def dctx(r):
        return (r.kept if r.kept is not None else r.prompt) + int(r.produced)

    def kvc_pressure(self):
        """A waiting request does not fit: its uncached part (+ output) exceeds the free pool (idle prefixes count as
        free, they are evictable)."""
        pinned = self.pinned()
        idle = sum(n for b, n in self.gpu_prefix.items() if self.refs.get(b, 0) == 0 and b not in pinned)
        free = self.free() + idle
        for r in self.reqs:
            if r.state == "waiting":
                hit = min(self.gpu_prefix.get(r.book, 0), r.shared)
                if r.prompt - hit + r.out > free:
                    return True
        return False

    def kvc_release(self):
        if self.p.kvc_trigger == "pressure" and self.kvc_pressure():
            for r in self.reqs:
                if r.state == "decode" and r.kept is None and getattr(r, "kvc_keep", None):
                    if self.p.kvx:
                        on_cpu = sum(q.prompt - q.kept for q in self.reqs if q.state == "decode" and q.kept)
                        if on_cpu + r.prompt - r.kvc_keep > self.p.kvx_cap_tokens:
                            continue
                    r.kept, r.kvc_release_at = r.kvc_keep, self.t + self.p.kvc_delay
                    self.kvc_decided = getattr(self, "kvc_decided", 0) + 1
        for r in self.reqs:
            if r.state != "decode" or r.kept is None or self.t < r.kvc_release_at or self.refs.get(r.book, 0) != 1:
                continue
            b = r.book
            r.kvc_release_at = math.inf
            if self.gpu_prefix.get(b, 0):
                resident = self.gpu_prefix.pop(b)      # the rest is released (fragmented prefix, no longer a hit)
                kept_shared = min(r.kept, resident)
                r.reserved += kept_shared              # the kept prefix blocks stay with the request
                self.kvc_released_tokens = getattr(self, "kvc_released_tokens", 0) + resident - kept_shared

    # -- memory
    def used(self):
        prefix = sum(self.gpu_prefix.values())
        run = sum(r.reserved for r in self.reqs if r.state in ("restoring", "restoring_dec", "prefill", "decode"))
        return prefix + run

    def free(self):
        return self.pool - self.used()

    def pinned(self) -> set:
        if not self.p.pin:
            return set()
        waiting = {r.book for r in self.reqs if r.state == "waiting"}
        cand = [b for b in self.gpu_prefix if self.refs.get(b, 0) == 0 and b in waiting
                and self.t - self.released_at.get(b, -math.inf) <= self.p.pin_age]
        out, tot = set(), 0
        for b in sorted(cand, key=lambda x: self.released_at[x]):
            if tot + self.gpu_prefix[b] <= self.p.pin_cap * self.pool:
                out.add(b)
                tot += self.gpu_prefix[b]
        return out

    def evict_for(self, need):
        pinned = self.pinned()
        while self.free() < need:
            idle = [b for b in self.gpu_prefix if self.refs.get(b, 0) == 0 and b not in pinned]
            if not idle:
                return False
            b = min(idle, key=lambda x: self.lru.get(x, 0))
            n = self.gpu_prefix.pop(b)
            if self.p.host_tier_tokens and n > self.host.get(b, 0):
                self.host[b] = n
                self.host_lru[b] = self.t
                while sum(self.host.values()) > self.p.host_tier_tokens:
                    v = min(self.host, key=lambda x: self.host_lru[x])
                    del self.host[v]
        return True

    # -- admission of one waiting request; returns True if admitted
    def try_admit(self, r: Req):
        b = r.book
        owner = self.owner_of.get(b)
        if self.p.defer and owner is not None and owner is not r and owner.state == "prefill":
            return False                                 # S3: wait for the prefix instead of recomputing it
        hit = min(self.gpu_prefix.get(b, 0), r.shared) // BLOCK * BLOCK
        if owner is not None and owner.state == "prefill" and owner is not r:
            hit = min(hit, owner.computed // BLOCK * BLOCK)
        restore = 0
        if hit < r.shared // BLOCK * BLOCK and self.host.get(b, 0) > hit:
            restore = min(self.host[b], r.shared) // BLOCK * BLOCK - hit
        need = r.prompt - hit + r.out + self.gdn_seq      # restored tokens count as new GPU KV
        r.incr = False
        if self.p.incremental and not restore and r.shared - hit > self.p.chunk:
            partial = sum(1 for q in self.reqs if getattr(q, "incr", False) and q.state == "prefill"
                          and q.computed < q.shared)
            if partial >= self.p.max_partial:
                return False
            need = (r.prompt - r.shared) + r.out + self.gdn_seq   # own part; the prefix is allocated per chunk
            r.incr = True
            if not self.evict_for(need + min(self.p.chunk, r.shared - hit)):   # admit only if the first chunk fits
                return False
        if not self.evict_for(need):
            return False
        # whatever prefix stays GPU-resident is shared; the request reserves only its own part
        r.reserved = need
        self.refs[b] = self.refs.get(b, 0) + 1
        r.computed = hit + restore
        if restore:
            self.restored += restore
            start = max(self.t, self.pcie_free_at)
            self.pcie_free_at = start + restore * self.c.kv_bytes_per_token / self.pcie_bw
            r.ready_at = self.pcie_free_at
            r.state = "restoring"
            self.host_lru[b] = self.t
        else:
            r.state = "prefill"
        if r.computed < r.shared and (owner is None or owner.state != "prefill"):
            self.owner_of[b] = r
            r.owner = True
        return True

    def key(self, r: Req):
        if self.p.order == "srpt":
            return (r.prompt - r.computed, r.arrival)
        if self.p.order == "edf":
            return (r.arrival + 10 * self.single[r.rid]["ttft"], r.arrival)
        return (r.arrival,)

    def decode_slack(self, decs):
        if not self.p.tpot_kappa or not decs:
            return math.inf
        s = math.inf
        for r in decs:
            k = self.p.dsp_kappa if getattr(r, "swapped_once", False) else self.p.tpot_kappa
            tau = k * self.single[r.rid]["tpot"]
            s = min(s, tau * max(r.produced - 1, 1) - (self.t - r.first))
        return s

    # -- DSP helpers
    def _dsp_projected_tpot_x(self, r, pause):
        """Mean TPOT (x single) if the request ended right after the pause: TPOT is measured at completion and the
        output length is unknown in advance, so only the tokens produced so far may be counted."""
        s = self.single[r.rid]["tpot"]
        return ((self.t - r.first) + pause) / max(r.produced - 1, 1) / s

    def _dsp_resume(self, force_only):
        for r in sorted([r for r in self.reqs if r.state == "swapped"],
                        key=lambda r: self._dsp_projected_tpot_x(r, 0), reverse=True):
            b = r.book
            hit = min(self.gpu_prefix.get(b, 0), r.shared) // BLOCK * BLOCK
            restore = max(0, r.shared // BLOCK * BLOCK - hit)
            own = (r.prompt - r.shared) + r.out + self.gdn_seq
            t_restore = restore * self.c.kv_bytes_per_token / self.pcie_bw
            urgent = self._dsp_projected_tpot_x(r, t_restore + 10.0) > self.p.dsp_kappa
            if force_only and not urgent:
                continue
            idle_ok = self.free() >= restore + own
            if not (urgent or idle_ok):
                continue
            if not self.evict_for(restore + own):
                continue
            self.refs[b] = self.refs.get(b, 0) + 1
            self.gpu_prefix[b] = max(hit, r.shared // BLOCK * BLOCK)
            r.reserved = own
            self.lru[b] = self.t
            if restore:
                self.restored += restore
                start = max(self.t, self.pcie_free_at)
                self.pcie_free_at = start + t_restore
                r.ready_at, r.state = self.pcie_free_at, "restoring_dec"
            else:
                r.state = "decode"
            self.dsp_resumes = getattr(self, "dsp_resumes", 0) + 1

    def _dsp_swap_out(self):
        """Called when the step would be decode-only while cold work waits for memory."""
        waiting = sorted([r for r in self.reqs if r.state == "waiting"], key=self.key)
        if not waiting:
            return False
        w = waiting[0]
        hit = min(self.gpu_prefix.get(w.book, 0), w.shared) // BLOCK * BLOCK
        need = w.prompt - hit + w.out + self.gdn_seq
        if self.p.incremental:
            need = (w.prompt - w.shared) + w.out + self.gdn_seq + min(self.p.chunk, w.shared - hit)
        pause = (w.prompt - hit) * 130e-6 + 2.0           # est. prefill time of the waiting document (A100 model)
        cands = []
        for r in self.reqs:
            if r.state != "decode" or self.refs.get(r.book, 0) != 1 or r.book not in self.host:
                continue
            if self.host.get(r.book, 0) < r.shared // BLOCK * BLOCK:
                continue
            if self._dsp_projected_tpot_x(r, pause) > self.p.dsp_kappa * 0.8:
                continue
            cands.append(r)
        freed = 0
        chosen = []
        idle = sum(n for b, n in self.gpu_prefix.items() if self.refs.get(b, 0) == 0)
        for r in sorted(cands, key=lambda r: -self.gpu_prefix.get(r.book, 0)):
            if self.free() + idle + freed >= need:
                break
            chosen.append(r)
            freed += self.gpu_prefix.get(r.book, 0) + r.reserved
        if not chosen or self.free() + idle + freed < need:
            return False
        for r in chosen:
            r.state = "swapped"
            r.swapped_once = True
            self.refs[r.book] -= 1
            r.reserved = 0
            self.lru[r.book] = self.t
            self.dsp_swaps = getattr(self, "dsp_swaps", 0) + 1
        return True

    def plan(self):
        if self.p.dsp:
            self._dsp_resume(force_only=any(r.state == "waiting" for r in self.reqs))
        p0, d0 = self._plan()
        if self.p.dsp and not p0 and d0 and self._dsp_swap_out():
            return self._plan()
        return p0, d0

    def _plan(self):
        decs = [r for r in self.reqs if r.state == "decode"]
        if self.p.sprint_n > 0 and decs:
            sprint = [r for r in decs if r.max_tokens <= self.p.sprint_short_max
                      and 1 <= r.produced < self.p.sprint_n and self.t - r.first <= self.p.sprint_t]
            if sprint:
                self.sprint_steps = getattr(self, "sprint_steps", 0) + 1
                return [], sprint
        budget = self.p.chunk - (0 if self.p.spatial else len(decs))
        dec_ctx = [] if self.p.spatial else [self.dctx(r) for r in decs]
        allow = math.inf if self.p.spatial else self.decode_slack(decs)
        base = self.c.step([], dec_ctx)
        plan = []

        def take(r):
            nonlocal budget
            left = r.prompt - r.computed
            n = min(left, budget)
            if getattr(r, "incr", False) and r.computed < r.shared:
                # prefix KV is allocated per chunk: limited by free memory (idle prefixes may be evicted)
                want = min(n, r.shared - r.computed)
                self.evict_for(want)
                # tokens below the block-floored resident prefix are already allocated (partial last block)
                slack = r.computed - self.gpu_prefix.get(r.book, 0)
                n = min(want, max(0, self.free() - slack)) if want < n or self.free() - slack < want else n
                n = max(0, n)
            if allow < math.inf:
                lo, hi = 0, n
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if self.c.step([self._pc(q, k) for q, k in plan] + [self._pc(r, mid)], dec_ctx) <= max(allow, base):
                        lo = mid
                    else:
                        hi = mid - 1
                n = lo
            if n > 0:
                plan.append((r, n))
                budget -= n

        running = sorted([r for r in self.reqs if r.state == "prefill"], key=self.key)
        if self.p.order == "fcfs":   # vLLM: running in admission order first, then waiting FCFS
            for r in running:
                if budget <= 0 or len(plan) >= self.p.max_prefills:
                    break
                take(r)
            for r in [r for r in self.reqs if r.state == "waiting"]:
                if budget <= 0 or len(plan) >= self.p.max_prefills:
                    break
                if not self.try_admit(r):
                    if self.p.defer:
                        continue
                    break            # FCFS head-of-line: stop at the first request that does not fit
                if r.state == "prefill":
                    take(r)
        else:
            # waiting requests are admitted in policy order; running and newly admitted prefills share the budget
            for r in sorted([r for r in self.reqs if r.state == "waiting"], key=self.key):
                if not self.try_admit(r) and not self.p.defer:
                    pass
            cands = sorted([r for r in self.reqs if r.state == "prefill"], key=self.key)
            for r in cands:
                if budget <= 0 or len(plan) >= self.p.max_prefills:
                    break
                take(r)
        return plan, decs

    def run(self):
        pending = list(self.reqs)
        while True:
            while pending and pending[0].arrival <= self.t + 1e-9:
                pending.pop(0).state = "waiting"
            for r in self.reqs:
                if r.state == "restoring" and r.ready_at <= self.t + 1e-9:
                    r.state = "prefill"
                if r.state == "restoring_dec" and r.ready_at <= self.t + 1e-9:
                    r.state = "decode"
            if all(r.state == "done" for r in self.reqs):
                break
            plan, decs = self.plan()
            if not plan and not decs:
                if self.p.dsp and any(r.state == "swapped" for r in self.reqs):
                    self._dsp_resume(force_only=False)
                    if not any(r.state == "swapped" for r in self.reqs) or any(
                            r.state in ("decode", "restoring_dec") for r in self.reqs):
                        continue
                    sw = [r for r in self.reqs if r.state == "swapped"]
                    for r in sw:   # nothing else can run: force the most urgent one back
                        r_dummy = r
                    self.p = dataclasses.replace(self.p, dsp_kappa=0.0)
                    self._dsp_resume(force_only=True)
                    self.p = dataclasses.replace(self.p, dsp_kappa=self._kappa0)
                    if any(r.state in ("decode", "restoring_dec") for r in self.reqs):
                        continue
                nxt = [r.ready_at for r in self.reqs if r.state in ("restoring", "restoring_dec")]
                nxt += [pending[0].arrival] if pending else []
                if not nxt:
                    raise RuntimeError(f"deadlock at t={self.t:.1f}: free={self.free()} "
                                       f"waiting={sum(r.state == 'waiting' for r in self.reqs)}")
                self.t = max(self.t, min(nxt))
                continue
            t0 = self.t
            if self.p.spatial and plan:
                dt = self.c.step([self._pc(r, n) for r, n in plan], []) * (1 + (self.p.sp_prefill_slow if decs else 0))
                if decs:
                    td = self.c.step([], [self.dctx(r) for r in decs]) * self.p.sp_decode_slow
                    for r in decs:
                        need = r.out - r.produced
                        if need * td <= dt:
                            r.produced, r.done_at = r.out, t0 + need * td
                        else:
                            r.produced += dt / td
                decs = []
            else:
                pf_ = [self._pc(r, n) for r, n in plan]
                dc_ = [self.dctx(r) for r in decs]
                dt = self.c.step(pf_, dc_)
                comp = self.__dict__.setdefault("comp", {})
                for k, v in self.c.components(pf_, dc_).items():
                    comp[k] = comp.get(k, 0.0) + v
                if self.p.kvx:
                    cpu_tok = sum(r.prompt - r.kept for r in decs if r.kept is not None and r.kvc_release_at
                                  is not None)
                    if cpu_tok > 0:
                        cpu = cpu_tok * self.c.kv_bytes_per_token / (self.p.kvx_gbps * 1e9)
                        win = self.c.attn_time([self._pc(r, n) for r, n in plan])
                        exp_ = max(0.0, cpu - win) + self.p.kvx_sync_s
                        dt += exp_
                        self.kvx_exposed = getattr(self, "kvx_exposed", 0.0) + exp_
            self.t += dt
            self.busy += dt
            self.steps += 1
            bd = self.__dict__.setdefault("bd", {"decode_only_s": 0.0, "prefill_step_s": 0.0, "decode_only_steps": 0,
                                                 "small_prefill_s": 0.0})
            if plan:
                bd["prefill_step_s"] += dt
                if sum(n for _, n in plan) < self.p.chunk // 2:
                    bd["small_prefill_s"] += dt
            else:
                bd["decode_only_s"] += dt
                bd["decode_only_steps"] += 1
                tl = self.__dict__.setdefault("do_tl", [])
                tl.append((round(t0, 2), round(dt * 1000, 1), len(decs),
                           sum(1 for r in self.reqs if r.state == "waiting"), self.free()))
            for r, n in plan:
                r.computed += n
                self.prefill_tokens += n
                b = r.book
                if r.owner:
                    self.gpu_prefix[b] = max(self.gpu_prefix.get(b, 0), min(r.computed, r.shared) // BLOCK * BLOCK)
                    if not getattr(r, "incr", False):
                        r.reserved -= min(n, max(0, r.shared - (r.computed - n)))   # prefix part moves to the shared pool
                    # incremental: the prefix was never in r.reserved (allocated chunk by chunk)
                    self.lru[b] = self.t
                if r.computed >= r.prompt:
                    r.state, r.first, r.produced = "decode", self.t, 1
                    if (self.p.kvc and r.prompt >= self.p.kvc_min_prompt and r.max_tokens >= self.p.kvc_min_maxtok):
                        keep = max(self.p.kvc_min, int(self.p.kvc_frac * r.prompt)) // BLOCK * BLOCK
                        if r.prompt - keep >= self.p.kvc_min_drop * r.prompt:
                            r.kvc_keep = keep
                            if self.p.kvc_trigger == "always":
                                r.kept, r.kvc_release_at = keep, self.t + self.p.kvc_delay
                    if r.owner and self.p.host_tier_tokens:
                        self.host[b] = max(self.host.get(b, 0), self.gpu_prefix[b])
                        self.host_lru[b] = self.t
            for r in decs:
                r.produced += 1
            if self.p.kvc:
                self.kvc_release()
            for r in self.reqs:
                if r.state == "decode" and r.produced >= r.out:
                    r.state, r.done = "done", getattr(r, "done_at", None) or self.t
                    self.refs[r.book] -= 1
                    if self.refs[r.book] == 0:
                        self.released_at[r.book] = self.t
                    self.lru[r.book] = self.t
                    r.reserved = 0
                    if self.owner_of.get(r.book) is r:
                        del self.owner_of[r.book]
        return self

    def metrics(self):
        last = max(r.done for r in self.reqs)
        shared = {r.book: r.shared for r in self.reqs}
        unique = sum(shared.values()) + sum(r.prompt - r.shared for r in self.reqs)
        self.recomputed = self.prefill_tokens + self.restored - unique
        rows = []
        for r in self.reqs:
            s = self.single[r.rid]
            ttft = r.first - r.arrival
            tpot = (r.done - r.first) / (r.out - 1) if r.out > 1 else None
            rows.append({"ttft_x": ttft / s["ttft"], "tpot_x": tpot / s["tpot"] if tpot else 0.0, "ttft": ttft})
        return {
            "qps": len(self.reqs) / last, "makespan": last, "prefill_M": self.prefill_tokens / 1e6,
            "recomputed_M": self.recomputed / 1e6, "restored_M": self.restored / 1e6, "gpu_busy": self.busy / last,
            "max_ttft_x": max(x["ttft_x"] for x in rows), "max_tpot_x": max(x["tpot_x"] for x in rows),
            "mean_ttft_x": statistics.mean(x["ttft_x"] for x in rows),
            "mean_tpot_x": statistics.mean(x["tpot_x"] for x in rows if x["tpot_x"]),
            "viol": sum(1 for x in rows if x["ttft_x"] > 10 or x["tpot_x"] > 10),
            "steps": self.steps, "dsp_swaps": getattr(self, "dsp_swaps", 0),
            "kvc_released_M": getattr(self, "kvc_released_tokens", 0) / 1e6,
            "kvc_compressed": sum(1 for r in self.reqs if r.kept is not None),
            "components_s": {**getattr(self, "comp", {}), "kvx_exposed": getattr(self, "kvx_exposed", 0.0)},
            "breakdown": {**getattr(self, "bd", {}), "idle_s": last - self.busy,
                          "ideal_prefill_s": self.c.step([(0, 8192)], []) * 0 + sum(
                              self.c.step([(s0, min(8192, L - s0))], []) for L in
                              [*{r.book: r.shared for r in self.reqs}.values()] for s0 in range(0, L, 8192))},
        }


# ----------------------------------------------------------------------------------------------- presets
POLICIES = {
    "v3-incr": Policy("v3-incr", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                      incremental=True),
    # v1.0.2 as implemented: cold documents FCFS (EDF existed only in a100_sim), align mode floors chunks to 7616
    "v102-real": Policy("v102-real", chunk=7616, order="fcfs", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000),
    "v3": Policy("v3", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000),
    "v4-dsp": Policy("v4-dsp", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                     dsp=True),
    "v4-dsp-incr": Policy("v4-dsp-incr", chunk=7616, order="edf", defer=True, tpot_kappa=4.5,
                          host_tier_tokens=1_900_000, dsp=True, incremental=True, max_partial=1),
    "v3-k3": Policy("v3-k3", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                    kvc=True),
    "v3-k3-30": Policy("v3-k3-30", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                       kvc=True, kvc_frac=0.3, kvc_min=32_768),
    "v3-k3-20": Policy("v3-k3-20", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                       kvc=True, kvc_frac=0.2, kvc_min=16_384),
    "v3-k3p": Policy("v3-k3p", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                     kvc=True, kvc_trigger="pressure"),
    "v3-k3p-30": Policy("v3-k3p-30", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                        kvc=True, kvc_frac=0.3, kvc_min=32_768, kvc_trigger="pressure"),
    "v3-k3-incr": Policy("v3-k3-incr", chunk=7616, order="edf", defer=True, tpot_kappa=4.5,
                         host_tier_tokens=1_900_000, kvc=True, incremental=True),
    # KVX (K3-exact): lossless, so it can stay on under pressure; CPU bandwidth sweep (EPYC 7543 socket ~120 GB/s
    # with >= 24 cores, 16 cores ~65, 8 cores ~35 [EST, docs/research/qps_deepdive2/F_cpu_decode_attention.md])
    "v4-kvx": Policy("v4-kvx", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                     kvc=True, kvc_frac=0.0, kvc_min=3 * 1088, kvc_trigger="pressure", kvx=True),
    "v4-kvx-65": Policy("v4-kvx-65", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                        kvc=True, kvc_frac=0.0, kvc_min=3 * 1088, kvc_trigger="pressure", kvx=True, kvx_gbps=65),
    "v4-kvx-35": Policy("v4-kvx-35", chunk=7616, order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000,
                        kvc=True, kvc_frac=0.0, kvc_min=3 * 1088, kvc_trigger="pressure", kvx=True, kvx_gbps=35),
    "stock": Policy("stock"),
    "v2": Policy("v2", order="edf", defer=True, tpot_kappa=4.5, host_tier_tokens=1_900_000),
    "v2-spatial": Policy("v2-spatial", order="edf", defer=True, host_tier_tokens=1_900_000, spatial=True),
    "v2-spatial-pess": Policy("v2-spatial-pess", order="edf", defer=True, host_tier_tokens=1_900_000, spatial=True,
                              sp_prefill_slow=0.30, sp_decode_slow=2.5),
}

COSTS = {
    # research-calibrated presets (docs/research/qps_deepdive/, 2026-12-05). FP8 penalty 1.3 = cluster B central
    # estimate for FlashInfer's FP8->BF16 in-kernel path on SM80 (RTX 5080 measured 1.29-1.36x); SEG-FA2 removes it;
    # fused FlashInfer GDN prefill on SM80 (cluster C idea 1): ~ -2.5 us/token; SEG-FA2 scratch costs ~20K tokens.
    "v102": (dict(fp8_attn_penalty=1.3), 474_000),
    "v102-pen1.15": (dict(fp8_attn_penalty=1.15), 474_000),
    "v102-pen1.6": (dict(fp8_attn_penalty=1.6), 474_000),
    "v3-segfa2": (dict(fp8_attn_penalty=1.0), 454_000),
    "v3-segfa2-gdn": (dict(fp8_attn_penalty=1.0, gdn_us_per_token=7.5), 454_000),
    "v4-lldce": (dict(fp8_attn_penalty=1.0, attn_layers=7.0), 454_000),           # v3 + LL-DCE (attention only)
    "v4-lldce-tail": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, p_lin_dead_frac=0.029), 454_000),
    # v4-lldce + SPA (sparse prefill attention, CostX.spa_*); ~4K tokens of pool go to SPA scratch
    **{f"v5-spa-r{int(round(r * 100)):02d}": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, spa=True, spa_rho=r), 450_000)
       for r in (0.05, 0.10, 0.20, 0.30)},
    "v5-spa-r10-min64k": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, spa=True, spa_rho=0.10, spa_min_ctx=65_536),
                          450_000),
    # higher keep fractions (dev: attention looks diffuse) and a smaller dense tail on non-final chunks
    **{f"v5-spa-r{int(round(r * 100)):02d}": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, spa=True, spa_rho=r), 450_000)
       for r in (0.35, 0.50)},
    **{f"v5-spa-r20-tm{tm}": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, spa=True, spa_rho=0.20, spa_tail_mid=tm),
                              450_000) for tm in (0, 128)},
    # calibrated on the dev kernel bench (results/dev-rtx5080/spa_bench, 2026-12-08): executor efficiency 0.80 of the
    # dense SEG-FA2 path per kept key (gather + extra merges); v5c-rXX[-tm0] = the dev-measured operating points
    **{f"v5c-r{r:02d}{'-tm0' if tm == 0 else ''}": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, spa=True,
                                                        spa_rho=r / 100, spa_eta=0.80, spa_tail_mid=tm), 450_000)
       for r in (10, 20, 30) for tm in (0, None)},
    # FA2 occupancy modelled (108 SMs): v1.0.3 as is, and with SEG-FA2 KV packing (exact); v5c-r20 + packing
    "v4-lldce-occ": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, attn_sms=108), 454_000),
    "v4-lldce-pack": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, attn_sms=108, attn_pack=True), 453_000),
    "v5c-r20-pack": (dict(fp8_attn_penalty=1.0, attn_layers=7.0, spa=True, spa_rho=0.20, spa_eta=0.80, attn_sms=108,
                          attn_pack=True), 449_000),
    # name: (CostX kwargs, pool tokens)
    "fp8-fi": (dict(), 474_000),                                      # v1.0.2: FP8 KV via FlashInfer, embed on host
    "fp8-fi-pen1.25": (dict(fp8_attn_penalty=1.25), 474_000),
    "bf16-fa2": (dict(kv_bytes_per_token=32768), 237_000),            # BF16 KV + FA2, embed on host
}

SCENARIOS = {
    "sample-x1": lambda: official_sample(1.0),
    "sample-x3": lambda: official_sample(3.0),
    "sample-x6": lambda: official_sample(6.0),
    "sample-burst": lambda: official_sample(1e9),
    "dist10-burst": lambda: synthetic(10, 0, "burst", seed=1),
    "dist20-r0.5": lambda: synthetic(20, 0.5, seed=2),
    "dist20-burst": lambda: synthetic(20, 0, "burst", seed=3),
    "dist20-burst-interleave": lambda: synthetic(20, 0, "burst", order="interleave", seed=4),
    "long10-burst": lambda: synthetic(10, 0, "burst", seed=5, min_len=180_000),
    # hard suite (2026-12-08): built to break v1.0.3 / stay saturated. 86 books fit MAX_LEN (21 >= 180K, 12 < 80K).
    # Seeds 101-108, one per scenario; burst = all requests at t=0.
    "hard-long20-burst": lambda: synthetic(20, 0, "burst", seed=101, min_len=180_000),
    "hard-dist40-r0.3": lambda: synthetic(40, 0.3, seed=102),
    "hard-dist40-r1.0": lambda: synthetic(40, 1.0, seed=103),
    "hard-sumheavy-burst": lambda: synthetic(15, 0, "burst", seed=104, n_summary=3, n_short=3),
    "hard-cold60-burst": lambda: synthetic(60, 0, "burst", seed=105, one_per_book=True),
    "hard-maxlen-burst": lambda: synthetic(12, 0, "burst", seed=106, books=_longest_books(12)),
    "hard-interleave40-burst": lambda: synthetic(40, 0, "burst", order="interleave", seed=107),
    "hard-mixed-r0.5": lambda: synthetic(0, 0.5, order="interleave", seed=108, books=_mixed_books(12, seed=108)),
}


A100_PEAK_FLOPS = 312e12
A100_PEAK_BW = 1.555e12


def hw_lower_bound(reqs, cost: CostX):
    """Pure-hardware lower bound on the makespan [model]: unique prefill FLOPs (each book prefix once + each request's
    own suffix; linear 2*p_lin per token + exact dense causal attention in attn_layers layers, no sparsity, GDN scan
    FLOPs ignored) at the 312 TFLOP/s BF16 peak, and decode KV bytes (every decode step reads the full prompt + produced
    context, kv_bytes_per_token) at the 1.555 TB/s HBM peak. Roofline: makespan >= max(prefill, decode, last arrival);
    weight reads, overheads and all inefficiency are ignored."""
    att = 16384.0 * cost.attn_layers
    books = {}
    for r in reqs:
        books[r.book] = r.shared
    flops = sum(2 * cost.p_lin * L + att * L * L / 2 for L in books.values())
    for r in reqs:
        n = r.prompt - r.shared
        flops += 2 * cost.p_lin * n + att * n * (r.shared + n / 2)
    kv = sum(sum(r.prompt + j for j in range(1, r.out)) * cost.kv_bytes_per_token for r in reqs)
    t_pf, t_dec = flops / A100_PEAK_FLOPS, kv / A100_PEAK_BW
    t_arr = max(r.arrival for r in reqs)
    lb = max(t_pf, t_dec, t_arr)
    return {"prefill_PFLOP": flops / 1e15, "decode_KV_TB": kv / 1e12, "t_prefill_s": t_pf, "t_decode_s": t_dec,
            "t_last_arrival_s": t_arr, "lb_makespan_s": lb, "lb_qps": len(reqs) / lb}


def run_one(scen, cost_name, pol: Policy):
    kw, pool = COSTS[cost_name]
    cost = CostX(**kw)
    reqs = SCENARIOS[scen]()
    too_long = [r.rid for r in reqs if r.prompt + r.out + 3_000 > pool]
    if too_long:   # the server cannot hold this context at all -> request error -> run invalid
        return {"infeasible": f"{len(too_long)} requests exceed the KV pool ({pool} tokens)"}
    single = single_run(reqs, reference_cost())
    e = Engine(reqs, cost, pol, pool_tokens=pool, single=single).run()
    m = e.metrics()
    m["n_reqs"] = len(reqs)
    m["hw_bound"] = hw_lower_bound(SCENARIOS[scen](), CostX(fp8_attn_penalty=1.0, attn_layers=7.0))
    m["qps_frac_of_bound"] = m["qps"] / m["hw_bound"]["lb_qps"]
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    ap.add_argument("--costs", nargs="+", default=["fp8-fi"])
    ap.add_argument("--policies", nargs="+", default=list(POLICIES))
    ap.add_argument("--json")
    a = ap.parse_args()
    res = []
    for s in a.scenarios:
        for c in a.costs:
            for p in a.policies:
                m = run_one(s, c, POLICIES[p])
                m.update(scenario=s, cost=c, policy=p)
                res.append(m)
                if "infeasible" in m:
                    print(f"{s:24s} {c:15s} {p:12s} INFEASIBLE: {m['infeasible']}")
                    continue
                print(f"{s:24s} {c:15s} {p:12s} QPS {m['qps']:.4f}  makespan {m['makespan']:7.1f}s  "
                      f"prefill {m['prefill_M']:.2f}M (recomp {m['recomputed_M']:.2f}M, restored {m['restored_M']:.2f}M)  "
                      f"busy {m['gpu_busy']:.2f}  maxTTFTx {m['max_ttft_x']:.1f}  maxTPOTx {m['max_tpot_x']:.1f}  viol {m['viol']}")
    if a.json:
        pathlib.Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()

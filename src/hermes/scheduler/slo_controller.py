"""Metric-exact SLO controller (HERMES scheduler feature S6, flag HERMES_SLO=1).

Why (measured + modelled):
- The official client scores TPOT per request as a MEAN: (t_last - t_first) / (n_tokens - 1), and TTFT/TPOT must
  stay <= 10x an interference-free single run. Short questions produce ~10-60 tokens. In stock vLLM a running cold
  prefill chunk (8192 tokens, ~0.5-2 s on an A100 at 100K-200K context) is scheduled ahead of requests admitted
  after it, so a short request that decodes next to it gets ~1 token per multi-second step: TPOT 27-70x single run
  in the A100 model (benchmarks/sim/a100_sim.py), 9x on the dev GPU (EXP-007).
- A fixed chunk cap or vLLM's fixed prefill cadence (`prefill_schedule_interval`) trades this blindly: too small
  wastes prefill throughput, too large breaks TPOT, and the right value depends on context length and GPU.

What it does, every scheduling step:
1. Online step-time model. Each step's wall time is regressed on its shape (prefill tokens, prefill attention work
   sum n*(start+n/2), decode count, decode context) with a ridge prior (A100 estimates). It self-calibrates on any
   GPU within tens of steps and predicts both mixed steps and a request's *own* single-run decode step time.
2. Per-request mean-TPOT invariant. For each decoding request i with n_i tokens after the in-flight step and first
   token at f_i, this step may last at most  Delta_i = tau_i * max(n_i - 1, 1) - (T_start - f_i),  tau_i = kappa * d_i
   (n_i - 1: the step's token may be a text-less EOS, which the client times but does not count), where d_i
   is the predicted batch-1 decode step at i's context. If every step respects min_i Delta_i, the client's mean TPOT
   of every request stays <= tau_i at *every* possible stopping point (EOS can come at any token). Decode-only steps
   (cheaper than tau) bank slack; prefill chunks spend it. Steady state: each step fills exactly tau with a prefill
   chunk, so decodes ride along with prefill instead of stalling it.
3. Prefill allowance = the largest token count whose predicted step time fits min_i Delta_i (quadratic in the chunk
   because attention cost grows with position); the step token budget is set to (#decodes + allowance) for this
   step only. Decodes are ordered first, running prefills shortest-remaining-first (protects TTFT of follow-up
   questions whose prefix is cached), and S5's reservation keeps room for cached waiting requests.
   Cold waiting documents are admitted in EDF order (deadline = arrival + 10 x predicted cold single-run prefill):
   in a burst, FCFS lets a short document wait behind long ones (max TTFT/single 22x in the model vs 6.5x).
4. TTFT pressure. When the projected TTFT of queued requests approaches the 10x bound (overload), kappa is raised
   from HERMES_SLO_KAPPA towards HERMES_SLO_KAPPA_MAX: the TPOT margin is spent to protect TTFT, never beyond it.

Pure scheduling: prompts, max_tokens, sampling and outputs are untouched; only *when* tokens are computed changes.
Fail-safe: any exception in the controller logs once and falls back to stock scheduling for that step.
"""
from __future__ import annotations

import collections
import itertools
import math
import os
import sys
import time

KAPPA = float(os.environ.get("HERMES_SLO_KAPPA", "4.5"))
KAPPA_MAX = float(os.environ.get("HERMES_SLO_KAPPA_MAX", "6.5"))
TTFT_TARGET = float(os.environ.get("HERMES_SLO_TTFT_TARGET", "6.0"))   # projected TTFT/single ratio that counts as pressure
SAFETY = float(os.environ.get("HERMES_SLO_SAFETY", "0.85"))           # fraction of the allowance the prediction may use
MARGIN_S = float(os.environ.get("HERMES_SLO_MARGIN_S", "0.003"))
MIN_PREFILL = int(os.environ.get("HERMES_SLO_MIN_PREFILL", "64"))
READY_MAX_TOKENS = int(os.environ.get("HERMES_SLO_READY_MAX_TOKENS", "4096"))
WINDOW = int(os.environ.get("HERMES_SLO_WINDOW", "64"))
T_MAX_S = float(os.environ.get("HERMES_SLO_TMAX_S", "0"))              # optional cap on any step (0 = off)
LOG_EVERY = int(os.environ.get("HERMES_SLO_LOG_EVERY", "500"))
TRACE = os.environ.get("HERMES_SLO_TRACE", "0") == "1"                # per-step plan/actual lines (dev diagnostics)
EDF = os.environ.get("HERMES_SLO_EDF", "1") == "1"                    # order cold waiting documents by TTFT deadline
EDF_FACTOR = float(os.environ.get("HERMES_SLO_EDF_FACTOR", "10"))      # deadline = arrival + factor * single-run TTFT
BACKFILL = os.environ.get("HERMES_SLO_BACKFILL", "0") == "1"          # EASY backfill past a head that does not fit
BACKFILL_MAX = int(os.environ.get("HERMES_SLO_BACKFILL_MAX", "8"))     # requests moved ahead per step at most
# Uniform (stall-free) mixing: no step may last longer than the tightest per-token target tau_i, so every step carries
# every decode and no decode-only steps are needed to re-bank slack (Sarathi-Serve-style). Off = bank-and-spend.
UNIFORM = os.environ.get("HERMES_SLO_UNIFORM", "0") == "1"
# Short-tail sprint (I-12). vLLM's detokenizer primes a DecodeStream with the whole prompt, so the API process spends
# O(prompt) time (~15-50 ms for 70K-200K tokens, more under load) on a request's FIRST token; the tokens the engine
# produces meanwhile leave in the same SSE chunk. In a single run a 4-6 token answer is complete before its first
# text is sent: reference TPOT 0.4-8 ms (A100 2026-12-08), i.e. a 10x limit of 4-80 ms that no mixed step can meet.
# Sprint: while a short request (max_tokens <= SHORT_MAX) has produced fewer than SPRINT_N tokens and started less than
# SPRINT_T s ago, every step decodes ONLY the sprinting requests (~13 ms each, like the single run), so its tail is
# generated at single-run speed. Other decodes pause a few steps (their own allowance pays for it); no prefill runs.
SPRINT_N = int(os.environ.get("HERMES_SLO_SPRINT", "0"))               # 0 = off; tokens per short request to sprint
SPRINT_T = float(os.environ.get("HERMES_SLO_SPRINT_T", "0.4"))         # max sprint duration per request (s)
SHORT_MAX = int(os.environ.get("HERMES_SLO_SHORT_MAX", "128"))         # max_tokens that marks a short request
# Overcommit admission (I-13). vLLM admits a waiting request only if its WHOLE prompt fits in the free blocks now
# (scheduler_reserve_full_isl). With 70K-200K documents and a ~350K-token pool, the next document then waits until a
# decoding summary finishes (W03 A100: 40 s of 185 s with requests waiting and no prefill, KV 60-90% used). Credit:
# blocks that running decodes own alone come back when they finish (bounded by max_tokens), so a document is
# admitted when  need <= free + sum(freeable of decodes) - outstanding(running prefills) - reserve, and its prefill
# is paced to the blocks actually free (it pauses instead of preempting while decodes drain). Progress invariant:
# outstanding prefill need never exceeds what free + finishing decodes return; with no decode running, vLLM's own
# behaviour applies unchanged.
# Upper bound on the predicted single-request decode step used for the TPOT target (A100: 12-15 ms at 0-262K
# context; a fit polluted by stalls must not loosen the per-token allowance beyond kappa x this).
DEC_CAP_S = float(os.environ.get("HERMES_SLO_DEC_CAP_S", "0.04"))
OVERCOMMIT = os.environ.get("HERMES_SLO_OVERCOMMIT", "0") == "1"
OC_RESERVE = int(os.environ.get("HERMES_SLO_OC_RESERVE", "2"))         # blocks kept per running request
# KV-pressure kappa (I-15). In a saturated long-document burst the KV pool (~350K tokens under the 24 GiB cap) holds
# ~2 documents; a 1200-token summary decoding at the TPOT allowance (kappa x ~14 ms) keeps its document's blocks for
# ~2 min, so the next document's prefill stalls on KV (W03 v1.2.2oc: 57 s of 216 s, pool 97-99% used, decode-only).
# When the prefill work in front (running prefills' outstanding blocks + the next cold waiting document) does not fit
# the free pool and a long decode owns blocks alone, kappa drops to KAPPA_KV: summaries ride shorter mixed steps and
# release their blocks sooner. Only makes steps shorter (TPOT targets tighter, never looser). 0 = off.
KAPPA_KV = float(os.environ.get("HERMES_SLO_KAPPA_KV", "0"))

STATS = collections.Counter()


def _log(msg):
    print(f"[hermes] (pid {os.getpid()}) slo: {msg}", file=sys.stderr, flush=True)


# ----------------------------------------------------------------------------------------------------------------
# Step-time model
# ----------------------------------------------------------------------------------------------------------------
class StepModel:
    """t_decode = b0 + b1*n_dec + b2*C        (C = decode context, Mtok)
       t_mixed  = c0 + c1*n_tok + c2*A + c3*C  (n_tok in Ktok, A = sum n*(start+n/2) in Gtok^2)
    Fitted by least squares on recent observations plus prior pseudo-observations (A100 estimates)."""

    PRIOR_DEC = (0.0162, 0.0002, 0.0126)
    PRIOR_MIX = (0.020, 0.0735, 0.84, 0.0126)

    def __init__(self, window=400, refit_every=8):
        self.dec = list(self.PRIOR_DEC)
        self.mix = list(self.PRIOR_MIX)
        self.obs_dec = collections.deque(maxlen=window)
        self.obs_mix = collections.deque(maxlen=window)
        self.refit_every, self.n_new = refit_every, 0
        self.err = collections.deque(maxlen=200)   # relative prediction errors, for logging

    @staticmethod
    def _prior_points_dec():
        return [(1, n, c) for n in (1, 2, 4, 16) for c in (0.0, 0.1, 0.4)]

    @staticmethod
    def _prior_points_mix():
        return [(1, k, a, c) for k in (0.5, 2, 8) for a in (0.0, 0.5, 2.0) for c in (0.0, 0.2)]

    def predict_decode(self, n_dec, c_mtok):
        b = self.dec
        return b[0] + b[1] * n_dec + b[2] * c_mtok

    def predict(self, n_pf, attn_g, n_dec, c_mtok):
        if n_pf <= 0:
            return self.predict_decode(n_dec, c_mtok)
        c = self.mix
        mixed = c[0] + c[1] * (n_pf + n_dec) / 1000.0 + c[2] * attn_g + c[3] * c_mtok
        return max(mixed, self.predict_decode(n_dec, c_mtok))

    def prefill_time(self, start, n, budget):
        """Predicted time to prefill n tokens from position start alone, in chunks of `budget`."""
        if n <= 0:
            return 0.0
        c = self.mix
        chunks = math.ceil(n / max(budget, 1))
        return chunks * c[0] + c[1] * n / 1000.0 + c[2] * n * (start + n / 2.0) / 1e9

    def max_prefill(self, allow, n_dec, c_mtok, start, cap):
        """Largest n <= cap with predict(n, n*(start+n/2), ...) <= allow (closed form, attention is quadratic in n)."""
        c = self.mix
        rest = allow - (c[0] + c[1] * n_dec / 1000.0 + c[3] * c_mtok)
        if rest <= 0:
            return 0
        a2, a1 = c[2] / 2e9, c[1] / 1000.0 + c[2] * start / 1e9
        if a2 > 0:
            n = (-a1 + math.sqrt(a1 * a1 + 4 * a2 * rest)) / (2 * a2)
        else:
            n = rest / a1 if a1 > 0 else cap
        return max(0, min(cap, int(n)))

    def observe(self, n_pf, attn_g, n_dec, c_mtok, dt):
        if dt <= 0 or dt > 120:
            return
        pred = self.predict(n_pf, attn_g, n_dec, c_mtok)
        self.err.append((dt - pred) / dt)
        if n_pf > 0:
            self.obs_mix.append(((1.0, (n_pf + n_dec) / 1000.0, attn_g, c_mtok), dt))
        else:
            self.obs_dec.append(((1.0, float(n_dec), c_mtok), dt))
        self.n_new += 1
        if self.n_new >= self.refit_every:
            self.n_new = 0
            self._refit()

    def _refit(self):
        import numpy as np
        for obs, prior_pts, coef_name in ((self.obs_dec, self._prior_points_dec(), "dec"),
                                          (self.obs_mix, self._prior_points_mix(), "mix")):
            if not obs:
                continue
            coef = getattr(self, coef_name)
            X = [list(x) for x, _ in obs]
            y = [t for _, t in obs]
            # prior pseudo-observations at the current coefficients' scale: keep the fit well-posed when the
            # observed shapes do not span every feature (e.g. no decode context yet)
            prior = list(self.PRIOR_DEC if coef_name == "dec" else self.PRIOR_MIX)
            w = 0.3
            for p in prior_pts:
                X.append([w * v for v in p])
                y.append(w * sum(a * b for a, b in zip(p, prior)))
            Xa, ya = np.asarray(X), np.asarray(y)
            sol, *_ = np.linalg.lstsq(Xa, ya, rcond=None)
            # Trimmed refit: stalls that are not the step's own cost (host-tier transfers, GC, the first step after
            # an idle period) show up as steps 3-60x slower than their shape predicts (A100 w03-v106: decode-only
            # steps of 0.24-1.2 s early in the run pushed the single-decode prediction to 0.2 s, kappa x that = 1.9 s
            # per-token allowance, so next-sentence answers got 0.6 s mixed steps). Drop points > 2x the fit, refit.
            for _ in range(2):
                pred = Xa @ sol
                keep = ya <= 2.0 * np.maximum(pred, 1e-3) + 0.01
                if keep.all() or keep.sum() < Xa.shape[1] + 2:
                    break
                sol, *_ = np.linalg.lstsq(Xa[keep], ya[keep], rcond=None)
            new = [max(float(v), 0.0) for v in sol]
            if new[0] <= 0:
                new[0] = coef[0]
            setattr(self, coef_name, new)

    def summary(self):
        e = sorted(abs(x) for x in self.err)
        med = e[len(e) // 2] if e else float("nan")
        return {"dec": [round(v, 5) for v in self.dec], "mix": [round(v, 5) for v in self.mix],
                "n_dec_obs": len(self.obs_dec), "n_mix_obs": len(self.obs_mix), "median_abs_rel_err": round(med, 3)}


# ----------------------------------------------------------------------------------------------------------------
# Controller state (one per Scheduler)
# ----------------------------------------------------------------------------------------------------------------
class _State:
    def __init__(self):
        self.model = StepModel()
        self.first: dict[str, float] = {}           # request id -> monotonic time its first token was observed
        self.pending = collections.deque()          # (scheduler_output, t_sched, features, pred, emit_ids)
        self.last_update = 0.0
        self.kappa = KAPPA
        self.failed = False

    def inflight_end(self, now):
        if not self.pending:
            return now
        return max(now, self.last_update + sum(p[3] for p in self.pending))

    def inflight_tokens(self, rid):
        return sum(1 for p in self.pending if rid in p[4])


def step_shape(sched, out):
    """(n_pf, attn_g, n_dec, c_mtok, emit_ids) of a scheduler output, after vLLM advanced num_computed_tokens."""
    n_pf, attn, n_dec, ctx, emit = 0, 0.0, 0, 0, set()
    for rid, n in out.num_scheduled_tokens.items():
        r = sched.requests.get(rid)
        if r is None:
            continue
        start = r.num_computed_tokens - n
        if start < r.num_prompt_tokens:                       # prefill (possibly finishing the prompt)
            n_pf += n
            attn += n * (start + n / 2.0)
            if r.num_computed_tokens >= r.num_prompt_tokens:
                emit.add(rid)
                if n == 1 and start > 0:
                    # a prompt finished by a 1-token chunk: its attention rows look like decode rows to the backend
                    STATS["prefill_tail1"] += 1
                    if STATS["prefill_tail1"] <= 20:
                        _log(f"prefill finished by a 1-token chunk: {rid} (prompt {r.num_prompt_tokens})")
        else:
            n_dec += 1
            ctx += start
            emit.add(rid)
    return n_pf, attn / 1e9, n_dec, ctx / 1e6, emit


def ready_remainders(sched):
    from vllm.v1.request import RequestStatus
    out = []
    probe = sched.kv_cache_manager.get_num_cached_tokens
    for req in itertools.islice(sched.waiting, WINDOW):
        if req.status != RequestStatus.WAITING or req.num_computed_tokens:
            continue
        rem = req.num_prompt_tokens - probe(req)
        if 0 < rem <= READY_MAX_TOKENS:
            out.append((req, rem))
    return out


def expected_hit(sched, req) -> int:
    """Prompt tokens a waiting request will not have to compute: its current prefix-cache hit, or the junction a
    running prefill of the same document will leave cached (S3 holds it until then)."""
    hit = 0
    try:
        hit = sched.kv_cache_manager.get_num_cached_tokens(req)
    except Exception:  # noqa: BLE001
        pass
    try:
        from hermes.scheduler import prefix_defer
        owner, junction = prefix_defer.find_inflight_owner(sched, req)
        if owner is not None:
            hit = max(hit, junction)
    except Exception:  # noqa: BLE001
        pass
    return min(hit, req.num_prompt_tokens - 1)


def edf_reorder(st: _State, sched) -> bool:
    """Order plain waiting requests (not started, not blocked) by TTFT deadline = arrival + EDF_FACTOR x predicted
    cold single-run prefill time (the SLO bound is 10x; the factor matters because arrivals differ). With a burst this is
    shortest-document-first; under sustained load an old long document still wins once its deadline is nearest
    (no starvation). Preemptive EDF minimises the maximum lateness on one machine (Horn 1974), i.e. it is the order
    that keeps max TTFT/single smallest. vLLM's cache-aware reorder runs afterwards with ties broken by position,
    so cached follow-ups still go first and cold documents keep this order. Only slots held by plain waiting
    requests are permuted (same rule as vLLM's own reorder)."""
    waiting = sched.waiting
    if len(waiting) < 2:
        return False
    head = list(itertools.islice(waiting, WINDOW))
    slots = [i for i, r in enumerate(head)
             if getattr(r.status, "name", r.status) == "WAITING" and not r.num_computed_tokens]
    if len(slots) < 2:
        return False
    b = sched.max_num_scheduled_tokens
    key = {i: head[i].arrival_time + EDF_FACTOR * st.model.prefill_time(0, head[i].num_prompt_tokens, b)
           for i in slots}
    order = sorted(slots, key=lambda i: (key[i], i))
    if order == slots:
        return False
    new = list(head)
    for slot, src in zip(slots, order):
        new[slot] = head[src]
    waiting.remove_requests(head)
    for r in reversed(new):
        waiting.prepend_request(r)
    STATS["edf_reorders"] += 1
    return True


def _need_blocks(sched, req) -> int:
    """Blocks vLLM's whole-ISL admission test (scheduler_reserve_full_isl) needs for a request with no prefix hit."""
    kvm = sched.kv_cache_manager
    n = min(req.num_tokens, sched.max_model_len)
    return kvm.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id, num_tokens=n, new_computed_blocks=kvm.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0, total_computed_tokens=0, num_local_computed_tokens=0, num_tokens_main_model=n,
        apply_admission_cap=True, prefill_end=req.num_prompt_tokens) + kvm.watermark_blocks


def _freeable_blocks(sched, rid) -> int:
    """Blocks that return to the free pool when request rid finishes (owned by it alone)."""
    total = 0
    for m in sched.kv_cache_manager.coordinator.single_type_managers:
        total += sum(1 for b in m.req_to_blocks.get(rid, ()) if b.ref_cnt <= 1 and not getattr(b, "is_null", False))
    return total


def _outstanding_blocks(sched, req) -> int:
    """Blocks a running prefilling request still needs to hold its whole prompt."""
    kvm = sched.kv_cache_manager
    n = min(req.num_tokens, sched.max_model_len)
    return kvm.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id, num_tokens=n, new_computed_blocks=kvm.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0, total_computed_tokens=req.num_computed_tokens,
        num_local_computed_tokens=req.num_computed_tokens, num_tokens_main_model=n, apply_admission_cap=True,
        prefill_end=req.num_prompt_tokens)


def _chunk_blocks(sched, req, x) -> int:
    """Blocks vLLM allocates to advance a running prefill by x tokens."""
    kvm = sched.kv_cache_manager
    n = min(req.num_computed_tokens + x, sched.max_model_len)
    return kvm.coordinator.get_num_blocks_to_allocate(
        request_id=req.request_id, num_tokens=n, new_computed_blocks=kvm.empty_kv_cache_blocks.blocks,
        num_encoder_tokens=0, total_computed_tokens=req.num_computed_tokens,
        num_local_computed_tokens=req.num_computed_tokens, num_tokens_main_model=n,
        prefill_end=req.num_prompt_tokens)


def kv_pressure(sched, decodes, prefilling) -> bool:
    """True when the prefill work in front does not fit the free KV pool and a long decode (max_tokens > SHORT_MAX)
    holds blocks alone (finishing it sooner returns them)."""
    long_owner = False
    for r in decodes:
        mt = getattr(getattr(r, "sampling_params", None), "max_tokens", None)
        if (mt is None or mt > SHORT_MAX) and _freeable_blocks(sched, r.request_id) > 0:
            long_owner = True
            break
    if not long_owner:
        return False
    need = sum(_outstanding_blocks(sched, r) for r in prefilling)
    for r in itertools.islice(sched.waiting, WINDOW):
        if expected_hit(sched, r) < r.num_prompt_tokens // 2:     # first cold document in service order
            need += _need_blocks(sched, r)
            break
    return need > sched.kv_cache_manager.block_pool.get_num_free_blocks()


def overcommit_credit(sched) -> int:
    """Blocks beyond the free pool a new admission may count on (see OVERCOMMIT)."""
    credit = 0
    for r in sched.running:
        if r.num_computed_tokens >= r.num_prompt_tokens:
            credit += _freeable_blocks(sched, r.request_id)
        else:
            credit -= _outstanding_blocks(sched, r)
        credit -= OC_RESERVE
    return credit


def pace_prefill(sched, budget, decodes, prefilling) -> int:
    """Largest token budget whose prefill chunks fit the blocks free now. Prefilling requests are served in running
    order; the first one that does not fit gets the largest chunk that does, and nothing after it is planned (vLLM
    would otherwise preempt to make room)."""
    kvm = sched.kv_cache_manager
    avail = kvm.block_pool.get_num_free_blocks() - OC_RESERVE * len(decodes)
    left = budget - len(decodes)
    total = 0
    for r in prefilling:
        if left <= 0:
            break
        x = min(left, r.num_prompt_tokens - r.num_computed_tokens)
        need = _chunk_blocks(sched, r, x)
        if need > avail:
            lo, hi = 0, x
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if _chunk_blocks(sched, r, mid) <= avail:
                    lo = mid
                else:
                    hi = mid - 1
            return len(decodes) + total + lo
        avail -= need
        total += x
        left -= x
    return budget


def install_overcommit(kvm, sched) -> None:
    """Wrap this scheduler's allocate_slots: a whole-ISL admission that fails on the free pool alone is retried with
    the overcommit credit added to the free count for that one check (the chunk allocation itself stays exact)."""
    orig = kvm.allocate_slots
    pool = kvm.block_pool

    def allocate_slots(request, *args, **kwargs):
        out = orig(request, *args, **kwargs)
        if out is not None or not kwargs.get("full_sequence_must_fit"):
            return out
        try:
            credit = overcommit_credit(sched)
        except Exception as e:  # noqa: BLE001
            if not STATS["oc_errors"]:
                _log(f"overcommit credit error (admission unchanged): {type(e).__name__}: {e}")
            STATS["oc_errors"] += 1
            return out
        if credit <= 0:
            return out
        real = pool.get_num_free_blocks
        calls = [0]

        def boosted():
            calls[0] += 1
            return real() + credit if calls[0] == 1 else real()   # 1st call = the whole-ISL check only
        pool.get_num_free_blocks = boosted
        try:
            out = orig(request, *args, **kwargs)
        finally:
            del pool.get_num_free_blocks
        if out is not None:
            STATS["oc_admits"] += 1
        return out

    kvm.allocate_slots = allocate_slots


def easy_backfill(st: _State, sched, now) -> int:
    """EASY backfilling (Lifka 1995; Mu'alem & Feitelson 2001) in front of vLLM's head-of-line admission break.

    vLLM admits waiting requests in queue order and stops at the first one whose whole prompt does not fit
    (scheduler.py: `if new_blocks is None: break`). With EDF the head is often a long cold document waiting for a
    decoding summary to free memory; everything behind it waits too. EASY gives the head a reservation R = the
    predicted time enough blocks free up (decoding requests finish, upper bound: max_tokens), and moves a later
    plain waiting request c ahead of it only if c fits now and its predicted service (prefill + max_tokens decode
    steps) ends before R, so the head's start is not delayed by c's memory. The exact fit test stays vLLM's own: a
    moved request that does not fit hits the same break, as before. Pure ordering; returns the number moved."""
    waiting = sched.waiting
    if len(waiting) < 2 or not sched.running:
        return 0
    head = list(itertools.islice(waiting, WINDOW))
    plain = [i for i, r in enumerate(head)
             if getattr(r.status, "name", r.status) == "WAITING" and not r.num_computed_tokens]
    if len(plain) < 2:
        return 0
    h = head[plain[0]]
    kvm = sched.kv_cache_manager
    free = kvm.block_pool.get_num_free_blocks()
    if expected_hit(sched, h) > 0:
        return 0                                   # a cached head is cheap; vLLM's cache-aware order handles it
    deficit = _need_blocks(sched, h) - free
    if deficit <= 0:
        return 0
    model = st.model
    decodes = [r for r in sched.running if r.num_computed_tokens >= r.num_prompt_tokens]
    c_mtok = sum(r.num_computed_tokens for r in decodes) / 1e6
    step = model.predict_decode(max(len(decodes), 1), c_mtok)
    t0 = st.inflight_end(now)
    finish = sorted(((r.max_tokens - r.num_output_tokens) * step, _freeable_blocks(sched, r.request_id))
                    for r in decodes)
    R, got = math.inf, 0
    for t, blocks in finish:
        got += blocks
        if got >= deficit:
            R = t0 + t
            break
    if R == math.inf:
        return 0                                   # no prediction of when the head fits: keep FIFO/EDF order
    budget = sched.max_num_scheduled_tokens
    moved = []
    for i in plain[1:]:
        c = head[i]
        hit = expected_hit(sched, c)
        service = model.prefill_time(hit, c.num_prompt_tokens - hit, budget) + c.max_tokens * step
        if t0 + service < R:
            moved.append(i)
            if len(moved) >= BACKFILL_MAX:
                break
    if not moved:
        return 0
    # new order of the plain slots: moved candidates first (keeping their order), then the head and the rest
    order = moved + [i for i in plain if i not in moved]
    new = list(head)
    for slot, src in zip(plain, order):
        new[slot] = head[src]
    waiting.remove_requests(head)
    for r in reversed(new):
        waiting.prepend_request(r)
    STATS["backfill_steps"] += 1
    STATS["backfilled"] += len(moved)
    if TRACE:
        _log(f"backfill head={h.request_id[:12]} deficit={deficit} R={R - now:.2f}s moved={len(moved)}")
    return len(moved)


def plan_step(st: _State, sched, now, wall_now):
    """Return (token_budget or None for 'unchanged', long_prefill_cap or 0) and reorder sched.running in place."""
    running = sched.running
    decodes = [r for r in running if r.num_computed_tokens >= r.num_prompt_tokens]
    prefilling = [r for r in running if r.num_computed_tokens < r.num_prompt_tokens]
    if prefilling:
        prefilling.sort(key=lambda r: r.num_prompt_tokens - r.num_computed_tokens)
        running[:] = decodes + prefilling
    budget0 = sched.max_num_scheduled_tokens
    model = st.model
    t_start = st.inflight_end(now)

    ready = ready_remainders(sched) if sched.waiting else []

    # TTFT pressure -> kappa (projection of queued prefill work in service order)
    st.kappa = KAPPA
    if KAPPA_MAX > KAPPA and (prefilling or sched.waiting):
        t, worst = t_start - now, 0.0
        queue = [(r, r.num_computed_tokens) for r in prefilling]
        queue += [(r, expected_hit(sched, r)) for r in itertools.islice(sched.waiting, WINDOW)]
        for r, start in queue:
            t += model.prefill_time(start, r.num_prompt_tokens - start, budget0)
            single = model.prefill_time(0, r.num_prompt_tokens, budget0)
            if single > 0:
                worst = max(worst, (wall_now - r.arrival_time + t) / single)
        p = worst / TTFT_TARGET
        st.kappa = KAPPA + (KAPPA_MAX - KAPPA) * min(max(2.0 * (p - 0.5), 0.0), 1.0)

    if KAPPA_KV > 0 and decodes and st.kappa > KAPPA_KV and (prefilling or sched.waiting):
        try:
            if kv_pressure(sched, decodes, prefilling):
                st.kappa = KAPPA_KV
                STATS["kv_pressure_steps"] += 1
        except Exception as e:  # noqa: BLE001
            if not STATS["kvp_errors"]:
                _log(f"kv pressure check error (ignored): {type(e).__name__}: {e}")
            STATS["kvp_errors"] += 1

    if SPRINT_N > 0 and decodes:
        sprint = []
        for r in decodes:
            sp = getattr(r, "sampling_params", None)
            mt = getattr(sp, "max_tokens", None)
            if mt is None or mt > SHORT_MAX:
                continue
            n = r.num_output_tokens + st.inflight_tokens(r.request_id)
            if n < 1 or n >= SPRINT_N:
                continue
            f = st.first.get(r.request_id)
            if f is not None and now - f > SPRINT_T:
                continue
            sprint.append(r)
        if sprint:
            ids = {id(r) for r in sprint}
            running[:] = sprint + [r for r in running if id(r) not in ids]
            STATS["sprint_steps"] += 1
            if TRACE:
                _log(f"plan t={now:.3f} sprint n={len(sprint)}")
            return len(sprint), 0

    # per-request mean-TPOT allowance
    allow = math.inf
    tau_min = math.inf
    c_mtok = sum(r.num_computed_tokens for r in decodes) / 1e6
    for r in decodes:
        # tokens that will exist when this step starts (observed + produced by steps still in flight)
        n = r.num_output_tokens + st.inflight_tokens(r.request_id)
        if n < 1:
            continue
        # first token not observed yet (async scheduling: it is produced by an in-flight step) -> it arrives at
        # t_start at the latest; using t_start is exact for that worst case.
        f = st.first.get(r.request_id)
        if f is None:
            if r.num_output_tokens > 0:
                # an observed token without a recorded first-token time (k8-official 2026-12-08: short answers got
                # 0.4-0.9 s steps, the allowance growing as tau*(n-1) with no elapsed time charged): record it now
                f = st.first[r.request_id] = now
                STATS["first_fallback"] += 1
            else:
                f = t_start
        tau = st.kappa * min(model.predict_decode(1, r.num_computed_tokens / 1e6), DEC_CAP_S)
        # The client divides by (text tokens - 1) and the final EOS step carries no text, so the token this step
        # produces may be EOS: worst case is n-1 counted intervals spanning n steps (n >= 2); for n == 1 the
        # client's TPOT exists only if this token is text (1 interval).
        a_i = tau * max(n - 1, 1) - (t_start - f)
        tau_min = min(tau_min, tau)
        if TRACE and a_i < allow:
            st.trace_bind = (r.request_id[:12], n, round(t_start - f, 3), round(tau, 3))
        allow = min(allow, a_i)
    if UNIFORM and tau_min < math.inf:
        allow = min(allow, tau_min)
    if T_MAX_S > 0:
        allow = min(allow, T_MAX_S)
    if allow == math.inf:
        return None, 0
    allow = allow * SAFETY - MARGIN_S
    starts = [r.num_computed_tokens for r in prefilling] + [r.num_prompt_tokens - rem for r, rem in ready]
    if not starts and sched.waiting:
        starts = [0]
    start = max(starts) if starts else 0
    cap = budget0 - len(decodes)
    p_allow = model.max_prefill(allow, len(decodes), c_mtok, start, cap) if cap > 0 else 0
    if p_allow < MIN_PREFILL:
        p_allow = 0
    STATS["steps_controlled"] += 1
    if p_allow == 0:
        STATS["decode_only_steps"] += 1
    elif p_allow < cap:
        STATS["prefill_limited_steps"] += 1
    budget = len(decodes) + p_allow
    if TRACE:
        _log(f"plan t={now:.3f} inflight_end={t_start:.3f} allow={allow:.3f} kappa={st.kappa:.2f} n_dec={len(decodes)} "
             f"start={start} p_allow={p_allow} bind={getattr(st, 'trace_bind', None)}")
        st.trace_bind = None
    if budget <= 0:
        return None, 0
    long_cap = 0
    if ready and prefilling and p_allow > 0:
        reserve = sum(rem + 1 for _, rem in ready)
        long_cap = max(p_allow - reserve, MIN_PREFILL)
    return min(budget, budget0), long_cap


def install() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler, "_hermes_slo", False):
        return
    orig_schedule = Scheduler.schedule
    orig_update = Scheduler.update_from_output

    def state(self) -> _State:
        st = getattr(self, "_hermes_slo_state", None)
        if st is None:
            st = self._hermes_slo_state = _State()
        return st

    def schedule(self, *args, **kwargs):
        st = state(self)
        now = time.monotonic()
        budget, long_cap = None, 0
        if EDF and not st.failed:
            try:
                edf_reorder(st, self)
            except Exception as e:  # noqa: BLE001
                _log(f"edf reorder error (ignored): {type(e).__name__}: {e}")
        if BACKFILL and not st.failed:
            try:
                easy_backfill(st, self, now)
            except Exception as e:  # noqa: BLE001
                if not STATS["backfill_errors"]:
                    _log(f"backfill error (ignored): {type(e).__name__}: {e}")
                STATS["backfill_errors"] += 1
        if not st.failed and self.scheduler_config.enable_chunked_prefill and self.running:
            try:
                budget, long_cap = plan_step(st, self, now, time.time())
            except Exception as e:  # never let the controller take the engine down
                st.failed = True
                _log(f"controller error, falling back to stock scheduling: {type(e).__name__}: {e}")
                budget, long_cap = None, 0
        if OVERCOMMIT and not st.failed:
            try:
                if not getattr(self, "_hermes_oc", False):
                    install_overcommit(self.kv_cache_manager, self)
                    self._hermes_oc = True
                decodes = [r for r in self.running if r.num_computed_tokens >= r.num_prompt_tokens]
                if decodes and budget != len(decodes):
                    prefilling = [r for r in self.running if r.num_computed_tokens < r.num_prompt_tokens]
                    b = budget if budget is not None else self.max_num_scheduled_tokens
                    paced = pace_prefill(self, b, decodes, prefilling)
                    if paced < b:
                        budget = paced
                        long_cap = 0
                        STATS["oc_paced"] += 1
            except Exception as e:  # noqa: BLE001
                if not STATS["oc_errors"]:
                    _log(f"overcommit pacing error (ignored): {type(e).__name__}: {e}")
                STATS["oc_errors"] += 1
        cfg = self.scheduler_config
        old_budget, old_cap = self.max_num_scheduled_tokens, cfg.long_prefill_token_threshold
        try:
            if budget is not None:
                self.max_num_scheduled_tokens = budget
            if long_cap and not (0 < old_cap <= long_cap):
                cfg.long_prefill_token_threshold = long_cap
            out = orig_schedule(self, *args, **kwargs)
        finally:
            self.max_num_scheduled_tokens = old_budget
            cfg.long_prefill_token_threshold = old_cap
        if not st.failed:
            try:
                n_pf, attn_g, n_dec, c_mtok, emit = step_shape(self, out)
                pred = st.model.predict(n_pf, attn_g, n_dec, c_mtok) if (n_pf or n_dec) else 0.0
                st.pending.append((out, now, (n_pf, attn_g, n_dec, c_mtok), pred, emit))
            except Exception as e:
                st.failed = True
                _log(f"shape error, controller disabled: {type(e).__name__}: {e}")
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        res = orig_update(self, scheduler_output, model_runner_output)
        st = getattr(self, "_hermes_slo_state", None)
        if st is None or st.failed:
            return res
        try:
            now = time.monotonic()
            entry = None
            for i, p in enumerate(st.pending):
                if p[0] is scheduler_output:
                    entry = p
                    del st.pending[i]
                    break
            if entry is not None:
                _, t_sched, shape, pred, emit = entry
                if shape[0] or shape[2]:
                    dt = now - max(t_sched, st.last_update)
                    if TRACE:
                        _log(f"step done t={now:.3f} n_pf={shape[0]} attn={shape[1]:.3f} n_dec={shape[2]} "
                             f"pred={pred:.3f} actual={dt:.3f}")
                    st.model.observe(*shape, dt)
                for rid in emit:
                    if rid not in st.first:
                        r = self.requests.get(rid)
                        if r is not None and r.num_output_tokens > 0:
                            st.first[rid] = now
            st.last_update = now
            if len(st.first) > 4 * max(len(self.requests), 16):
                st.first = {k: v for k, v in st.first.items() if k in self.requests}
            STATS["updates"] += 1
            if STATS["updates"] % LOG_EVERY == 0:
                _log(f"kappa={st.kappa:.2f} stats={dict(STATS)} model={st.model.summary()}")
        except Exception as e:
            st.failed = True
            _log(f"update error, controller disabled: {type(e).__name__}: {e}")
        return res

    Scheduler.schedule = schedule
    Scheduler.update_from_output = update_from_output
    Scheduler._hermes_slo = True
    _log(f"installed (kappa={KAPPA}, kappa_max={KAPPA_MAX}, ttft_target={TTFT_TARGET}, safety={SAFETY}, "
         f"min_prefill={MIN_PREFILL}, ready_max_tokens={READY_MAX_TOKENS}, t_max={T_MAX_S}, backfill={BACKFILL}, "
         f"uniform={UNIFORM}, sprint={SPRINT_N}/{SPRINT_T}s/short<={SHORT_MAX}, overcommit={OVERCOMMIT})")

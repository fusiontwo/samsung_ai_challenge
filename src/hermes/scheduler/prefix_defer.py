"""In-flight prefix deferral (HERMES scheduler feature S3, flag HERMES_PREFIX_DEFER=1).

Problem (measured on the official workload shape): requests that share a 70K-210K token book prefix arrive
~10 s apart, while the first request's prefill of that prefix takes tens of seconds. On a hybrid model a
prefix hit needs a GDN-state checkpoint, and vLLM keeps a checkpoint only where a prefill *finished* (or at a
known junction). A request arriving mid-prefill therefore sees no usable hit and prefills the same prefix
again, concurrently: duplicate compute, slower for both, and twice the KV blocks.

Policy: a fresh waiting request B is held back while some running request R is still prefilling a prefix that
B shares (block-hash comparison), and R has not yet computed past the shared part. At the same time R is told
the junction (R.shared_prefix_boundary), so R stops a chunk exactly at the block-floored junction and the GDN
state there is cached. When R passes the junction, B is admitted and hits KV + state at the junction.

Safety: holding never drops or rejects B; B is only skipped for scheduling steps. A hold ends when R passes the
junction, R leaves the running set (finished/preempted/aborted), or B has been held longer than
HERMES_PREFIX_DEFER_MAX_S (aging bound against starvation). Pure scheduling: outputs are unchanged.
"""
from __future__ import annotations

import os
import time

MIN_SHARED_BLOCKS = int(os.environ.get("HERMES_PREFIX_DEFER_MIN_BLOCKS", "2"))
MAX_HOLD_S = float(os.environ.get("HERMES_PREFIX_DEFER_MAX_S", "600"))

# Junction pin (I-16, flag HERMES_PREFIX_PIN=1). A100 2026-12-09 (w03-v122-dec2): four siblings of book 134 were
# released at 41 s (the leader passed the junction) but only scheduled at 128 s, although the leader kept decoding
# with the book's KV on the GPU until 79 s. Under ~97% KV usage the junction's GDN-state pages (ref 0 once the
# leader moves on) are evicted first; without a state at the junction the hybrid hit collapses (vLLM
# `get_computed_blocks_for_connector`: diverged per-group hits -> host-tier fetch / full re-prefill) and the
# fetch waits for free pages. Pin: when a held request is released, take one reference on every page of its GPU
# hit (all groups) and drop it once the request is scheduled, leaves, or after PIN_MAX_S. Scheduling only: pages
# are never written, outputs unchanged; extra pressure bounded by PIN_MAX_FRAC of the pool (only pages that were
# evictable count).
PIN = os.environ.get("HERMES_PREFIX_PIN", "0") == "1"
PIN_MAX_S = float(os.environ.get("HERMES_PREFIX_PIN_MAX_S", "30"))
PIN_MAX_FRAC = float(os.environ.get("HERMES_PREFIX_PIN_MAX_FRAC", "0.15"))
_PINS: dict = {}   # request_id -> [request, blocks, extra_pages, hit_tokens, t0]
_HELD: dict = {}   # request_id -> (request, owner R, junction): pinned right after R passes the junction
_DIAG = {"t": 0.0}

def _log(msg):
    import sys
    print(f"[hermes] (pid {os.getpid()}) prefix_defer: {msg}", file=sys.stderr, flush=True)


STATS = {"holds": 0, "held_steps": 0, "released_passed": 0, "released_timeout": 0, "junctions_set": 0,
         "pins": 0, "pin_pages": 0, "pin_skipped_cap": 0, "unpin_scheduled": 0, "unpin_timeout": 0, "unpin_gone": 0,
         "sched_hit_short": 0}


def shared_hash_blocks(a, b) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def find_inflight_owner(sched, req):
    """Return (R, junction_tokens) for the running request whose unfinished prefill covers the longest prefix
    shared with `req`, or (None, 0)."""
    hbs = getattr(sched, "hash_block_size", None) or sched.cache_config.block_size
    blk = sched.cache_config.block_size
    best, best_j = None, 0
    for r in sched.running:
        if r.num_computed_tokens >= r.num_prompt_tokens:  # R is decoding: its prefix is already cached
            continue
        shared = shared_hash_blocks(req.block_hashes, r.block_hashes) * hbs
        junction = shared // blk * blk  # a GDN state can only be cached at a block boundary
        if junction < MIN_SHARED_BLOCKS * blk or junction > r.num_prompt_tokens:
            continue
        if r.num_computed_tokens < junction and junction > best_j:
            best, best_j = r, junction
    return best, best_j


def _flat_blocks(kvb):
    blocks = getattr(kvb, "blocks", kvb)
    out = []
    for g in blocks:
        out.extend(b for b in g if not getattr(b, "is_null", False))
    return out


def pin_hit(sched, req) -> None:
    """Take one reference on every page of req's current GPU prefix hit (see PIN above)."""
    if req.request_id in _PINS:
        return
    kvm = sched.kv_cache_manager
    try:
        kvb, hit = kvm.get_computed_blocks(req)[:2]
    except Exception as e:  # noqa: BLE001
        _log(f"pin lookup failed for {req.request_id[:12]}: {type(e).__name__}: {e}")
        return
    blocks = _flat_blocks(kvb)
    if not blocks or hit <= 0:
        return
    pool = kvm.block_pool
    extra = sum(1 for b in blocks if b.ref_cnt == 0)
    in_use = sum(v[2] for v in _PINS.values())
    if in_use + extra > PIN_MAX_FRAC * pool.num_gpu_blocks:
        STATS["pin_skipped_cap"] += 1
        return
    pool.touch(blocks)
    _PINS[req.request_id] = [req, blocks, extra, hit, time.monotonic()]
    STATS["pins"] += 1
    STATS["pin_pages"] += extra


def pin_released(sched) -> None:
    """After every schedule(): a held request whose owner passed the junction (or left the running set) is pinned
    now, not when the waiting loop next reaches it (token budget exhausted -> may be steps later)."""
    if not _HELD:
        return
    running = set(id(r) for r in sched.running)
    for rid in list(_HELD):
        req, owner, junction = _HELD[rid]
        if sched.requests.get(rid) is not req or req.num_computed_tokens > 0:
            del _HELD[rid]
            continue
        if owner.num_computed_tokens >= junction or id(owner) not in running:
            del _HELD[rid]
            pin_hit(sched, req)


def unpin_due(sched) -> None:
    """After every schedule(): drop pins of requests that were scheduled, left the scheduler or timed out."""
    pin_released(sched)
    if not _PINS:
        return
    now = time.monotonic()
    pool = sched.kv_cache_manager.block_pool
    for rid in list(_PINS):
        req, blocks, extra, hit, t0 = _PINS[rid]
        gone = sched.requests.get(rid) is not req
        scheduled = req.num_computed_tokens > 0 or getattr(getattr(req, "status", None), "name", "") == "RUNNING"
        if not (gone or scheduled or now - t0 > PIN_MAX_S):
            continue
        del _PINS[rid]
        pool.free_blocks(reversed(blocks))
        if scheduled:
            STATS["unpin_scheduled"] += 1
            short = req.num_computed_tokens + sched.cache_config.block_size <= hit
            STATS["sched_hit_short"] += int(short)
            _log(f"pin released {rid[:12]}: scheduled after {now - t0:.1f}s with {req.num_computed_tokens} computed "
                 f"(pinned hit {hit}, pages {len(blocks)}, extra {extra})" + (" SHORT" if short else ""))
        elif gone:
            STATS["unpin_gone"] += 1
        else:
            STATS["unpin_timeout"] += 1
            _log(f"pin timeout {rid[:12]} after {now - t0:.0f}s (hit {hit}) stats={STATS}")
    if _PINS and now - _DIAG["t"] > 5.0:
        # who is in front of the pinned requests (vLLM stops admitting at the first waiting request whose
        # allocation fails), and how many pages are free
        _DIAG["t"] = now
        try:
            head = []
            for r in list(sched.waiting)[:4]:
                head.append(f"{r.request_id[:12]}:{r.num_prompt_tokens}/{r.num_computed_tokens}"
                            f"{'P' if r.request_id in _PINS else ''}")
            ages = ", ".join(f"{rid[:12]} {now - v[4]:.0f}s hit {v[3]}" for rid, v in list(_PINS.items())[:6])
            _log(f"pins waiting: {ages}; free pages {pool.get_num_free_blocks()}/{pool.num_gpu_blocks}; "
                 f"running {len(sched.running)}; waiting head {' '.join(head)}")
        except Exception as e:  # noqa: BLE001
            _log(f"pin diag failed: {type(e).__name__}: {e}")


def install() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler, "_hermes_prefix_defer", False):
        return
    orig = Scheduler._handle_blocked_waiting_request

    def _handle_blocked_waiting_request(self, request):
        ok = orig(self, request)
        if not ok or request.num_computed_tokens > 0 or request.num_preemptions \
                or getattr(request, "_hermes_hold_expired", False):
            return ok
        r, junction = find_inflight_owner(self, request)
        held_since = getattr(request, "_hermes_hold_t0", None)
        if r is None:
            if held_since is not None:
                STATS["released_passed"] += 1
                request._hermes_hold_t0 = None
                if PIN:
                    _HELD.pop(request.request_id, None)
                    pin_hit(self, request)
            return True
        now = time.monotonic()
        if held_since is None:
            request._hermes_hold_t0 = held_since = now
            STATS["holds"] += 1
        if now - held_since > MAX_HOLD_S:
            STATS["released_timeout"] += 1
            _log(f"hold timeout {request.request_id[:12]} after {now - held_since:.0f}s")
            request._hermes_hold_t0 = None
            request._hermes_hold_expired = True  # aging: never hold this request again
            return True
        # R checkpoints the GDN state at the junction. Never displace a junction R has not reached yet.
        if (r.shared_prefix_boundary <= r.num_computed_tokens or r.shared_prefix_boundary == 0) \
                and r.shared_prefix_boundary != junction and junction <= r.num_prompt_tokens:
            r.shared_prefix_boundary = junction
            STATS["junctions_set"] += 1
            _log(f"hold {request.request_id[:12]} behind {r.request_id[:12]}: junction {junction} "
                 f"(R computed {r.num_computed_tokens}/{r.num_prompt_tokens}) stats={STATS}")
        STATS["held_steps"] += 1
        if PIN:
            _HELD[request.request_id] = (request, r, junction)
        return False

    Scheduler._handle_blocked_waiting_request = _handle_blocked_waiting_request
    if PIN:
        orig_schedule = Scheduler.schedule

        def schedule(self, *a, **k):
            out = orig_schedule(self, *a, **k)
            try:
                unpin_due(self)
            except Exception as e:  # noqa: BLE001
                _log(f"unpin failed: {type(e).__name__}: {e}")
            return out

        Scheduler.schedule = schedule
        _log(f"junction pin on (max {PIN_MAX_S:.0f}s, max {PIN_MAX_FRAC:.0%} of the pool)")
    Scheduler._hermes_prefix_defer = True

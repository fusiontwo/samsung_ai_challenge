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

def _log(msg):
    import sys
    print(f"[hermes] (pid {os.getpid()}) prefix_defer: {msg}", file=sys.stderr, flush=True)


STATS = {"holds": 0, "held_steps": 0, "released_passed": 0, "released_timeout": 0, "junctions_set": 0}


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
        return False

    Scheduler._handle_blocked_waiting_request = _handle_blocked_waiting_request
    Scheduler._hermes_prefix_defer = True

"""Ready-request budget reservation (HERMES scheduler feature S5, flag HERMES_READY_RESERVE=1).

Problem (measured, EXP-002/003): a cold 70K-210K-token prefill that is already *running* takes the whole per-step
token budget (vLLM schedules running requests first), so a waiting request whose prefix is already cached and
that needs only a few hundred tokens of compute waits for the entire cold prefill: TTFT 7-38 s instead of ~0.7 s
in the single run. That threatens the TTFT SLO (10x single run) and delays completions. A static prefill cap
(`long_prefill_token_threshold`) fixes the wait but lets cold prefills run side by side and duplicate shared
prefixes (EXP-003: 3.4x prefill work).

Policy, per scheduling step:
  1. Find "ready" waiting requests: fresh, plain WAITING, and whose uncached remainder (prompt minus the
     prefix-cache hit, probed with vLLM's side-effect-free `get_num_cached_tokens`) is <= HERMES_READY_MAX_TOKENS.
  2. If some running request still has a long prefill ahead (> budget), reserve
     R = min(sum of ready remainders (+1 each), HERMES_READY_MAX_FRAC * budget) and cap long prefills at
     budget - R for this step only (never below HERMES_READY_MIN_CHUNK).
  3. vLLM's cache-aware admission window (config `cache_aware_admission_window`) moves cached requests ahead of
     cold ones in the waiting queue, so the reserved budget goes to them; S3 (prefix_defer) keeps a second cold
     request of the same document from re-prefilling it.

Pure scheduling: prompt, max_tokens, sampling and outputs are untouched. The cap only applies on steps where a
ready request exists, so with no short work waiting the behaviour is exactly stock vLLM.
"""
from __future__ import annotations

import itertools
import os
import sys

MAX_TOKENS = int(os.environ.get("HERMES_READY_MAX_TOKENS", "4096"))
MAX_FRAC = float(os.environ.get("HERMES_READY_MAX_FRAC", "0.5"))
MIN_CHUNK = int(os.environ.get("HERMES_READY_MIN_CHUNK", "1024"))
WINDOW = int(os.environ.get("HERMES_READY_WINDOW", "64"))

STATS = {"steps_reserved": 0, "tokens_reserved": 0, "ready_seen": 0}


def _log(msg):
    print(f"[hermes] (pid {os.getpid()}) ready_reserve: {msg}", file=sys.stderr, flush=True)


def ready_remainders(sched) -> list[int]:
    """Uncached remainders of fresh waiting requests that are cheap to start (prefix cached)."""
    from vllm.v1.request import RequestStatus

    out = []
    probe = sched.kv_cache_manager.get_num_cached_tokens
    for req in itertools.islice(sched.waiting, WINDOW):
        if req.status != RequestStatus.WAITING or req.num_computed_tokens:
            continue
        rem = req.num_prompt_tokens - probe(req)
        if 0 < rem <= MAX_TOKENS:
            out.append(rem)
    return out


def plan_cap(budget: int, running_prefill_left: list[int], ready: list[int]) -> int:
    """Per-step cap for long prefills, or 0 for 'no change'. Pure function (unit-tested)."""
    if not ready or not any(left > budget for left in running_prefill_left):
        return 0
    reserve = min(sum(ready) + len(ready), int(budget * MAX_FRAC))
    return max(budget - reserve, MIN_CHUNK)


def install() -> None:
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler, "_hermes_ready_reserve", False):
        return
    orig = Scheduler.schedule

    def schedule(self, *args, **kwargs):
        cfg = self.scheduler_config
        if not cfg.enable_chunked_prefill or not self.waiting or not self.running:
            return orig(self, *args, **kwargs)
        budget = self.max_num_scheduled_tokens
        left = [r.num_prompt_tokens - r.num_computed_tokens for r in self.running
                if r.num_computed_tokens < r.num_prompt_tokens]
        ready = ready_remainders(self) if left else []
        STATS["ready_seen"] += len(ready)
        cap = plan_cap(budget, left, ready)
        old = cfg.long_prefill_token_threshold
        if cap == 0 or (0 < old <= cap):
            return orig(self, *args, **kwargs)
        STATS["steps_reserved"] += 1
        STATS["tokens_reserved"] += budget - cap
        if STATS["steps_reserved"] in (1, 10, 100) or STATS["steps_reserved"] % 1000 == 0:
            _log(f"cap long prefills at {cap}/{budget} (stats={STATS})")
        cfg.long_prefill_token_threshold = cap
        try:
            return orig(self, *args, **kwargs)
        finally:
            cfg.long_prefill_token_threshold = old

    Scheduler.schedule = schedule
    Scheduler._hermes_ready_reserve = True
    _log(f"installed (max_tokens={MAX_TOKENS}, max_frac={MAX_FRAC}, min_chunk={MIN_CHUNK}, window={WINDOW})")

"""CPU-side observation of the engine-core main thread (diagnostic; flag HERMES_SCHED_PROF, never in a release
config).

vLLM v0.34 with async scheduling and the single-process executor runs, on ONE thread per engine step
(`EngineCore.step_with_batch_queue`, `UniProcExecutor.collective_rpc`):

    schedule(k+1) -> execute_model(k+1) -> sample_tokens(k+1) -> wait for the output of step k -> update_from_output(k)

execute_model / sample_tokens are synchronous Python (input preparation, host syncs, the eager launch of every kernel
of the forward); only the kernels themselves run behind on the GPU. So the step trace's `dt` of step k (time between
two update_from_output calls) = launch of step k+1 + whatever is left of step k. Consequences:

  * a decode-only step (15.7 ms on the A100) in front of a full prefill chunk is LOGGED as 0.08-0.16 s: the eager
    launch of the chunk forward. That time is GPU time of the chunk step, not idle time: at equal context a
    (decode-only + chunk) pair costs -7 +- 10 ms / +3 +- 14 ms more than a chunk after a chunk (A100 80GB PCIe,
    2026-12-10, w03-x5-1 / w03-exact-r2, 102 chunk steps each; docs/research/bubble_1210/README.md section 11.2).
    The 2026-12-10 hypothesis "schedule() in front of a banked chunk idles the GPU" is REFUTED: schedule() is
    <= 7 ms there (dev RTX 5080, EXP-066, cProfile on).
  * the token of step k reaches the client only after the launch of step k+1.

This hook measures the three parts so that the trace can be attributed correctly:

  HERMES_SCHED_PROF=1   timers around schedule(), execute_model() + sample_tokens() and the wait for the step output
                        (a few time.perf_counter calls per step: usable on a measured run). With HERMES_STEP_TRACE=2
                        every `[hermes] step` line gets three more fields: sched, launch, wait (seconds of the main
                        thread inside this step's dt; wait ~ 0 means the step had already finished when the thread
                        asked for it, i.e. its end was NOT observed). Also one `[hermes] sched {json}` line per
                        schedule() call of at least HERMES_SCHED_PROF_MS (default 5 ms).
  HERMES_SCHED_PROF=2   also cProfile every schedule() call and, for the slow ones, log the functions with the largest
                        own and cumulative time (`[hermes] schedprof {json}`), plus an aggregate every 20 slow calls.
                        cProfile inflates Python-heavy calls: mode 2 is an observation, never a gate number.
"""
from __future__ import annotations

import json
import os
import time

MODE = int(os.environ.get("HERMES_SCHED_PROF", "0") or 0)
SLOW_MS = float(os.environ.get("HERMES_SCHED_PROF_MS", "5"))
TOP = int(os.environ.get("HERMES_SCHED_PROF_TOP", "14"))
MAX_DETAIL = int(os.environ.get("HERMES_SCHED_PROF_MAX", "200"))     # slow calls reported in detail (mode 2)


def shape(out) -> dict:
    """Prefill tokens / decode rows / new requests of a SchedulerOutput (a request scheduled > 1 token is prefill)."""
    toks = getattr(out, "num_scheduled_tokens", None) or {}
    pf = sum(n for n in toks.values() if n > 1)
    return {"pf": pf, "dec": sum(1 for n in toks.values() if n == 1),
            "new": len(getattr(out, "scheduled_new_reqs", ()) or ())}


def top_functions(stats, top=TOP) -> dict:
    """{'own': [[name, ms, calls]], 'cum': [[name, ms, calls]]} from a pstats.Stats-like `.stats` mapping
    {(file, line, func): (cc, nc, tt, ct, callers)}."""
    rows = []
    for (fn, line, func), (_cc, nc, tt, ct, _callers) in stats.items():
        name = "%s:%d(%s)" % (os.path.basename(fn), line, func)
        rows.append((name, tt, ct, nc))
    own = sorted(rows, key=lambda r: -r[1])[:top]
    cum = sorted(rows, key=lambda r: -r[2])[:top]
    return {"own": [[n, round(tt * 1e3, 2), nc] for n, tt, _, nc in own],
            "cum": [[n, round(ct * 1e3, 2), nc] for n, _, ct, nc in cum]}


ACC = {"on": False, "sched": 0.0, "launch": 0.0, "wait": 0.0}


def take():
    """(sched_s, launch_s, wait_s) of the engine main thread since the previous call, or None when the timers are not
    installed. Called once per step by the step trace (vllm_plugin `_patch_step_trace`)."""
    if not ACC["on"]:
        return None
    v = (ACC["sched"], ACC["launch"], ACC["wait"])
    ACC["sched"] = ACC["launch"] = ACC["wait"] = 0.0
    return v


def wrap_timer(cls, name: str, key: str) -> bool:
    """Replace cls.<name> by a wrapper that adds its wall time to ACC[key]. False if the method does not exist or is
    already wrapped (idempotent)."""
    orig = cls.__dict__.get(name)
    if orig is None or getattr(orig, "_hermes_timer", False):
        return False

    def timed(self, *a, **k):
        t0 = time.perf_counter()
        try:
            return orig(self, *a, **k)
        finally:
            ACC[key] += time.perf_counter() - t0
    timed._hermes_timer = True
    timed.__name__ = name
    timed.__doc__ = getattr(orig, "__doc__", None)
    setattr(cls, name, timed)
    return True


def install_timers(log=print) -> None:
    """Main-thread timers on the executor launch calls and on the wait for a step output (mode >= 1)."""
    done = []
    try:
        from vllm.v1.executor.uniproc_executor import UniProcExecutor
        for m in ("execute_model", "sample_tokens"):
            if wrap_timer(UniProcExecutor, m, "launch"):
                done.append(m)
    except Exception as e:  # noqa: BLE001
        log("schedprof: launch timers not installed (%s: %s)" % (type(e).__name__, e))
    try:
        from vllm.v1.engine import core
        # EngineCoreProc overrides the method (it polls the input queue while it waits) and does not call the base
        n = sum(wrap_timer(c, "_wait_for_output", "wait")
                for c in (core.EngineCore, getattr(core, "EngineCoreProc", None)) if c is not None)
        if n:
            done.append("_wait_for_output")
    except Exception as e:  # noqa: BLE001
        log("schedprof: wait timer not installed (%s: %s)" % (type(e).__name__, e))
    # the three fields are only meaningful together (dt = sched + launch + wait + output processing)
    ACC["on"] = len(done) == 3
    log("schedprof: main-thread timers %s (%s)" % ("on" if ACC["on"] else "OFF: step lines keep 15 fields",
                                                    ", ".join(done) or "none"))


def install(log=print) -> None:
    if MODE <= 0:
        return
    from vllm.v1.core.sched.scheduler import Scheduler

    if getattr(Scheduler, "_hermes_sched_prof", False):
        return
    orig = Scheduler.schedule
    st = {"n": 0, "slow": 0, "slow_ms": 0.0, "all_ms": 0.0, "agg": None, "detail": 0}

    def schedule(self, *a, **k):
        prof = None
        if MODE >= 2 and st["detail"] < MAX_DETAIL:
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
        t0 = time.perf_counter()
        try:
            out = orig(self, *a, **k)
        finally:
            ms = (time.perf_counter() - t0) * 1e3
            if prof is not None:
                prof.disable()
        st["n"] += 1
        st["all_ms"] += ms
        ACC["sched"] += ms * 1e-3
        if ms < SLOW_MS:
            return out
        try:
            st["slow"] += 1
            st["slow_ms"] += ms
            rec = {"t": round(time.monotonic(), 4), "ms": round(ms, 2), **shape(out), "run": len(self.running),
                   "wait": len(self.waiting), "calls": st["n"], "slow": st["slow"], "slow_ms": round(st["slow_ms"], 1),
                   "all_ms": round(st["all_ms"], 1)}
            log("sched " + json.dumps(rec))
            if prof is not None:
                import pstats
                ps = pstats.Stats(prof)
                st["detail"] += 1
                log("schedprof " + json.dumps({"ms": rec["ms"], "pf": rec["pf"], "dec": rec["dec"],
                                               **top_functions(ps.stats)}))
                if st["agg"] is None:
                    st["agg"] = ps
                else:
                    st["agg"].add(ps)
                if st["detail"] % 20 == 0 or st["detail"] == MAX_DETAIL:
                    log("schedprof-agg " + json.dumps({"slow_calls": st["detail"], **top_functions(st["agg"].stats)}))
        except Exception as e:  # noqa: BLE001
            log("schedprof error (ignored): %s: %s" % (type(e).__name__, e))
        return out

    Scheduler.schedule = schedule
    Scheduler._hermes_sched_prof = True
    install_timers(log)
    log("schedprof: installed (mode %d, slow >= %.1f ms%s): OBSERVATION, not a gate number in mode 2"
        % (MODE, SLOW_MS, ", cProfile" if MODE >= 2 else ""))

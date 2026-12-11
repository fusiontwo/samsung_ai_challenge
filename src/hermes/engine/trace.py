"""Observation tools of the plugin (compliance row 21; read-only, never on in a release config): memory timeline
(HERMES_MEM_TRACE_S), per-step and per-request lines (HERMES_STEP_TRACE=1|2), short-answer stream timing in the
API process (HERMES_STREAM_TRACE)."""
from __future__ import annotations

import os

from hermes.engine.plugin_log import _log


def _patch_mem_trace(every_s: float) -> None:
    """Memory timeline (directive 7.1/13): every `every_s` seconds the engine core (scheduler and worker share the
    process with one GPU) logs one JSON line `[hermes] memtrace {...}`: torch live bytes now and the PEAK live bytes
    since the previous line (torch.cuda.max_memory_allocated, reset each line, so short transients are not missed by
    a 1 Hz NVML poll), torch reserved now / peak, device used (cudaMemGetInfo, includes non-torch and the KV cache's
    own VMM mapping), KV blocks used / total, running and waiting requests. Read-only; ~20 us per line."""
    try:
        import json
        import sys
        import time
        import torch
        from vllm.v1.core.sched.scheduler import Scheduler
        orig = Scheduler.update_from_output
        if getattr(orig, "_hermes_mem", False):
            return
        st = {"t": 0.0}
        G = float(1 << 30)

        def update_from_output(self, scheduler_output, model_runner_output):
            res = orig(self, scheduler_output, model_runner_output)
            now = time.monotonic()
            if now - st["t"] >= every_s:
                st["t"] = now
                try:
                    free, total = torch.cuda.mem_get_info()
                    bp = self.kv_cache_manager.block_pool
                    nb = bp.num_gpu_blocks
                    rec = {"t": round(time.time(), 3),
                           "live": round(torch.cuda.memory_allocated() / G, 3),
                           "live_peak": round(torch.cuda.max_memory_allocated() / G, 3),
                           "reserved": round(torch.cuda.memory_reserved() / G, 3),
                           "reserved_peak": round(torch.cuda.max_memory_reserved() / G, 3),
                           "device_used": round((total - free) / G, 3),
                           "kv_used_blocks": nb - bp.get_num_free_blocks(), "kv_blocks": nb,
                           "running": len(self.running), "waiting": len(self.waiting)}
                    torch.cuda.reset_peak_memory_stats()
                    print("[hermes] memtrace " + json.dumps(rec), file=sys.stderr, flush=True)
                except Exception as e:  # noqa: BLE001
                    _log("plugin: memtrace error (%s)", e)
            return res
        update_from_output._hermes_mem = True
        Scheduler.update_from_output = update_from_output
        _log("plugin: memory trace every %.2f s", every_s)
    except Exception as e:  # noqa: BLE001
        _log("plugin: memory trace not installed (%s: %s)", type(e).__name__, e)


def _patch_stream_trace() -> None:
    """Read-only timing of short streamed answers in the API process (TPOT study): for requests with max_tokens <= 128,
    one line at finish with, for every engine output batch, [engine timestamp, arrival in the API process, end of
    processing, tokens, detokenizer ms] and, for every hand-off to the stream generator, [time, tokens]. All times are
    CLOCK_MONOTONIC milliseconds (the engine process and a client on the same host use the same clock:
    benchmarks/official/stream_probe.py). The first detokenizer step primes the DecodeStream with the whole prompt on
    the event loop. Nothing is delayed, merged or reordered by the trace.
    `[hermes] stream rid=.. prompt=.. batches=[[..], ..] handoffs=[[..], ..]`"""
    import json
    import time
    try:
        from vllm.v1.engine import detokenizer as dtk
        from vllm.v1.engine import output_processor as op
        D = dtk.FastIncrementalDetokenizer
        orig_dn = D.decode_next

        def decode_next(self, next_token_id):
            t = time.monotonic()
            r = orig_dn(self, next_token_id)
            self._hermes_dt = getattr(self, "_hermes_dt", 0.0) + (time.monotonic() - t)
            return r
        D.decode_next = decode_next
        P = op.OutputProcessor
        orig_po = P.process_outputs
        log: dict = {}

        def ms(t):
            return round(1000 * t, 2)

        def process_outputs(self, engine_core_outputs, engine_core_timestamp=None, *a, **kw):
            now = time.monotonic()
            pre = []
            for eco in engine_core_outputs:
                st = self.request_states.get(eco.request_id)
                mt = getattr(st, "max_tokens_param", None) if st is not None else None
                if mt is not None and mt <= 128 and eco.new_token_ids:
                    det = getattr(st, "detokenizer", None)
                    pre.append((eco, st, det, getattr(det, "_hermes_dt", 0.0)))
                    if st.queue is not None:
                        st.queue._hermes_rec = log.setdefault(
                            eco.request_id, {"b": [], "h": [], "prompt": len(st.prompt_token_ids or [])})
            res = orig_po(self, engine_core_outputs, engine_core_timestamp, *a, **kw)
            end = time.monotonic()
            for eco, st, det, d0 in pre:
                rec = log.get(eco.request_id)
                if rec is not None:
                    rec["b"].append([ms(engine_core_timestamp or 0.0), ms(now), ms(end), len(eco.new_token_ids),
                                     ms(getattr(det, "_hermes_dt", 0.0) - d0)])
                    if eco.finish_reason is not None:
                        rec["rid"] = eco.request_id[-12:]
                        log.pop(eco.request_id)
            return res
        P.process_outputs = process_outputs
        C = op.RequestOutputCollector
        orig_get, orig_nowait = C.get, C.get_nowait

        def note(self, out):
            rec = getattr(self, "_hermes_rec", None)
            if rec is not None and out is not None and getattr(out, "outputs", None):
                rec["h"].append([ms(time.monotonic()), sum(len(o.token_ids) for o in out.outputs)])
                if out.finished:
                    _log("stream rid=%s prompt=%d batches=%s handoffs=%s", rec.get("rid"), rec["prompt"],
                         json.dumps(rec["b"]), json.dumps(rec["h"]))
            return out

        async def get(self):
            return note(self, await orig_get(self))

        def get_nowait(self):
            return note(self, orig_nowait(self))
        C.get, C.get_nowait = get, get_nowait
        from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
        orig_stream = OpenAIServingCompletion.completion_stream_generator

        async def completion_stream(self, request, engine_inputs, result_generator, request_id, *a, **kw):
            stream = orig_stream(self, request, engine_inputs, result_generator, request_id, *a, **kw)
            if request.max_tokens is None or request.max_tokens > 128:
                async for frame in stream:
                    yield frame
                return
            frames = []
            async for frame in stream:
                # Starlette awaits ASGI send before asking this generator for the next frame.
                yielded = ms(time.monotonic())
                yield frame
                frames.append([yielded, ms(time.monotonic()), frame.strip() == "data: [DONE]"])
            _log("sse trace response=%s frames=%s", request_id, json.dumps(frames))

        OpenAIServingCompletion.completion_stream_generator = completion_stream
        _log("plugin: stream trace installed (short answers, API process)")
    except Exception as e:  # noqa: BLE001
        _log("plugin: stream trace NOT installed (%s: %s)", type(e).__name__, e)


def _step_trace_ext(sched, out, now, pf_t, st) -> str:
    """HERMES_STEP_TRACE=2 fields after the 8 base fields (read-only, cheap; -1 = not computed):
    free blocks, waiting requests held by S3 (prefix_defer), running requests still in their prompt (partial
    prefill) and the blocks they still need for the whole prompt, the I-13 overcommit credit, and -- only on steps
    with waiting requests but no prefill -- the whole-prompt block need and the expected prefix hit (tokens) of the
    first waiting request that is not held (cached per request for 1 s). The analysis
    (benchmarks/analysis/critical_path.py) classifies a blocked step as held / kv-admission / kv-paced / policy."""
    kvm = sched.kv_cache_manager
    free = kvm.block_pool.get_num_free_blocks()
    held = sum(1 for r in sched.waiting if getattr(r, "_hermes_hold_t0", None) is not None)
    from hermes.scheduler import slo_controller as sc
    part = [r for r in sched.running if r.num_computed_tokens < r.num_prompt_tokens]
    try:
        pf_out = sum(sc._outstanding_blocks(sched, r) for r in part)
    except Exception:  # noqa: BLE001
        pf_out = -1
    try:
        credit = sc.overcommit_credit(sched)
    except Exception:  # noqa: BLE001
        credit = -1
    need = hit = -1
    if pf_t == 0 and len(sched.waiting):
        head = next((r for r in sched.waiting if getattr(r, "_hermes_hold_t0", None) is None), None)
        if head is not None:
            rid, t, n0, h0 = st["head"]
            if rid == head.request_id and now - t < 1.0:
                need, hit = n0, h0
            else:
                try:
                    hit = sc.expected_hit(sched, head)
                    bs = max(1, int(getattr(sched, "block_size", 0) or sched.cache_config.block_size))
                    need = max(0, sc._need_blocks(sched, head) - hit // bs)
                except Exception:  # noqa: BLE001
                    need = hit = -1
                st["head"] = (head.request_id, now, need, hit)
    return ",%d,%d,%d,%d,%d,%d,%d" % (free, held, len(part), pf_out, credit, need, hit)


def _patch_request_trace(Scheduler) -> None:
    """HERMES_STEP_TRACE=2: one `[hermes] req {json}` line per finished request: arrival (epoch), first scheduled /
    first token / finish (monotonic, same clock as the step lines), prompt and output tokens, prefix-cache hit at the
    first schedule (local GPU, external = host tier), preemptions."""
    import json
    import sys
    import time
    orig_sched = Scheduler.schedule
    orig_free = Scheduler._free_request
    orig_upd = Scheduler.update_from_output

    def schedule(self, *a, **k):
        out = orig_sched(self, *a, **k)
        try:
            now = time.monotonic()
            for nr in out.scheduled_new_reqs:
                r = self.requests.get(nr.req_id)
                if r is None or getattr(r, "_h_s0", None) is not None:
                    continue
                r._h_s0 = now
                ps = getattr(r, "prefill_stats", None)
                r._h_hit = (int(getattr(ps, "num_local_cached_tokens", -1)), int(getattr(ps, "num_external_cached_tokens",
                                                                                         -1))) if ps else (-1, -1)
        except Exception:  # noqa: BLE001
            pass
        return out

    def update_from_output(self, scheduler_output, model_runner_output):
        res = orig_upd(self, scheduler_output, model_runner_output)
        try:
            now = time.monotonic()
            for rid in scheduler_output.num_scheduled_tokens:
                r = self.requests.get(rid)
                if r is not None and r.num_output_tokens > 0 and getattr(r, "_h_ft", None) is None:
                    r._h_ft = now
        except Exception:  # noqa: BLE001
            pass
        return res

    def _free_request(self, request, *a, **k):
        try:
            now = time.monotonic()
            hit = getattr(request, "_h_hit", (-1, -1))
            rec = {"id": request.request_id, "arrival": round(float(request.arrival_time), 4),
                   "s0": getattr(request, "_h_s0", None), "ft": getattr(request, "_h_ft", None) or now, "end": now,
                   "prompt": request.num_prompt_tokens, "out": request.num_output_tokens, "hit_gpu": hit[0],
                   "hit_host": hit[1], "preempt": request.num_preemptions,
                   "max_tokens": getattr(getattr(request, "sampling_params", None), "max_tokens", None)}
            print("[hermes] req " + json.dumps(rec), file=sys.stderr)
        except Exception:  # noqa: BLE001
            pass
        return orig_free(self, request, *a, **k)

    update_from_output._hermes_mem = getattr(orig_upd, "_hermes_mem", False)
    Scheduler.schedule = schedule
    Scheduler._free_request = _free_request
    Scheduler.update_from_output = update_from_output


def _patch_step_trace() -> None:
    """Per engine step (read-only): one stderr line `[hermes] step t,dt,pf_tok,pf_req,dec_tok,dec_req,run,wait` with
    t = monotonic end of the step's output processing, dt = time since the previous step's output was processed.
    NOTE: the engine thread launches step k+1 before it waits for step k, so dt of step k contains the launch of
    step k+1 (hermes.engine.sched_prof; benchmarks/analysis/critical_path.py re-attributes it). Then: prefill tokens /
    requests (scheduled > 1 token or still in the prompt), decode tokens /
    requests, running and waiting queue lengths. benchmarks/evaluation/steptrace.py splits the run's wall time into
    prefill-only / mixed / decode-only steps and gaps, and the token rates of each."""
    try:
        import sys
        import time
        from vllm.v1.core.sched.scheduler import Scheduler
        if getattr(Scheduler.update_from_output, "_hermes_step", False):
            return
        st = {"t": None, "head": (None, 0.0, -1, -1)}
        ext = os.environ.get("HERMES_STEP_TRACE") == "2"
        if ext and int(os.environ.get("HERMES_SCHED_PROF", "0") or 0) > 0:
            from hermes.engine import sched_prof
            st["take"] = sched_prof.take          # None until the timers are installed (end of register())
        if ext:
            _patch_request_trace(Scheduler)      # wraps update_from_output first: the step line wraps that wrapper
        orig = Scheduler.update_from_output

        def update_from_output(self, scheduler_output, model_runner_output):
            res = orig(self, scheduler_output, model_runner_output)
            if st.get("off"):
                return res
            try:
                now = time.monotonic()
                pf_t = pf_r = dc_t = dc_r = 0
                for rid, n in scheduler_output.num_scheduled_tokens.items():
                    r = self.requests.get(rid)
                    if n > 1 or (r is not None and r.num_output_tokens == 0):
                        pf_t += n
                        pf_r += 1
                    else:
                        dc_t += n
                        dc_r += 1
                dt = 0.0 if st["t"] is None else now - st["t"]
                st["t"] = now
                tail = ""
                if ext:
                    tail = _step_trace_ext(self, scheduler_output, now, pf_t, st)
                    mt = st["take"]() if st.get("take") else None
                    if mt is not None:
                        # main-thread split of this dt (HERMES_SCHED_PROF): schedule + launch of the NEXT step, then
                        # the wait for THIS step's output (~0 = this step's end was not observed)
                        tail += ",%.4f,%.4f,%.4f" % mt
                print("[hermes] step %.4f,%.4f,%d,%d,%d,%d,%d,%d%s" % (now, dt, pf_t, pf_r, dc_t, dc_r, len(self.running),
                                                                      len(self.waiting), tail), file=sys.stderr)
            except Exception as e:  # noqa: BLE001
                st["off"] = True
                _log("plugin: step trace error, trace stopped (%s: %s)", type(e).__name__, e)
            return res
        update_from_output._hermes_step = True
        update_from_output._hermes_mem = getattr(orig, "_hermes_mem", False)
        Scheduler.update_from_output = update_from_output
        _log("plugin: step trace installed")
    except Exception as e:  # noqa: BLE001
        _log("plugin: step trace not installed (%s: %s)", type(e).__name__, e)

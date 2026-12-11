"""Passive same-host clock probes for vLLM v0.34 and streaming responses."""
from collections import deque
from functools import wraps
import json
import os
import sys
from threading import local
from time import monotonic_ns, thread_time_ns

_installed = False


def emit(record):
    print("[stream-clock] " + json.dumps(record, separators=(",", ":")), file=sys.stderr)


class CopyClock:
    def __init__(self, event):
        self.event = event
        self.window = None

    def synchronize(self):
        start = monotonic_ns()
        self.event.synchronize()
        self.window = [start, monotonic_ns()]


def install_gpu_clock(async_output):
    """Time decode on-device and bracket the existing output-copy wait."""
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    state = local()
    execute = GPUModelRunner.execute_model
    init_output = async_output.__init__

    @wraps(execute)
    def execute_with_clock(self, scheduler_output, *args, **kwargs):
        state.forward = None
        short_step = 0 < scheduler_output.total_num_scheduled_tokens <= 8
        if not short_step or kwargs.get("dummy_run", False):
            return execute(self, scheduler_output, *args, **kwargs)
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record(self.main_stream)
        result = execute(self, scheduler_output, *args, **kwargs)
        end.record(self.main_stream)
        state.forward = (start, end)
        return result

    @wraps(init_output)
    def init_with_clock(self, model_runner_output, sampler_output, num_sampled_tokens,
                        main_stream, copy_stream, check_ep_fault, pending_aux_output):
        forward = getattr(state, "forward", None)
        state.forward = None
        if forward is not None:
            sampled = torch.cuda.Event(enable_timing=True)
            sampled.record(main_stream)
        init_output(self, model_runner_output, sampler_output, num_sampled_tokens,
                    main_stream, copy_stream, check_ep_fault, pending_aux_output)
        if forward is not None:
            self._stream_clock_gpu_events = (*forward, sampled)

    GPUModelRunner.execute_model = execute_with_clock
    async_output.__init__ = init_with_clock


def install():
    global _installed
    if _installed:
        return
    _installed = True

    from vllm.entrypoints.openai.completion.serving import OpenAIServingCompletion
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.engine import EngineCoreOutputs
    from vllm.v1.engine.core import EngineCore, EngineCoreProc
    from vllm.v1.engine.detokenizer import FastIncrementalDetokenizer
    from vllm.v1.engine.output_processor import OutputProcessor, RequestOutputCollector
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
    from vllm.v1.worker.gpu.async_utils import AsyncOutput

    gpu_clock = os.environ.get("HERMES_STREAM_GPU_CLOCK") == "1"
    if gpu_clock:
        install_gpu_clock(AsyncOutput)

    plans = deque(maxlen=16)
    core_records = {}
    api_records = {}
    receiver = deque(maxlen=128)
    sync_window = None
    ipc_packet = None

    schedule = Scheduler.schedule
    commit = Scheduler.update_from_output
    wait = EngineCore._wait_for_output
    read_output = AsyncOutput.get_output

    @wraps(read_output)
    def read_output_with_clock(self):
        events = getattr(self, "_stream_clock_gpu_events", None) if gpu_clock else None
        clock = CopyClock(self.copy_event) if events is not None else None
        if clock is not None:
            self.copy_event = clock
        start = monotonic_ns()
        try:
            out = read_output(self)
        finally:
            if clock is not None:
                self.copy_event = clock.event
        out._stream_clock_readout_ns = (start, monotonic_ns())
        if events is not None:
            forward_start, forward_end, sampled = events
            # AsyncOutput has already waited for the copy stream, which depends on the main stream.
            out._stream_clock_gpu = {"forward_device_ms": forward_start.elapsed_time(forward_end),
                                    "sample_device_ms": forward_end.elapsed_time(sampled),
                                    "sync_ns": clock.window}
        return out

    @wraps(schedule)
    def schedule_with_clock(self, *args, **kwargs):
        start = monotonic_ns()
        out = schedule(self, *args, **kwargs)
        if out.total_num_scheduled_tokens:
            plans.append((out, start, monotonic_ns()))
        return out

    @wraps(wait)
    def wait_with_clock(self, *args, **kwargs):
        nonlocal sync_window
        start = monotonic_ns()
        out = wait(self, *args, **kwargs)
        sync_window = (start, monotonic_ns())
        return out

    @wraps(commit)
    def commit_with_clock(self, scheduler_output, model_runner_output):
        start = monotonic_ns()
        max_tokens = {rid: req.max_tokens for rid in scheduler_output.num_scheduled_tokens
                      if (req := self.requests.get(rid)) is not None and req.max_tokens <= 128}
        out = commit(self, scheduler_output, model_runner_output)
        end = monotonic_ns()
        plan = next(((a, b) for item, a, b in plans if item is scheduler_output), None)
        for packet in out.values():
            for req in packet.outputs:
                if req.request_id not in max_tokens and req.request_id not in core_records:
                    continue
                core_records.setdefault(req.request_id, []).append({
                    "plan_ns": plan, "model_wait_ns": sync_window, "commit_ns": [start, end],
                    "gpu_readout_ns": getattr(model_runner_output, "_stream_clock_readout_ns", None),
                    "gpu_clock": getattr(model_runner_output, "_stream_clock_gpu", None),
                    "engine_output_ns": round(packet.timestamp * 1e9), "ids": list(req.new_token_ids),
                    "scheduled_tokens": scheduler_output.total_num_scheduled_tokens,
                    "scheduled_requests": len(scheduler_output.num_scheduled_tokens),
                })
        return out

    encode = MsgpackEncoder.encode_into
    send = EngineCoreProc._send_msg_tracking_payload
    decode = MsgpackDecoder.decode

    @wraps(encode)
    def encode_with_clock(self, obj, *args, **kwargs):
        nonlocal ipc_packet
        start = monotonic_ns()
        out = encode(self, obj, *args, **kwargs)
        if isinstance(obj, EngineCoreOutputs) and obj.outputs:
            ipc_packet = (obj, start, monotonic_ns())
        return out

    @wraps(send)
    def send_with_clock(*args, **kwargs):
        nonlocal ipc_packet
        stamp, ipc_packet = ipc_packet, None
        start = monotonic_ns()
        out = send(*args, **kwargs)
        end = monotonic_ns()
        if stamp is not None:
            packet, begin, encoded = stamp
            for req in packet.outputs:
                records = core_records.get(req.request_id)
                if records is None:
                    continue
                engine_ns = round(packet.timestamp * 1e9)
                for record in reversed(records):
                    if record["engine_output_ns"] == engine_ns:
                        record["ipc_out_ns"] = [begin, encoded, start, end]
                        break
                if req.finish_reason is not None:
                    emit({"stage": "core", "id": req.request_id, "events": core_records.pop(req.request_id)})
        return out

    @wraps(decode)
    def decode_with_clock(self, *args, **kwargs):
        start = monotonic_ns()
        out = decode(self, *args, **kwargs)
        if isinstance(out, EngineCoreOutputs) and out.outputs:
            receiver.append((out.timestamp, start, monotonic_ns()))
        return out

    process = OutputProcessor.process_outputs
    detok = FastIncrementalDetokenizer.decode_next

    @wraps(detok)
    def detok_with_clock(self, *args, **kwargs):
        wall, cpu = monotonic_ns(), thread_time_ns()
        out = detok(self, *args, **kwargs)
        self._stream_clock_wall = getattr(self, "_stream_clock_wall", 0) + monotonic_ns() - wall
        self._stream_clock_cpu = getattr(self, "_stream_clock_cpu", 0) + thread_time_ns() - cpu
        return out

    @wraps(process)
    def process_with_clock(self, engine_core_outputs, engine_core_timestamp=None, *args, **kwargs):
        start = monotonic_ns()
        records = []
        received = next(((a, b) for t, a, b in reversed(receiver) if t == engine_core_timestamp), None)
        for item in engine_core_outputs:
            state = self.request_states.get(item.request_id)
            maximum = getattr(state, "max_tokens_param", None)
            if maximum is None or maximum > 128:
                continue
            record = api_records.setdefault(item.request_id, {"events": [], "handoffs": []})
            if state.queue is not None:
                state.queue._stream_clock_record = record
            det = state.detokenizer
            records.append((item, record, det, getattr(det, "_stream_clock_wall", 0),
                            getattr(det, "_stream_clock_cpu", 0)))
        out = process(self, engine_core_outputs, engine_core_timestamp, *args, **kwargs)
        end = monotonic_ns()
        for item, record, det, wall, cpu in records:
            record["events"].append({
                "ids": list(item.new_token_ids), "ipc_receive_ns": received,
                "engine_output_ns": round(engine_core_timestamp * 1e9) if engine_core_timestamp else None,
                "processor_ns": [start, end], "detokenize_wall_ns": getattr(det, "_stream_clock_wall", 0) - wall,
                "detokenize_cpu_ns": getattr(det, "_stream_clock_cpu", 0) - cpu,
            })
            if item.finish_reason is not None:
                record["id"] = item.request_id
                api_records.pop(item.request_id, None)
        return out

    def record_handoff(collector, output):
        rec = getattr(collector, "_stream_clock_record", None)
        if rec is not None and output is not None and getattr(output, "outputs", None):
            rec["handoffs"].append([monotonic_ns(), sum(len(item.token_ids) for item in output.outputs)])
            if output.finished:
                emit({"stage": "api", **rec})
        return output

    get = RequestOutputCollector.get
    get_nowait = RequestOutputCollector.get_nowait

    @wraps(get)
    async def get_with_clock(self):
        return record_handoff(self, await get(self))

    @wraps(get_nowait)
    def get_nowait_with_clock(self):
        return record_handoff(self, get_nowait(self))

    stream = OpenAIServingCompletion.completion_stream_generator

    @wraps(stream)
    async def stream_with_clock(self, request, engine_inputs, result_generator, request_id, *args, **kwargs):
        original = stream(self, request, engine_inputs, result_generator, request_id, *args, **kwargs)
        if request.max_tokens is None or request.max_tokens > 128:
            async for frame in original:
                yield frame
            return
        frames = []
        waiting = monotonic_ns()
        async for frame in original:
            ready = monotonic_ns()
            yield frame
            frames.append([waiting, ready, monotonic_ns(), frame.strip() == "data: [DONE]"])
            waiting = monotonic_ns()
        emit({"stage": "sse", "id": request_id, "frames": frames})

    Scheduler.schedule = schedule_with_clock
    Scheduler.update_from_output = commit_with_clock
    EngineCore._wait_for_output = wait_with_clock
    AsyncOutput.get_output = read_output_with_clock
    MsgpackEncoder.encode_into = encode_with_clock
    MsgpackDecoder.decode = decode_with_clock
    EngineCoreProc._send_msg_tracking_payload = staticmethod(send_with_clock)
    FastIncrementalDetokenizer.decode_next = detok_with_clock
    OutputProcessor.process_outputs = process_with_clock
    RequestOutputCollector.get = get_with_clock
    RequestOutputCollector.get_nowait = get_nowait_with_clock
    OpenAIServingCompletion.completion_stream_generator = stream_with_clock
    emit({"stage": "installed"})

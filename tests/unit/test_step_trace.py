"""HERMES_STEP_TRACE=2 (Level-1 instrumentation): the step line keeps its 8 base fields and appends the 7 block-reason
fields; a finished request leaves one `[hermes] req {json}` line with its lifecycle. vLLM is not importable on the dev
host, so a fake `vllm.v1.core.sched.scheduler.Scheduler` stands in for it."""
import json
import sys
import types

import pytest


class _Pool:
    def __init__(self, free):
        self.free = free

    def get_num_free_blocks(self):
        return self.free


class _Coord:
    single_type_managers = ()

    def get_num_blocks_to_allocate(self, request_id, num_tokens, **kw):
        done = kw.get("total_computed_tokens", 0)
        return -(-(num_tokens - done) // 1088)


class _KVM:
    def __init__(self, free, cached):
        self.block_pool = _Pool(free)
        self.coordinator = _Coord()
        self.empty_kv_cache_blocks = types.SimpleNamespace(blocks=())
        self.watermark_blocks = 0
        self._cached = cached

    def get_num_cached_tokens(self, req):
        return self._cached


class _Req:
    def __init__(self, rid, prompt, computed=0, out=0):
        self.request_id = rid
        self.num_prompt_tokens = prompt
        self.num_tokens = prompt + out
        self.num_computed_tokens = computed
        self.num_output_tokens = out
        self.num_preemptions = 0
        self.arrival_time = 1000.0
        self.sampling_params = types.SimpleNamespace(max_tokens=128)
        self.prefill_stats = types.SimpleNamespace(num_local_cached_tokens=2176, num_external_cached_tokens=0)
        self.shared_prefix_boundary = 0


@pytest.fixture
def patched(monkeypatch):
    class Scheduler:
        def schedule(self):
            return self._next_out

        def update_from_output(self, scheduler_output, model_runner_output):
            for rid, n in scheduler_output.num_scheduled_tokens.items():
                r = self.requests[rid]
                if r.num_computed_tokens >= r.num_prompt_tokens:
                    r.num_output_tokens += 1
                r.num_computed_tokens += n
            return "res"

        def _free_request(self, request, delay_free_blocks=False):
            return None, None

    mods = {}
    for name in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched", "vllm.v1.core.sched.scheduler"):
        mods[name] = types.ModuleType(name)
    mods["vllm.v1.core.sched.scheduler"].Scheduler = Scheduler
    for k, v in mods.items():
        monkeypatch.setitem(sys.modules, k, v)
    monkeypatch.setenv("HERMES_STEP_TRACE", "2")
    from hermes.engine import trace, vllm_plugin
    trace.install_step_trace(vllm_plugin._log)
    return Scheduler


def _sched(Scheduler, free=40, cached=0):
    s = Scheduler()
    s.kv_cache_manager = _KVM(free, cached)
    s.max_model_len = 262144
    s.block_size = 1088
    s.cache_config = types.SimpleNamespace(block_size=1088)
    s.requests, s.running, s.waiting = {}, [], []
    return s


def test_step_line_has_reason_fields_and_request_lifecycle(patched, capsys):
    s = _sched(patched, free=40, cached=0)
    dec = _Req("dec", 1000, computed=1000, out=5)           # decoding
    part = _Req("part", 20000, computed=8704)               # partial prefill (admitted, paced)
    head = _Req("head", 150000)                              # waiting, not held
    held = _Req("held", 150500)
    held._hermes_hold_t0 = 1.0
    s.requests = {r.request_id: r for r in (dec, part, head, held)}
    s.running, s.waiting = [dec, part], [held, head]
    s._next_out = types.SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={"dec": 1})
    out = s.schedule()
    assert s.update_from_output(out, None) == "res"
    line = [l for l in capsys.readouterr().err.splitlines() if l.startswith("[hermes] step ")][-1]
    f = line[len("[hermes] step "):].split(",")
    assert len(f) == 15
    free, nheld, npart, pf_out, credit, need, hit = (int(x) for x in f[8:])
    assert (free, nheld, npart) == (40, 1, 1)
    assert pf_out == -(-(20000 - 8704) // 1088)
    assert need == -(-150000 // 1088) and hit == 0           # head = first waiting request that is not held

    # a new request: hit recorded at its first schedule, first token, finish -> one req line
    new = _Req("new", 3000)
    s.requests["new"] = new
    s._next_out = types.SimpleNamespace(scheduled_new_reqs=[types.SimpleNamespace(req_id="new")],
                                        num_scheduled_tokens={"new": 3000})
    s.update_from_output(s.schedule(), None)
    s._next_out = types.SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={"new": 1})
    s.update_from_output(s.schedule(), None)
    s._free_request(new)
    reqs = [json.loads(l[len("[hermes] req "):]) for l in capsys.readouterr().err.splitlines()
            if l.startswith("[hermes] req ")]
    assert len(reqs) == 1
    r = reqs[0]
    assert r["id"] == "new" and r["prompt"] == 3000 and r["hit_gpu"] == 2176 and r["hit_host"] == 0
    assert r["s0"] is not None and r["s0"] <= r["ft"] <= r["end"]


def test_prefill_step_skips_head_computation(patched, capsys):
    s = _sched(patched)
    p = _Req("p", 5000)
    w = _Req("w", 9000)
    s.requests = {"p": p, "w": w}
    s.running, s.waiting = [p], [w]
    s._next_out = types.SimpleNamespace(scheduled_new_reqs=[], num_scheduled_tokens={"p": 4352})
    s.update_from_output(s.schedule(), None)
    line = [l for l in capsys.readouterr().err.splitlines() if l.startswith("[hermes] step ")][-1]
    f = line[len("[hermes] step "):].split(",")
    assert int(f[2]) == 4352 and f[13:] == ["-1", "-1"]      # need/hit only on steps without prefill

"""S6 SLO controller: step model, prefill inversion, and the per-request mean-TPOT invariant in a closed loop."""
import math
import types

import pytest

from hermes.scheduler import slo_controller as slo


def test_max_prefill_inverts_predict():
    m = slo.StepModel()
    for start in (0, 50_000, 200_000):
        for allow in (0.05, 0.2, 1.0):
            n = m.max_prefill(allow, n_dec=3, c_mtok=0.3, start=start, cap=8192)
            if 0 < n < 8192:
                at = lambda k: m.predict(k, k * (start + k / 2) / 1e9, 3, 0.3)
                assert at(n) <= allow + 1e-9
                assert at(n + 2) > allow


def test_model_calibrates_to_other_gpu():
    m = slo.StepModel()
    true_dec = (0.25, 0.001, 0.05)              # e.g. a slow dev GPU with weight offload
    true_mix = (0.40, 0.30, 3.0, 0.05)
    import random
    rng = random.Random(0)
    for _ in range(300):
        if rng.random() < 0.5:
            n, c = rng.randint(1, 8), rng.uniform(0, 0.5)
            m.observe(0, 0.0, n, c, true_dec[0] + true_dec[1] * n + true_dec[2] * c)
        else:
            k, s, n, c = rng.randint(64, 8192), rng.randint(0, 150_000), rng.randint(0, 4), rng.uniform(0, 0.3)
            a = k * (s + k / 2) / 1e9
            m.observe(k, a, n, c, true_mix[0] + true_mix[1] * (k + n) / 1000 + true_mix[2] * a + true_mix[3] * c)
    assert m.predict_decode(2, 0.2) == pytest.approx(0.25 + 0.002 + 0.01, rel=0.05)
    k, s = 4096, 100_000
    a = k * (s + k / 2) / 1e9
    assert m.predict(k, a, 1, 0.1) == pytest.approx(0.40 + 0.30 * 4.097 + 3.0 * a + 0.005, rel=0.05)


class FakeReq:
    def __init__(self, rid, prompt, out, arrival):
        self.request_id, self.num_prompt_tokens, self.out = rid, prompt, out
        self.num_computed_tokens, self._produced, self.arrival_time = 0, 0, arrival
        self.first = None
        self.times = []

    @property
    def num_output_tokens(self):
        return self._produced


def _closed_loop(kappa=4.5, seed=0, true_dec=(0.020, 0.0003, 0.015), true_mix=(0.025, 0.080, 1.0, 0.015), info=None,
                 kappa_floor=None):
    """Drive plan_step against a 'true' GPU whose costs differ from the prior; synchronous engine."""
    import random
    rng = random.Random(seed)
    true = slo.StepModel()
    true.dec = list(true_dec)
    true.mix = list(true_mix)
    st = slo._State()
    old = (slo.KAPPA, slo.KAPPA_MAX)
    slo.KAPPA = slo.KAPPA_MAX = kappa
    if kappa_floor is not None:
        slo.KAPPA = kappa_floor                 # a kappa range: the pressure law (S7 / parity) picks within it
    sched = types.SimpleNamespace(running=[], waiting=[], max_num_scheduled_tokens=8192,
                                  kv_cache_manager=None)
    arrivals = sorted([(rng.uniform(0, 30), rng.choice([60_000, 120_000, 200_000]), rng.choice([20, 40, 900]))
                       for _ in range(14)])
    reqs = [FakeReq(f"r{i}", p, o, a) for i, (a, p, o) in enumerate(arrivals)]
    pending, t, done = list(reqs), 0.0, []
    try:
        while pending or sched.running:
            while pending and pending[0].arrival_time <= t:
                sched.running.append(pending.pop(0))       # admitted immediately (no prefix cache here)
            if not sched.running:
                t = pending[0].arrival_time
                continue
            budget, _ = slo.plan_step(st, sched, t, t)
            budget = 8192 if budget is None else budget
            decodes = [r for r in sched.running if r.num_computed_tokens >= r.num_prompt_tokens]
            left = budget - len(decodes)
            plan = []
            for r in sched.running:
                if r.num_computed_tokens < r.num_prompt_tokens and left > 0:
                    n = min(left, r.num_prompt_tokens - r.num_computed_tokens)
                    plan.append((r, n))
                    left -= n
            n_pf = sum(n for _, n in plan)
            attn = sum(n * (r.num_computed_tokens + n / 2) for r, n in plan) / 1e9
            c = sum(r.num_computed_tokens for r in decodes) / 1e6
            dt = true.predict(n_pf, attn, len(decodes), c) * rng.uniform(0.95, 1.05)
            st.model.observe(n_pf, attn, len(decodes), c, dt)
            t += dt
            if info is not None:
                info["t"] = t
                info["mixed" if (n_pf and decodes) else "prefill" if n_pf else "decode"] = \
                    info.get("mixed" if (n_pf and decodes) else "prefill" if n_pf else "decode", 0) + 1
            for r in decodes:
                r.num_computed_tokens += 1
                r._produced += 1
                r.times.append(t)
            for r, n in plan:
                r.num_computed_tokens += n
                if r.num_computed_tokens >= r.num_prompt_tokens:
                    r._produced = 1
                    r.times.append(t)
                    st.first[r.request_id] = t
            for r in list(sched.running):
                if r._produced >= r.out:
                    sched.running.remove(r)
                    done.append(r)
    finally:
        slo.KAPPA, slo.KAPPA_MAX = old
    return done, true


def test_mean_tpot_invariant_holds_at_every_stopping_point():
    for seed in range(3):
        done, true = _closed_loop(kappa=4.5, seed=seed)
        assert len(done) == 14
        worst = 0.0
        for r in done:
            d = true.predict_decode(1, r.num_prompt_tokens / 1e6)
            for k in range(1, len(r.times)):
                # client view: token k may be a text-less EOS -> k-1 counted intervals over k steps (k >= 2)
                worst = max(worst, (r.times[k] - r.times[0]) / max(k - 1, 1) / (4.5 * d))
        # the guarantee is <= 1 x tau after calibration; allow a little for the first uncalibrated steps / noise
        assert worst <= 1.10, worst


def test_no_decodes_means_no_limit():
    st = slo._State()
    r = FakeReq("a", 100_000, 10, 0.0)
    sched = types.SimpleNamespace(running=[r], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    assert slo.plan_step(st, sched, 0.0, 0.0) == (None, 0)


def test_exhausted_slack_gives_decode_only_step():
    st = slo._State()
    a = FakeReq("a", 100_000, 10, 0.0)          # cold prefill
    b = FakeReq("b", 50_000, 10, 0.0)           # decoding, first token just now, no slack banked
    b.num_computed_tokens, b._produced = 50_000, 1
    st.first["b"] = 10.0
    sched = types.SimpleNamespace(running=[a, b], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    budget, _ = slo.plan_step(st, sched, 10.0 + 4.5 * st.model.predict_decode(1, 0.05), 0.0)
    assert sched.running[0] is b                 # decodes ordered first
    assert budget == 1                           # decode-only


def test_host_kv_plan_respects_container_memory():
    from hermes.server.launch import host_kv_plan, build_argv, GiB
    cfg = {"hermes": {"host_kv_gib": 64}}
    big = {"usable": 1000 * GiB, "shm_free": 1000 * GiB}
    p = host_kv_plan(cfg, big)
    assert p["enabled"] and p["size_GiB"] == 64
    small = {"usable": 48 * GiB, "shm_free": 1000 * GiB}   # 0.5*48 - 16 = 8 GiB allowed
    p = host_kv_plan(cfg, small)
    assert p["enabled"] and p["size_GiB"] == 8
    tiny = {"usable": 30 * GiB, "shm_free": 1000 * GiB}    # -1 GiB allowed -> off
    # private pinned tensor (default): /dev/shm size does not matter
    assert host_kv_plan(cfg, {"usable": 1000 * GiB, "shm_free": 64 << 20})["size_GiB"] == 64
    shm_cfg = {"hermes": {"host_kv_gib": 64, "host_kv_private": False}}
    assert not host_kv_plan(shm_cfg, {"usable": 1000 * GiB, "shm_free": 64 << 20})["enabled"]   # docker default shm
    assert host_kv_plan(shm_cfg, {"usable": 1000 * GiB, "shm_free": 20 * GiB})["size_GiB"] == 17
    assert not host_kv_plan(shm_cfg, {"usable": 1000 * GiB})["enabled"]
    assert not host_kv_plan(cfg, tiny)["enabled"]
    assert not host_kv_plan(cfg, {"usable": None, "shm_free": GiB})["enabled"]
    assert not host_kv_plan({"hermes": {}}, big)["enabled"]
    argv = build_argv({"vllm_args": {}}, None, host_kv_plan(cfg, big))
    assert argv[argv.index("--kv-offloading-backend") + 1] == "native"
    assert argv[argv.index("--kv-offloading-size") + 1] == "64"


def test_unobserved_first_token_is_constrained():
    st = slo._State()
    a = FakeReq("a", 100_000, 10, 0.0)
    b = FakeReq("b", 50_000, 10, 0.0)
    b.num_computed_tokens, b._produced = 50_000, 1     # first token produced, update not seen by the controller
    sched = types.SimpleNamespace(running=[a, b], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    budget, _ = slo.plan_step(st, sched, 5.0, 0.0)
    tau = slo.KAPPA * st.model.predict_decode(1, 0.05)
    k = budget - 1
    assert st.model.predict(k, k * (0 + k / 2) / 1e9, 1, 0.05) <= tau


def test_expected_hit_uses_inflight_owner_junction():
    owner = types.SimpleNamespace(num_computed_tokens=1000, num_prompt_tokens=10_000, block_hashes=list(range(9)))
    follower = types.SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=9_500, block_hashes=list(range(8)) + [99])
    sched = types.SimpleNamespace(running=[owner], cache_config=types.SimpleNamespace(block_size=1000),
                                  hash_block_size=1000,
                                  kv_cache_manager=types.SimpleNamespace(get_num_cached_tokens=lambda r: 0))
    assert slo.expected_hit(sched, follower) == 8000      # 8 shared blocks -> junction 8000
    lone = types.SimpleNamespace(num_computed_tokens=0, num_prompt_tokens=5000, block_hashes=[50, 51])
    assert slo.expected_hit(sched, lone) == 0


def test_edf_reorder_burst_is_shortest_document_first():
    """Burst: equal arrivals -> cold documents ordered by predicted single-run prefill (shortest first);
    requests that are not plain WAITING keep their slots."""
    RequestStatus = types.SimpleNamespace(WAITING="WAITING", WAITING_FOR_REMOTE_KVS="WAITING_FOR_REMOTE_KVS")

    class Q(list):
        def remove_requests(self, reqs):
            for r in reqs:
                self.remove(r)

        def prepend_request(self, r):
            self.insert(0, r)

    def req(rid, prompt, arrival, status=RequestStatus.WAITING, computed=0):
        return types.SimpleNamespace(request_id=rid, num_prompt_tokens=prompt, arrival_time=arrival,
                                     status=status, num_computed_tokens=computed)

    blocked = req("blocked", 50_000, 0.0, status=RequestStatus.WAITING_FOR_REMOTE_KVS)
    q = Q([req("a209k", 209_000, 0.0), blocked, req("b71k", 71_000, 0.0), req("c120k", 120_000, 0.0)])
    sched = types.SimpleNamespace(waiting=q, max_num_scheduled_tokens=8192)
    assert slo.edf_reorder(slo._State(), sched)
    assert [r.request_id for r in q] == ["b71k", "blocked", "c120k", "a209k"]


def test_edf_reorder_no_starvation_for_old_long_document():
    """Sustained load: a long document that arrived long ago is due before a fresh short one."""
    RequestStatus = types.SimpleNamespace(WAITING="WAITING", WAITING_FOR_REMOTE_KVS="WAITING_FOR_REMOTE_KVS")

    class Q(list):
        def remove_requests(self, reqs):
            for r in reqs:
                self.remove(r)

        def prepend_request(self, r):
            self.insert(0, r)

    st = slo._State()
    long_t = slo.EDF_FACTOR * st.model.prefill_time(0, 200_000, 8192)
    old = types.SimpleNamespace(request_id="old200k", num_prompt_tokens=200_000, arrival_time=0.0,
                                status=RequestStatus.WAITING, num_computed_tokens=0)
    new = types.SimpleNamespace(request_id="new70k", num_prompt_tokens=70_000, arrival_time=long_t,
                                status=RequestStatus.WAITING, num_computed_tokens=0)
    q = Q([new, old])
    slo.edf_reorder(st, types.SimpleNamespace(waiting=q, max_num_scheduled_tokens=8192))
    assert [r.request_id for r in q] == ["old200k", "new70k"]


def test_edf_deadline_uses_the_10x_bound():
    """Arrivals differ: a short document arriving a bit later must still go before a long one whose 10x deadline is
    later (an arrival + 1x single-run key would wrongly keep FCFS here)."""
    class Q(list):
        def remove_requests(self, reqs):
            for r in reqs:
                self.remove(r)

        def prepend_request(self, r):
            self.insert(0, r)

    st = slo._State()
    s_long = st.model.prefill_time(0, 200_000, 8192)
    s_short = st.model.prefill_time(0, 70_000, 8192)
    gap = 2.0 * (s_long - s_short)          # later than 1x would allow, well within the 10x deadlines
    long_ = types.SimpleNamespace(request_id="long", num_prompt_tokens=200_000, arrival_time=0.0,
                                  status="WAITING", num_computed_tokens=0)
    short = types.SimpleNamespace(request_id="short", num_prompt_tokens=70_000, arrival_time=gap,
                                  status="WAITING", num_computed_tokens=0)
    q = Q([long_, short])
    slo.edf_reorder(st, types.SimpleNamespace(waiting=q, max_num_scheduled_tokens=8192))
    assert [r.request_id for r in q] == ["short", "long"]



class _Q(list):
    def remove_requests(self, reqs):
        for r in reqs:
            self.remove(r)

    def prepend_request(self, r):
        self.insert(0, r)


def _backfill_world(free, decode_left, cands):
    """head: 200K cold document needing 200 blocks; one decoding summary owning 150 blocks with decode_left tokens to
    go; candidates (rid, prompt, max_tokens, need)."""
    blk = types.SimpleNamespace(ref_cnt=1)
    summ = types.SimpleNamespace(request_id="sum", num_prompt_tokens=50_000, num_computed_tokens=50_100,
                                 num_output_tokens=100, max_tokens=100 + decode_left)
    need = {"head": 200}
    reqs = [types.SimpleNamespace(request_id="head", num_prompt_tokens=200_000, num_tokens=200_000,
                                  arrival_time=0.0, status="WAITING", num_computed_tokens=0, max_tokens=1200)]
    for rid, prompt, mt, n in cands:
        need[rid] = n
        reqs.append(types.SimpleNamespace(request_id=rid, num_prompt_tokens=prompt, num_tokens=prompt,
                                          arrival_time=0.0, status="WAITING", num_computed_tokens=0, max_tokens=mt))
    coord = types.SimpleNamespace(
        get_num_blocks_to_allocate=lambda request_id, **kw: need[request_id],
        single_type_managers=[types.SimpleNamespace(req_to_blocks={"sum": [blk] * 150})])
    kvm = types.SimpleNamespace(coordinator=coord, empty_kv_cache_blocks=types.SimpleNamespace(blocks=()),
                                watermark_blocks=0, get_num_cached_tokens=lambda r: 0,
                                block_pool=types.SimpleNamespace(get_num_free_blocks=lambda: free))
    sched = types.SimpleNamespace(waiting=_Q(reqs), running=[summ], kv_cache_manager=kvm, max_model_len=262_144,
                                  max_num_scheduled_tokens=8192, cache_config=types.SimpleNamespace(block_size=1000),
                                  hash_block_size=1000)
    return sched


def test_backfill_moves_short_job_that_ends_before_the_head_reservation():
    sched = _backfill_world(free=100, decode_left=1000, cands=[("long", 150_000, 1200, 90), ("short", 20_000, 64, 20)])
    assert slo.easy_backfill(slo._State(), sched, 0.0) == 1
    assert [r.request_id for r in sched.waiting] == ["short", "head", "long"]


def test_backfill_keeps_order_when_head_fits_or_job_would_delay_head():
    sched = _backfill_world(free=300, decode_left=1000, cands=[("short", 20_000, 64, 20)])
    assert slo.easy_backfill(slo._State(), sched, 0.0) == 0            # head fits: nothing to do
    sched = _backfill_world(free=100, decode_left=5, cands=[("short", 20_000, 64, 20)])
    assert slo.easy_backfill(slo._State(), sched, 0.0) == 0            # head's memory is free in 5 steps
    assert [r.request_id for r in sched.waiting] == ["head", "short"]


def test_uniform_mode_keeps_invariant_without_decode_only_steps():
    old = slo.UNIFORM
    slo.UNIFORM = True
    try:
        slo.STATS.clear()
        for seed in range(3):
            done, true = _closed_loop(kappa=8.0, seed=seed)
            assert len(done) == 14
            worst = 0.0
            for r in done:
                d = true.predict_decode(1, r.num_prompt_tokens / 1e6)
                for k in range(1, len(r.times)):
                    worst = max(worst, (r.times[k] - r.times[0]) / max(k - 1, 1) / (8.0 * d))
            assert worst <= 1.10, worst
    finally:
        slo.UNIFORM = old


def test_short_tail_sprint_schedules_only_the_short_request():
    st = slo._State()
    old = slo.SPRINT_N
    slo.SPRINT_N = 8
    try:
        cold = FakeReq("cold", 200_000, 1200, 0.0)                     # prefilling a long document
        summ = FakeReq("summ", 70_000, 1200, 0.0)                      # long answer, decoding
        summ.num_computed_tokens, summ._produced = 70_000, 300
        blank = FakeReq("blank", 70_100, 128, 0.0)                     # short answer, first token just produced
        blank.num_computed_tokens, blank._produced = 70_100, 1
        summ.sampling_params = types.SimpleNamespace(max_tokens=1200)
        blank.sampling_params = types.SimpleNamespace(max_tokens=128)
        st.first["blank"] = 10.0
        st.first["summ"] = 0.0
        sched = types.SimpleNamespace(running=[cold, summ, blank], waiting=[], max_num_scheduled_tokens=8192,
                                      kv_cache_manager=None)
        budget, cap = slo.plan_step(st, sched, 10.01, 0.0)
        assert (budget, cap) == (1, 0) and sched.running[0] is blank     # sprint: the short request only
        blank._produced = 8                                              # sprint done -> normal control
        budget, _ = slo.plan_step(st, sched, 10.1, 0.0)
        assert budget is None or budget > 1
        blank._produced = 2                                              # sprint window expired
        n0 = slo.STATS["sprint_steps"]
        slo.plan_step(st, sched, 10.0 + slo.SPRINT_T + 0.01, 0.0)
        assert slo.STATS["sprint_steps"] == n0
        slo.SPRINT_N = 0                                                 # off -> no sprint
        budget, _ = slo.plan_step(st, sched, 10.01, 0.0)
        assert budget != 1
    finally:
        slo.SPRINT_N = old


class _FakeKV:
    """Block accounting with one group: ceil(tokens / BS) blocks per request."""
    BS = 1000

    def __init__(self, num_blocks):
        self.num_blocks = num_blocks
        self.held = {}                                    # rid -> blocks held (owned alone)
        kv = self
        self.empty_kv_cache_blocks = types.SimpleNamespace(blocks=((),))
        self.watermark_blocks = 0

        class Pool:
            def get_num_free_blocks(self):
                return kv.num_blocks - sum(kv.held.values())
        self.block_pool = Pool()

        class Coord:
            def get_num_blocks_to_allocate(self, request_id, num_tokens, **kw):
                return max(0, -(-num_tokens // kv.BS) - kv.held.get(request_id, 0))
        self.coordinator = Coord()
        self.coordinator.single_type_managers = [types.SimpleNamespace(req_to_blocks=self)]

    def get(self, rid, default=()):                       # req_to_blocks view: ref_cnt 1 blocks
        return [types.SimpleNamespace(ref_cnt=1)] * self.held.get(rid, 0)

    def allocate_slots(self, request, num_new_tokens, full_sequence_must_fit=False, **kw):
        if full_sequence_must_fit:
            need = -(-request.num_tokens // self.BS) - self.held.get(request.request_id, 0)
            if need > self.block_pool.get_num_free_blocks():
                return None
        n = request.num_computed_tokens + num_new_tokens
        need = max(0, -(-n // self.BS) - self.held.get(request.request_id, 0))
        if need > self.block_pool.get_num_free_blocks():
            return None
        self.held[request.request_id] = self.held.get(request.request_id, 0) + need
        return "blocks"


def _oc_req(rid, prompt, computed, out=0):
    r = FakeReq(rid, prompt, 1200, 0.0)
    r.num_computed_tokens, r._produced = computed, out
    r.num_tokens = prompt + out
    return r


def test_overcommit_admits_against_finishing_decodes_and_paces_prefill():
    kv = _FakeKV(300)
    dec = _oc_req("dec", 150_000, 150_000, 500)           # decoding summary owning 151 blocks
    kv.held["dec"] = 151
    pf = _oc_req("pf", 100_000, 40_000)                   # prefilling, holds 40, needs 60 more
    kv.held["pf"] = 40
    sched = types.SimpleNamespace(running=[dec, pf], kv_cache_manager=kv, max_model_len=262_144)
    assert slo.overcommit_credit(sched) == 151 - 60 - 2 * slo.OC_RESERVE
    new = _oc_req("new", 150_000, 0)                      # free = 109 < 150: vLLM's whole-ISL check refuses
    assert kv.allocate_slots(new, 8000, full_sequence_must_fit=True) is None
    slo.install_overcommit(kv, sched)
    assert kv.allocate_slots(new, 8000, full_sequence_must_fit=True) == "blocks"   # 150 <= 109 + 87
    assert kv.held["new"] == 8 and kv.block_pool.get_num_free_blocks() == 101       # chunk allocation is exact
    huge = _oc_req("huge", 260_000, 0)
    assert kv.allocate_slots(huge, 8000, full_sequence_must_fit=True) is None        # beyond the credit
    # pacing: 30 blocks free, 1 decode (reserve 2) -> the prefill may grow by 28 blocks only
    kv2 = _FakeKV(100)
    kv2.held.update({"dec": 40, "pf": 30})
    sched2 = types.SimpleNamespace(running=[dec, pf], kv_cache_manager=kv2, max_model_len=262_144)
    pf.num_computed_tokens = 30_000
    b = slo.pace_prefill(sched2, 1 + 60_000, [dec], [pf])
    assert b == 1 + 28_000
    assert slo.pace_prefill(sched2, 1 + 5_000, [dec], [pf]) == 1 + 5_000                # fits: unchanged


def test_unrecorded_first_token_is_charged_from_first_sighting():
    st = slo._State()
    a = FakeReq("a", 100_000, 10, 0.0)
    a.num_computed_tokens = 50_000
    b = FakeReq("b", 50_000, 128, 0.0)
    b.num_computed_tokens, b._produced = 50_000, 6                  # tokens observed, first time never recorded
    sched = types.SimpleNamespace(running=[a, b], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    slo.plan_step(st, sched, 10.0, 0.0)
    assert st.first["b"] == 10.0
    budget, _ = slo.plan_step(st, sched, 10.0 + 6 * slo.KAPPA * st.model.predict_decode(1, 0.05), 0.0)
    assert budget == 1                                               # slack spent -> decode-only


def test_decode_fit_ignores_stalls_and_tau_is_capped():
    m = slo.StepModel()
    for i in range(200):
        m.observe(0, 0.0, 1 + i % 8, 0.1 * (i % 5), 0.0115 + 0.0006 * (1 + i % 8) + 0.008 * 0.1 * (i % 5))
    for dt in (0.24, 1.2, 0.5, 0.9):                       # stalls
        for _ in range(3):
            m.observe(0, 0.0, 1, 0.0, dt)
    m._refit()
    assert m.predict_decode(1, 0.2) < 0.02
    st = slo._State()
    st.model.dec = [0.2, 0.0, 0.0]                          # polluted fit -> capped tau
    a = FakeReq("a", 100_000, 10, 0.0)
    a.num_computed_tokens = 50_000
    b = FakeReq("b", 50_000, 128, 0.0)
    b.num_computed_tokens, b._produced = 50_000, 3
    st.first["b"] = 10.0
    sched = types.SimpleNamespace(running=[a, b], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    budget, _ = slo.plan_step(st, sched, 10.0, 0.0)
    allow = (slo.KAPPA * slo.DEC_CAP_S * 2) * slo.SAFETY
    k = budget - 1
    assert st.model.predict(k, k * (0 + k / 2) / 1e9, 1, 0.05) <= allow + 1e-6


def test_kv_pressure_detects_blocked_next_document():
    kv = _FakeKV(300)
    dec = _oc_req("dec", 150_000, 150_000, 500)           # summary (max_tokens 1200) owning 151 blocks
    dec.sampling_params = types.SimpleNamespace(max_tokens=1200)
    kv.held["dec"] = 151
    pf = _oc_req("pf", 100_000, 40_000)                   # prefilling: needs 60 more; free = 109
    kv.held["pf"] = 40
    nxt = _oc_req("nxt", 80_000, 0)                       # next cold document: 80 blocks -> 140 > 109
    sched = types.SimpleNamespace(running=[dec, pf], waiting=[nxt], kv_cache_manager=kv, max_model_len=262_144)
    assert slo.kv_pressure(sched, [dec], [pf])
    sched.waiting = [_oc_req("small", 30_000, 0)]          # 60 + 30 <= 109: no pressure
    assert not slo.kv_pressure(sched, [dec], [pf])
    sched.waiting = [nxt]
    dec.sampling_params = types.SimpleNamespace(max_tokens=128)   # only short decodes: finishing them frees nothing
    assert not slo.kv_pressure(sched, [dec], [pf])


# ------------------------------------------------------------------------------------------- I-17 sibling reserve
def _sib_world(monkeypatch, free_blocks, leader_computed, hits=None):
    """Book of 74 blocks (BS 1000): leader prefilling its 74,500-token prompt, 3 siblings sharing 73 blocks, a second
    (overcommitted) prefill of another book, one decoding summary."""
    import sys
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.v1", types.ModuleType("vllm.v1"))
    req_mod = types.ModuleType("vllm.v1.request")
    req_mod.RequestStatus = types.SimpleNamespace(WAITING="WAITING")
    monkeypatch.setitem(sys.modules, "vllm.v1.request", req_mod)
    monkeypatch.setattr(slo, "SIB_RESERVE", True)
    slo._SIB_SEEN.clear()
    slo._SIB_STEP.update(ids=frozenset(), fails=0, until=0.0)
    slo._SIB_CACHE[0] = None
    kv = _FakeKV(1000)
    hits = hits or {}
    kv.get_num_cached_tokens = lambda r: hits.get(r.request_id, 0)
    book = list(range(100, 174))

    def mk(rid, prompt, computed, hashes, out=0):
        r = _oc_req(rid, prompt, computed, out)
        r.block_hashes, r.num_preemptions, r.status = hashes, 0, "WAITING"
        r.next_decode_eligible_step = 0
        return r
    leader = mk("leader", 74_500, leader_computed, book + [1])
    other = mk("other", 120_000, 20_000, list(range(500, 620)))
    dec = mk("dec", 100_000, 100_000, list(range(700, 800)), out=300)
    sibs = [mk(f"sib{i}", 73_900 + i, 0, book[:73] + [900 + i]) for i in range(3)]
    kv.held.update({"leader": -(-leader_computed // 1000), "other": 20, "dec": 101})
    kv.held["pad"] = kv.num_blocks - sum(kv.held.values()) - free_blocks
    sched = types.SimpleNamespace(running=[dec, leader, other], waiting=list(sibs), skipped_waiting=[],
                                  kv_cache_manager=kv, max_model_len=262_144, hash_block_size=1000,
                                  cache_config=types.SimpleNamespace(block_size=1000),
                                  max_num_scheduled_tokens=8192, current_step=7)
    return sched, kv, leader, other, dec, sibs


def test_sibling_reserve_counts_siblings_only_near_the_junction(monkeypatch):
    sched, kv, leader, other, dec, sibs = _sib_world(monkeypatch, free_blocks=40, leader_computed=30_000)
    assert slo.sibling_reserve(sched, now=0.0) == (0, {})            # leader 43K tokens before the junction
    leader.num_computed_tokens = 68_000                              # within SIB_NEAR of junction 73,000
    total, by_owner = slo.sibling_reserve(sched, now=1.0)
    per = 1 + slo.SIB_EXTRA                                          # 900..902 tokens -> 1 block + state pages
    assert total == 3 * per and by_owner == {id(leader): 3 * per}
    # cold waiting document and a started request are not siblings
    cold = _oc_req("cold", 90_000, 0)
    cold.block_hashes, cold.num_preemptions, cold.status = list(range(2000, 2090)), 0, "WAITING"
    sched.waiting.insert(0, cold)
    assert slo.sibling_reserve(sched, now=1.0)[0] == 3 * per


def test_sibling_reserve_paces_the_other_prefill_not_the_leader(monkeypatch):
    sched, kv, leader, other, dec, sibs = _sib_world(monkeypatch, free_blocks=20, leader_computed=68_000)
    per = 1 + slo.SIB_EXTRA
    # without the reserve the other prefill may take free - OC_RESERVE*decodes = 18 blocks
    monkeypatch.setattr(slo, "SIB_RESERVE", False)
    assert slo.pace_prefill(sched, 1 + 60_000, [dec], [other]) == 1 + 18_000
    monkeypatch.setattr(slo, "SIB_RESERVE", True)
    assert slo.pace_prefill(sched, 1 + 60_000, [dec], [other]) == 1 + (18 - 3 * per) * 1000
    # the leader is never charged for its own siblings: it may use every block to reach the junction
    assert slo.pace_prefill(sched, 1 + 6_500, [dec], [leader]) == 1 + 6_500
    # the overcommit credit for a new admission is reduced by the reserve
    monkeypatch.setattr(slo, "SIB_RESERVE", False)
    c0 = slo.overcommit_credit(sched)
    monkeypatch.setattr(slo, "SIB_RESERVE", True)
    assert slo.overcommit_credit(sched) == c0 - 3 * per


def test_sibling_reserve_expires_for_released_requests(monkeypatch):
    """Released siblings (GPU hit, no in-flight owner) hold the reserve for at most SIB_MAX_S each."""
    hits = {f"sib{i}": 73_000 for i in range(3)}
    sched, kv, leader, other, dec, sibs = _sib_world(monkeypatch, free_blocks=20, leader_computed=74_500, hits=hits)
    per = 1 + slo.SIB_EXTRA
    assert slo.sibling_reserve(sched, now=10.0) == (3 * per, {})
    assert slo.sibling_reserve(sched, now=10.0 + slo.SIB_MAX_S - 0.1)[0] == 3 * per
    assert slo.sibling_reserve(sched, now=10.0 + slo.SIB_MAX_S + 0.1)[0] == 0
    sched.waiting.clear()                                           # admitted: bookkeeping is dropped
    slo.sibling_reserve(sched, now=30.0)
    assert not slo._SIB_SEEN


def test_sibling_step_serves_ready_siblings_instead_of_the_long_prefill(monkeypatch):
    hits = {f"sib{i}": 73_000 for i in range(3)}
    sched, kv, leader, other, dec, sibs = _sib_world(monkeypatch, free_blocks=20, leader_computed=74_100, hits=hits)
    monkeypatch.setattr(slo, "SIB_BACKOFF_S", 0.0)                # this test repeats the same step: no back-off
    per = 1 + slo.SIB_EXTRA
    # leader has 400 tokens left (finishes this step), "other" is a long prefill: it sits the step out
    skip, budget = slo.sibling_step(sched, 1 + 3000)
    assert skip == [other] and budget == 1 + 3000                    # 400 + 901 + 902 + 903 > room 3000 -> room
    skip, budget = slo.sibling_step(sched, None)
    assert skip == [other] and budget == 1 + 400 + (901 + 902 + 903)
    # blocks for two siblings only
    kv.held["pad"] += 20 - (2 * per + slo.OC_RESERVE)
    skip, budget = slo.sibling_step(sched, None)
    assert skip == [other] and budget == 1 + 400 + 901 + 902
    # no block for any sibling, a decode-only plan, or nothing ready: the step stays as planned
    kv.held["pad"] += 2 * per
    assert slo.sibling_step(sched, 1 + 3000) == ([], 1 + 3000)
    kv.held["pad"] -= 2 * per
    assert slo.sibling_step(sched, 1) == ([], 1)
    hits.clear()
    assert slo.sibling_step(sched, 1 + 3000) == ([], 1 + 3000)
    # no long prefill running: nobody starves the waiting requests
    hits.update({f"sib{i}": 73_000 for i in range(3)})
    sched.running = [dec, leader]
    assert slo.sibling_step(sched, 1 + 3000) == ([], 1 + 3000)


# ------------------------------------------------------------------------- I-18 pacing without a running decode
def test_prefill_is_paced_by_free_blocks_when_no_decode_runs(monkeypatch):
    """The 160K-token recomputation of 2026-12-10: the last decode finished, its blocks were not back yet (deferred
    free), the lone prefill got a full chunk, the allocation failed and vLLM preempted the prefill itself."""
    st = slo._State()
    kv = _FakeKV(330)
    pf = _oc_req("pf", 208_000, 160_000)
    kv.held.update({"pf": 160, "finished-not-yet-freed": 167})          # 3 blocks free
    sched = types.SimpleNamespace(running=[pf], kv_cache_manager=kv, max_model_len=262_144)
    monkeypatch.setattr(slo, "SIB_RESERVE", False)
    # flag off: stock behaviour (no pacing without a decode)
    monkeypatch.setattr(slo, "OC_PACE_IDLE", False)
    assert slo.oc_must_pace(st, [], [pf], 10.0) is False
    # flag on: the chunk is cut to the 3 free blocks
    monkeypatch.setattr(slo, "OC_PACE_IDLE", True)
    assert slo.oc_must_pace(st, [], [pf], 10.0) is True
    assert slo.pace_prefill(sched, 8192, [], [pf]) == 3000
    # nothing free: empty steps for at most OC_IDLE_WAIT_S, then stock vLLM resolves it (deadlock safety)
    kv.held["finished-not-yet-freed"] = 170
    assert slo.pace_prefill(sched, 8192, [], [pf]) == 0
    st.oc_idle_t0 = 10.0
    assert slo.oc_must_pace(st, [], [pf], 10.0 + slo.OC_IDLE_WAIT_S - 0.1) is True
    before = slo.STATS["oc_idle_fallback"]
    assert slo.oc_must_pace(st, [], [pf], 10.0 + slo.OC_IDLE_WAIT_S + 0.1) is False
    assert slo.STATS["oc_idle_fallback"] == before + 1 and st.oc_idle_t0 is None
    # a running decode resets the wait and always paces (I-13); no prefill: nothing to pace
    dec = _oc_req("dec", 100_000, 100_000, out=5)
    st.oc_idle_t0 = 3.0
    assert slo.oc_must_pace(st, [dec], [pf], 99.0) is True and st.oc_idle_t0 is None
    assert slo.oc_must_pace(st, [dec], [], 99.0) is False


def test_sibling_reserve_is_evaluated_once_per_scheduler_step(monkeypatch):
    sched, kv, leader, other, dec, sibs = _sib_world(monkeypatch, free_blocks=40, leader_computed=68_000)
    slo._SIB_CACHE[0] = None
    calls = []
    real = kv.get_num_cached_tokens
    kv.get_num_cached_tokens = lambda r: (calls.append(r.request_id), real(r))[1]
    a = slo.sibling_reserve(sched)
    n = len(calls)
    assert n == 3 and slo.sibling_reserve(sched) == a and len(calls) == n       # same step: cached
    sched.current_step += 1
    assert slo.sibling_reserve(sched) == a and len(calls) == 2 * n               # next step: evaluated again
    slo._SIB_CACHE[0] = None


def test_sibling_step_backs_off_when_it_admits_nothing(monkeypatch):
    """vLLM stops admitting at the first waiting request that does not fit: a sibling step can admit nothing. The
    long prefill must not sit out forever."""
    hits = {f"sib{i}": 73_000 for i in range(3)}
    sched, kv, leader, other, dec, sibs = _sib_world(monkeypatch, free_blocks=20, leader_computed=74_100, hits=hits)
    before = slo.STATS["sib_backoff"]
    assert slo.sibling_step(sched, None)[0] == [other]            # sibling step 1
    assert slo.sibling_step(sched, None)[0] == [other]            # nothing was admitted: 1 failure, one more try
    assert slo.sibling_step(sched, None) == ([], None)            # 2 failures: back off
    assert slo.STATS["sib_backoff"] == before + 1
    assert slo.sibling_step(sched, None) == ([], None)            # still backing off
    slo._SIB_STEP["until"] = 0.0                                  # back-off over
    assert slo.sibling_step(sched, None)[0] == [other]
    sched.waiting = sibs[1:]                                      # progress: one sibling was admitted
    assert slo.sibling_step(sched, None)[0] == [other]
    sched.waiting = sibs[2:]
    assert slo.sibling_step(sched, None)[0] == [other] and slo._SIB_STEP["fails"] == 0


def test_victim_is_the_prefill_with_the_least_recompute_debt(monkeypatch):
    """vLLM preempts running[-1] on a failed allocation. With VICTIM_MIN_DEBT the last running request is the prefill
    that has computed the least, not the one with the most tokens left."""
    st = slo._State()
    big = FakeReq("big", 208_000, 10, 0.0)      # 108K computed, 100K left
    mid = FakeReq("mid", 100_000, 10, 0.0)      # 10K computed, 90K left
    sib = FakeReq("sib", 74_000, 10, 0.0)       # 73.5K computed (prefix hit), 500 left
    big.num_computed_tokens, mid.num_computed_tokens, sib.num_computed_tokens = 108_000, 10_000, 73_500
    sched = types.SimpleNamespace(running=[mid, big, sib], waiting=[], max_num_scheduled_tokens=8192,
                                  kv_cache_manager=None)
    monkeypatch.setattr(slo, "VICTIM_MIN_DEBT", False)
    slo.plan_step(st, sched, 0.0, 0.0)
    assert [r.request_id for r in sched.running] == ["sib", "mid", "big"]       # by tokens left: victim = big
    monkeypatch.setattr(slo, "VICTIM_MIN_DEBT", True)
    slo.plan_step(st, sched, 0.0, 0.0)
    assert [r.request_id for r in sched.running] == ["sib", "big", "mid"]       # victim = mid (10K tokens lost)


# the A100 80GB PCIe costs measured on 2026-12-10: decode-only step 13.6 ms + context, a step with prefill tokens pays
# a fixed ~45 ms (eager forward + per-step dequantization of the cached context)
_PCIE_DEC = (0.0136, 0.0004, 0.0101)
_PCIE_MIX = (0.045, 0.0727, 0.655, 0.0101)


def test_full_chunk_banking_keeps_the_tpot_invariant_and_saves_fixed_costs(monkeypatch):
    res = {}
    for bank in (False, True):
        monkeypatch.setattr(slo, "BANK", bank)
        tot, mixed = 0.0, 0
        for seed in range(3):
            info = {}
            done, true = _closed_loop(kappa=9.0, seed=seed, true_dec=_PCIE_DEC, true_mix=_PCIE_MIX, info=info)
            assert len(done) == 14
            worst = 0.0
            for r in done:
                d = true.predict_decode(1, r.num_prompt_tokens / 1e6)
                for k in range(1, len(r.times)):
                    worst = max(worst, (r.times[k] - r.times[0]) / max(k - 1, 1) / (9.0 * d))
            # without banking the first small steps are under-predicted by the prior (fixed cost 20 ms vs 45 ms
            # here) until the model has calibrated; with banking the first prefill steps are full chunks
            assert worst <= (1.02 if bank else 1.30), (bank, seed, worst)
            tot += info["t"]
            mixed += info.get("mixed", 0)
        res[bank] = (tot, mixed)
    # fewer steps pay the fixed cost and the same work finishes sooner
    assert res[True][1] < 0.5 * res[False][1], res
    assert res[True][0] < 0.95 * res[False][0], res


def test_banking_waits_for_a_full_chunk_then_spends(monkeypatch):
    monkeypatch.setattr(slo, "BANK", True)
    monkeypatch.setattr(slo, "KAPPA", 9.0)
    monkeypatch.setattr(slo, "KAPPA_MAX", 9.0)
    st = slo._State()
    st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    dec = FakeReq("dec", 100_000, 900, 0.0)
    dec.num_computed_tokens, dec._produced = 100_000, 2
    pf = FakeReq("pf", 150_000, 900, 0.0)
    pf.num_computed_tokens = 60_000
    sched = types.SimpleNamespace(running=[dec, pf], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    st.first["dec"] = 0.0
    before = slo.STATS["bank_steps"]
    step = st.model.predict_decode(1, 0.1)
    t, n_bank = step, 0
    while True:
        budget, _ = slo.plan_step(st, sched, t, t)
        if budget != 1:
            break
        n_bank += 1                                   # decode-only step: one more token, allowance grows
        dec._produced += 1
        t += step
        assert n_bank < 40
    assert 5 <= n_bank <= 20 and slo.STATS["bank_steps"] == before + n_bank
    assert budget - 1 >= 0.9 * 8191                   # then one (nearly) full chunk
    # a remainder smaller than the chunk does not wait for a full chunk's allowance
    st2 = slo._State()
    st2.model.dec, st2.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    pf.num_computed_tokens = 150_000 - 300
    dec._produced = 4
    st2.first["dec"] = 0.0
    budget, _ = slo.plan_step(st2, sched, 4 * step, 4 * step)
    assert budget == 1 + 300 or budget >= 301         # 300 tokens fit the allowance of 3 intervals: no banking


def test_banking_run_is_bounded(monkeypatch):
    monkeypatch.setattr(slo, "BANK", True)
    monkeypatch.setattr(slo, "BANK_MAX", 3)
    monkeypatch.setattr(slo, "KAPPA", 9.0)
    monkeypatch.setattr(slo, "KAPPA_MAX", 9.0)
    st = slo._State()
    st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    dec = FakeReq("dec", 100_000, 900, 0.0)
    dec.num_computed_tokens, dec._produced = 100_000, 3
    pf = FakeReq("pf", 150_000, 900, 0.0)
    pf.num_computed_tokens = 60_000
    sched = types.SimpleNamespace(running=[dec, pf], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    st.first["dec"] = 0.0
    # the allowance never grows here (time advances by tau per call): after BANK_MAX banking steps the small step runs
    tau = 9.0 * st.model.predict_decode(1, 0.1)
    out = []
    for i in range(5):
        dec._produced = 3 + i
        budget, _ = slo.plan_step(st, sched, 0.05 + tau * (1 + i), 0.0)
        out.append(budget)
    assert out[:3] == [1, 1, 1] and out[3] > 1, out


# ------------------------------------------------------------------------- S7 margin keeping (2026-12-10)
def test_ref_step_ratio_makes_kappa_a_multiple_of_the_reference_tpot(monkeypatch):
    """tau = kappa x REF_STEP_RATIO x own step: with ratio 0.85 no request ends above kappa x 0.85 x its own step,
    whatever it overlaps (v1.3.0: kappa 9.0-9.5 x own step = 10.0-11.7x the BF16 reference's TPOT)."""
    monkeypatch.setattr(slo, "BANK", True)
    monkeypatch.setattr(slo, "REF_STEP_RATIO", 0.85)
    for seed in range(3):
        done, true = _closed_loop(kappa=6.5, seed=seed, true_dec=_PCIE_DEC, true_mix=_PCIE_MIX)
        assert len(done) == 14
        worst = 0.0
        for r in done:
            d = true.predict_decode(1, r.num_prompt_tokens / 1e6)
            for k in range(1, len(r.times)):
                worst = max(worst, (r.times[k] - r.times[0]) / max(k - 1, 1) / (6.5 * 0.85 * d))
        assert worst <= 1.02, (seed, worst)


def test_step_cap_bounds_prefill_only_steps(monkeypatch):
    st = slo._State()
    st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    pf = FakeReq("pf", 210_000, 900, 0.0)
    pf.num_computed_tokens = 180_000
    sched = types.SimpleNamespace(running=[pf], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    assert slo.plan_step(st, sched, 1.0, 1.0) == (None, 0)                 # off: stock chunk
    full = st.model.predict(8192, 8192 * (180_000 + 4096) / 1e9, 0, 0.0)
    assert full > 1.2                                                      # a full chunk at 180K context
    monkeypatch.setattr(slo, "T_MAX_S", 0.8)
    budget, long_cap = slo.plan_step(st, sched, 1.0, 1.0)
    assert long_cap == 0 and slo.T_MAX_FLOOR <= budget < 8192
    assert st.model.predict(budget, budget * (180_000 + budget / 2) / 1e9, 0, 0.0) <= 0.8 + 1e-6
    # a chunk that already fits the cap is left alone
    pf.num_computed_tokens = 2_000
    assert slo.plan_step(st, sched, 1.0, 1.0) == (None, 0)
    # the floor: a cap the model cannot meet does not produce tiny steps
    monkeypatch.setattr(slo, "T_MAX_S", 0.05)
    pf.num_computed_tokens = 180_000
    assert slo.plan_step(st, sched, 1.0, 1.0)[0] == slo.T_MAX_FLOOR


def test_step_cap_is_the_banking_target_when_a_decode_runs(monkeypatch):
    """With a decode running the cap lowers the chunk banking saves for: no endless banking for a chunk the cap forbids."""
    monkeypatch.setattr(slo, "BANK", True)
    monkeypatch.setattr(slo, "KAPPA", 6.0)
    monkeypatch.setattr(slo, "KAPPA_MAX", 6.0)
    monkeypatch.setattr(slo, "T_MAX_S", 0.6)
    st = slo._State()
    st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    dec = FakeReq("dec", 100_000, 900, 0.0)
    dec.num_computed_tokens, dec._produced = 100_000, 2
    pf = FakeReq("pf", 210_000, 900, 0.0)
    pf.num_computed_tokens = 150_000
    sched = types.SimpleNamespace(running=[dec, pf], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    st.first["dec"] = 0.0
    step = st.model.predict_decode(1, 0.1)
    t, n_bank = step, 0
    while True:
        budget, _ = slo.plan_step(st, sched, t, t)
        if budget != 1:
            break
        n_bank += 1
        dec._produced += 1
        t += step
        assert n_bank <= slo.BANK_MAX
    n = budget - 1
    assert slo.T_MAX_FLOOR <= n < 8191
    assert st.model.predict(n, n * (150_000 + n / 2) / 1e9, 1, 0.1) <= 0.6 + 1e-6
    assert n_bank < slo.BANK_MAX                                           # spent because the capped chunk was covered


def test_ready_first_serves_cached_requests_before_the_banked_chunk(monkeypatch):
    hits = {f"sib{i}": 73_000 for i in range(3)}
    sched, kv, leader, other, dec, sibs = _sib_world(monkeypatch, free_blocks=20, leader_computed=74_500, hits=hits)
    sched.running = [dec, other]                       # the book's prefix is cached; "other" is a long cold prefill
    monkeypatch.setattr(slo, "BANK", True)
    monkeypatch.setattr(slo, "KAPPA", 6.0)
    monkeypatch.setattr(slo, "KAPPA_MAX", 6.0)
    monkeypatch.setattr(slo, "SIB_BACKOFF_S", 0.0)
    dec._produced = 12

    def plan(ready_first):
        monkeypatch.setattr(slo, "READY_FIRST", ready_first)
        st = slo._State()
        st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
        st.first["dec"] = 0.0
        tau = 6.0 * st.model.predict_decode(1, 0.1)
        now = 11 * tau - 0.6                           # 0.6 s of allowance: a 2.7K-token step fits, a full chunk not
        return slo.plan_step(st, sched, now, now)

    before = slo.STATS["ready_first_steps"]
    budget, _ = plan(False)
    assert budget == 1                                 # v1.3.0: decode-only, banking for the full chunk
    budget, _ = plan(True)
    need = 901 + 902 + 903
    assert budget == 1 + need and slo.STATS["ready_first_steps"] == before + 1
    skip, b2 = slo.sibling_step(sched, budget)         # and the sibling step takes exactly this budget
    assert skip == [other] and b2 == 1 + need
    # no free block for a ready request -> banking as before (the small budget must not go to the long prefill)
    kv.held["pad"] += 20
    assert plan(True)[0] == 1
    kv.held["pad"] -= 20
    # sibling steps in back-off -> banking as before
    slo._SIB_STEP["until"] = 1e18
    assert plan(True)[0] == 1
    slo._SIB_STEP["until"] = 0.0


def test_overload_stage_lets_kappa_follow_the_projected_ttft_ratio(monkeypatch):
    """S7 overload stage: below KAPPA_MAX nothing changes; above it kappa equals the projected TTFT ratio of the
    queue, capped by KAPPA_EMERG (the TPOT margin is spent only when TTFT has already lost as much)."""
    monkeypatch.setattr(slo, "KAPPA", 3.5)
    monkeypatch.setattr(slo, "KAPPA_MAX", 6.5)
    monkeypatch.setattr(slo, "TTFT_TARGET", 4.0)
    st = slo._State()
    st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    dec = FakeReq("dec", 100_000, 900, 0.0)
    dec.num_computed_tokens, dec._produced = 100_000, 2
    st.first["dec"] = 0.0

    def kappa_for(waited_s, emerg):
        monkeypatch.setattr(slo, "KAPPA_EMERG", emerg)
        pf = FakeReq("pf", 120_000, 900, 100.0 - waited_s)
        pf.num_computed_tokens = 0
        sched = types.SimpleNamespace(running=[dec, pf], waiting=[], max_num_scheduled_tokens=8192,
                                      kv_cache_manager=None)
        slo.plan_step(st, sched, 100.0, 100.0)
        return st.kappa

    single = st.model.prefill_time(0, 120_000, 8192)
    assert kappa_for(0.0, 8.0) == 3.5                                   # projected ratio 1: no pressure
    assert kappa_for(4 * single, 8.0) == 6.5                            # ratio 5: the normal maximum, stage not entered
    assert abs(kappa_for(6.2 * single, 8.0) - 7.2) < 0.05               # ratio 7.2: kappa follows it
    assert kappa_for(20 * single, 8.0) == 8.0                           # capped
    assert kappa_for(20 * single, 0.0) == 6.5                           # stage off (default): v1.3.1 margin behaviour


def test_sprint_guard_never_pauses_a_decode_beyond_its_allowance(monkeypatch):
    """S7 sprint guard: an exclusive sprint step only while every other decode can afford the pause; otherwise the
    step decodes every running decode (no prefill). Guard off = v1.3.0 (the pause is taken unconditionally)."""
    monkeypatch.setattr(slo, "SPRINT_N", 128)
    monkeypatch.setattr(slo, "SPRINT_T", 2.5)
    monkeypatch.setattr(slo, "KAPPA", 3.5)
    monkeypatch.setattr(slo, "KAPPA_MAX", 3.5)
    st = slo._State()
    st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    cold = FakeReq("cold", 200_000, 1200, 0.0)
    summ = FakeReq("summ", 70_000, 1200, 0.0)
    summ.num_computed_tokens, summ._produced = 70_000, 3              # a long answer that has just started
    blank = FakeReq("blank", 70_100, 128, 0.0)
    blank.num_computed_tokens, blank._produced = 70_100, 1
    summ.sampling_params = types.SimpleNamespace(max_tokens=1200)
    blank.sampling_params = types.SimpleNamespace(max_tokens=128)
    sched = types.SimpleNamespace(running=[cold, summ, blank], waiting=[], max_num_scheduled_tokens=8192,
                                  kv_cache_manager=None)
    step = st.model.predict_decode(1, 0.07)
    st.first["blank"] = 10.0

    # the summary is 1 s behind its target (2 intervals in 1.0 s): it cannot afford a pause
    st.first["summ"] = 9.0
    monkeypatch.setattr(slo, "SPRINT_GUARD", False)
    assert slo.plan_step(st, sched, 10.0, 10.0) == (1, 0) and sched.running[0] is blank       # v1.3.0: paused anyway
    monkeypatch.setattr(slo, "SPRINT_GUARD", True)
    n0 = slo.STATS["sprint_shared_steps"]
    sched.running = [cold, summ, blank]
    assert slo.plan_step(st, sched, 10.0, 10.0) == (2, 0)                                     # both decodes, no prefill
    assert set(map(id, sched.running[:2])) == {id(summ), id(blank)} and sched.running[2] is cold
    assert slo.STATS["sprint_shared_steps"] == n0 + 1

    # the summary is ahead of its target (allowance > one sprint step): the sprint stays exclusive
    summ._produced = 300
    st.first["summ"] = 10.0 - 299 * step
    sched.running = [cold, summ, blank]
    assert slo.plan_step(st, sched, 10.0, 10.0) == (1, 0) and sched.running[0] is blank
    assert slo.STATS["sprint_shared_steps"] == n0 + 1


def test_parity_keeps_kappa_equal_to_the_projected_ttft_ratio(monkeypatch):
    """S8 margin parity: kappa = clamp(projected worst TTFT ratio, KAPPA, KAPPA_MAX). The S7 law reaches KAPPA_MAX at a
    projected ratio of TTFT_TARGET (6.5 at 4x); parity never spends more TPOT margin than TTFT has already lost."""
    monkeypatch.setattr(slo, "KAPPA", 3.0)
    monkeypatch.setattr(slo, "KAPPA_MAX", 6.0)
    monkeypatch.setattr(slo, "TTFT_TARGET", 4.0)
    monkeypatch.setattr(slo, "REF_STEP_RATIO", 0.85)
    monkeypatch.setattr(slo, "KAPPA_PARITY", True)
    monkeypatch.setattr(slo, "PARITY_DUTY", False)
    st = slo._State()
    st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    dec = FakeReq("dec", 100_000, 900, 0.0)
    dec.num_computed_tokens, dec._produced = 100_000, 2
    st.first["dec"] = 0.0

    def kappa_for(waited_s):
        pf = FakeReq("pf", 120_000, 900, 100.0 - waited_s)
        pf.num_computed_tokens = 0
        sched = types.SimpleNamespace(running=[dec, pf], waiting=[], max_num_scheduled_tokens=8192,
                                      kv_cache_manager=None)
        slo.plan_step(st, sched, 100.0, 100.0)
        return st.kappa

    single = st.model.prefill_time(0, 120_000, 8192)
    assert kappa_for(0.0) == 3.0                                  # projected ratio 1: the floor
    assert kappa_for(1.5 * single) == 3.0                         # ratio 2.5: still below the floor
    assert abs(kappa_for(3.0 * single) - 4.0) < 0.02              # ratio 4.0 -> kappa 4.0 (S7 law: 6.5)
    assert abs(kappa_for(4.2 * single) - 5.2) < 0.02
    assert kappa_for(9.0 * single) == 6.0                         # capped: beyond this only TTFT grows
    monkeypatch.setattr(slo, "KAPPA_PARITY", False)
    assert abs(kappa_for(3.0 * single) - 6.0) < 1e-9              # the S7 law at the same point


def test_parity_duty_projects_the_queue_at_the_prefill_duty_cycle(monkeypatch):
    """With a long decode running the queue advances only in the share of each tau the decode leaves:
    1 - 1/(kappa x REF_STEP_RATIO). The projection is stretched by it (kappa of the previous step), so kappa rises
    before the waiting time has accumulated; without a long decode nothing is stretched."""
    monkeypatch.setattr(slo, "KAPPA", 3.0)
    monkeypatch.setattr(slo, "KAPPA_MAX", 6.0)
    monkeypatch.setattr(slo, "REF_STEP_RATIO", 0.85)
    monkeypatch.setattr(slo, "KAPPA_PARITY", True)
    monkeypatch.setattr(slo, "PARITY_DUTY", True)
    single = slo.StepModel().prefill_time(0, 120_000, 8192)

    def kappa_for(long_decode):
        st = slo._State()
        st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
        dec = FakeReq("dec", 100_000, 900, 0.0)
        dec.num_computed_tokens, dec._produced = 100_000, 2
        dec.sampling_params = types.SimpleNamespace(max_tokens=1200 if long_decode else 64)
        st.first["dec"] = 0.0
        pf = FakeReq("pf", 120_000, 900, 100.0 - 2.5 * st.model.prefill_time(0, 120_000, 8192))
        sched = types.SimpleNamespace(running=[dec, pf], waiting=[], max_num_scheduled_tokens=8192,
                                      kv_cache_manager=None)
        slo.plan_step(st, sched, 100.0, 100.0)
        return st.kappa

    k_short, k_long = kappa_for(False), kappa_for(True)
    assert abs(k_short - 3.5) < 0.05                               # waited 2.5 + own prefill 1.0, no stretch
    stretch = 1.0 / (1.0 - 1.0 / (3.0 * 0.85))                     # previous kappa = the floor
    assert abs(k_long - (2.5 + stretch)) < 0.05 and k_long > k_short
    assert single > 0


def test_parity_never_exceeds_kappa_max_times_the_reference_step(monkeypatch):
    """Closed loop with parity on: whatever the queue, no request's mean TPOT exceeds KAPPA_MAX x REF_STEP_RATIO x its
    own batch-1 step at any stopping point (the bound that makes the worst TPOT ratio a config constant)."""
    monkeypatch.setattr(slo, "BANK", True)
    monkeypatch.setattr(slo, "REF_STEP_RATIO", 0.85)
    monkeypatch.setattr(slo, "KAPPA_PARITY", True)
    for seed in range(3):
        before = slo.STATS["parity_steps"]
        done, true = _closed_loop(kappa=6.0, seed=seed, true_dec=_PCIE_DEC, true_mix=_PCIE_MIX, kappa_floor=3.0)
        assert len(done) == 14
        assert slo.STATS["parity_steps"] > before          # the law was in force (kappa above the floor)
        worst = 0.0
        for r in done:
            d = true.predict_decode(1, r.num_prompt_tokens / 1e6)
            for k in range(1, len(r.times)):
                worst = max(worst, (r.times[k] - r.times[0]) / max(k - 1, 1) / (6.0 * 0.85 * d))
        assert worst <= 1.02, (seed, worst)


def test_late_binding_defers_the_plan_while_a_long_step_is_in_flight(monkeypatch):
    """S9: vLLM plans step k+1 at the start of step k, so an arrival during k waits for k and k+1. With DEFER_S the
    plan is deferred (empty step) while the step in flight has more than DEFER_S left; short (decode-only) steps keep
    the overlapped pipeline; off by default."""
    st = slo._State()
    st.last_update = 100.0
    st.pending.append((object(), 100.001, (7616, 1.0, 0, 0.0), 0.90, ()))      # a 0.9 s chunk launched at t=100.001
    monkeypatch.setattr(slo, "DEFER_S", 0.0)
    assert not slo.defer_next_step(st, 100.002)                                # default: stock behaviour
    monkeypatch.setattr(slo, "DEFER_S", 0.1)
    assert slo.defer_next_step(st, 100.002)                                    # 0.9 s left: do not plan k+1 yet
    assert slo.defer_next_step(st, 100.70)                                     # 0.2 s left
    assert not slo.defer_next_step(st, 100.85)                                 # 0.05 s left: plan now (overlap kept)
    st.pending.clear()
    st.pending.append((object(), 100.001, (0, 0.0, 2, 0.1), 0.016, ("a", "b")))  # a decode-only step
    assert not slo.defer_next_step(st, 100.002)
    st.pending.clear()
    assert not slo.defer_next_step(st, 100.002)                                # nothing in flight


def test_late_binding_measures_the_step_from_its_own_launch_after_an_idle_period(monkeypatch):
    """After an idle period last_update is old: the first step in flight started when it was scheduled, not when
    the previous step ended (otherwise the first chunk of a burst would never be deferred behind)."""
    monkeypatch.setattr(slo, "DEFER_S", 0.1)
    st = slo._State()
    st.last_update = 40.0                                                     # idle for a minute
    st.pending.append((object(), 100.0, (7616, 0.03, 0, 0.0), 0.60, ()))
    assert abs(st.inflight_remaining(100.1) - 0.5) < 1e-9
    assert slo.defer_next_step(st, 100.1)
    # an empty (deferred) step in flight behind it adds nothing
    st.pending.append((object(), 100.1, (0, 0.0, 0, 0.0), 0.0, ()))
    assert abs(st.inflight_remaining(100.3) - 0.3) < 1e-9


def test_decode_ref_ignores_decode_steps_booked_with_a_chunk_launch(monkeypatch):
    """S10: the TPOT target is a multiple of the batch-1 decode step. Decode-only steps booked together with the
    launch of the next prefill chunk (0.1-0.15 s) raise the least-squares fit when they are frequent; the lower
    quartile of the observations does not move, and the target follows it."""
    true = lambda n, c: 0.0130 + 0.00044 * n + 0.0126 * c          # A100 80GB PCIe, 2026-12-10
    m = slo.StepModel()
    for i in range(200):
        n, c = 1 + i % 2, 0.15
        m.observe(0, 0.0, n, c, 0.13 if i % 5 < 2 else true(n, c))   # 40% of the decode-only steps carry a launch
    m._refit()
    assert m.predict_decode(1, 0.15) > 1.5 * true(1, 0.15)          # the defect: the fit is a mean
    monkeypatch.setattr(slo, "DEC_REF_Q", 0.0)
    assert m.decode_ref(0.15) == m.predict_decode(1, 0.15)          # off = the fit alone (rc4 and before)
    monkeypatch.setattr(slo, "DEC_REF_Q", 0.25)
    m._refit()
    assert 0.9 * true(1, 0.15) <= m.decode_ref(0.15) <= 1.05 * true(1, 0.15)
    # the target (tau) follows the robust step
    monkeypatch.setattr(slo, "REF_STEP_RATIO", 0.85)
    st = slo._State()
    st.model = m
    st.kappa = 6.0
    r = FakeReq("r", 150_000, 1200, 0.0)
    r.num_computed_tokens, r._produced = 150_000, 10
    st.first["r"] = 0.0
    _, tau, _, _ = slo.decode_allowance(st, r, 1.0, 1.0, m)
    assert tau <= 6.0 * 0.85 * 1.05 * true(1, 0.15)                 # <= 5.4x the true step (fit alone: capped at 0.04 s)


def test_decode_ref_stays_at_the_fit_when_the_steps_are_undisturbed(monkeypatch):
    monkeypatch.setattr(slo, "DEC_REF_Q", 0.25)
    m = slo.StepModel()
    import random
    rnd = random.Random(3)
    for i in range(300):
        n, c = 1 + i % 3, 0.05 * (i % 6)
        m.observe(0, 0.0, n, c, (0.0130 + 0.00044 * n + 0.0126 * c) * rnd.gauss(1.0, 0.03))
    m._refit()
    for c in (0.0, 0.1, 0.29):
        fit, ref = m.predict_decode(1, c), m.decode_ref(c)
        assert 0.93 * fit <= ref <= fit, (c, fit, ref)              # a few percent below the mean, never above
    few = slo.StepModel()
    for _ in range(8):
        few.observe(0, 0.0, 1, 0.0, 0.5)
    few._refit()
    assert few.dec_scale is None and few.decode_ref(0.0) == few.predict_decode(1, 0.0)   # too few observations


def test_sprint_guard_counts_the_step_that_decodes_the_paused_request(monkeypatch):
    """S10: a decode left out of an exclusive sprint step gets its next token from the step after it. With
    SPRINT_GUARD_NEXT the allowance must cover both steps; without it (rc4) the sprint step alone."""
    monkeypatch.setattr(slo, "SPRINT_N", 128)
    monkeypatch.setattr(slo, "SPRINT_T", 2.5)
    monkeypatch.setattr(slo, "KAPPA", 3.5)
    monkeypatch.setattr(slo, "KAPPA_MAX", 3.5)
    monkeypatch.setattr(slo, "SPRINT_GUARD", True)
    monkeypatch.setattr(slo, "MARGIN_S", 0.0)
    monkeypatch.setattr(slo, "SAFETY", 1.0)
    st = slo._State()
    st.model.dec, st.model.mix = list(_PCIE_DEC), list(_PCIE_MIX)
    summ = FakeReq("summ", 70_000, 1200, 0.0)
    summ.num_computed_tokens, summ._produced = 70_000, 2
    blank = FakeReq("blank", 70_100, 128, 0.0)
    blank.num_computed_tokens, blank._produced = 70_100, 1
    summ.sampling_params = types.SimpleNamespace(max_tokens=1200)
    blank.sampling_params = types.SimpleNamespace(max_tokens=128)
    st.first["blank"] = 10.0
    m = st.model
    t_sp = m.predict_decode(1, 0.0701)
    t_next = m.predict_decode(2, 0.1401)
    tau = slo.decode_allowance(st, summ, 10.0, 10.0, m)[1]
    # allowance of the summary = 1.5 sprint steps: covers the sprint step, not the sprint step plus its own
    st.first["summ"] = 10.0 - (tau * 1 - 1.5 * t_sp)
    assert t_sp < slo.decode_allowance(st, summ, 10.0, 10.0, m)[0] < t_sp + t_next
    sched = types.SimpleNamespace(running=[summ, blank], waiting=[], max_num_scheduled_tokens=8192, kv_cache_manager=None)
    monkeypatch.setattr(slo, "SPRINT_GUARD_NEXT", False)
    assert slo.plan_step(st, sched, 10.0, 10.0) == (1, 0) and sched.running[0] is blank       # rc4: exclusive
    monkeypatch.setattr(slo, "SPRINT_GUARD_NEXT", True)
    sched.running = [summ, blank]
    assert slo.plan_step(st, sched, 10.0, 10.0) == (2, 0)                                     # shared: both decode


class _WQ(list):
    def remove_requests(self, reqs):
        for r in reqs:
            self.remove(r)

    def prepend_request(self, r):
        self.insert(0, r)


def _shed_world(monkeypatch, reqs, running=(), now=1000.0):
    """Waiting cold documents with a linear prefill model (1 s per 1,000 tokens): single run of n tokens = n / 1000 s,
    bound = arrival + 10 x that."""
    monkeypatch.setattr(slo, "EDF_SHED", True)
    monkeypatch.setattr(slo, "EDF_FACTOR", 10.0)
    monkeypatch.setattr(slo, "SHED_FACTOR", 10.0)
    st = slo._State()
    st.model = types.SimpleNamespace(prefill_time=lambda start, n, b: n / 1000.0)
    q = _WQ(reqs)
    sched = types.SimpleNamespace(waiting=q, running=list(running), max_num_scheduled_tokens=8192,
                                  hash_block_size=1000, kv_cache_manager=None)
    changed = slo.edf_reorder(st, sched, 0.0, now)
    return [r.request_id for r in q], changed


def _doc(rid, tokens, due_in, now=1000.0, doc=None, shared=None):
    """A waiting cold request whose 10x bound ends `due_in` seconds from now."""
    n_h = tokens // 1000
    d = rid if doc is None else doc
    hashes = [(d, i) for i in range(n_h if shared is None else shared)] + [(rid, i) for i in range(n_h)][:n_h - (shared or n_h)]
    return types.SimpleNamespace(request_id=rid, num_prompt_tokens=tokens, num_computed_tokens=0, status="WAITING",
                                 arrival_time=now + due_in - 10 * tokens / 1000.0, block_hashes=hashes,
                                 sampling_params=types.SimpleNamespace(max_tokens=1200))


def test_shed_order_is_the_edf_order_while_every_bound_is_reachable(monkeypatch):
    n0 = slo.STATS["shed_reorders"]
    order, _ = _shed_world(monkeypatch, [_doc("c", 6_000, 30), _doc("a", 10_000, 10), _doc("b", 6_000, 16)])
    assert order == ["a", "b", "c"]                                  # 10 s, 16 s, 22 s: all within their bounds
    assert slo.STATS["shed_reorders"] == n0


def test_shed_order_keeps_the_largest_set_that_can_meet_its_bound(monkeypatch):
    """Moore-Hodgson: EDF (a, b, c) ends at 10, 16, 22 s against bounds 10, 12, 16 s: b and c are lost behind a.
    Without a they end at 6 and 12 s: two requests within the bound instead of one."""
    reqs = [_doc("a", 10_000, 10), _doc("b", 6_000, 12), _doc("c", 6_000, 16)]
    n0 = slo.STATS["shed_reorders"]
    order, changed = _shed_world(monkeypatch, list(reqs))
    assert order == ["b", "c", "a"] and changed
    assert slo.STATS["shed_reorders"] == n0 + 1
    monkeypatch.setattr(slo, "EDF_SHED", False)                      # off: the EDF order of v1.3.x
    q = _WQ(list(reqs))
    st = slo._State()
    st.model = types.SimpleNamespace(prefill_time=lambda start, n, b: n / 1000.0)
    slo.edf_reorder(st, types.SimpleNamespace(waiting=q, running=[], max_num_scheduled_tokens=8192), 0.0, 1000.0)
    assert [r.request_id for r in q] == ["a", "b", "c"]


def test_shed_order_moves_a_document_that_has_lost_its_bound_behind_the_others(monkeypatch):
    order, _ = _shed_world(monkeypatch, [_doc("lost", 60_000, 20), _doc("y", 20_000, 100), _doc("z", 20_000, 110)])
    assert order == ["y", "z", "lost"]                               # 60 s of prefill against 20 s left
    # the same documents with time for all three: EDF
    order, _ = _shed_world(monkeypatch, [_doc("lost", 60_000, 60), _doc("y", 20_000, 100), _doc("z", 20_000, 110)])
    assert order == ["lost", "y", "z"]


def test_shed_slack_keeps_a_document_that_is_late_by_less_than_the_slack(monkeypatch):
    """S13: EDF (a, b, c) ends at 10, 16, 22 s against bounds 10, 15.5, 100 s. b's own bound is 10 x 6 s = 60 s, so
    it is predicted 0.5 s = 0.8% beyond it: with zero slack a goes behind the others (rc8), with 5% slack the
    prediction is not trusted that far and the EDF order stays. Far beyond the bound the slack changes nothing."""
    reqs = [_doc("a", 10_000, 10), _doc("b", 6_000, 15.5), _doc("c", 6_000, 100)]
    monkeypatch.setattr(slo, "SHED_SLACK", 0.0)
    assert _shed_world(monkeypatch, list(reqs))[0] == ["b", "c", "a"]
    monkeypatch.setattr(slo, "SHED_SLACK", 0.05)
    n0 = slo.STATS["shed_reorders"]
    assert _shed_world(monkeypatch, list(reqs))[0] == ["a", "b", "c"]
    assert slo.STATS["shed_reorders"] == n0
    order, _ = _shed_world(monkeypatch, [_doc("lost", 60_000, 20), _doc("y", 20_000, 100), _doc("z", 20_000, 110)])
    assert order == ["y", "z", "lost"]                               # 40 s late against a 600 s bound x 5% = 30 s


def test_shed_order_counts_the_prefill_in_flight(monkeypatch):
    run = types.SimpleNamespace(request_id="run", num_prompt_tokens=50_000, num_computed_tokens=20_000,
                                sampling_params=types.SimpleNamespace(max_tokens=1200))
    reqs = lambda: [_doc("a", 10_000, 35), _doc("b", 6_000, 42)]
    assert _shed_world(monkeypatch, reqs())[0] == ["a", "b"]         # idle GPU: 10 s and 16 s
    assert _shed_world(monkeypatch, reqs(), running=[run])[0] == ["b", "a"]   # 30 s in flight: a ends at 40 > 35


def test_shed_order_weighs_a_document_by_the_requests_that_wait_for_it(monkeypatch):
    """A book with five waiting questions and a single document: the single one leaves although it is shorter (GPU
    time per request). The questions keep their slots relative to each other."""
    book = [_doc("book", 10_000, 12)] + [_doc(f"q{i}", 10_000, 14 + i, doc="book", shared=9) for i in range(5)]
    single = _doc("single", 8_000, 9)
    order, _ = _shed_world(monkeypatch, [single] + book)             # EDF: single (8 s), book 18 s > 12 s
    assert order == ["book", "q0", "q1", "q2", "q3", "q4", "single"]
    # two single documents of the same sizes: the longer one leaves (plain Moore-Hodgson)
    order, _ = _shed_world(monkeypatch, [_doc("single", 8_000, 9), _doc("other", 10_000, 12)])
    assert order == ["single", "other"]


def test_shed_order_never_moves_back_a_document_that_has_waited_long(monkeypatch):
    monkeypatch.setattr(slo, "SHED_MAX_WAIT_S", 900.0)
    old = _doc("old", 10_000, -850)                                  # arrived 950 s ago, bound long gone
    order, _ = _shed_world(monkeypatch, [old, _doc("b", 6_000, 12), _doc("c", 6_000, 20)])
    assert order[0] == "old"                                         # served next; b (16 s > 12 s) leaves, c stays
    assert order == ["old", "c", "b"]
    young = _doc("young", 10_000, -50)                               # lost, but has waited only 150 s
    order, _ = _shed_world(monkeypatch, [young, _doc("b", 6_000, 12), _doc("c", 6_000, 20)])
    assert order == ["b", "c", "young"]


def test_shed_order_error_keeps_the_edf_order(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("x")
    monkeypatch.setattr(slo, "shed_order", boom)
    n0 = slo.STATS["shed_errors"]
    order, _ = _shed_world(monkeypatch, [_doc("b", 6_000, 12), _doc("a", 10_000, 10), _doc("c", 6_000, 16)])
    assert order == ["a", "b", "c"] and slo.STATS["shed_errors"] == n0 + 1


def test_shed_order_on_equal_documents_moves_the_one_found_late(monkeypatch):
    """Equal documents (ties in GPU time per request): the one whose bound cannot be met leaves, not an earlier one
    that is still on time."""
    reqs = [_doc(f"d{i}", 10_000, 12 + 9 * i) for i in range(4)]      # bounds 12, 21, 30, 39 s; ends 10, 20, 30, 40 s
    order, _ = _shed_world(monkeypatch, reqs)
    assert order == ["d0", "d1", "d2", "d3"]                           # d3 is late and already last: nothing moves
    reqs = [_doc("d0", 10_000, 12), _doc("d1", 10_000, 19), _doc("d2", 10_000, 30), _doc("d3", 10_000, 40)]
    order, _ = _shed_world(monkeypatch, reqs)                          # d1 ends at 20 > 19: d1 leaves, d0 stays
    assert order == ["d0", "d2", "d3", "d1"]


def test_shed_order_compares_block_hashes_once_per_pair(monkeypatch):
    from hermes.scheduler import prefix_defer
    calls = []
    real = prefix_defer.shared_hash_blocks
    monkeypatch.setattr(prefix_defer, "shared_hash_blocks", lambda a, b: calls.append(1) or real(a, b))
    monkeypatch.setattr(slo, "EDF_SHED", True)
    st = slo._State()
    st.model = types.SimpleNamespace(prefill_time=lambda start, n, b: n / 1000.0)
    book = [_doc("book", 10_000, 12)] + [_doc(f"q{i}", 10_000, 14 + i, doc="book", shared=9) for i in range(5)]
    for _ in range(3):
        sched = types.SimpleNamespace(waiting=_WQ(list(book)), running=[], max_num_scheduled_tokens=8192,
                                      hash_block_size=1000, kv_cache_manager=None)
        slo.shed_order(st, sched, list(sched.waiting), list(range(6)), 0.0, 1000.0)
    assert len(calls) == 5 and len(st.shed_shared) == 5


def test_s12_tpot_target_is_a_multiple_of_the_reference_tpot_of_the_request(monkeypatch):
    """Official definition (2026-12-10): the reference is the uncapped baseline, per request, cold. tau = kappa x the
    reference's TPOT at this request's context, scaled by how our own measured step relates to the calibration."""
    monkeypatch.setattr(slo, "REF_DEC0", 0.01186)
    monkeypatch.setattr(slo, "REF_DEC_CTX", 0.01986)
    monkeypatch.setattr(slo, "OWN_CAL0", 0.01344)
    monkeypatch.setattr(slo, "OWN_CAL_CTX", 0.0126)
    monkeypatch.setattr(slo, "REF_STEP_RATIO", 0.85)                 # ignored once the reference model is set
    assert abs(slo.ref_ratio(0.071) - 13.27 / 14.33) < 0.005 and abs(slo.ref_ratio(0.208) - 15.99 / 16.06) < 0.005
    st = slo._State()
    st.kappa = 6.0
    for c, ref_ms in ((71_000, 13.27), (208_000, 15.99)):
        # on the calibration GPU our measured step is the calibration step: tau = 6 x the reference TPOT
        st.model.dec = [0.0130, 0.00044, 0.0126]
        r = FakeReq("r", c, 1200, 0.0)
        r.num_computed_tokens, r._produced = c, 10
        st.first["r"] = 0.0
        tau = slo.decode_allowance(st, r, 1.0, 1.0, st.model)[1]
        assert abs(tau - 6.0 * ref_ms / 1000) < 0.0008, (c, tau)
        # a GPU on which every step is 20% slower: the reference is 20% slower too
        st.model.dec = [1.2 * v for v in (0.0130, 0.00044, 0.0126)]
        tau = slo.decode_allowance(st, r, 1.0, 1.0, st.model)[1]
        assert abs(tau - 1.2 * 6.0 * ref_ms / 1000) < 0.001, (c, tau)
    monkeypatch.setattr(slo, "REF_DEC0", 0.0)                        # off: S7's constant
    assert slo.ref_ratio(0.1) == 0.85


def test_s12_ttft_deadlines_are_multiples_of_the_reference_cold_ttft(monkeypatch):
    """REF_PF_RATIO scales the single-run time of every TTFT deadline: a document that would miss 10x our own prefill
    but meets 10x the (slower) reference's cold TTFT is not moved back."""
    reqs = lambda: [_doc("a", 10_000, 10), _doc("b", 6_000, 12), _doc("c", 6_000, 16)]
    assert _shed_world(monkeypatch, reqs())[0] == ["b", "c", "a"]
    monkeypatch.setattr(slo, "REF_PF_RATIO", 1.2)                    # bounds 20% later: 30 / 24 / 28 s from now
    order, _ = _shed_world(monkeypatch, reqs())
    assert order == ["b", "c", "a"]                                  # deadline order b (24) c (28) a (30); 6, 12, 22 s: all met


def test_s12_ref_abs_paces_at_the_reference_line_whatever_the_own_step(monkeypatch):
    """REF_ABS (speculative decoding: the own step is not a one-token step): tau = kappa x the reference line."""
    monkeypatch.setattr(slo, "REF_DEC0", 0.01186)
    monkeypatch.setattr(slo, "REF_DEC_CTX", 0.01986)
    monkeypatch.setattr(slo, "REF_ABS", True)
    st = slo._State()
    st.kappa = 6.0
    r = FakeReq("r", 100_000, 1200, 0.0)
    r.num_computed_tokens, r._produced = 100_000, 10
    st.first["r"] = 0.0
    for scale in (1.0, 1.3):                                         # a step 30% longer (draft + 3 verified tokens)
        st.model.dec = [scale * v for v in (0.0130, 0.00044, 0.0126)]
        tau = slo.decode_allowance(st, r, 1.0, 1.0, st.model)[1]
        assert abs(tau - 6.0 * (0.01186 + 0.01986 * 0.1)) < 1e-9


def test_decode_rows_take_one_plus_k_budget_tokens_with_speculative_decoding(monkeypatch):
    """vLLM schedules a decoding request's k draft tokens next to its last token: a step budget counted in rows would
    cut the drafts or leave rows out. Every budget the controller returns counts 1 + k tokens per decode row."""
    rows = [object(), object(), object()]
    assert slo.dec_budget(rows) == 3
    monkeypatch.setattr(slo, "_DEC_TOK", [3])                        # k = 2 draft tokens
    assert slo.dec_budget(rows) == 9 and slo.dec_budget([]) == 0


def _settle_world(monkeypatch, reqs, running=()):
    monkeypatch.setattr(slo, "SETTLE_QUIET_S", 0.3)
    monkeypatch.setattr(slo, "SETTLE_MAX_S", 2.5)
    monkeypatch.setattr(slo, "SETTLE_MIN_TOKENS", 32_768)
    monkeypatch.setattr(slo, "EDF_SHED", False)
    monkeypatch.setattr(slo, "EDF_FACTOR", 10.0)
    monkeypatch.setattr(slo, "expected_hit", lambda sched, r: getattr(r, "hit", 0))
    st = slo._State()
    st.model = types.SimpleNamespace(prefill_time=lambda start, n, b: n / 1000.0)
    sched = types.SimpleNamespace(waiting=_WQ(reqs), running=list(running), max_num_scheduled_tokens=8192,
                                  hash_block_size=1000, kv_cache_manager=None)
    return st, sched


def test_settle_holds_an_idle_engine_while_a_burst_is_still_arriving(monkeypatch):
    """S14: a long cold prefill does not start on an idle engine while requests are still becoming visible; once the
    burst has settled EDF has ordered it (the short document goes first) and the hold ends."""
    long_doc, short_doc = _doc("long", 144_000, 1440), _doc("short", 71_000, 710)
    st, sched = _settle_world(monkeypatch, [long_doc])
    slo.settle_note(st, sched, 10.0)
    assert slo.settle_hold(st, sched, 10.0)                     # first request visible: wait for the burst
    sched.waiting.append(short_doc)
    slo.settle_note(st, sched, 10.2)
    assert slo.settle_hold(st, sched, 10.2)                     # still arriving
    assert sched.waiting[0].request_id == "short"               # EDF already put the nearer bound first
    assert not slo.settle_hold(st, sched, 10.55)                # quiet for 0.35 s: start


def test_settle_is_bounded_and_never_holds_a_busy_engine_or_a_short_head(monkeypatch):
    st, sched = _settle_world(monkeypatch, [_doc("a", 100_000, 1000)])
    for i in range(30):                                         # a request appears every 0.1 s for 3 s
        sched.waiting.append(_doc(f"x{i}", 100_000 + i, 1000 + i))
        slo.settle_note(st, sched, 10.0 + 0.1 * i)
    assert not slo.settle_hold(st, sched, 12.95)                # SETTLE_MAX_S after the first: no more waiting
    st, sched = _settle_world(monkeypatch, [_doc("a", 100_000, 1000)], running=[object()])
    slo.settle_note(st, sched, 10.0)
    assert not slo.settle_hold(st, sched, 10.0)                 # busy engine: never held
    cached = _doc("c", 100_000, 1000)
    cached.hit = 90_000                                         # 10K tokens left to compute
    st, sched = _settle_world(monkeypatch, [cached])
    slo.settle_note(st, sched, 10.0)
    assert not slo.settle_hold(st, sched, 10.0)                 # short head: start at once
    monkeypatch.setattr(slo, "SETTLE_QUIET_S", 0.0)
    st, sched = _settle_world(monkeypatch, [_doc("a", 100_000, 1000)])
    monkeypatch.setattr(slo, "SETTLE_QUIET_S", 0.0)
    slo.settle_note(st, sched, 10.0)
    assert not slo.settle_hold(st, sched, 10.0)                 # off


def test_settle_bound_holds_when_new_requests_take_the_head(monkeypatch):
    """The SETTLE_MAX_S bound counts from the start of the idle period, not from the oldest request at the head."""
    st, sched = _settle_world(monkeypatch, [_doc("a", 100_000, 5000)])
    slo.settle_note(st, sched, 10.0)
    assert slo.settle_hold(st, sched, 10.0)
    for i in range(80):                                         # nearer bounds keep arriving and go to the head
        sched.waiting.append(_doc(f"n{i}", 100_000, 100 - i))
        slo.settle_note(st, sched, 10.0 + 0.05 * i)
        held = slo.settle_hold(st, sched, 10.0 + 0.05 * i)
        assert held == (0.05 * i < 2.5)


def test_settle_reports_why_it_released_and_logs_one_line_per_episode(monkeypatch):
    lines = []
    monkeypatch.setattr(slo, "_log", lines.append)
    st, sched = _settle_world(monkeypatch, [_doc("a", 100_000, 1000)])
    slo.settle_note(st, sched, 10.0)
    for t in (10.0, 10.1, 10.2):
        slo.settle_episode(st, sched, t, slo.settle_hold(st, sched, t))
    assert st.settle_why == "hold" and not lines
    held = slo.settle_hold(st, sched, 10.31)
    slo.settle_episode(st, sched, 10.31, held)
    assert not held and st.settle_why == "quiet"
    assert len(lines) == 1 and "held 0.310s steps=3" in lines[0] and "release=quiet" in lines[0]
    sched.running.append(object())
    assert not slo.settle_hold(st, sched, 10.4) and st.settle_why == "busy"

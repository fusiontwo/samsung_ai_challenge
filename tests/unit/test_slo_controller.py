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


def _closed_loop(kappa=4.5, seed=0):
    """Drive plan_step against a 'true' GPU whose costs differ from the prior; synchronous engine."""
    import random
    rng = random.Random(seed)
    true = slo.StepModel()
    true.dec = [0.020, 0.0003, 0.015]
    true.mix = [0.025, 0.080, 1.0, 0.015]
    st = slo._State()
    old = (slo.KAPPA, slo.KAPPA_MAX)
    slo.KAPPA = slo.KAPPA_MAX = kappa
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

from hermes.scheduler.ready_reserve import plan_cap, MIN_CHUNK


def test_no_ready_no_cap():
    assert plan_cap(8192, [100_000], []) == 0


def test_no_long_prefill_no_cap():
    # running prefills that fit in one step: nothing is starved
    assert plan_cap(8192, [3000], [500]) == 0
    assert plan_cap(8192, [], [500]) == 0


def test_reserve_ready_tokens():
    assert plan_cap(8192, [140_000], [600, 300]) == 8192 - (900 + 2)


def test_reserve_bounded_by_fraction_and_min_chunk():
    assert plan_cap(8192, [140_000], [4000, 4000]) == 4096          # at most half the budget reserved
    assert plan_cap(1500, [140_000], [700]) == max(1500 - 701, MIN_CHUNK)


def test_launcher_flag():
    from hermes.server.launch import feature_env
    assert feature_env({"hermes": {"ready_reserve": True}})["HERMES_READY_RESERVE"] == "1"
    assert feature_env({})["HERMES_READY_RESERVE"] == "0"

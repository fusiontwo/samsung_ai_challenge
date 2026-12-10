"""sched_prof.py helpers (the hook itself needs vLLM: exercised by the dev observation run)."""
import types

from hermes.engine import sched_prof as sp


def test_shape_counts_prefill_and_decode_rows():
    out = types.SimpleNamespace(num_scheduled_tokens={"a": 7616, "b": 1, "c": 1, "d": 300}, scheduled_new_reqs=[1, 2])
    assert sp.shape(out) == {"pf": 7916, "dec": 2, "new": 2}
    assert sp.shape(types.SimpleNamespace()) == {"pf": 0, "dec": 0, "new": 0}


def test_top_functions_orders_by_own_and_cumulative_time():
    stats = {("/x/a.py", 10, "slow_leaf"): (5, 5, 0.200, 0.200, {}),
             ("/x/b.py", 20, "caller"): (1, 1, 0.001, 0.250, {}),
             ("/x/c.py", 30, "cheap"): (9, 9, 0.002, 0.002, {})}
    t = sp.top_functions(stats, top=2)
    assert t["own"][0] == ["a.py:10(slow_leaf)", 200.0, 5]
    assert t["cum"][0][0] == "b.py:20(caller)" and t["cum"][1][0] == "a.py:10(slow_leaf)"
    assert len(t["own"]) == 2


def test_wrap_timer_accumulates_and_is_idempotent():
    class Exec:
        def execute_model(self, x, non_block=False):
            """doc"""
            return x * 2

    class Sub(Exec):
        pass

    assert sp.wrap_timer(Exec, "execute_model", "launch") is True
    assert sp.wrap_timer(Exec, "execute_model", "launch") is False        # already wrapped
    assert sp.wrap_timer(Sub, "execute_model", "launch") is False         # inherited, not defined there
    assert sp.wrap_timer(Exec, "missing", "launch") is False
    assert Exec.execute_model.__doc__ == "doc"
    sp.ACC.update(on=True, sched=0.0, launch=0.0, wait=0.0)
    try:
        assert Sub().execute_model(21, non_block=True) == 42              # result and arguments pass through
        sp.ACC["sched"] += 0.002
        s, l, w = sp.take()
        assert s == 0.002 and l > 0.0 and w == 0.0
        assert sp.take() == (0.0, 0.0, 0.0)                               # reset by take()
    finally:
        sp.ACC.update(on=False, sched=0.0, launch=0.0, wait=0.0)
    assert sp.take() is None                                              # timers off -> the trace keeps 15 fields


def test_wrap_timer_counts_time_of_a_raising_call():
    class Core:
        def _wait_for_output(self, fut):
            raise RuntimeError("step failed")

    sp.wrap_timer(Core, "_wait_for_output", "wait")
    sp.ACC.update(on=True, sched=0.0, launch=0.0, wait=0.0)
    try:
        try:
            Core()._wait_for_output(None)
            raise AssertionError("the exception must pass through")
        except RuntimeError:
            pass
        assert sp.take()[2] > 0.0
    finally:
        sp.ACC.update(on=False, sched=0.0, launch=0.0, wait=0.0)

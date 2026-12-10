"""critical_path.reattribute: the logged dt of a decode-only step in front of a prefill-carrying step contains the
launch of that step (the engine thread launches step k+1 before it waits for step k)."""
from benchmarks.analysis.critical_path import reattribute

DEC = "decode-only, blocked, kv-paced (admitted prefill waits for blocks)"


def row(cls, dt, pf=0, dec=1, wait=None):
    return dict(cls=cls, dt=dt, pf_tok=pf, dec_tok=dec, dec_req=dec, wait_out=wait)


def trace(pre_chunk_dt, wait=None, clean_wait=None):
    rows = [row(DEC, 0.0157, wait=clean_wait) for _ in range(8)]
    rows += [row(DEC, pre_chunk_dt, wait=wait), row("mixed", 0.65, pf=7616, wait=clean_wait)]
    rows += [row(DEC, 0.0157, wait=clean_wait) for _ in range(3)]
    return rows


def test_heuristic_moves_the_launch_to_the_chunk_step():
    rows = trace(0.16)
    a = reattribute(rows)
    assert a["moved_steps"] == 1 and abs(a["moved_s"] - (0.16 - 0.0157)) < 1e-3
    assert rows[8]["dt_attr"] == 0.0157 and abs(rows[9]["dt_attr"] - (0.65 + 0.16 - 0.0157)) < 1e-3
    assert abs(sum(r["dt_attr"] for r in rows) - sum(r["dt"] for r in rows)) < 1e-3      # time is moved, never created
    assert "no main-thread timers" in a["mode"] and a["decode_model_ms"] == {1: 15.7}


def test_heuristic_keeps_a_step_below_twice_the_model():
    rows = trace(0.030)
    assert reattribute(rows)["moved_steps"] == 0 and rows[8]["dt_attr"] == 0.030


def test_timers_decide_when_present():
    # output already there when the thread asked (wait ~ 0): end not observed -> moved, even below 2x the model
    rows = trace(0.030, wait=0.0, clean_wait=0.012)
    a = reattribute(rows)
    assert a["moved_steps"] == 1 and rows[8]["dt_attr"] == 0.0157 and a["mode"].startswith("main-thread timers")
    # the thread really waited for the step: its end was observed -> the logged time is the step, however long
    rows = trace(0.16, wait=0.14, clean_wait=0.012)
    a = reattribute(rows)
    assert a["moved_steps"] == 0 and rows[8]["dt_attr"] == 0.16


def test_no_model_no_move():
    rows = [row(DEC, 0.2), row("mixed", 0.6, pf=7616)]
    a = reattribute(rows)
    assert a["moved_steps"] == 0 and a["decode_model_ms"] == {}


def test_speculative_rows_are_decode_rows():
    from benchmarks.analysis.critical_path import spec_rows_as_decode
    spec, chunk, plain = [1.0, 0.02, 6, 2, 0, 0, 2, 3], [2.0, 0.9, 7619, 2, 0, 0, 3, 2], [3.0, 0.016, 0, 0, 1, 1, 1, 0]
    out = spec_rows_as_decode([spec, chunk, plain], 2)
    assert out[0] == [1.0, 0.02, 0, 0, 6, 2, 2, 3]
    assert out[1] == chunk and out[2] == plain
    assert spec_rows_as_decode([spec], 0) == [spec]

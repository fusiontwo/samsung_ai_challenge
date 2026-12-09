"""Step profiler (HERMES_STEP_PROF, observation tool): step classification and the busy/idle accounting."""
from hermes.engine import step_prof


def test_classify_steps():
    assert step_prof.classify({"a": 1, "b": 1}) == ("decode", {"pf_tok": 0, "pf_req": 0, "n_dec": 2})
    assert step_prof.classify({"a": 1, "b": 900})[0] == "mixed-small"
    assert step_prof.classify({"a": 1, "b": 7616}) == ("mixed-large", {"pf_tok": 7616, "pf_req": 1, "n_dec": 1})
    assert step_prof.classify({"b": 512, "c": 512})[0] == "prefill-small"
    assert step_prof.classify({"b": 4096, "c": 4096}) == ("prefill-large", {"pf_tok": 8192, "pf_req": 2, "n_dec": 0})


def test_busy_union_merges_overlaps_and_reports_gaps():
    busy, gaps = step_prof.busy_union([(0, 10), (5, 12), (20, 30), (30, 31), (100, 101)])
    assert busy == 12 + 11 + 1
    assert [g[0] for g in gaps] == [8, 69]
    assert step_prof.busy_union([]) == (0.0, [])
    # a short kernel nested inside a long one does not open a gap
    assert step_prof.busy_union([(0, 100), (10, 20), (120, 130)])[1][0][0] == 20


def test_summarize_accounts_idle_time():
    kern = [(0.0, 400.0, "gemm"), (500.0, 300.0, "attn"), (1500.0, 100.0, "gemm"), (1600.0, 50.0, "Memcpy DtoH")]
    r = step_prof.summarize(kern, wall_us=2000.0)
    assert r["busy_ms"] == 0.85 and r["idle_ms"] == 1.15 and r["kernels"] == 4
    assert r["gpu_span_ms"] == 1.65
    assert r["gaps"]["n"] == 1 and r["gaps"]["ms"] == 0.7 and r["gaps"]["all_ms"] == 0.8      # the 100 us gap is not "big"
    assert r["gaps"]["largest"][0] == [0.7, "attn", "gemm"]
    assert r["top"][0] == ["gemm", 0.5, 2]

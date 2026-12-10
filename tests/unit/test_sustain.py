"""sustain.py: queue-growth verdict of an open-loop run (stable vs growing backlog), and the legacy one-line mode
that scripts/runpod/pod_msvt.sh parses."""
import json

from benchmarks.analysis import slo_forensics as sf
from benchmarks.evaluation import sustain

ALL = {"R1": {"joint_attainment": 1.0, "num_errors": 0}}


def _single_server(n, gap, service):
    """(arrival, done) of a FIFO single server: arrivals every `gap` s, each request takes `service` s."""
    sp, free = [], 0.0
    for i in range(n):
        t = i * gap
        free = max(t, free) + service
        sp.append((t, free))
    return sp


def _write(d, sp, clock=False, seed=None):
    d.mkdir()
    ids = [f"en_sum_next/{i}/0" for i in range(len(sp))]
    (d / "trace.json").write_text(json.dumps({"requests": [{"id": i, "offset": a} for i, (a, _) in zip(ids, sp)]}))
    rows = [{"id": i, "e2e_s": round(e - a, 4), **({"sent_s": a, "done_s": e} if clock else {})}
            for i, (a, e) in zip(ids, sp)]
    (d / "requests.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    if seed is not None:
        (d / "tasks.json").write_text(json.dumps({"seed": seed, "stages": [{"name": "sample", "type": "poisson",
                                                  "requests": [{"seq": k, "id": i} for k, i in enumerate(ids)]}]}))
    return d


def test_stable_queue_is_sustainable_only_with_full_slo_attainment():
    b = sustain.backlog(_single_server(60, 10.0, 5.0))           # half the capacity: never more than one in system
    assert b["applicable"] and b["backlog_stable"] and abs(b["growth_share"]) < 0.02
    assert b["in_system"]["max"] == 1 and b["completion_ratio"] >= 0.96 and b["growth_tolerance"] == 0.10
    assert abs(b["arrival_rps"] - 0.1) < 1e-9 and b["second_half"]["arrived"] == 30 and b["drain_s"] == 5.0
    assert sustain.verdict(b, ALL) == ("sustainable", [])
    v, why = sustain.verdict(b, {"R1": {"joint_attainment": 1.0, "num_errors": 0},
                                 "R2": {"joint_attainment": 0.9833, "num_errors": 0}})
    assert v == "not_sustainable" and why == ["joint 98% vs R2"]            # every reference given must be 100%
    v, why = sustain.verdict(b, {})
    assert v == "not_sustainable" and why == ["no reference given: SLO unknown"]
    v, why = sustain.verdict(b, {"R1": {"joint_attainment": 1.0, "num_errors": 1}})
    assert v == "not_sustainable" and "1 errors" in why[0]


def test_growing_queue_is_not_sustainable_even_at_full_attainment():
    b = sustain.backlog(_single_server(60, 10.0, 15.0))          # 1.5x over capacity: one more waits every 30 s
    assert b["applicable"] and not b["backlog_stable"]
    assert abs(b["backlog_slope_rps"] - 1 / 30) < 0.004 and abs(b["growth_share"] - 1 / 3) < 0.04
    assert b["completion_ratio"] < 0.75 and b["in_system"]["at_last_arrival"] > b["in_system"]["at_half"] > 5
    assert b["drain_s"] > 250                                    # the backlog outlives the arrivals
    v, why = sustain.verdict(b, ALL)
    assert v == "not_sustainable" and len(why) == 1 and "backlog grows" in why[0] and "tolerance 10%" in why[0]
    # just above the tolerance / just below it (service 11.5 s vs 10.5 s per 10 s: 13% / 4.8% of the arrivals pile up)
    assert not sustain.backlog(_single_server(120, 10.0, 11.5))["backlog_stable"]
    assert sustain.backlog(_single_server(120, 10.0, 10.5))["backlog_stable"]


def test_runs_without_an_arrival_window_are_not_applicable():
    burst = sustain.backlog([(0.0, 5.0 * (i + 1)) for i in range(60)])
    assert not burst["applicable"] and sustain.verdict(burst, ALL)[0] == "not_applicable"
    few = sustain.backlog(_single_server(12, 10.0, 5.0))         # 6 arrivals in the second half: no slope from that
    assert not few["applicable"] and "second half" in few["why"]
    assert sustain.md_line("w03", burst, *sustain.verdict(burst, ALL), ALL).startswith("| w03 | not_applicable |")


def test_reads_run_directories_and_prints_one_markdown_line(tmp_path, monkeypatch, capsys):
    grow = _write(tmp_path / "grow", _single_server(60, 10.0, 15.0))
    sp = sustain.spans(grow)
    assert sp == sorted(sp) and len(sp) == 60 and sp[1] == (10.0, 30.0)
    # loadgen's sent_s / done_s (run clock) win over offset + e2e
    late = [(a + 0.5, e + 0.5) for a, e in _single_server(20, 10.0, 5.0)]
    d = _write(tmp_path / "clock", late, clock=True)
    tr = json.loads((d / "trace.json").read_text())
    for r in tr["requests"]:
        r["offset"] -= 0.5
    (d / "trace.json").write_text(json.dumps(tr))
    assert sustain.spans(d)[0] == (0.5, 5.5)
    (tmp_path / "requests.jsonl").write_text("")
    assert sustain.spans(tmp_path) is None                       # no trace.json: the arrival schedule is unknown
    # the official sample has no trace.json: its seeded schedule (the one slo_forensics uses) with --official-sample
    off = _write(tmp_path / "official", _single_server(20, 10.0, 5.0), seed=20261201)
    (off / "trace.json").unlink()
    arr = sf.arrivals(off, {})
    got = sustain.spans(off, official_sample=True)
    assert [round(a, 6) for a, _ in got] == [round(v, 6) for v in sorted(arr.values())]
    # command line: JSON + one markdown line; the SLO side from an existing slo_eval.json
    (tmp_path / "slo.json").write_text(json.dumps({"references": {"R1 cold": {"joint_attainment": 1.0, "num_errors": 0}}}))
    monkeypatch.setattr("sys.argv", ["sustain.py", str(grow), "--slo-eval", str(tmp_path / "slo.json"),
                                     "--json", str(tmp_path / "s.json"), "--md-header"])
    assert sustain.main() == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("| Run | Verdict |") and len(out) == 3
    assert out[2].startswith("| grow | not_sustainable | 0.1000 |") and "100% R1 cold" in out[2]
    j = json.loads((tmp_path / "s.json").read_text())
    assert j["verdict"] == "not_sustainable" and j["backlog_stable"] is False and j["slo"]["R1 cold"]["joint_attainment"] == 1.0
    stable = _write(tmp_path / "stable", _single_server(60, 10.0, 5.0))
    monkeypatch.setattr("sys.argv", ["sustain.py", str(stable), "--slo-eval", str(tmp_path / "slo.json")])
    sustain.main()
    assert capsys.readouterr().out.startswith("| stable | sustainable | 0.1000 |")


def test_legacy_invocation_keeps_its_one_line_output(tmp_path, monkeypatch, capsys):
    d = _write(tmp_path / "run", _single_server(60, 10.0, 5.0))
    (tmp_path / "gates.json").write_text(json.dumps({"req_throughput": 0.1, "verdict": "VALID", "checks": {}}))
    monkeypatch.setattr("sys.argv", ["sustain.py", str(d), "0.1", str(tmp_path / "gates.json")])
    sustain.main()
    assert capsys.readouterr().out.split() == ["SUSTAINED", "0.1", "0.0", "1.0", "-"]      # what pod_msvt.sh reads
    (tmp_path / "gates.json").write_text(json.dumps({"req_throughput": 0.05, "verdict": "INVALID",
                                                     "checks": {"slo": False, "errors": True}}))
    sustain.main()
    out = capsys.readouterr().out.split()
    assert out[:2] == ["NOT_SUSTAINED", "0.05"] and out[4].startswith("invalid:slo;throughput")

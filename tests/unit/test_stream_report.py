"""stream_report joins the client's SSE arrivals with the server's stream trace on one clock."""
import importlib.util
import json
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "stream_report", Path(__file__).resolve().parents[2] / "benchmarks/analysis/stream_report.py")
sr = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sr)


def _run(tmp_path, name, batches, handoffs, lines, t0=1000.0, prompt=200000):
    d = tmp_path / name
    d.mkdir()
    (d / "server.log").write_text(
        f"(APIServer pid=1) INFO x\n[hermes] (pid 1) stream rid=ab-0-1 prompt={prompt} batches={json.dumps(batches)} "
        f"handoffs={json.dumps(handoffs)}\n")
    (d / "stream_probe.json").write_text(json.dumps(
        [{"id": "q/1", "label": "alone", "input_tokens": prompt, "t0_ms": t0, "background_running": False, "lines": lines}]))
    return d


def test_merged_tokens_explain_a_short_span(tmp_path):
    # 5 tokens, 15 ms apart; the first detokenizer step takes 26 ms, so tokens 1-2 leave together
    b = [[1100.0, 1100.5, 1126.5, 1, 26.0], [1115.0, 1126.6, 1126.7, 1, 0.0], [1130.0, 1130.5, 1130.6, 1, 0.0],
         [1145.0, 1145.5, 1145.6, 1, 0.0], [1160.0, 1160.5, 1160.6, 1, 0.0]]
    h = [[1126.8, 2], [1130.7, 1], [1145.7, 1], [1160.7, 1]]
    lines = [[127.0, "The answer", None], [131.0, " is", None], [146.0, " B", None], [161.0, "", "stop"], [161.1, "[DONE]", None]]
    r = sr.join(_run(tmp_path, "cand", b, h, lines))[0]
    assert r["n"] == 5 and r["merged"] == 2
    assert abs(r["gen"] - 60.0) < 1e-6
    assert abs(r["span"] - (r["gen"] - r["lag1"] + r["lagN"])) < 1e-6      # the identity the report is built on
    assert r["span"] < r["gen"]
    assert r["gen_tpot"] == 15.0


def test_unmatched_is_reported_not_dropped(tmp_path):
    d = _run(tmp_path, "x", [[5000.0, 5000.1, 5000.2, 1, 0.0]], [[5000.3, 1]], [[10.0, "a", None], [11.0, "[DONE]", None]])
    r = sr.join(d)
    assert r == [{"id": "q/1", "label": "alone", "unmatched": 0}]
    assert "NOT MATCHED" in sr.table("x", r)


def test_compare_uses_the_reference_alone_phase(tmp_path):
    b = [[1100.0, 1100.5, 1101.0, 1, 0.5], [1110.0, 1110.5, 1110.6, 1, 0.0]]
    h = [[1101.1, 1], [1110.7, 1]]
    lines = [[101.2, "a", None], [111.2, "[DONE]", None]]
    a = sr.join(_run(tmp_path, "a", b, h, lines))
    t = sr.compare("a", a, "b", a)
    assert "| 1.00 |" in t


def test_wall_tpot_uses_client_tokens_when_recorded(tmp_path):
    b = [[1100.0, 1100.5, 1101.0, 1, 0.5], [1110.0, 1110.5, 1110.6, 2, 0.0]]
    h = [[1101.1, 1], [1110.7, 2]]
    lines = [[101.2, "a b", None], [111.2, "[DONE]", None]]
    d = _run(tmp_path, "client-tokens", b, h, lines)
    p = d / "stream_probe.json"
    capture = json.loads(p.read_text())
    capture[0]["client_output_tokens"] = 2
    p.write_text(json.dumps(capture))
    r = sr.join(d)[0]
    assert r["n"] == 3 and r["client_n"] == 2
    assert r["tpot"] == 10.0 and r["gen_tpot"] == 5.0

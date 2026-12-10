"""feature_check.py: a run is filed under its config only when every requested feature reported itself active."""
import json

from benchmarks.evaluation import feature_check as fc

FEATS = {"HERMES_EMBED_ON_CPU": "copy", "HERMES_EMB_SO": "1", "HERMES_GDN_BV8": "1", "HERMES_FE_TOK": "1",
         "HERMES_SLO": "1", "HERMES_SLO_BANK": "1", "HERMES_SLO_SIB_RESERVE": "1", "HERMES_PTH_SEG": "1",
         "HERMES_PTH_DEC": "1", "HERMES_KVC": "0", "HERMES_SEG_FA2": "0"}
ACTIVE = """[hermes] (pid 2) plugin: embed_on_cpu=copy patch installed on m.Q
[hermes] (pid 2) plugin: GDN-BV8 installed (SM80 + FP32 state: packed GDN decode BV 32 -> 8; 2 references rebound)
[hermes] (pid 2) fe_tok: installed (min 65536 chars, 8 pieces)
[hermes] (pid 2) pth_seg: installed (Triton backend, per-token-head KV: decode rows stock kernel, prefill rows SEG-FA2)
[hermes] (pid 2) slo: installed (kappa=9.0, overcommit=True, sib_reserve=True, oc_pace_idle=True, bank=True/0.9/64)
[hermes] (pid 2) pth_seg: split-KV decode kernel on (tile 64, warps 4)
"""
EMB_OK = "[hermes] (pid 2) plugin: EMB-SO stream-ordered embedding gather active (8 pool threads)\n"
EMB_BAD = "[hermes] (pid 2) plugin: EMB-SO NOT active, synchronous gather kept (CalledProcessError: g++)\n"


def log(body, feats=FEATS, prewarm=""):
    head = "[hermes] config=/x.yaml name=x\n[hermes] features %s\n" % json.dumps(feats)
    return prewarm + head + body


def test_all_active():
    r = fc.check(log(ACTIVE + EMB_OK))
    assert r["features_line"] and not r["not_active"]
    assert r["requested"]["HERMES_EMB_SO"] == "ACTIVE" and r["requested"]["HERMES_SLO_BANK"] == "ACTIVE"
    assert "HERMES_KVC" not in r["requested"] and "HERMES_SEG_FA2" not in r["requested"]     # switched off: not checked


def test_emb_so_fallback_is_a_mismatch():
    """The 2026-12-10 pod case: the feature printed its fallback line and the run went on."""
    r = fc.check(log(ACTIVE + EMB_BAD))
    assert [x["flag"] for x in r["not_active"]] == ["HERMES_EMB_SO"]
    assert r["not_active"][0]["status"] == "INACTIVE" and "NOT active" in r["not_active"][0]["evidence"]


def test_missing_activation_line_is_inactive():
    r = fc.check(log(ACTIVE.replace("GDN-BV8 installed", "GDN-BV8 something else") + EMB_OK))
    assert [x["flag"] for x in r["not_active"]] == ["HERMES_GDN_BV8"]
    assert "no activation line" in r["not_active"][0]["evidence"]


def test_runtime_fallback_is_degraded():
    body = ACTIVE + EMB_OK + "[hermes] (pid 2) pth_seg: DISABLED after error, stock Triton path from now on: X: y\n"
    r = fc.check(log(body))
    assert r["requested"]["HERMES_PTH_SEG"] == "DEGRADED"
    body = ACTIVE + EMB_OK + "[hermes] slo: controller error, falling back to stock scheduling: X: y\n"
    assert fc.check(log(body))["requested"]["HERMES_SLO"] == "DEGRADED"


def test_prewarm_pass_lines_do_not_count():
    """A JIT prewarm pass prints its own activation lines before the real start: only the real start is judged."""
    prewarm = log(ACTIVE + EMB_OK)
    r = fc.check(log(ACTIVE + EMB_BAD, prewarm=prewarm))
    assert [x["flag"] for x in r["not_active"]] == ["HERMES_EMB_SO"]


def test_slo_subflag_not_echoed():
    body = ACTIVE.replace("bank=True/0.9/64", "bank=False/0.9/64") + EMB_OK
    r = fc.check(log(body))
    assert [x["flag"] for x in r["not_active"]] == ["HERMES_SLO_BANK"]


def test_no_features_line():
    r = fc.check("some other server\n")
    assert r["features_line"] is False and r["requested"] == {}


def test_cli_exit_status(tmp_path, monkeypatch, capsys):
    (tmp_path / "server.log").write_text(log(ACTIVE + EMB_BAD))
    monkeypatch.setattr("sys.argv", ["feature_check.py", str(tmp_path)])
    assert fc.main() == 1
    assert json.loads((tmp_path / "features_active.json").read_text())["verdict"] == "MISMATCH"
    (tmp_path / "server.log").write_text(log(ACTIVE + EMB_OK))
    assert fc.main() == 0
    (tmp_path / "server.log").write_text("nothing\n")
    assert fc.main() == 0
    monkeypatch.setattr("sys.argv", ["feature_check.py", str(tmp_path), "--strict"])
    assert fc.main() == 1

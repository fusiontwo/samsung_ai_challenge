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


def test_s7_parameters_must_be_echoed_by_the_controller():
    """A v1.3.1 config on a build without S7 (no ref_step_ratio in the installed line) is a MISMATCH."""
    feats = ('{"HERMES_SLO": "1", "HERMES_SLO_KAPPA": "3.5", "HERMES_SLO_KAPPA_MAX": "6.5", '
             '"HERMES_SLO_REF_STEP_RATIO": "0.85", "HERMES_SLO_READY_FIRST": "1", "HERMES_SLO_TMAX_S": "1.0"}')
    head = f"[hermes] config=x\n[hermes] features {feats}\n"
    old_build = head + "[hermes] (pid 2) slo: installed (kappa=3.5, kappa_max=6.5, t_max=1.0, bank=True/0.9/32)\n"
    res = fc.check(old_build)
    assert fc.verdict(res) == "MISMATCH"
    assert {x["flag"] for x in res["not_active"]} == {"HERMES_SLO_REF_STEP_RATIO", "HERMES_SLO_READY_FIRST"}
    new_build = head + ("[hermes] (pid 2) slo: installed (kappa=3.5, kappa_max=6.5, ttft_target=4.0, t_max=1.0, "
                        "bank=True/0.9/32, ref_step_ratio=0.85, ready_first=True, edf_factor=7.0)\n")
    res = fc.check(new_build)
    assert fc.verdict(res) == "ALL_ACTIVE", res["not_active"]
    wrong = new_build.replace("kappa_max=6.5", "kappa_max=9.5")
    assert [x["flag"] for x in fc.check(wrong)["not_active"]] == ["HERMES_SLO_KAPPA_MAX"]


def test_s10_s11_options_must_be_echoed_by_the_controller():
    """The candidate config on an image without S10 / S11 (rc4 and before: no dec_ref_q / edf_shed in the installed
    line) is a MISMATCH: the run would not be a measurement of its config."""
    feats = ('{"HERMES_SLO": "1", "HERMES_SLO_KAPPA": "3.0", "HERMES_SLO_KAPPA_MAX": "6.0", '
             '"HERMES_SLO_REF_STEP_RATIO": "0.85", "HERMES_SLO_EDF_FACTOR": "10", "HERMES_SLO_DEC_REF_Q": "0.25", '
             '"HERMES_SLO_SPRINT_GUARD": "1", "HERMES_SLO_SPRINT_GUARD_NEXT": "1", "HERMES_SLO_EDF_SHED": "1"}')
    head = f"[hermes] config=x\n[hermes] features {feats}\n"
    rc4 = head + ("[hermes] (pid 2) slo: installed (kappa=3.0, kappa_max=6.0, kappa_emerg=0.0, ttft_target=4.0, "
                  "t_max=1.0, sprint_guard=True, ref_step_ratio=0.85, ready_first=True, edf_factor=10.0, "
                  "kappa_parity=True, parity_gain=1.0, parity_duty=True, defer=0.0)\n")
    res = fc.check(rc4)
    assert fc.verdict(res) == "MISMATCH"
    assert {x["flag"] for x in res["not_active"]} == {"HERMES_SLO_DEC_REF_Q", "HERMES_SLO_SPRINT_GUARD_NEXT",
                                                      "HERMES_SLO_EDF_SHED"}
    rc5 = rc4.replace("defer=0.0)", "defer=0.0, dec_ref_q=0.25, sprint_guard_next=True, edf_shed=True, "
                                    "shed_factor=10.0, shed_max_wait=900.0)")
    res = fc.check(rc5)
    assert fc.verdict(res) == "ALL_ACTIVE", res["not_active"]
    off = rc5.replace("edf_shed=True", "edf_shed=False")
    assert [x["flag"] for x in fc.check(off)["not_active"]] == ["HERMES_SLO_EDF_SHED"]


JIT_WARN = ("(EngineCore pid=9) WARNING [jit_monitor.py:143] Triton kernel JIT compilation during inference: "
            "_merge_kernel. This causes a latency spike; consider extending warmup to cover this shape/config.\n")


def test_jit_warning_alone_is_recorded_not_judged():
    """vLLM's jit_monitor warns on the first use of a kernel in the serving process, also when Triton loads it from
    the on-disk cache (A100 warm starts 2026-12-09/10 print the same warnings as cold starts): no verdict from it."""
    feats = {**FEATS, "HERMES_JIT_PREWARM_MODE": "full"}
    r = fc.check(log(ACTIVE + EMB_OK + JIT_WARN, feats=feats))
    assert r["jit_first_use_in_serving"] == ["_merge_kernel"]
    assert r["requested"]["HERMES_JIT_PREWARM_MODE"] == "NOT_VERIFIED" and not r["not_active"]
    assert fc.verdict(r) == "ALL_ACTIVE" and [x["flag"] for x in r["unverified"]] == ["HERMES_JIT_PREWARM_MODE"]


def test_full_prewarm_is_degraded_when_the_disk_cache_grew_while_serving():
    feats = {**FEATS, "HERMES_JIT_PREWARM_MODE": "full"}
    same = fc.check(log(ACTIVE + EMB_OK + JIT_WARN, feats=feats), {"at_ready": 41, "at_end": 41})
    assert same["requested"]["HERMES_JIT_PREWARM_MODE"] == "ACTIVE" and not same["not_active"]
    grew = fc.check(log(ACTIVE + EMB_OK + JIT_WARN, feats=feats), {"at_ready": 41, "at_end": 44})
    assert [x["flag"] for x in grew["not_active"]] == ["HERMES_JIT_PREWARM_MODE"]
    assert "3 JIT cache" in grew["not_active"][0]["evidence"] and fc.verdict(grew) == "MISMATCH"
    # the profile-only prewarm (v1.3.0's start) makes no such promise: growth is recorded, not a mismatch
    prof = fc.check(log(ACTIVE + EMB_OK + JIT_WARN, feats={**FEATS, "HERMES_JIT_PREWARM_MODE": "profile"}),
                    {"at_ready": 41, "at_end": 44})
    assert not prof["not_active"] and prof["jit_cache"] == {"at_ready": 41, "at_end": 44}


def test_lldce_that_disabled_itself_is_a_mismatch():
    """EXP-075: with a speculator configured the plugin switches LL-DCE off at model build; a run that asked for it
    used to be filed ALL_ACTIVE because the install line is printed before the model exists."""
    feats = dict(FEATS, HERMES_PTH_LLDCE="1", HERMES_LLDCE="1")
    on = "[hermes] (pid 2) lldce: installed (enabled=True)\n"
    r = fc.check(log(ACTIVE + EMB_OK + on, feats))
    assert r["requested"]["HERMES_PTH_LLDCE"] == "ACTIVE" and not r["not_active"]
    r = fc.check(log(ACTIVE + EMB_OK + on + "[hermes] (pid 2) lldce: DISABLED (speculative decoding configured)\n",
                     feats))
    assert {"HERMES_PTH_LLDCE", "HERMES_LLDCE"} <= {x["flag"] for x in r["not_active"]}
    # requested off (the speculative arms): not checked at all
    r = fc.check(log(ACTIVE + EMB_OK + on + "[hermes] (pid 2) lldce: DISABLED (speculative decoding configured)\n",
                     dict(FEATS, HERMES_PTH_LLDCE="0", HERMES_LLDCE="0")))
    assert not r["not_active"]


def test_detok_tail_requested_must_report_itself():
    feats = dict(FEATS, HERMES_DETOK_TAIL="32")
    ok = "[hermes] (pid 1) detok_tail: installed (prime the decode stream with the last 32 prompt tokens when ...)\n"
    assert fc.check(log(ACTIVE + EMB_OK + ok, feats))["requested"]["HERMES_DETOK_TAIL"] == "ACTIVE"
    assert [x["flag"] for x in fc.check(log(ACTIVE + EMB_OK, feats))["not_active"]] == ["HERMES_DETOK_TAIL"]
    off = dict(FEATS, HERMES_DETOK_TAIL="0")
    assert "HERMES_DETOK_TAIL" not in fc.check(log(ACTIVE + EMB_OK, off))["requested"]

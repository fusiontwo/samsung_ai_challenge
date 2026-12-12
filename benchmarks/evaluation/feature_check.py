#!/usr/bin/env python3
"""Was every feature the config switched on actually active in this run?

    feature_check.py <run dir> [--json] [--strict]

A HERMES feature that cannot start falls back to the stock path and logs one line (so a submission never fails to
serve because of an optional optimisation). For a measurement that is a trap: the run finishes, the numbers look
plausible and they are filed under a config that was not the one executed. 2026-12-10, A100 80GB PCIe pod: the pod's
`pip install` carried no C++ sources, EMB-SO printed "NOT active, synchronous gather kept" in all 46 server starts of
the night and every "bundle" / v1.3.0 number of that session was measured without it, while the image built from the
same commit has it active (found 12 hours later by reading a log for another reason).

The check reads `server.log`: the launcher's `[hermes] features {json}` line (the flags exported for the engine) and
the plugin's activation lines. Per requested feature: ACTIVE (its activation line is there, no failure line),
INACTIVE (a "NOT installed / NOT active / not installed" line, or no activation line at all), DEGRADED (it started and
switched itself off later: runtime fallback). Exit status 1 when any requested feature is not ACTIVE, so campaign
scripts can refuse to file the run under its config name. `--strict` also fails when the log has no features line.

Only log lines are read: the tool cannot prove that a kernel ran, only that the feature did not report a fallback.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

# flag -> (value test, activation regex, failure regexes, runtime-degradation regexes)
ON = lambda v: str(v) == "1"  # noqa: E731
FEATURES = {
    "HERMES_EMBED_ON_CPU": (lambda v: str(v).lower() in ("1", "copy", "uva"),
                            r"embed_tokens moved to pinned host memory|embed_on_cpu=\w+ patch installed", [], []),
    "HERMES_EMB_SO": (ON, r"EMB-SO stream-ordered embedding gather active",
                      [r"EMB-SO NOT active"], [r"EMB-SO disabled after a runtime error"]),
    "HERMES_GDN_BV8": (ON, r"GDN-BV8 installed", [r"GDN-BV8 NOT installed"], []),
    "HERMES_GDN_TRIL_ILP": (ON, r"gdn_tril: solve_tril BT=64 -> interleaved", [r"gdn_tril: not installed"], []),
    "HERMES_HX_ATTN": (ON, r"hx_attn: HX-PV2 hd256 prefill attention on", [r"hx_attn: off \("],
                       [r"hx_attn: disabled after error"]),
    "HERMES_FE_TOK": (ON, r"fe_tok: installed", [r"fe_tok:? not installed|fe_tok NOT installed"],
                      [r"fe_tok: fallback after", r"fe_tok: disabled for this tokenizer"]),
    "HERMES_INITIAL_CHUNK": (ON, r"initial_chunk: installed", [r"initial_chunk:? NOT installed"], []),
    "HERMES_API_FLUSH": (ON, r"api_flush: installed", [r"api_flush NOT installed"], [r"api_flush: disabled after"]),
    "HERMES_PREFIX_DEFER": (ON, r"prefix_defer installed", [], []),
    "HERMES_PREFIX_PIN": (ON, r"prefix_defer: junction pin on", [], []),
    "HERMES_HOSTKV_PRIVATE": (ON, r"host KV tier uses a private pinned tensor", [r"host KV tier.*NOT"], []),
    "HERMES_PTH_SEG": (ON, r"pth_seg: installed", [r"pth_seg NOT installed", r"pth_seg: DISABLED at setup"],
                       [r"pth_seg: DISABLED: split output differs", r"pth_seg: DISABLED after error"]),
    "HERMES_PTH_DEC": (ON, r"pth_seg: split-KV decode kernel on", [],
                       [r"pth_seg: split-KV decode DISABLED"]),
    # speculative rows (1 + k query tokens) on the split-KV decode kernel as pseudo-rows; needs a speculator and
    # HERMES_PTH_DEC. Requested without a speculator, or switched off by an error = not the configuration measured.
    "HERMES_PTH_DEC_SPEC": (lambda v: str(v) in ("1", "2"), r"pth_seg: speculative rows on the split-KV decode kernel", [],
                            [r"pth_seg: speculative split-KV decode DISABLED", r"pth_seg: split-KV decode DISABLED"]),
    "HERMES_KERNEL_WARM": (ON, r"kernel_warm: done", [r"kernel_warm: (NOT done|FAILED)"], []),
    # no positive line: the path is taken when a step needs it
    "HERMES_PTH_DEC_RAGGED": (ON, r"pth_seg: speculative rows on the split-KV decode kernel", [],
                              [r"pth_seg: ragged speculative decode DISABLED"]),
    # draft window / reduced draft vocabulary of the native MTP head; the first line is written by the first draft call
    "HERMES_MTP_W": (lambda v: int(v or 0) > 0, r"mtp_window: draft window on", [r"mtp_window NOT installed"],
                     [r"mtp_window: DISABLED"]),
    "HERMES_MTP_VOCAB": (lambda v: int(v or 0) > 0, r"mtp_window: draft vocabulary \d+ of", [r"mtp_window NOT installed"],
                         [r"mtp_window: draft vocabulary NOT reduced"]),
    # "lldce: DISABLED (<why>)" = the feature switched itself off at model build (speculative decoding configured,
    # last layer not full attention, ...): a run that asked for it is not a measurement of its config
    "HERMES_PTH_LLDCE": (ON, r"lldce: installed \(enabled=True\)", [r"pth LL-DCE NOT installed", r"lldce: DISABLED"],
                         []),
    "HERMES_PTH_DEC_SHARED": (ON, r"pth_seg: physical prefix tile sharing enabled", [],
                              [r"pth_seg: split-KV decode DISABLED"]),
    # exact int8 -> bf16 conversion in the split-KV decode kernels (pth_decode CONV=1)
    "HERMES_PTH_DEC_CONV": (lambda v: str(v) == "1", r"pth_seg: decode int8->bf16 by byte permute \+ packed FMA", [],
                            [r"pth_seg: split-KV decode DISABLED"]),
    "HERMES_PTH_DEC_PAGE_SCALAR": (lambda v: str(v) == "1", r"pth_seg: split-KV decode kernel on \(.*page scalar True", [],
                                   [r"pth_seg: split-KV decode DISABLED"]),
    "HERMES_PTH_DEC_MERGE_DB": (lambda v: str(v) not in ("", "0"), r"pth_seg: split-KV merge tiled over the head dimension",
                                [], [r"pth_seg: split-KV decode DISABLED"]),
    "HERMES_FINAL_LAYER_ROWS": (ON, r"final_layer_rows: installed", [r"pth LL-DCE NOT installed"], []),
    "HERMES_LLDCE": (ON, r"lldce: installed", [r"lldce: DISABLED"], []),
    "HERMES_SEG_FA2": (ON, r"seg_fa2: FlashInfer prefill wrapper replaced", [],
                       [r"seg_fa2: DISABLED after"]),
    "HERMES_KVC": (ON, r"kvc: installed", [r"K3-I14 NOT installed"], [r"kvc: .*disabled"]),
    "HERMES_KVX": (ON, r"kvx: installed", [], [r"kvx: .*disabled"]),
    "HERMES_SPA": (lambda v: str(v).lower() in ("1", "on", "shadow"), r"spa: installed", [], [r"spa: .*disabled"]),
    "HERMES_SLO": (ON, r"slo: installed", [],
                   [r"controller error, falling back", r"controller disabled"]),
    "HERMES_EXPANDABLE_SEGMENTS": (ON, r"expandable_segments:True", [r"expandable_segments not set"], []),
    "HERMES_GDN_FI_SM80": (ON, r"Using FlashInfer GDN prefill kernel|GDN FlashInfer SM80",
                           [r"GDN FlashInfer SM80 patch not installed", r"GDN SM80 check failed"], []),
}
# sub-flags of the SLO controller are echoed in its "installed (...)" line: name in that line -> env flag
SLO_ECHO = {"overcommit": "HERMES_SLO_OVERCOMMIT", "sib_reserve": "HERMES_SLO_SIB_RESERVE",
            "oc_pace_idle": "HERMES_SLO_OC_PACE_IDLE", "ready_first": "HERMES_SLO_READY_FIRST",
            "sprint_guard": "HERMES_SLO_SPRINT_GUARD", "kappa_parity": "HERMES_SLO_KAPPA_PARITY",
            "sprint_guard_next": "HERMES_SLO_SPRINT_GUARD_NEXT", "edf_shed": "HERMES_SLO_EDF_SHED", "ref_abs": "HERMES_SLO_REF_ABS"}
# S7 (2026-12-10) numeric parameters: the value the config asked for must be the value the controller echoes. A build
# without S7 has no `ref_step_ratio=` in its line: a v1.3.1 config on a v1.3.0 build is a MISMATCH, not a measurement.
SLO_NUM = {"HERMES_SLO_REF_STEP_RATIO": "ref_step_ratio", "HERMES_SLO_TMAX_S": "t_max",
           "HERMES_SLO_EDF_FACTOR": "edf_factor", "HERMES_SLO_TTFT_TARGET": "ttft_target",
           "HERMES_SLO_PARITY_GAIN": "parity_gain", "HERMES_SLO_DEFER_S": "defer",
           "HERMES_SLO_DEC_REF_Q": "dec_ref_q", "HERMES_SLO_SHED_FACTOR": "shed_factor",
           "HERMES_SLO_SHED_MAX_WAIT_S": "shed_max_wait", "HERMES_SLO_SHED_SLACK": "shed_slack",
           "HERMES_SLO_REF_DEC0": "ref_dec0",
           "HERMES_SLO_REF_DEC_CTX": "ref_dec_ctx", "HERMES_SLO_OWN_CAL0": "own_cal0",
           "HERMES_SLO_OWN_CAL_CTX": "own_cal_ctx", "HERMES_SLO_REF_PF_RATIO": "ref_pf_ratio",
           "HERMES_SLO_SETTLE_QUIET_S": "settle_quiet", "HERMES_SLO_SETTLE_MAX_S": "settle_max",
           "HERMES_SLO_SETTLE_MIN_TOKENS": "settle_min_tokens"}
SLO_NUM_S7 = {"HERMES_SLO_KAPPA": "kappa", "HERMES_SLO_KAPPA_MAX": "kappa_max", "HERMES_SLO_KAPPA_EMERG": "kappa_emerg"}   # checked when S7 is requested


def parse_features(text: str) -> dict | None:
    """The last `[hermes] features {json}` line (the real start; a JIT prewarm pass prints the same flags first)."""
    feats = None
    for m in re.finditer(r"\[hermes\] features (\{.*\})", text):
        try:
            feats = json.loads(m.group(1))
        except ValueError:
            continue
    return feats


def real_start(text: str) -> str:
    """Log text from the last launcher `[hermes] config=` line on: a prewarm pass has its own activation lines."""
    i = text.rfind("[hermes] config=")
    return text if i < 0 else text[i:]


def check(text: str, jit_cache: dict | None = None) -> dict:
    """jit_cache: {"at_ready": n, "at_end": m} = entries of the on-disk Triton cache at readiness and after the
    client (run_bench.sh / the pod run scripts write it as jit_cache.json), or None when it was not recorded."""
    feats = parse_features(text)
    body = real_start(text)
    res = {"features_line": feats is not None, "requested": {}, "not_active": [], "unverified": []}
    if feats is None:
        return res
    for flag, (is_on, act, fail, degr) in FEATURES.items():
        if flag not in feats or not is_on(feats[flag]):
            continue
        failed = [p for p in fail if re.search(p, body)]
        degraded = [p for p in degr if re.search(p, body)]
        active = re.search(act, body) is not None
        if failed or not active:
            status = "INACTIVE"
        elif degraded:
            status = "DEGRADED"
        else:
            status = "ACTIVE"
        res["requested"][flag] = status
        if status != "ACTIVE":
            line = next((l.strip()[:240] for l in body.splitlines()
                         if any(re.search(p, l) for p in failed + degraded)), "no activation line in the log")
            res["not_active"].append({"flag": flag, "status": status, "evidence": line})
    m = re.search(r"slo: installed \((.*)\)", body)
    if m and ON(feats.get("HERMES_SLO", "0")):
        echo = dict(kv.split("=", 1) for kv in m.group(1).split(", ") if "=" in kv)
        for name, flag in SLO_ECHO.items():
            if ON(feats.get(flag, "0")):
                ok = echo.get(name) == "True"
                res["requested"][flag] = "ACTIVE" if ok else "INACTIVE"
                if not ok:
                    res["not_active"].append({"flag": flag, "status": "INACTIVE",
                                              "evidence": f"slo: installed line says {name}={echo.get(name)}"})
        num = dict(SLO_NUM)
        if "HERMES_SLO_REF_STEP_RATIO" in feats:
            num.update(SLO_NUM_S7)
        for flag, name in num.items():
            if flag not in feats:
                continue
            try:
                ok = abs(float(echo[name]) - float(feats[flag])) < 1e-9
            except (KeyError, ValueError):
                ok = False
            res["requested"][flag] = "ACTIVE" if ok else "INACTIVE"
            if not ok:
                res["not_active"].append({"flag": flag, "status": "INACTIVE",
                                          "evidence": f"slo: installed line says {name}={echo.get(name)}, "
                                                      f"config asked for {feats[flag]}"})
        if ON(feats.get("HERMES_SLO_BANK", "0")):
            ok = echo.get("bank", "").startswith("True")
            res["requested"]["HERMES_SLO_BANK"] = "ACTIVE" if ok else "INACTIVE"
            if not ok:
                res["not_active"].append({"flag": "HERMES_SLO_BANK", "status": "INACTIVE",
                                          "evidence": f"slo: installed line says bank={echo.get('bank')}"})
    # S8 (2026-12-10). vLLM's jit_monitor warns on the FIRST USE of a kernel specialization in the serving process,
    # also when Triton loads it from the on-disk cache (A100 warm starts of 2026-12-09/10 print the same three
    # warnings as cold starts; a warm first use costs 0.1-0.4 s once, a cold one 0.3-1.3 s). The warning is therefore
    # recorded, not judged. A real compilation while serving is proven by the on-disk cache growing between readiness
    # and the end of the run (`jit_cache.json`, written by the run scripts): with `jit_prewarm_mode: full` that is
    # DEGRADED (not a measurement of the config that asked for the full prewarm); without the file: NOT_VERIFIED.
    res["jit_first_use_in_serving"] = sorted(set(re.findall(
        r"Triton kernel JIT compilation during inference: (\w+)", body)))
    res["jit_cache"] = jit_cache
    if feats.get("HERMES_JIT_PREWARM_MODE") == "full":
        if not jit_cache or jit_cache.get("at_ready") is None or jit_cache.get("at_end") is None:
            res["requested"]["HERMES_JIT_PREWARM_MODE"] = "NOT_VERIFIED"
            res["unverified"].append({"flag": "HERMES_JIT_PREWARM_MODE",
                                      "evidence": "no jit_cache.json (cache entries at readiness / at the end)"})
        else:
            grown = int(jit_cache["at_end"]) - int(jit_cache["at_ready"])
            res["requested"]["HERMES_JIT_PREWARM_MODE"] = "DEGRADED" if grown > 0 else "ACTIVE"
            if grown > 0:
                res["not_active"].append({"flag": "HERMES_JIT_PREWARM_MODE", "status": "DEGRADED",
                                          "evidence": f"{grown} JIT cache entr(y/ies) written while serving "
                                                      f"({jit_cache['at_ready']} at readiness, {jit_cache['at_end']} "
                                                      f"at the end); first uses: {res['jit_first_use_in_serving']}"})
    return res


def verdict(res: dict) -> str:
    """UNKNOWN: the log has no `[hermes] features` line (other server, or a log from before 2026-12-10)."""
    return "UNKNOWN" if not res["features_line"] else "MISMATCH" if res["not_active"] else "ALL_ACTIVE"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--strict", action="store_true", help="a log without a features line fails")
    ap.add_argument("--no-write", action="store_true", help="do not write features_active.json into the run dir")
    a = ap.parse_args()
    log = pathlib.Path(a.run)
    log = log / "server.log" if log.is_dir() else log
    if not log.exists():
        print(f"{a.run}: NOT CHECKED (no server.log)")
        return 2
    jc = None
    try:
        jc = json.loads((log.parent / "jit_cache.json").read_text())
    except (OSError, ValueError):
        pass
    res = check(log.read_text(errors="replace"), jc)
    res["run"] = str(a.run)
    res["verdict"] = verdict(res)
    if not a.no_write:
        try:
            (log.parent / "features_active.json").write_text(json.dumps(res, indent=1))
        except OSError:
            pass
    if a.json:
        print(json.dumps(res))
    else:
        n = len(res["requested"])
        print(f"{a.run}: features {res['verdict']} ({n - len(res['not_active'])}/{n} requested features active)")
        for x in res["not_active"]:
            print(f"  {x['flag']}: {x['status']}: {x['evidence']}")
        for x in res.get("unverified", []):
            print(f"  {x['flag']}: NOT_VERIFIED: {x['evidence']}")
    if res["verdict"] == "MISMATCH" or (a.strict and res["verdict"] == "UNKNOWN"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

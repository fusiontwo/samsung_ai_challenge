#!/usr/bin/env python3
"""docs/architecture/feature_flags.json: every HERMES_* environment variable of the shipped sources, generated.

Per variable: where it is read (file:line, function, default, the expression that parses it), where it is set,
which key of configs/production/submission.yaml produces it and the value the launcher hands to vLLM for that config
(golden = the production config on a simulated A100 40GB host, the same run as the launcher snapshot), the
optimisation it belongs to and whether that optimisation is on in golden. Locations come from the AST
(tests/characterization/plugin_inventory.py scan_env), production values from the launcher itself
(tests/characterization/launcher_snapshot.py), so the file follows a refactor that moves code (locations change,
nothing else may) and the check below fails when it is stale.

The optimisation IDs are the project's own names (configs/production/submission.yaml header, docs/compliance_matrix.md,
docs/design/, AGENTS.md decisions log); the table below is the one hand-written part.

  python tests/characterization/feature_flags.py --check | --write
"""
from __future__ import annotations

import argparse
import ast
import inspect
import json
import os
import re
import sys
import tempfile
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "docs" / "architecture" / "feature_flags.json"
PRODUCTION = "configs/production/submission.yaml"

# (pattern, optimisation ID, kind). First match wins. kind: switch (turns an optimisation on), option (parameter of
# one), observation (diagnostics only, compliance row 21), launcher (plumbing between launcher, prewarm and plugin),
# research (never in a release config).
IDS = [
    (r"HERMES_SLO_SETTLE_.*", "S14", "option"),
    (r"HERMES_SLO_SHED_SLACK", "S13", "option"),
    (r"HERMES_SLO_TMAX_S", "S7-A3/S13", "option"),
    (r"HERMES_SLO_TMAX_FLOOR", "S10", "option"),
    (r"HERMES_SLO_EDF_SHED", "S11", "switch"),
    (r"HERMES_SLO_SHED_(FACTOR|MAX_WAIT_S)", "S11", "option"),
    (r"HERMES_SLO_(REF_DEC0|REF_DEC_CTX|OWN_CAL0|OWN_CAL_CTX|REF_PF_RATIO|REF_ABS)", "S12", "option"),
    (r"HERMES_SLO_(DEC_REF_Q|DEC_REF_MIN|SPRINT_GUARD_NEXT)", "S10", "option"),
    (r"HERMES_SLO_KAPPA_PARITY", "S8", "switch"),
    (r"HERMES_SLO_PARITY_(GAIN|DUTY)", "S8", "option"),
    (r"HERMES_SLO_DEFER_S", "S9", "option"),
    (r"HERMES_SLO_(REF_STEP_RATIO|READY_FIRST|SPRINT_GUARD|KAPPA_EMERG)", "S7", "option"),
    (r"HERMES_SLO_BANK", "I-19", "switch"),
    (r"HERMES_SLO_BANK_.*", "I-19", "option"),
    (r"HERMES_SLO_SIB_RESERVE", "I-17", "switch"),
    (r"HERMES_SLO_SIB_.*", "I-17", "option"),
    (r"HERMES_SLO_OC_PACE_IDLE", "I-18", "switch"),
    (r"HERMES_SLO_OC_IDLE_WAIT_S", "I-18", "option"),
    (r"HERMES_SLO_OVERCOMMIT", "I-13", "switch"),
    (r"HERMES_SLO_(OC_RESERVE|VICTIM_MIN_DEBT)", "I-13", "option"),
    (r"HERMES_SLO_KAPPA_KV", "I-15", "option"),
    (r"HERMES_SLO_(SPRINT|SPRINT_T|SHORT_MAX)", "I-12", "option"),
    (r"HERMES_SLO_TRACE", "observation", "observation"),
    (r"HERMES_SLO_(BACKFILL|BACKFILL_MAX|UNIFORM)", "S6", "research"),
    (r"HERMES_SLO", "S6", "switch"),
    (r"HERMES_SLO_.*", "S6", "option"),
    (r"HERMES_PREFIX_DEFER", "S3", "switch"),
    (r"HERMES_PREFIX_DEFER_.*", "S3", "option"),
    (r"HERMES_PREFIX_PIN", "I-16", "switch"),
    (r"HERMES_PREFIX_PIN_.*", "I-16", "option"),
    (r"HERMES_READY_RESERVE", "S5", "switch"),
    (r"HERMES_READY_.*", "S5", "option"),
    (r"HERMES_PTH_SEG", "I-14", "switch"),
    (r"HERMES_PTH_SEG.*", "I-14", "option"),
    (r"HERMES_PTH_DEC", "I-14", "switch"),
    (r"HERMES_PTH_DEC_.*", "I-14", "option"),
    (r"HERMES_KERNEL_WARM", "I-14", "switch"),
    (r"HERMES_(PTH_LLDCE|LLDCE)", "LL-DCE", "switch"),
    (r"HERMES_LLDCE_ROWS", "LL-DCE", "option"),
    (r"HERMES_FINAL_LAYER_ROWS", "LL-DCE", "research"),
    (r"HERMES_SEG_FA2", "SEG-FA2", "switch"),
    (r"HERMES_SEG_FA2_.*", "SEG-FA2", "option"),
    (r"HERMES_KVC", "K3", "switch"),
    (r"HERMES_KVC_.*", "K3", "option"),
    (r"HERMES_KVX", "KVX", "switch"),
    (r"HERMES_KVX_.*", "KVX", "option"),
    (r"HERMES_SPA", "SPA", "switch"),
    (r"HERMES_SPA_.*", "SPA", "option"),
    (r"HERMES_MTP_(W|VOCAB)", "MTP-W", "switch"),
    (r"HERMES_MTP_.*", "MTP-W", "option"),
    (r"HERMES_FE_TOK", "FE-TOK", "switch"),
    (r"HERMES_FE_TOK_.*", "FE-TOK", "option"),
    (r"HERMES_EMB_SO", "EMB-SO", "switch"),
    (r"HERMES_EMB_.*", "EMB-SO", "option"),
    (r"HERMES_EMBED_ON_CPU", "EMBED-CPU", "switch"),
    (r"HERMES_GDN_BV8", "GDN-BV8", "switch"),
    (r"HERMES_GDN_(TUNE_T|FI_SM80)", "GDN-research", "research"),
    (r"HERMES_API_FLUSH", "API-FLUSH", "switch"),
    (r"HERMES_API_FLUSH_.*", "API-FLUSH", "option"),
    (r"HERMES_HOSTKV_PRIVATE", "HOST-KV", "switch"),
    (r"HERMES_EXPANDABLE_SEGMENTS", "ALLOC-EXPANDABLE", "switch"),
    (r"HERMES_(DEVICE_CAP_GIB|NONTORCH_RESERVE_GIB|PREEXISTING_USED_BYTES)", "DEVICE-CAP", "launcher"),
    (r"HERMES_(JIT_PREWARM|JIT_PREWARM_MARKER|PREWARM_PORT)", "JIT-PREWARM", "launcher"),
    (r"HERMES_JIT_PREWARM_MODE", "JIT-PREWARM", "launcher"),
    (r"HERMES_(STEP_TRACE|STREAM_TRACE|MEM_TRACE_S|STEP_PROF.*|SCHED_PROF.*)", "observation", "observation"),
    (r"HERMES_(KV_K_SCALES|KV_FAKEQUANT.*)", "KV-precision-research", "research"),
    (r"HERMES_(CONFIG|CONFIG_NAME|BIND_HOST|NVML_INDEX|METRICS)", "launcher", "launcher"),
    (r"VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "HTTP-KEEPALIVE", "launcher"),
]

# Optimisation -> (what, how golden turns it on: a predicate over the production environment, compliance row(s)).
OPTIMISATIONS = {
    "S3": ("prefix-family hold: a request whose shared prefix is being computed by another waits for it",
           lambda e: e.get("HERMES_PREFIX_DEFER") == "1", "12"),
    "S5": ("ready reserve (superseded by S6; not installed when HERMES_SLO=1)",
           lambda e: e.get("HERMES_READY_RESERVE") == "1" and e.get("HERMES_SLO") != "1", "12"),
    "S6": ("SLO controller: TPOT pacing (kappa), TTFT pressure, EDF order of cold documents",
           lambda e: e.get("HERMES_SLO") == "1", "12"),
    "S7": ("margin keeping: reference-relative TPOT target, ready-first, sprint guard, step cap",
           lambda e: e.get("HERMES_SLO") == "1" and e.get("HERMES_SLO_READY_FIRST") == "1", "12b"),
    "S7-A3/S13": ("step cap for every step (1.5 s in golden)",
                  lambda e: float(e.get("HERMES_SLO_TMAX_S", "0")) > 0, "12b, 12f"),
    "S8": ("margin parity: kappa = clamp(projected worst TTFT ratio, floor, ceiling)",
           lambda e: e.get("HERMES_SLO_KAPPA_PARITY") == "1", "12c"),
    "S9": ("late binding: empty step while a long step is in flight",
           lambda e: float(e.get("HERMES_SLO_DEFER_S", "0")) > 0, "12c"),
    "S10": ("robust decode reference (lower quartile of decode-only steps), sprint guard counts the next step",
            lambda e: float(e.get("HERMES_SLO_DEC_REF_Q", "0")) > 0, "12d"),
    "S11": ("overload order (Moore-Hodgson over waiting cold documents)",
            lambda e: e.get("HERMES_SLO_EDF_SHED") == "1", "12d"),
    "S12": ("reference anchor: TPOT target = kappa x the measured reference TPOT line, TTFT deadlines x 1.08",
            lambda e: float(e.get("HERMES_SLO_REF_DEC0", "0")) > 0, "12e"),
    "S13": ("slack of the overload order (S11 moves a document back only beyond 1.03x its bound)",
            lambda e: float(e.get("HERMES_SLO_SHED_SLACK", "0")) > 0, "12f"),
    "S14": ("burst settle: an idle engine waits until a burst is visible before a long cold prefill",
            lambda e: float(e.get("HERMES_SLO_SETTLE_QUIET_S", "0")) > 0, "none (scheduling only, rows 12/12a)"),
    "I-12": ("whole-answer sprint: short answers decode alone at single-run speed",
             lambda e: int(e.get("HERMES_SLO_SPRINT", "0")) > 0, "12a"),
    "I-13": ("overcommit admission + prefill paced by free KV blocks",
             lambda e: e.get("HERMES_SLO_OVERCOMMIT") == "1", "12a"),
    "I-15": ("KV-pressure kappa (discarded 2026-12-09)", lambda e: float(e.get("HERMES_SLO_KAPPA_KV", "0")) > 0, "12"),
    "I-16": ("junction pin of a prefix family's pages", lambda e: e.get("HERMES_PREFIX_PIN") == "1", "12a"),
    "I-17": ("sibling reserve / sibling step", lambda e: e.get("HERMES_SLO_SIB_RESERVE") == "1", "12a"),
    "I-18": ("prefill paced by free blocks also when nothing decodes",
             lambda e: e.get("HERMES_SLO_OC_PACE_IDLE") == "1", "12a"),
    "I-19": ("full-chunk banking", lambda e: e.get("HERMES_SLO_BANK") == "1", "12a"),
    "I-14": ("int8_per_token_head KV kernels: SEG-FA2 prefill rows + split-KV decode (pth_seg)",
             lambda e: e.get("HERMES_PTH_SEG") == "1", "5, 13d"),
    "LL-DCE": ("last layer's prefill attention only for sampled rows",
               lambda e: e.get("HERMES_PTH_LLDCE") == "1" or e.get("HERMES_LLDCE") == "1", "13c"),
    "SEG-FA2": ("FP8-KV SEG-FA2 attention backend (the FP8 path, not I-14)",
                lambda e: e.get("HERMES_SEG_FA2") == "1", "13a"),
    "K3": ("decode-time KV block eviction (accuracy-gated)", lambda e: e.get("HERMES_KVC") == "1", "5a"),
    "KVX": ("K3-exact: released blocks attended on the CPU", lambda e: e.get("HERMES_KVX") == "1", "5b"),
    "SPA": ("sparse prefill attention (GRAY)", lambda e: e.get("HERMES_SPA", "0") not in ("0", ""), "13b, 23"),
    "MTP-W": ("windowed native MTP draft head (RULE_UNCERTAIN)",
              lambda e: int(e.get("HERMES_MTP_W", "0") or 0) > 0 or int(e.get("HERMES_MTP_VOCAB", "0") or 0) > 0,
              "4c"),
    "FE-TOK": ("parallel tokenization of one long prompt in pieces", lambda e: e.get("HERMES_FE_TOK") == "1", "13f"),
    "EMB-SO": ("stream-ordered host embedding gather", lambda e: e.get("HERMES_EMB_SO") == "1", "13g"),
    "EMBED-CPU": ("BF16 embedding table in pinned host memory, explicit copies",
                  lambda e: e.get("HERMES_EMBED_ON_CPU", "0") in ("1", "copy"), "8"),
    "GDN-BV8": ("packed GDN decode kernel BV 32 -> 8 on SM80", lambda e: e.get("HERMES_GDN_BV8") == "1", "13h"),
    "GDN-research": ("GDN chunk-size tuning / FlashInfer GDN on SM80",
                     lambda e: e.get("HERMES_GDN_FI_SM80") == "1" or int(e.get("HERMES_GDN_TUNE_T", "0") or 0) > 0,
                     "13"),
    "API-FLUSH": ("API process yields before a batch carrying a request's first token",
                  lambda e: e.get("HERMES_API_FLUSH") == "1", "none (output path, rows 14/15)"),
    "HOST-KV": ("host KV tier in a private pinned tensor (no /dev/shm region)",
                lambda e: e.get("HERMES_HOSTKV_PRIVATE") == "1", "7"),
    "ALLOC-EXPANDABLE": ("torch allocator expandable_segments", lambda e: e.get("HERMES_EXPANDABLE_SEGMENTS") == "1",
                         "11"),
    "DEVICE-CAP": ("torch allocator cap derived from the device-level 24 GiB rule",
                   lambda e: bool(e.get("HERMES_DEVICE_CAP_GIB")), "11"),
    "JIT-PREWARM": ("fresh-container kernel compilation before the real start",
                    lambda e: e.get("HERMES_JIT_PREWARM_MODE", "off") != "off", "13e"),
    "KV-precision-research": ("K scales / KV fake quantisation (dev only)",
                              lambda e: bool(e.get("HERMES_KV_K_SCALES") or e.get("HERMES_KV_FAKEQUANT")), "5"),
    "observation": ("traces and profilers", lambda e: any(
        e.get(k, "0") not in ("0", "") for k in ("HERMES_STEP_TRACE", "HERMES_STREAM_TRACE", "HERMES_MEM_TRACE_S",
                                                  "HERMES_STEP_PROF", "HERMES_SCHED_PROF", "HERMES_SLO_TRACE")), "21"),
    "HTTP-KEEPALIVE": ("uvicorn keep-alive 75 s, longer than the official client's 15 s idle timeout (zero-error fix)",
                       lambda e: int(e.get("VLLM_HTTP_TIMEOUT_KEEP_ALIVE", "5")) > 15, "-"),
    "launcher": ("launcher plumbing", lambda e: True, "-"),
}
# speculative decoding is a vLLM engine argument, not an environment flag: listed for completeness
ENGINE_ARGS = {
    "speculative_config": ("SPEC-NGRAM", "prompt lookup, one draft token per step (method ngram, k = 1)", "4b"),
    "kv_cache_dtype": ("I-14", "int8_per_token_head KV storage (vLLM 0.34)", "5"),
    "renderer_num_workers": ("FE-TOK", "4 renderer workers for the API server's tokenization", "13f"),
    "kv_offloading_backend": ("HOST-KV", "vLLM native CPU KV offloading (added by the launcher's host KV plan)", "7"),
    "kv_offloading_size": ("HOST-KV", "host KV tier in GiB (host KV plan; 32 on the simulated A100 40GB host)", "7"),
    "enable_prefix_caching": ("prefix-cache", "vLLM prefix caching incl. hybrid GDN-state checkpoints", "6"),
    "cache_aware_admission_window": ("cache-aware-admission", "vLLM 0.34 cache-aware admission", "12"),
}


def _id(name: str):
    for pat, oid, kind in IDS:
        if re.fullmatch(pat, name):
            return oid, kind
    return None, None


def _feature_env_sources(launch) -> dict:
    """env name -> hermes.* / top-level keys of the config that feature_env() derives it from (from its AST)."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(launch.feature_env)))
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if isinstance(k, ast.Constant) and isinstance(k.value, str):
                    keys = []
                    for sub in ast.walk(v):
                        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute) and sub.func.attr == "get" \
                                and sub.args and isinstance(sub.args[0], ast.Constant):
                            base = sub.func.value
                            pre = "" if isinstance(base, ast.Name) and base.id == "cfg" else "hermes."
                            if ("%s%s" % (pre, sub.args[0].value)) not in keys:
                                keys.append("%s%s" % (pre, sub.args[0].value))
                    out[k.value] = keys
    # emb (embed_on_cpu) is computed before the dict
    out["HERMES_EMBED_ON_CPU"] = ["hermes.embed_on_cpu"]
    return out


def _production_exec(ls, launch) -> dict:
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            rec = ls._Run(launch, ls.HOSTS[ls.DEFAULT_HOST], tmp).run(PRODUCTION)
    finally:
        os.chdir(old)
    return rec["exec"]


def _argv_value(argv: list, key: str):
    """Value of `--key-name` in the `vllm serve` argv (JSON-decoded where possible; True for a bare switch)."""
    flag = "--" + key.replace("_", "-")
    if flag not in argv:
        return None
    i = argv.index(flag)
    if i + 1 >= len(argv) or argv[i + 1].startswith("--"):
        return True
    try:
        return json.loads(argv[i + 1])
    except ValueError:
        return argv[i + 1]


def build() -> dict:
    sys.path.insert(0, str(HERE))
    import launcher_snapshot as ls
    import plugin_inventory as pi
    launch = ls._launch()
    cfg = launch.load_config(ROOT / PRODUCTION)
    yaml_env = (cfg.get("hermes", {}) or {}).get("env", {}) or {}
    derived = _feature_env_sources(launch)
    prod_exec = _production_exec(ls, launch)
    prod = prod_exec["env"]
    occ = [o for o in pi.scan_env() if o["name"].startswith("HERMES_") or o["name"] in derived]
    names = sorted({o["name"] for o in occ} | {k for k in prod if k.startswith("HERMES_")})
    flags = []
    for n in names:
        oid, kind = _id(n)
        rec = {"name": n, "id": oid, "kind": kind, "reads": [], "sets": [], "mentions": []}
        for o in occ:
            if o["name"] != n:
                continue
            at = "%s:%d" % (o["file"], o["line"])
            if o["role"] == "read":
                rec["reads"].append({"at": at, "in": o["scope"], "default": o["default"], "parser": o["parser"],
                                     **({"option": o["option"]} if "option" in o else {})})
            elif o["role"] == "set":
                rec["sets"].append({"at": at, "in": o["scope"]})
            else:
                rec["mentions"].append({"at": at, "in": o["scope"]})
        for k in ("reads", "sets", "mentions"):          # order independent of the file a definition lives in
            rec[k].sort(key=lambda r: json.dumps({a: b for a, b in r.items() if a != "at"}, sort_keys=True))
        if n in yaml_env:
            src = "%s: hermes.env.%s" % (PRODUCTION, n)
        elif n in derived:
            src = "%s: derived by the launcher (feature_env) from %s" % (
                PRODUCTION, ", ".join(derived[n]) or "constants")
        else:
            src = None
        val = prod.get(n)
        defaults = sorted({str(r["default"]) for r in rec["reads"]})
        rec["golden"] = {"value": val, "source": src,
                         "state": ("unset: the default of every read applies" if val is None else
                                   "set to its default" if defaults == [val] else "set")}
        if not rec["reads"]:
            rec["note"] = ("read by vLLM, not by src/hermes" if not n.startswith("HERMES_")
                           else "read by no Python file under src/hermes")
        flags.append(rec)
    opts = {}
    for oid, (what, on, row) in OPTIMISATIONS.items():
        opts[oid] = {"what": what, "golden": "on" if on(prod) else "off", "compliance_row": row,
                     "flags": [f["name"] for f in flags if f["id"] == oid]}
    other = {k: {"value": v, "set_by": "launcher"} for k, v in prod.items()
             if not k.startswith("HERMES_") and k not in ("PATH", "HOME", "TRITON_CACHE_DIR")}
    engine = {}
    for k, (oid, what, row) in ENGINE_ARGS.items():       # from the argv, which includes the launcher's host KV plan
        engine[k] = {"id": oid, "what": what, "compliance_row": row, "golden": _argv_value(prod_exec["argv"], k)}
    return json.loads(json.dumps({
        "what": "HERMES_* environment flags of golden; generated by tests/characterization/feature_flags.py",
        "golden_values": "launcher environment and `vllm serve` argv for %s on a simulated A100 40GB host "
                         "(tests/characterization/launcher_snapshot.py, host a100_40)" % PRODUCTION,
        "kinds": {"switch": "turns an optimisation on", "option": "parameter of an optimisation",
                  "observation": "diagnostics only (compliance row 21)",
                  "launcher": "plumbing between launcher, prewarm and plugin", "research": "never in a release config"},
        "optimisations": opts,
        "engine_args": engine,
        "other_env": other,
        "flags": flags,
    }))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    data = build()
    text = json.dumps(data, indent=1, ensure_ascii=False) + "\n"
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text)
        print(f"wrote {OUT.relative_to(ROOT)} ({len(data['flags'])} flags, {len(data['optimisations'])} IDs)")
        return 0
    same = OUT.exists() and OUT.read_text() == text
    print("feature flags: up to date" if same else f"{OUT.relative_to(ROOT)} is stale: run --write")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())

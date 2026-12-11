"""Compliance guard of the launcher: configs that set forbidden engine options are refused before anything starts
(docs/compliance_matrix.md). Pure functions of the config dict."""
from __future__ import annotations

# Keys that may never appear in any config that can be released.
FORBIDDEN_ALWAYS = {
    "quantization": "weight quantization is prohibited (BF16 fixed)",
    "speculative_model": "separate draft model is prohibited",
    "num_speculative_tokens": "set it inside speculative_config",
    "load_format": "weights must be loaded unchanged from /model",
}

# Speculative decoding. Official Q&A (relayed by the user 2026-12-10 ~21:30 KST, docs/competition_rules.md): ALLOWED are
# the model's native MTP head and candidates taken from the request's own prompt / output, verified by the designated
# model; a separate draft model stays prohibited. So: only these methods, never a `model` entry that names other
# weights, and no cache of OTHER requests' outputs (suffix decoding's global cache).
SPEC_METHODS_ALLOWED = {
    "mtp": "native MTP head of the served checkpoint",
    "qwen3_5_mtp": "native MTP head of the served checkpoint",
    "ngram": "prompt lookup: n-grams of the request's own prompt and output",
    "ngram_gpu": "prompt lookup: n-grams of the request's own prompt and output",
    "suffix": "suffix match over the request's own prompt and output (global cache must be 0)",
}


def check_speculative(sc: object) -> list[str]:
    if not isinstance(sc, dict):
        return ["speculative_config: must be a mapping with an allowed method"]
    errs = []
    method = sc.get("method")
    if method not in SPEC_METHODS_ALLOWED:
        errs.append(f"speculative_config.method={method}: only {sorted(SPEC_METHODS_ALLOWED)} are allowed "
                    "(native MTP, or candidates from the request's own prompt / output); a draft model is prohibited")
    model = sc.get("model")
    if model not in (None, "/model", "${MODEL_PATH}"):
        errs.append(f"speculative_config.model={model}: no weights other than the served checkpoint")
    if method == "suffix" and int(sc.get("suffix_decoding_max_cached_requests", 0) or 0) != 0:
        errs.append("speculative_config: suffix decoding must not cache other requests' outputs "
                    "(suffix_decoding_max_cached_requests: 0)")
    return errs


# Keys allowed only in dev configs (configs/experiments with dev_only: true).
FORBIDDEN_PRODUCTION = {
    "cpu_offload_gb": "zero-copy UVA weight access: compliance unclear, dev-only",
    "enforce_eager": "allowed but slow; production must say so explicitly via hermes.allow_eager",
}


def check_compliance(cfg: dict) -> list[str]:
    errs = []
    va = cfg.get("vllm_args", {}) or {}
    dtype = va.get("dtype", "bfloat16")
    if dtype not in ("bfloat16", "auto"):
        errs.append(f"dtype={dtype}: weights must stay BF16")
    for k, why in FORBIDDEN_ALWAYS.items():
        if k in va:
            errs.append(f"{k}: {why}")
    if "speculative_config" in va:
        errs += check_speculative(va["speculative_config"])
    h = cfg.get("hermes", {}) or {}
    if "memory_cap_gib" in h and h["memory_cap_gib"] is None and not h.get("reference_only"):
        errs.append("memory_cap_gib may be omitted from the memory plan only for a BF16 reference")
    if str(h.get("embed_on_cpu", "")).lower() == "uva" and not h.get("dev_only"):
        errs.append("embed_on_cpu=uva: zero-copy UVA weight access, compliance unclear, dev-only")
    if h.get("embed_on_cpu") and h.get("embed_on_cpu") != "uva" and not (va.get("enable_prompt_embeds") and va.get("language_model_only")):
        errs.append("embed_on_cpu=copy needs enable_prompt_embeds and language_model_only (embeddings outside the graph)")
    if h.get("spa") and not (h.get("dev_only") or h.get("gray_ack")):
        errs.append("spa: sparse prefill attention is GRAY (compliance matrix row 13b); dev configs only, or a "
                    "candidate with hermes.gray_ack naming the user's approval")
    if any(int((h.get("env") or {}).get(k) or 0) > 0 for k in ("HERMES_MTP_W", "HERMES_MTP_VOCAB")) \
            and not (h.get("dev_only") or h.get("gray_ack")):
        errs.append("HERMES_MTP_W / HERMES_MTP_VOCAB: a restricted draft head is RULE_UNCERTAIN (compliance matrix row 4c); "
                    "dev configs only, or hermes.gray_ack naming the approval / the research purpose")
    if (h.get("env") or {}).get("HERMES_KV_FAKEQUANT") and not h.get("dev_only"):
        errs.append("HERMES_KV_FAKEQUANT: KV-precision emulation is a research tool (dev_only configs only)")
    if (h.get("env") or {}).get("HERMES_STEP_PROF") and not h.get("dev_only"):
        errs.append("HERMES_STEP_PROF: the step profiler is an observation tool (environment of a diagnostic run or "
                    "dev_only configs only)")
    if int((h.get("env") or {}).get("HERMES_SCHED_PROF", 0) or 0) >= 2 and not h.get("dev_only"):
        errs.append("HERMES_SCHED_PROF=2: cProfile of the scheduler is an observation tool (environment of a "
                    "diagnostic run or dev_only configs only)")
    if h.get("spa") and not h.get("seg_fa2"):
        errs.append("spa needs seg_fa2 (it runs on the SEG-FA2 prefill path)")
    if not h.get("dev_only", False):
        for k, why in FORBIDDEN_PRODUCTION.items():
            if k in va and not (k == "enforce_eager" and cfg.get("hermes", {}).get("allow_eager")):
                errs.append(f"{k}: {why}")
    return errs

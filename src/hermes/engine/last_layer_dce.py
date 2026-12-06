"""LL-DCE: final-layer dead-compute elimination for prefill attention (flag HERMES_LLDCE=1, needs HERMES_SEG_FA2=1).

Observation (exact, no approximation): Qwen3.5-9B's last decoder layer (31) is a full-attention layer. For a prompt row
that is not sampled, layer 31's attention output only feeds row-wise operations (output gate, o_proj, residual add,
RMSNorm, MLP, final norm) whose result is never read: vLLM samples one row per request (the last scheduled row) and
the prefix cache stores layer 31's K/V, which are computed *before* attention from the layer input. So in layer 31 the
prefill attention only has to be computed for the last row of each request; every other row is dead.
We compute the last 2 rows (HERMES_LLDCE_ROWS): with a single query row FA2 switches to its GQA-packed kernel
configuration and the row differs by ~1 ulp; with >= 2 rows it is bit-identical to the full call.

Mechanism: FlashInferImpl.forward is wrapped to mark calls of the model's last layer; on such a call the SEG-FA2
prefill wrapper computes only the last R query rows of each prefill request (R = 2, or the K3 scoring window when K3
is on) with the same key segmentation and merge order as the full call (bit-identical rows, test_last_layer_dce.py),
and writes zeros into the dead rows (finite values; row-independent consumers). KV writes and decode rows are
untouched. Saving: 1/8 of all prefill attention FLOPs (~4-7% of a long cold prefill on the A100 model).

Off automatically (never wrong): paused while any live request needs prompt logprobs (also vLLM's startup
warmup); disabled for speculative decoding, a last layer that is not
full attention, or any error in the SEG-FA2 path (the wrapper falls back to FlashInfer, full rows).
"""
from __future__ import annotations

import collections
import os
import re

STATE = {"enabled": os.environ.get("HERMES_LLDCE", "0") == "1", "n_layers": None, "cur_last": False,
         "why_off": None}
PLP_REQS: set = set()       # live requests that need prompt logprobs (every row): LL-DCE pauses while non-empty
STATS = collections.Counter()
_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def active() -> bool:
    return STATE["enabled"] and STATE["cur_last"] and not PLP_REQS


def disable(why: str, log=None) -> None:
    if STATE["enabled"]:
        STATE["enabled"] = False
        STATE["why_off"] = why
        if log:
            log("lldce: DISABLED (%s)" % why)


def install(log=print) -> None:
    from vllm.v1.attention.backends import flashinfer as fib

    Impl = fib.FlashInferImpl
    orig_init, orig_fwd = Impl.__init__, Impl.forward

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        if STATE["n_layers"] is None:
            try:
                from vllm.config import get_current_vllm_config
                cfg = get_current_vllm_config()
                hf = cfg.model_config.hf_text_config
                STATE["n_layers"] = int(hf.num_hidden_layers)
                types = getattr(hf, "layer_types", None)
                if types is not None and types[-1] != "full_attention":
                    disable("last layer is %s, not full attention" % types[-1], log)
                if cfg.speculative_config is not None:
                    disable("speculative decoding configured", log)
                if cfg.parallel_config.pipeline_parallel_size != 1:
                    disable("pipeline parallel", log)
            except Exception as e:  # noqa: BLE001
                disable("config check failed: %s: %s" % (type(e).__name__, e), log)

    def forward(self, layer, *a, **kw):
        last = getattr(layer, "_hermes_is_last", None)
        if last is None:
            m = _LAYER_RE.search(getattr(layer, "layer_name", "") or "")
            n = STATE["n_layers"]
            last = layer._hermes_is_last = bool(m and n and int(m.group(1)) == n - 1)
        STATE["cur_last"] = last
        try:
            return orig_fwd(self, layer, *a, **kw)
        finally:
            STATE["cur_last"] = False

    Impl.__init__, Impl.forward = __init__, forward

    try:
        from vllm.v1.worker.gpu.sample.prompt_logprob import PromptLogprobsWorker
        orig_add, orig_rm = PromptLogprobsWorker.add_request, PromptLogprobsWorker.remove_request

        def add_request(self, req_id, req_index, sampling_params):
            # vLLM's own startup warmup uses prompt logprobs too (warmup.py, "_v2_mixed_warmup*"): pause, not disable
            if sampling_params is not None and getattr(sampling_params, "prompt_logprobs", None) is not None:
                PLP_REQS.add(req_id)
                STATS["prompt_logprob_reqs"] += 1
            return orig_add(self, req_id, req_index, sampling_params)

        def remove_request(self, req_id, *a, **kw):
            PLP_REQS.discard(req_id)
            return orig_rm(self, req_id, *a, **kw)

        PromptLogprobsWorker.add_request = add_request
        PromptLogprobsWorker.remove_request = remove_request
    except Exception as e:  # noqa: BLE001 - cannot guarantee the guard -> stay off
        disable("prompt-logprobs guard not installable: %s" % e, log)
    log("lldce: installed (enabled=%s)" % STATE["enabled"])

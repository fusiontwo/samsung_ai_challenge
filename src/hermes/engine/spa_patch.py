"""SPA install (flag HERMES_SPA=1|shadow, needs HERMES_SEG_FA2=1). Kernel and method: src/hermes/kernels/spa.py.

GRAY (compliance matrix row 13b): approximate prefill attention. Developed on the user's directive of 2026-12-08;
never in a released config without the user's explicit approval (launcher guard: hermes.spa needs dev_only or
gray_ack).

Modes
- HERMES_SPA=1       sparse rows are served by SPA (rows [0, c - TAIL) of chunks with context >= MIN_CTX);
- HERMES_SPA=shadow  the output is the exact dense one; SPA runs beside it on the same inputs and the relative
                     error of the sparse rows is logged per layer (diagnostics: extra compute, host syncs).
Layers: HERMES_SPA_DENSE_LAYERS (model layer indices, comma separated) stay dense. The model's last layer is
always dense (LL-DCE computes only its sampled rows anyway).
Zero-error rule: any exception in SPA logs once, turns SPA off for good, and the call is served dense (SEG-FA2).
"""
from __future__ import annotations

import collections
import os
import re

MODE = os.environ.get("HERMES_SPA", "0").lower()
DENSE_LAYERS = {int(x) for x in os.environ.get("HERMES_SPA_DENSE_LAYERS", "").replace(" ", "").split(",") if x}
LOG_EVERY = int(os.environ.get("HERMES_SPA_LOG_EVERY", "2000"))
STATE = {"enabled": MODE in ("1", "on", "shadow"), "shadow": MODE == "shadow", "layer": None, "n_layers": None,
         "spa": None, "log": print}
SHADOW = collections.defaultdict(lambda: [0, 0.0, 0.0])   # layer -> [n, sum rel L2, max rel L2]
# shadow sweep: every eligible call is evaluated at each TAU; key (tau, layer|depth bucket) -> [n, sum err, max err,
# sum kept key fraction]
SHADOW_TAUS = [float(x) for x in os.environ.get("HERMES_SPA_SHADOW_TAUS", "").split(",") if x]
SWEEP = collections.defaultdict(lambda: [0, 0.0, 0.0, 0.0])
# shadow grid of FIXED keep fractions x row groups: "0.1x1,0.2x8" -> [(0.1, 1), (0.2, 8)]; key (rho, "G<ng> <depth>")
# a trailing "d" turns Delta on for that point ("0.1x8d"), "m" turns on mean-Delta ("0.1x8m")
SHADOW_GRID = [(float(r), int(g.rstrip("dm")), {"d": "row", "m": "mean"}.get(g[-1], False))
               for r, g in (x.split("x") for x in
                            os.environ.get("HERMES_SPA_SHADOW_GRID", "").replace(" ", "").split(",") if x)]
_LAYER_RE = re.compile(r"layers\.(\d+)\.")


def active_for_layer() -> bool:
    lay = STATE["layer"]
    if not STATE["enabled"] or lay is None:
        return False
    n = STATE["n_layers"]
    return lay not in DENSE_LAYERS and not (n is not None and lay == n - 1)


def disable(where, e) -> None:
    if STATE["enabled"]:
        STATE["enabled"] = False
        STATE["log"]("spa: DISABLED after %s error, dense from now on: %s: %s" % (where, type(e).__name__, e))


def get(device):
    """Lazily built selection buffers (first eligible call, after vLLM's memory profile; reserved by the launcher)."""
    s = STATE["spa"]
    if s is None:
        from hermes.kernels.spa import SPA
        s = STATE["spa"] = SPA(16, 4, 256, device)
    return s


def maybe_log():
    from hermes.kernels import spa
    n = spa.STATS["calls"]
    if n in (1, 50, 500) or (LOG_EVERY and n % LOG_EVERY == 0):
        msg = spa.summary()
        if STATE["shadow"] and SHADOW:
            msg += "; shadow rel L2 per layer (mean/max): " + ", ".join(
                "L%d %.4f/%.4f" % (lay, v[1] / max(1, v[0]), v[2]) for lay, v in sorted(SHADOW.items()))
        STATE["log"](msg)
        if SWEEP:
            STATE["log"]("spa sweep (tau key: n, mean err, max err, kept keys): " + "; ".join(
                "%.3f %s: %d %.4f %.4f %.3f" % (t, k, v[0], v[1] / max(1, v[0]), v[2], v[3] / max(1, v[0]))
                for (t, k), v in sorted(SWEEP.items(), key=lambda x: (x[0][0], str(x[0][1])))))


def depth_bucket(ctx_len: int) -> str:
    return "d<64K" if ctx_len < 65536 else ("d<128K" if ctx_len < 131072 else "d>=128K")


def record_sweep(tau: float, ctx_len: int, err: float, kept: float, key=None) -> None:
    for key in ((key,) if key else ("L%d" % STATE["layer"], depth_bucket(ctx_len))):
        v = SWEEP[(tau, key)]
        v[0] += 1
        v[1] += err
        v[2] = max(v[2], err)
        v[3] += kept


def record_shadow(err: float) -> None:
    v = SHADOW[STATE["layer"]]
    v[0] += 1
    v[1] += err
    v[2] = max(v[2], err)


def install(log=print) -> None:
    from vllm.v1.attention.backends import flashinfer as fib

    STATE["log"] = log
    Impl = fib.FlashInferImpl
    orig_init, orig_fwd = Impl.__init__, Impl.forward

    def __init__(self, *a, **kw):
        orig_init(self, *a, **kw)
        if STATE["n_layers"] is None:
            try:
                from vllm.config import get_current_vllm_config
                STATE["n_layers"] = int(get_current_vllm_config().model_config.hf_text_config.num_hidden_layers)
            except Exception as e:  # noqa: BLE001 - without the layer count the last layer cannot be recognised
                disable("config", e)

    def forward(self, layer, *a, **kw):
        idx = getattr(layer, "_hermes_layer_idx", None)
        if idx is None:
            m = _LAYER_RE.search(getattr(layer, "layer_name", "") or "")
            idx = layer._hermes_layer_idx = int(m.group(1)) if m else -1
        STATE["layer"] = idx if idx >= 0 else None
        try:
            return orig_fwd(self, layer, *a, **kw)
        finally:
            STATE["layer"] = None

    Impl.__init__, Impl.forward = __init__, forward
    from hermes.kernels import spa
    log("spa: installed (mode %s, min ctx %d, sink %d, window %d, tail %d, tau %.3f, rho [%.2f, %.2f], sample %d, "
        "dense layers %s)" % (MODE, spa.MIN_CTX, spa.SINK, spa.WINDOW, spa.TAIL, spa.TAU, spa.RHO_MIN, spa.RHO_MAX,
                              spa.SAMPLE, sorted(DENSE_LAYERS) or "none"))

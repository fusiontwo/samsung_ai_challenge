"""GDN-TRIL-ILP (flag HERMES_GDN_TRIL_ILP=1): route FLA's solve_tril for 64-token chunks to the interleaved kernel of
hermes.kernels.gdn_tril (bit-identical per launch config; see that module). Rebinds `solve_tril` in the vendored FLA
modules that imported it by name. Refuses on TMA platforms (stock path differs) and logs one line either way."""
from __future__ import annotations

import importlib

PKG = "vllm.third_party.flash_linear_attention.ops"
USERS = ("chunk", "kda")


def install(log=print) -> bool:
    try:
        st = importlib.import_module(PKG + ".solve_tril")
        utils = importlib.import_module(PKG + ".utils")
        if getattr(st.solve_tril, "_hermes_tril_ilp", False):
            return True
        if getattr(utils, "is_tma_supported", False):
            log("gdn_tril: not installed (TMA path active; the interleaved kernel copies the non-TMA path)")
            return False
        from hermes.kernels.gdn_tril import make_solve_tril
        stock = st.solve_tril
        fn = make_solve_tril(stock, st.prepare_chunk_indices, st.FLA_TRIL_PRECISION)
        guard = getattr(utils, "input_guard", None)
        if guard is not None:
            fn = guard(fn)
            fn._hermes_tril_ilp = True
        st.solve_tril = fn
        bound = ["solve_tril"]
        for u in USERS:
            try:
                m = importlib.import_module(PKG + "." + u)
            except Exception:  # noqa: BLE001
                continue
            if getattr(m, "solve_tril", None) is stock:
                m.solve_tril = fn
                bound.append(u)
        log("gdn_tril: solve_tril BT=64 -> interleaved forward substitution (bit-identical per launch config; %s)"
            % ", ".join(bound))
        return True
    except Exception as e:  # noqa: BLE001
        log("gdn_tril: not installed (%s: %s)" % (type(e).__name__, e))
        return False

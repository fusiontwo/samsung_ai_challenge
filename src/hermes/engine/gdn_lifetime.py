"""GDN-LIFETIME (flag HERMES_GDN_LIFETIME=1): release three GDN prefill intermediates as soon as their last reader
has been launched, so the transient peak of a prefill step (it sizes the KV pool) drops. Research, 2026-12-12.

Static analysis (docs/research/hx_1212/gdn_lifetime_1212.md, MODEL): on the A100 the step peak is inside every GDN
layer at FLA's chunk_fwd_o, ~1129 MiB for an 8192-token prefill beside a live decode; about half of the live bytes
there are already dead. Package A = C1 + C2 + C4 lowers the GDN peak to ~777 MiB (MLP 768 then nearly binds):
~352 MiB, ~20 KV blocks of 1088 tokens.

  C1  QwenGatedDeltaNetAttention._forward_core: after causal_conv1d_fn, drop the pre-conv qkv rows
      (mixed_qkv_non_spec_T, conv_input_non_spec unless the FlashInfer prefill backend reads them). With a live
      decode (any decode row counts as a spec row under n-gram) that tensor is an index_select copy, 128 MiB.
  C2  same function, after fused_post_conv_prep: drop the conv output (128 MiB) unless split_non_spec, where the
      decode rows are read from it later.
  C4  FLA chunk_gated_delta_rule_fwd: A is dead after recompute_w_u_fwd, w and u after chunk_gated_delta_rule_fwd_h
      (returned only at SUPPRESS_LEVEL >= 3; the autograd forward ignores A).

Why exact: no kernel, shape, launch order or value changes; only Python references are dropped earlier. The caching
allocator returns the block to the same stream's pool, and stream order keeps a later kernel from overwriting it
before the earlier reader ran. Source rewrites refuse (and log) unless every v0.34 anchor is found exactly once.
"""
from __future__ import annotations

import importlib
import inspect
import sys
import textwrap

GDN_MOD = "vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn"
GDN_CLS = "QwenGatedDeltaNetAttention"
FLA_MOD = "vllm.third_party.flash_linear_attention.ops.chunk"
MLP_MOD = "vllm.model_executor.models.qwen2_moe"
MLP_CLS = "Qwen2MoeMLP"
M2_ANCHOR = "    out = maybe_fused_act_quant(self.act_fn, gate_up, self.down_proj)\n"
M2_INSERT = M2_ANCHOR + "    del gate_up  # HERMES GDN-LIFETIME M2: dead before down_proj\n"
FLA_FN = "chunk_gated_delta_rule_fwd"

C1_ANCHOR = "            metadata=attn_metadata,\n        ).transpose(0, 1)\n"
C1_INSERT = ("            metadata=attn_metadata,\n        ).transpose(0, 1)\n"
             "        # HERMES GDN-LIFETIME C1: the pre-conv rows are dead unless FlashInfer reads them\n"
             "        mixed_qkv_non_spec_T = None\n"
             "        if self.gdn_prefill_backend != \"flashinfer\":\n"
             "            conv_input_non_spec = None\n")
C2_ANCHOR = "        query_non_spec = query_non_spec.unsqueeze(0)\n"
C2_INSERT = ("        # HERMES GDN-LIFETIME C2: the conv output is dead unless the decode rows are read from it\n"
             "        conv_output_prefill = None\n"
             "        if not split_non_spec:\n"
             "            mixed_qkv_non_spec = None\n"
             "        query_non_spec = query_non_spec.unsqueeze(0)\n")
C4_H = "    h, v_new, final_state = chunk_gated_delta_rule_fwd_h(\n"
C4_O = "    o = chunk_fwd_o(\n"


def _rewrite(src: str, pairs) -> str:
    src = textwrap.dedent(src)
    for anchor, new in pairs:
        if src.count(anchor) != 1:
            raise RuntimeError(f"GDN-LIFETIME: anchor not found exactly once: {anchor.strip()[:60]!r}")
        src = src.replace(anchor, new, 1)
    return src


def core_source(src: str) -> str:
    return _rewrite(src, [(C1_ANCHOR, C1_INSERT), (C2_ANCHOR, C2_INSERT)])


def fla_source(src: str) -> str:
    return _rewrite(src, [
        (C4_H, "    if SUPPRESS_LEVEL < 3:\n        A = None  # HERMES GDN-LIFETIME C4\n" + C4_H),
        (C4_O, "    if SUPPRESS_LEVEL < 3:\n        w = u = None  # HERMES GDN-LIFETIME C4\n" + C4_O),
    ])


def mlp_source(src: str) -> str:
    return _rewrite(src, [(M2_ANCHOR, M2_INSERT)])


def install_m2(log=print) -> bool:
    """M2 (flag HERMES_GDN_LIFETIME_M2=1): Qwen2MoeMLP.forward (Qwen3.5's dense MLP) keeps gate_up (2 x 12288 per
    token, 384 MiB at 8192 tokens) bound while down_proj runs; it is dead once SiLU-mul has read it. Counts at the step
    peak only once the GDN peak is below the MLP's (MODEL: after package A + C7)."""
    try:
        mod = importlib.import_module(MLP_MOD)
        cls = getattr(mod, MLP_CLS)
        old = cls.__dict__["forward"]
        ns = dict(mod.__dict__)
        exec(compile(mlp_source(inspect.getsource(old)), mod.__file__, "exec"), ns)
        new = ns["forward"]
        new._hermes_gdn_lifetime = True
        new.__qualname__ = old.__qualname__
        cls.forward = new
        log("gdn_lifetime: M2 MLP gate_up released before down_proj")
        return True
    except Exception as e:
        log(f"gdn_lifetime: M2 DISABLED ({type(e).__name__}: {e})")
        return False


def install(log=print) -> bool:
    try:
        fla = importlib.import_module(FLA_MOD)
        old_fn = getattr(fla, FLA_FN)
        exec(compile(fla_source(inspect.getsource(old_fn)), fla.__file__, "exec"), fla.__dict__)
        new_fn = fla.__dict__[FLA_FN]
        new_fn._hermes_gdn_lifetime = True
        for m in list(sys.modules.values()):          # rebind every module that imported the old function by name
            d = getattr(m, "__dict__", None)
            if d and d.get(FLA_FN) is old_fn:
                d[FLA_FN] = new_fn

        gdn = importlib.import_module(GDN_MOD)
        cls = getattr(gdn, GDN_CLS)
        old_core = cls.__dict__["_forward_core"]
        ns = dict(gdn.__dict__)
        exec(compile(core_source(inspect.getsource(old_core)), gdn.__file__, "exec"), ns)
        new_core = ns["_forward_core"]
        new_core._hermes_gdn_lifetime = True
        new_core.__qualname__ = old_core.__qualname__
        cls._forward_core = new_core
        log("gdn_lifetime: GDN prefill intermediates released early (C1 pre-conv rows, C2 conv output, C4 FLA A/w/u)")
        return True
    except Exception as e:                            # the stock path stays; the feature check reports it inactive
        log(f"gdn_lifetime: DISABLED ({type(e).__name__}: {e})")
        return False

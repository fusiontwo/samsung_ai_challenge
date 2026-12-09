"""GDN-BV8 (flag HERMES_GDN_BV8=1): backport of vLLM PR #68576 to v0.34 — on SM80 (A100) with an FP32 recurrent
state and K == V == 128 (Qwen3.5-9B: mamba_ssm_dtype float32, linear key/value head dim 128), the packed GDN decode
kernel uses a value tile BV = 8 instead of 32.

Why exact: only the tiling of the V dimension across programs changes; every program still reduces over the whole K
(BK = 128) in the same order, so the output and the updated state are bit-identical (the PR checks 236 shapes over
3 consecutive steps; tests/correctness/test_gdn_bv8.py checks BV 8 vs 32 on our shapes). Upstream A100 numbers:
kernel 1.125x geometric mean (B=1, HV=32: up to 1.46x, registers 217 -> 70 per thread), Qwen3.5-9B TPOT -0.5..-1.2 %.
Our A100 trace: grid [4, 32, 1] (BV 32), 7.2 us per call, 0.166 ms per decode step at batch 1.

The patch rewrites one function of vllm/third_party/flash_linear_attention/ops/fused_recurrent.py from its source
(adds the SM80 branch the PR adds, right after the SM90 branch) and rebinds every module attribute that held the old
function. It refuses (and logs) unless the v0.34 anchor text is found exactly once.
"""
from __future__ import annotations

import importlib
import inspect
import sys
import textwrap

MOD = "vllm.third_party.flash_linear_attention.ops.fused_recurrent"
FN = "fused_recurrent_gated_delta_rule_packed_decode"
ANCHOR = "        BV = 4\n    num_stages = 3\n"
INSERT = ("        BV = 4\n"
          "    elif (\n"
          "        K == V == 128\n"
          "        and initial_state.dtype == torch.float32\n"
          "        and current_platform.is_cuda()\n"
          "        and current_platform.is_device_capability(80, device_id=dev.index)\n"
          "    ):\n"
          "        # HERMES GDN-BV8 (vLLM PR #68576): tuned on A100 for FP32 state; BF16 keeps the default tile.\n"
          "        BV = 8\n"
          "    num_stages = 3\n")


def patched_source(src: str) -> str:
    src = textwrap.dedent(src)
    if src.count(ANCHOR) != 1:
        raise RuntimeError("GDN-BV8: v0.34 anchor not found exactly once (vLLM changed?)")
    if "is_device_capability(80" in src:
        raise RuntimeError("GDN-BV8: an SM80 branch already exists (upstream fix present?)")
    return src.replace(ANCHOR, INSERT, 1)


def install(log=print) -> bool:
    try:
        mod = importlib.import_module(MOD)
        old = getattr(mod, FN)
        new_src = patched_source(inspect.getsource(old))
        code = compile(new_src, mod.__file__, "exec")
        ns = mod.__dict__
        exec(code, ns)                     # redefines FN (with its decorators) in the module namespace
        new = ns[FN]
        new._hermes_gdn_bv8 = True
        n = 0
        for m in list(sys.modules.values()):
            d = getattr(m, "__dict__", None)
            if not d:
                continue
            for k, v in list(d.items()):
                if v is old:
                    setattr(m, k, new)
                    n += 1
        log("plugin: GDN-BV8 installed (SM80 + FP32 state: packed GDN decode BV 32 -> 8; %d references rebound)", n)
        return True
    except Exception as e:  # noqa: BLE001
        log("plugin: GDN-BV8 NOT installed (%s: %s)", type(e).__name__, e)
        return False

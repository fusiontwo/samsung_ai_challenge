"""HX-PV2 hd256 attention: build / load the extension in csrc/hx_attn (research, not wired into serving).

The extension holds two kernels with the same tile traits and compile flags: HX-PV2 (PV product on a 4 x 2 warp grid,
P through shared memory) and an unmodified FlashAttention-2 v2.7.4 kernel as the reference. Both need FA2's headers
(csrc/flash_attn/src of flash-attention 2.7.4) and CUTLASS 3.x headers: HX_FA2_SRC / HX_CUTLASS_INC point at them.

Tiles (build-time): "a100" = 128 x 64, 8 warps, PV 4 x 2 (FA2's own hd256 tile on SM80, 144.5 KB smem);
"small" = 64 x 32, 4 warps, PV 2 x 2 (fits the 99 KB of consumer GPUs: dev correctness only).
"""
from __future__ import annotations

import importlib.machinery
import importlib.util
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CSRC = ROOT / "csrc" / "hx_attn"
TILES = {"a100": (128, 64, 8, 4), "small": (64, 32, 4, 2)}
NVCC_FLAGS = [  # FA2 2.7.4 setup.py, C++20 (torch 2.14 headers require it)
    "-O3", "-std=c++20", "-U__CUDA_NO_HALF_OPERATORS__", "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__", "-U__CUDA_NO_BFLOAT16_CONVERSIONS__", "--expt-relaxed-constexpr",
    "--expt-extended-lambda", "--use_fast_math",
]


def _toolchain(tile: str):
    """(nvcc flags, include dirs, host flags) shared by the HX extension and the attention probes."""
    bm, bn, w, wm = TILES[tile]
    fa2 = os.environ.get("HX_FA2_SRC", str(ROOT.parent / "ext/src/flash-attention-2.7.4.post1/csrc/flash_attn/src"))
    cutlass = os.environ.get("HX_CUTLASS_INC", str(ROOT.parent / "ext/src/cutlass-3.6.0/include"))
    for p in (fa2, cutlass):
        if not Path(p).is_dir():
            raise FileNotFoundError(f"hx_attn: headers not found at {p} (set HX_FA2_SRC / HX_CUTLASS_INC)")
    flags = NVCC_FLAGS + [f"-DHX_BM={bm}", f"-DHX_BN={bn}", f"-DHX_WARPS={w}", f"-DHX_WM={wm}",
                          "--ptxas-options=-v", "-lineinfo"]
    if os.environ.get("NVCC_THREADS"):
        flags += ["--threads", os.environ["NVCC_THREADS"]]
    incs = [str(CSRC), fa2, cutlass]
    cflags = ["-O3", "-std=c++20"]
    try:  # CUDA library headers of the pip CUDA wheels (ATen/cuda/CUDAContext.h includes cusparse.h), searched
        import nvidia  # after the toolkit's own headers: the wheel's crt/host_runtime.h does not match this nvcc
        for p in (Path(nvidia.__path__[0]) / "cu13" / "include",):
            if p.is_dir():
                flags += ["-Xcompiler", f"-idirafter{p}"]
                cflags += [f"-idirafter{p}"]
    except ImportError:
        pass
    return flags, incs, cflags


def build(tile: str = "a100", build_dir: str | None = None, verbose: bool = False):
    """JIT-build with torch.utils.cpp_extension (arch from TORCH_CUDA_ARCH_LIST)."""
    from torch.utils.cpp_extension import load

    flags, incs, cflags = _toolchain(tile)
    name = f"hx_attn_{tile}"
    bdir = build_dir or str(ROOT / "build" / name)
    Path(bdir).mkdir(parents=True, exist_ok=True)
    return load(name=name, sources=[str(CSRC / "hx_api.cu")], extra_include_paths=incs,
                extra_cuda_cflags=flags, extra_cflags=cflags, build_directory=bdir, verbose=verbose)


PROBE_SOURCES = ("probe_api.cu", "probe_fa2_a.cu", "probe_fa2_b.cu", "probe_fa2_c.cu", "probe_hx.cu", "probe_ksq.cu", "probe_ppg.cu")


def build_probe(build_dir: str | None = None, verbose: bool = False):
    """Attention probes (csrc/hx_attn/attn_probe.h; diagnostic only, A100 tile, sm_80): FA2 2.7.4's loop and HX-PV2
    with phase timers and ablation bits. Never loaded by serving."""
    from torch.utils.cpp_extension import load

    flags, incs, cflags = _toolchain("a100")
    bdir = build_dir or str(ROOT / "build" / "attn_probe")
    Path(bdir).mkdir(parents=True, exist_ok=True)
    return load(name="attn_probe", sources=[str(CSRC / s) for s in PROBE_SOURCES], extra_include_paths=incs,
                extra_cuda_cflags=flags, extra_cflags=cflags, build_directory=bdir, verbose=verbose)


def load_so(path: str):
    """Import a prebuilt extension .so (pod runs: compiled on the dev host for sm_80)."""
    name = Path(path).name.split(".")[0]
    import torch  # noqa: F401  (the extension links against torch's libraries)
    loader = importlib.machinery.ExtensionFileLoader(name, path)
    spec = importlib.util.spec_from_loader(name, loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def attention(mod, q, k, v, cu_q, cu_k, max_q, max_k, scale, causal, reference=False):
    """q [Tq, H, 256], k/v [Tk, Hk, 256] bf16 -> (out [Tq, H, 256], lse [H, Tq] fp32)."""
    import torch

    out = torch.empty_like(q)
    lse = torch.empty(q.shape[1], q.shape[0], dtype=torch.float32, device=q.device)
    mod.fwd(q, k, v, out, lse, cu_q, cu_k, int(max_q), int(max_k), float(scale), bool(causal), bool(reference))
    return out, lse


# ----------------------------------------------------------------------------------------------------------------------
# Serving: SEG-FA2's `attention` hook (flag HERMES_HX_ATTN=1, pth_seg path). Exact by construction: the kernel is FA2's
# with the PV product on another warp grid; every output element sees the same operations in the same order. On by
# itself only where that holds: SM80, the 128 x 64 tile of vLLM's FA2 at head dim 256, and a startup self-check that
# compares HX-PV2 with vLLM's FA2 bit for bit on this GPU (otherwise vLLM's FA2 stays, with one log line).
# ----------------------------------------------------------------------------------------------------------------------
DEFAULT_SO = "/opt/hermes/lib/hx_attn_a100.so"
SELF_CHECK = ((False, [(300, 2100)]), (True, [(513, 513)]), (False, [(64, 4096), (64, 4096)]),
              (True, [(97, 7713)]), (False, [(1, 777), (130, 130), (17, 33)]))


def _self_check(mod, fa2, dev):
    import torch

    g = torch.Generator(device=dev).manual_seed(1234)
    worst = 0.0
    for causal, seqs in SELF_CHECK:
        tq, tk = sum(s[0] for s in seqs), sum(s[1] for s in seqs)
        q = torch.randn(tq, 16, 256, device=dev, dtype=torch.bfloat16, generator=g)
        k = torch.randn(tk, 4, 256, device=dev, dtype=torch.bfloat16, generator=g)
        v = torch.randn(tk, 4, 256, device=dev, dtype=torch.bfloat16, generator=g)
        cq, ck = [0], [0]
        for a, b in seqs:
            cq.append(cq[-1] + a)
            ck.append(ck[-1] + b)
        cu_q = torch.tensor(cq, dtype=torch.int32, device=dev)
        cu_k = torch.tensor(ck, dtype=torch.int32, device=dev)
        mq, mk = max(s[0] for s in seqs), max(s[1] for s in seqs)
        o_ref = torch.empty_like(q)
        _, l_ref = fa2(q, k, v, max_seqlen_q=mq, cu_seqlens_q=cu_q, max_seqlen_k=mk, cu_seqlens_k=cu_k, causal=causal,
                       softmax_scale=0.0625, out=o_ref, return_softmax_lse=True, fa_version=2)
        o_hx, l_hx = attention(mod, q, k, v, cu_q, cu_k, mq, mk, 0.0625, causal)
        if not (torch.equal(o_hx.view(torch.int16), o_ref.view(torch.int16))
                and torch.equal(l_hx.view(torch.int32), l_ref.view(torch.int32))):
            worst = max(worst, (o_hx.float() - o_ref.float()).abs().max().item(), 1e-30)
    return worst


def serving_attention(dev, log=print):
    """flash_attn_varlen_func-compatible HX-PV2 function for SegFA2, or None (with the reason logged)."""
    import torch

    try:
        cap = torch.cuda.get_device_capability(dev)
        if cap != (8, 0):
            log("hx_attn: off (sm_%d%d; the prebuilt kernel is the sm_80 128 x 64 tile)" % cap)
            return None
        path = os.environ.get("HERMES_HX_ATTN_SO", DEFAULT_SO)
        if not Path(path).is_file():
            log("hx_attn: off (no kernel library at %s)" % path)
            return None
        mod = load_so(path)
        if list(mod.config())[:4] != list(TILES["a100"]):
            log("hx_attn: off (library tile %s, expected %s)" % (list(mod.config())[:4], TILES["a100"]))
            return None
        from vllm.vllm_flash_attn import flash_attn_varlen_func as fa2
        worst = _self_check(mod, fa2, dev)
        if worst:
            log("hx_attn: off (not bit-identical to vLLM FA2 on this GPU, max |d| %.3g)" % worst)
            return None
    except Exception as e:  # noqa: BLE001
        log("hx_attn: off (%s: %s)" % (type(e).__name__, e))
        return None
    state = {"broken": False, "calls": 0}

    def fn(q, k, v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k, causal=False, softmax_scale=None,
           out=None, return_softmax_lse=False, fa_version=2, **kw):
        if state["broken"] or kw or q.shape[-1] != 256 or k.shape[-1] != 256:
            return fa2(q, k, v, max_seqlen_q=max_seqlen_q, cu_seqlens_q=cu_seqlens_q, max_seqlen_k=max_seqlen_k,
                       cu_seqlens_k=cu_seqlens_k, causal=causal, softmax_scale=softmax_scale, out=out,
                       return_softmax_lse=return_softmax_lse, fa_version=fa_version, **kw)
        try:
            o = out if out is not None else torch.empty_like(q)
            lse = torch.empty(q.shape[1], q.shape[0], dtype=torch.float32, device=q.device)
            scale = softmax_scale if softmax_scale is not None else q.shape[-1] ** -0.5
            mod.fwd(q, k, v, o, lse, cu_seqlens_q, cu_seqlens_k, int(max_seqlen_q), int(max_seqlen_k), float(scale),
                    bool(causal), False)
            state["calls"] += 1
            return (o, lse) if return_softmax_lse else o
        except Exception as e:  # noqa: BLE001
            state["broken"] = True
            log("hx_attn: disabled after error, vLLM FA2 from now on: %s: %s" % (type(e).__name__, e))
            return fn(q, k, v, max_seqlen_q, cu_seqlens_q, max_seqlen_k, cu_seqlens_k, causal, softmax_scale, out,
                      return_softmax_lse, fa_version)

    fn.hx_state = state
    log("hx_attn: HX-PV2 hd256 prefill attention on (sm_80 128 x 64 tile, PV warps 4 x 2; bit-identical to vLLM FA2 "
        "on %d self-check shapes)" % len(SELF_CHECK))
    return fn

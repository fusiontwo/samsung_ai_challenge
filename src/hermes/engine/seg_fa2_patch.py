"""Install SEG-FA2 (src/hermes/kernels/seg_fa2.py) into vLLM v0.34's FlashInfer backend (flag HERMES_SEG_FA2=1).

Mechanism: vLLM's FlashInfer metadata builder constructs `BatchPrefillWithPagedKVCacheWrapper` by its module-level
name, calls plan() with host-side indptr arrays, and FlashInferImpl.forward checks `isinstance` against the same name
before calling run(q, (k_cache, v_cache), q_scale, k_scale, v_scale, out). We replace that module attribute with a
subclass whose plan() records the request layout and whose run() computes the exact attention with FP8->BF16
segment dequantization + FlashAttention-2's non-paged kernel. Any case outside the validated envelope (non-causal,
sliding window, soft-cap, non-BF16 query, non-FP8/BF16 cache, page-size mismatch) falls back to FlashInfer.

Memory: scratch is allocated once, at the first construction of the wrapper, with a fixed size
(`scratch_bytes()`); the launcher subtracts it from the vLLM budget so the 24 GiB plan stays exact.
Decode is untouched (FlashInfer decode wrappers, CUDA graphs).
"""
from __future__ import annotations

import collections
import os

SEG_TOKENS = int(os.environ.get("HERMES_SEG_FA2_SEG", "16384"))
Q_CHUNK = int(os.environ.get("HERMES_SEG_FA2_QCHUNK", "8192"))   # queries per pass (4096 halves the fp32 accumulator but costs ~6% attention speed, EXP-013)
# Online A/B on the serving GPU: for the first TRIAL_SAMPLES prefill attention calls with >= TRIAL_MIN_CTX cached
# tokens, run both FlashInfer (v1.0.2 path) and SEG-FA2 on the same inputs, time them with CUDA events (no host
# sync), compare outputs, then keep the faster path for the rest of the run. We cannot measure the A100 ourselves.
AUTOTUNE = os.environ.get("HERMES_SEG_FA2_AUTOTUNE", "1") == "1"
TRIAL_SAMPLES = int(os.environ.get("HERMES_SEG_FA2_TRIAL_SAMPLES", "16"))
TRIAL_MIN_CTX = int(os.environ.get("HERMES_SEG_FA2_TRIAL_MIN_CTX", "16384"))
MIN_GAIN = float(os.environ.get("HERMES_SEG_FA2_MIN_GAIN", "0.03"))     # keep SEG only if >= 3% faster
# Output agreement is judged RELATIVELY: attention outputs of the real model reach |x| ~ 100, where one bf16 ulp is
# 0.5 (EXP-014: absolute max diff 0.5 rejected an exact kernel). Both paths are exact up to summation order.
MAX_REL_L2 = float(os.environ.get("HERMES_SEG_FA2_MAX_REL_L2", "0.02"))   # ||SEG-FI||_2 / ||FI||_2
MAX_REL_MAX = float(os.environ.get("HERMES_SEG_FA2_MAX_REL_MAX", "0.05"))  # max|SEG-FI| / max|FI|
MAX_CHUNK = int(os.environ.get("HERMES_SEG_FA2_MAX_CHUNK", "8192"))
HQ, HKV, HEAD = 16, 4, 256   # Qwen3.5-9B full-attention layers (checked at run time)


def scratch_bytes(seg=SEG_TOKENS, max_chunk=MAX_CHUNK, hq=HQ, hkv=HKV, d=HEAD, qc=Q_CHUNK) -> int:
    qc = min(qc, max_chunk)
    kv = 2 * max(seg, qc) * hkv * d * 2                   # K and V BF16 segment buffers
    acc = qc * hq * d * 4 + hq * qc * 4                   # fp32 accumulator + lse
    seg_out = qc * hq * d * 2
    trial = max_chunk * hq * d * 2 if AUTOTUNE else 0     # FlashInfer output buffer during the online A/B
    return kv + acc + seg_out + trial


_STATS = collections.Counter()


_KVC = None             # hermes.engine.kv_compress when HERMES_KVC=1 (block scoring needs the row LSE)
_gather_dequant = None
_LLDCE = None           # hermes.engine.last_layer_dce when HERMES_LLDCE=1 (last layer: only sampled rows)


def install(log=print) -> None:
    """Zero-error rule: nothing in this path may take the engine down. FlashInfer is ALWAYS planned as well (it is the
    v1.0.2 path), so any Python-level failure in SEG-FA2 (setup, plan, run) logs once, switches the whole process to
    FlashInfer for good, and serves the current call with FlashInfer."""
    import torch
    from vllm.v1.attention.backends import flashinfer as fib

    from hermes.kernels.seg_fa2 import SegFA2, warmup

    Base = fib.BatchPrefillWithPagedKVCacheWrapper
    shared = {"mode": "trial" if AUTOTUNE else "seg"}

    def _disable(where, e):
        if not shared.get("broken"):
            log("seg_fa2: DISABLED after %s error, FlashInfer from now on: %s: %s" % (where, type(e).__name__, e))
        shared["mode"] = "fi"
        shared["broken"] = True     # also stops LL-DCE (which runs on the SEG path even when the A/B chose FI)
        _STATS["errors"] += 1

    def _setup():
        import time as _t
        dev = torch.device("cuda", torch.cuda.current_device())
        qc = min(Q_CHUNK, MAX_CHUNK)
        seg = SegFA2(HKV, HEAD, seg_tokens=SEG_TOKENS, max_chunk=MAX_CHUNK, device=dev, q_chunk=qc)
        seg._scratch(max(SEG_TOKENS, qc))
        shared["seg"] = seg
        shared["acc"] = torch.empty(qc, HQ, HEAD, device=dev, dtype=torch.float32)
        shared["lse"] = torch.empty(HQ, qc, device=dev, dtype=torch.float32)
        shared["seg_out"] = torch.empty(qc, HQ, HEAD, device=dev, dtype=torch.bfloat16)
        shared["pending"], shared["t_fi"], shared["t_seg"], shared["n"] = [], 0.0, 0.0, 0
        shared["rel_l2"], shared["rel_max"] = 0.0, 0.0
        if shared["mode"] == "trial":
            shared["fi_out"] = torch.empty(MAX_CHUNK, HQ, HEAD, device=dev, dtype=torch.bfloat16)
        t0 = _t.time()
        for dt in (torch.float8_e4m3fn, torch.bfloat16):
            warmup(seg, dt, 64, dev)
        log("seg_fa2: scratch allocated (%.0f MiB, segment %d tokens, max chunk %d), kernels warmed up in %.1f s, "
            "mode %s" % (scratch_bytes() / 2**20, SEG_TOKENS, MAX_CHUNK, _t.time() - t0, shared["mode"]))

    class SegFA2PrefillWrapper(Base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self._seg_ok = False
            self._trial = False
            if "seg" not in shared and shared["mode"] != "fi":
                try:
                    _setup()
                except Exception as e:  # noqa: BLE001
                    _disable("setup", e)

        def plan(self, qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len, num_qo_heads,
                 num_kv_heads, head_dim_qk, page_size, head_dim_vo=None, custom_mask=None, packed_custom_mask=None,
                 causal=False, pos_encoding_mode="NONE", use_fp16_qk_reduction=False, sm_scale=None,
                 window_left=-1, logits_soft_cap=None, rope_scale=None, rope_theta=None, q_data_type="float16",
                 kv_data_type=None, o_data_type=None, non_blocking=True, seq_lens=None, **kw):
            # FlashInfer plan first, always: the fallback must be ready for every call
            res = super().plan(qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len,
                               num_qo_heads, num_kv_heads, head_dim_qk, page_size, head_dim_vo=head_dim_vo,
                               custom_mask=custom_mask, packed_custom_mask=packed_custom_mask, causal=causal,
                               pos_encoding_mode=pos_encoding_mode, use_fp16_qk_reduction=use_fp16_qk_reduction,
                               sm_scale=sm_scale, window_left=window_left, logits_soft_cap=logits_soft_cap,
                               rope_scale=rope_scale, rope_theta=rope_theta, q_data_type=q_data_type,
                               kv_data_type=kv_data_type, o_data_type=o_data_type, non_blocking=non_blocking,
                               seq_lens=seq_lens, **kw)
            self._seg_ok = self._trial = False
            if shared.get("broken") or (shared["mode"] == "fi" and _LLDCE is None):
                return res
            try:
                kvdt = kv_data_type if isinstance(kv_data_type, torch.dtype) else None
                if isinstance(kv_data_type, str):
                    kvdt = {"fp8_e4m3": torch.float8_e4m3fn, "fp8": torch.float8_e4m3fn,
                            "bfloat16": torch.bfloat16, "auto": torch.bfloat16}.get(kv_data_type)
                qdt = q_data_type if isinstance(q_data_type, torch.dtype) else getattr(torch, str(q_data_type), None)
                ok = (causal and (window_left is None or window_left < 0) and not logits_soft_cap
                      and custom_mask is None and packed_custom_mask is None and qdt == torch.bfloat16
                      and kvdt in (torch.float8_e4m3fn, torch.bfloat16)
                      and num_qo_heads == HQ and num_kv_heads == HKV and head_dim_qk == HEAD
                      and head_dim_vo in (None, HEAD))
                if not ok:
                    _STATS["unsupported_plans"] += 1
                    return res
                qo = qo_indptr.tolist()
                if max(b - a for a, b in zip(qo[:-1], qo[1:])) > MAX_CHUNK:
                    _STATS["unsupported_plans"] += 1
                    return res
                ip = paged_kv_indptr.tolist()
                last = paged_kv_last_page_len.tolist()
                kvlen = [(ip[i + 1] - ip[i] - 1) * page_size + last[i] for i in range(len(last))]
                self._seg_page, self._seg_qo, self._seg_indptr, self._seg_kvlen = page_size, qo, ip, kvlen
                self._seg_indices = paged_kv_indices
                self._seg_scale = sm_scale if sm_scale is not None else head_dim_qk ** -0.5
                if shared["mode"] == "trial":
                    ctx = max(kvlen[i] - (qo[i + 1] - qo[i]) for i in range(len(kvlen)))
                    self._trial = ctx >= TRIAL_MIN_CTX
                self._seg_ok = True
            except Exception as e:  # noqa: BLE001
                _disable("plan", e)
                self._seg_ok = self._trial = False
            return res

        def run(self, q, paged_kv_cache, *args, q_scale=None, k_scale=None, v_scale=None, out=None, **kw):
            if self._seg_ok and _LLDCE is not None and shared["mode"] != "trial" and _LLDCE.active():
                try:
                    return self._run_dce(q, paged_kv_cache, q_scale, k_scale, v_scale, out)
                except Exception as e:  # noqa: BLE001
                    _disable("lldce run", e)
                    return super().run(q, paged_kv_cache, *args, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale,
                                       out=out, **kw)
            if not self._seg_ok or shared["mode"] == "fi":
                return super().run(q, paged_kv_cache, *args, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale,
                                   out=out, **kw)
            try:
                return self._run_seg(q, paged_kv_cache, args, q_scale, k_scale, v_scale, out, kw)
            except Exception as e:  # noqa: BLE001
                _disable("run", e)
                return super().run(q, paged_kv_cache, *args, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale,
                                   out=out, **kw)

        def _run_dce(self, q, paged_kv_cache, q_scale, k_scale, v_scale, out):
            """Model's last layer: only the last R rows of each prefill request are ever read (LL-DCE)."""
            k_cache, v_cache = paged_kv_cache
            if k_cache.shape[2] != self._seg_page or k_cache.shape[1] != HKV or k_cache.stride(-1) != 1:
                raise ValueError(f"unexpected cache view {tuple(k_cache.shape)} page {self._seg_page}")
            ret = out
            if out is None:
                ret = out = torch.empty(q.shape[0], HQ, HEAD, device=q.device, dtype=torch.bfloat16)
            o3 = out.view(out.shape[0], HQ, HEAD) if out.dim() == 2 else out
            q3 = q.view(q.shape[0], HQ, HEAD) if q.dim() == 2 else q
            scale = self._seg_scale * (q_scale if q_scale is not None else 1.0)
            ks = 1.0 if k_scale is None else float(k_scale)
            vs = 1.0 if v_scale is None else float(v_scale)
            seg = shared["seg"]
            qo, ip, idx = self._seg_qo, self._seg_indptr, self._seg_indices
            R = max(int(os.environ.get("HERMES_LLDCE_ROWS", "2")), _KVC.WINDOW if _KVC is not None else 1)
            o3.zero_()                                  # dead rows: finite, never read
            skipped = 0
            for i in range(len(qo) - 1):
                a, b = qo[i], qo[i + 1]
                c = b - a
                if c == 0:
                    continue
                L = self._seg_kvlen[i]
                r = min(c, R)
                skipped += c - r
                seg.run_one(q3[b - r:b], k_cache, v_cache, idx[ip[i]:ip[i + 1]], L - c, c, scale, ks, vs,
                            o3[b - r:b], acc=shared["acc"][:r], lse_acc=shared["lse"][:, :r],
                            seg_out=shared["seg_out"][:r])
                if _KVC is not None and c <= seg.QC and L - c > 0:
                    _KVC.score_final_chunk(i, q3[b - r:b], k_cache, idx[ip[i]:ip[i + 1]], L, r, scale, ks,
                                           shared["lse"][:, :r], _gather_dequant, seg._k, seg.S)
            _STATS["dce_calls"] += 1
            _STATS["dce_rows_skipped"] += skipped
            _LLDCE.STATS["calls"] += 1
            _LLDCE.STATS["rows_skipped"] += skipped
            if _LLDCE.STATS["calls"] in (1, 100, 1000) or _LLDCE.STATS["calls"] % 10000 == 0:
                log("lldce: %d last-layer prefill calls, %d dead rows skipped" % (_LLDCE.STATS["calls"],
                                                                                 _LLDCE.STATS["rows_skipped"]))
            return ret

        def _run_seg(self, q, paged_kv_cache, args, q_scale, k_scale, v_scale, out, kw):
            k_cache, v_cache = paged_kv_cache
            if k_cache.shape[2] != self._seg_page or k_cache.shape[1] != HKV or k_cache.stride(-1) != 1:
                raise ValueError(f"unexpected cache view {tuple(k_cache.shape)} page {self._seg_page}")
            ret = out
            if out is None:
                ret = out = torch.empty(q.shape[0], HQ, HEAD, device=q.device, dtype=torch.bfloat16)
            o3 = out.view(out.shape[0], HQ, HEAD) if out.dim() == 2 else out
            q3 = q.view(q.shape[0], HQ, HEAD) if q.dim() == 2 else q
            scale = self._seg_scale * (q_scale if q_scale is not None else 1.0)
            ks = 1.0 if k_scale is None else float(k_scale)
            vs = 1.0 if v_scale is None else float(v_scale)
            seg = shared["seg"]
            qo, ip, idx = self._seg_qo, self._seg_indptr, self._seg_indices
            trial = self._trial and shared["mode"] == "trial"
            if trial:
                _collect_trials()                      # may decide the A/B and leave trial mode
                trial = shared["mode"] == "trial"
                if shared["mode"] == "fi":
                    return Base.run(self, q, paged_kv_cache, *args, q_scale=q_scale, k_scale=k_scale,
                                    v_scale=v_scale, out=out, **kw)
            if trial:
                n_tok = q3.shape[0]
                e0, e1, e2 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                fi_out = shared["fi_out"][:n_tok]
                e0.record()
                Base.run(self, q, paged_kv_cache, *args, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale,
                         out=fi_out, **kw)
                e1.record()
            for i in range(len(qo) - 1):
                a, b = qo[i], qo[i + 1]
                c = b - a
                if c == 0:
                    continue
                L = self._seg_kvlen[i]
                cq = min(c, seg.QC)
                seg.run_one(q3[a:b], k_cache, v_cache, idx[ip[i]:ip[i + 1]], L - c, c, scale, ks, vs, o3[a:b],
                            acc=shared["acc"][:cq], lse_acc=shared["lse"][:, :cq], seg_out=shared["seg_out"][:cq])
                if _KVC is not None and c <= seg.QC and L - c > 0:
                    # K3: block scores of the request's final prompt chunk (row LSE is final here)
                    _KVC.score_final_chunk(i, q3[a:b], k_cache, idx[ip[i]:ip[i + 1]], L, c, scale, ks,
                                           shared["lse"][:, :c], _gather_dequant, seg._k, seg.S)
            _STATS["seg_calls"] += 1
            if trial:
                e2.record()
                diff = o3[:n_tok].float() - fi_out.float()
                ref = fi_out.float()
                d = torch.stack([diff.norm() / ref.norm().clamp_min(1e-6),
                                 diff.abs().max() / ref.abs().max().clamp_min(1e-6)])
                e3 = torch.cuda.Event()
                e3.record()
                shared["pending"].append((e0, e1, e2, e3, d))
            return ret

    def _collect_trials():
        """Fold completed A/B samples (events already done: no host sync) and decide once enough are in."""
        keep = []
        for e0, e1, e2, e3, d in shared["pending"]:
            if e3.query():
                shared["t_fi"] += e0.elapsed_time(e1)
                shared["t_seg"] += e1.elapsed_time(e2)
                rl2, rmax = d.tolist()
                shared["rel_l2"] = max(shared["rel_l2"], rl2)
                shared["rel_max"] = max(shared["rel_max"], rmax)
                shared["n"] += 1
            else:
                keep.append((e0, e1, e2, e3, d))
        shared["pending"] = keep
        if shared["mode"] == "trial" and shared["n"] >= TRIAL_SAMPLES:
            fi, sg = shared["t_fi"], shared["t_seg"]
            agree = shared["rel_l2"] <= MAX_REL_L2 and shared["rel_max"] <= MAX_REL_MAX
            good = agree and sg <= fi * (1 - MIN_GAIN)
            shared["mode"] = "seg" if good else "fi"
            shared.pop("fi_out", None)
            log("seg_fa2: online A/B over %d prefill attention calls: FlashInfer %.1f ms, SEG-FA2 %.1f ms (%.2fx), "
                "worst rel L2 %.2e, worst rel max %.2e -> using %s"
                % (shared["n"], fi, sg, fi / max(sg, 1e-9), shared["rel_l2"], shared["rel_max"],
                   "SEG-FA2" if good else "FlashInfer"))

    fib.BatchPrefillWithPagedKVCacheWrapper = SegFA2PrefillWrapper
    log("seg_fa2: FlashInfer prefill wrapper replaced (segment %d tokens, autotune %s)" % (SEG_TOKENS, AUTOTUNE))

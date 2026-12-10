"""I-14: per-token-head quantized KV (vLLM `int8_per_token_head`) with the SEG-FA2 prefill path (flag HERMES_PTH_SEG=1).

Why: FP8 e4m3 KV with one per-tensor scale flips borderline multiple-choice answers (A100: W03 en_sum_next/134/1 with
scale 1, official 114/0 with scale 0.045). vLLM's int8_per_token_head cache (int8 values + one fp32 scale per token
and KV head, 16.25 KiB/token vs 16 KiB for FP8) keeps the answers (A100 W03: mean 1.002, min 0.95) but is only served
by the Triton backend, whose unified kernel runs long-context prefill at 1.7K tok/s (FP8 + SEG-FA2: 9.1K tok/s).

What: the Triton backend stays (KV write, decode, CUDA graphs). For mixed / prefill steps its forward is split:
  * decode rows (query length 1, first in the batch: the builder is told to reorder like FlashInfer's) -> the stock
    unified kernel on that sub-batch;
  * every prefill row range -> SEG-FA2 (src/hermes/kernels/seg_fa2.py): the cached context and the chunk are
    dequantized per segment from the int8 cache with their per-token-head scales into a BF16 scratch buffer and
    attended with FlashAttention-2's non-paged kernel, exact LSE merge.
Every K/V value is the value the unified kernel would dequantize (int8 x fp32 scale); only the summation order
differs. Pure decode batches (FULL CUDA graphs) take the stock path unchanged, or with HERMES_PTH_DEC=1 the split-KV
decode kernel of hermes.kernels.pth_decode (int8 tiles converted, per-token scales folded into scores and
probabilities; graph-safe: device seq_lens, launch shape fixed per batch size), also for the decode rows of mixed steps. Any failure disables the split for the
process and serves the call with the stock kernel (zero-error rule).
With a speculator (native MTP, k draft tokens) a decode row has up to 1 + k query tokens: such rows, and every
step made only of them, take the stock kernel (their host-side lengths are upper bounds; EXP-075).
"""
from __future__ import annotations

import collections
import os

_STATS = collections.Counter()
HQ, HKV, HEAD = 16, 4, 256   # Qwen3.5-9B full-attention layers (checked per call)
CHECK_CALLS = int(os.environ.get("HERMES_PTH_SEG_CHECKS", "16"))
MAX_REL = float(os.environ.get("HERMES_PTH_SEG_MAX_REL", "0.02"))
# split-KV decode kernel (hermes.kernels.pth_decode) for decode rows, pure-decode batches included (CUDA-graph safe)
DEC = os.environ.get("HERMES_PTH_DEC", "0") == "1"
DEC_TILE = int(os.environ.get("HERMES_PTH_DEC_TILE", "64"))
DEC_WARPS = int(os.environ.get("HERMES_PTH_DEC_WARPS", "2"))
DEC_STAGES = int(os.environ.get("HERMES_PTH_DEC_STAGES", "1"))
DEC_WAVES = int(os.environ.get("HERMES_PTH_DEC_WAVES", "8"))
DEC_MAX_SEQS = int(os.environ.get("HERMES_PTH_DEC_MAX_SEQS", "64"))   # = max_num_seqs of the configs
DEC_MAX_SPLITS = int(os.environ.get("HERMES_PTH_DEC_MAX_SPLITS", "256"))
DEC_PAGE_SCALAR = os.environ.get("HERMES_PTH_DEC_PAGE_SCALAR", "0") == "1"   # one block-table read per KV tile
DEC_EARLY_V = os.environ.get("HERMES_PTH_DEC_EARLY_V", "0") == "1"           # K and V tile loads issued together
# LL-DCE on the I-14 path (hermes.engine.last_layer_dce semantics): in the model's last layer (full attention) only the
# last LLDCE_ROWS rows of each prefill request are attended (the other rows' outputs are never read); set by the plugin
_LLDCE = None
LLDCE_ROWS = int(os.environ.get("HERMES_LLDCE_ROWS", "2"))
# K3-I14: hermes.engine.kv_compress when HERMES_KVC=1 on this path (block scores of a summary's final prompt chunk come
# from the SEG-FA2 row LSE; the decode view and the block release live in kv_compress.install_triton)
_KVC = None


def install(log=print) -> None:
    import torch
    from vllm.v1.attention.backends import triton_attn as ta

    from hermes.engine.seg_fa2_patch import MAX_CHUNK, Q_CHUNK, SEG_TOKENS
    from hermes.kernels.seg_fa2 import SegFA2, gather_dequant

    shared: dict = {"broken": False}
    Builder, Impl = ta.TritonAttentionMetadataBuilder, ta.TritonAttentionImpl

    # decodes first, then prefills (same contract as FlashInfer's builder)
    Builder.reorder_batch_threshold = 1
    orig_init_builder = Builder.__init__

    seg64 = int(os.environ.get("HERMES_PTH_SEG64_MAXSEQS", "8"))

    def init_builder(self, *a, **kw):
        orig_init_builder(self, *a, **kw)
        try:
            # with a speculator the threshold becomes 1 + k (vLLM: max_decode_query_len): its decode rows come
            # first like plain decodes; without one this is 1 as before
            self._init_reorder_batch_threshold(1, supports_spec_as_decode=True)
        except Exception:  # noqa: BLE001
            self.reorder_batch_threshold = 1
        # Decode split-KV width: vLLM uses 64 softmax segments only on SM120 (16 elsewhere). At 100K+ cached tokens
        # and a handful of decodes, 16 segments x 4 KV heads leave each CTA ~6K keys in sequence (A100 W03 int8:
        # decode-only step 35 ms vs 16 ms with FlashInfer FP8). Same mechanism as vLLM's SM120 branch: 64 segments
        # while the batch has <= seg64 requests, the 16-segment view of the same scratch above that.
        try:
            if seg64 > 0 and self.max_seqs_64_segments == 0:
                from vllm.utils.math_utils import cdiv
                n3d = min(self.seq_threshold_3D, self.vllm_config.scheduler_config.max_num_seqs)
                rows = max(min(seg64, n3d), cdiv(n3d, 64 // ta.NUM_PAR_SOFTMAX_SEGMENTS))
                dpad = self.softmax_segm_output.shape[-1]
                dev = self.softmax_segm_output.device
                self.max_seqs_64_segments = seg64
                self.num_par_softmax_segments = 64
                self.softmax_segm_output = torch.empty((rows, self.num_heads_q, 64, dpad), dtype=torch.float32,
                                                       device=dev)
                self.softmax_segm_max = torch.empty((rows, self.num_heads_q, 64), dtype=torch.float32, device=dev)
                self.softmax_segm_expsum = torch.empty((rows, self.num_heads_q, 64), dtype=torch.float32, device=dev)
        except Exception as e:  # noqa: BLE001
            log("pth_seg: 64-segment decode not enabled (%s: %s)" % (type(e).__name__, e))
    Builder.__init__ = init_builder

    orig_build = Builder.build

    def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
        md = orig_build(self, common_prefix_len, common_attn_metadata, fast_build)
        try:
            md.hermes_qsl = common_attn_metadata.query_start_loc_cpu
            md.hermes_seq_lens = common_attn_metadata.seq_lens_cpu_upper_bound
            md.hermes_num_reqs = common_attn_metadata.num_reqs
        except Exception:  # noqa: BLE001
            md.hermes_qsl = None
        return md
    Builder.build = build

    def _setup(dev):
        qc = min(Q_CHUNK, MAX_CHUNK)
        seg = SegFA2(HKV, HEAD, seg_tokens=SEG_TOKENS, max_chunk=MAX_CHUNK, device=dev, q_chunk=qc)
        seg._scratch(max(SEG_TOKENS, qc))
        shared["seg"] = seg
        shared["acc"] = torch.empty(qc, HQ, HEAD, device=dev, dtype=torch.float32)
        shared["lse"] = torch.empty(HQ, qc, device=dev, dtype=torch.float32)
        shared["seg_out"] = torch.empty(qc, HQ, HEAD, device=dev, dtype=torch.bfloat16)
        if DEC:
            from hermes.kernels.pth_decode import PthDecode
            shared["dec"] = PthDecode(DEC_MAX_SEQS, HQ, HKV, HEAD, device=dev, tile=DEC_TILE, warps=DEC_WARPS,
                                      stages=DEC_STAGES, waves=DEC_WAVES, max_splits=DEC_MAX_SPLITS,
                                      page_scalar=DEC_PAGE_SCALAR, early_v=DEC_EARLY_V)
            log("pth_seg: split-KV decode kernel on (tile %d, warps %d, stages %d, waves %d, max seqs %d, max splits "
                "%d, page scalar %s, early V %s)" % (DEC_TILE, DEC_WARPS, DEC_STAGES, DEC_WAVES, DEC_MAX_SEQS,
                                                     DEC_MAX_SPLITS, DEC_PAGE_SCALAR, DEC_EARLY_V))
        log("pth_seg: SEG-FA2 scratch allocated for per-token-head KV (segment %d, max chunk %d)" % (SEG_TOKENS,
                                                                                                  MAX_CHUNK))

    orig_impl_init = Impl.__init__

    def impl_init(self, *a, **kw):
        orig_impl_init(self, *a, **kw)
        if "spec_k" not in shared:
            try:
                from vllm.config import get_current_vllm_config
                sc = get_current_vllm_config().speculative_config
                shared["spec_k"] = int(getattr(sc, "num_speculative_tokens", 0) or 0) if sc is not None else 0
            except Exception:  # noqa: BLE001
                shared["spec_k"] = 0
            if shared["spec_k"]:
                log("pth_seg: speculative decoding (k=%d): rows of <= %d query tokens take the stock kernel "
                    "(device-side lengths)" % (shared["spec_k"], 1 + shared["spec_k"]))
        if _LLDCE is not None and _LLDCE.STATE["n_layers"] is None:
            try:
                from vllm.config import get_current_vllm_config
                cfg = get_current_vllm_config()
                hf = cfg.model_config.hf_text_config
                _LLDCE.STATE["n_layers"] = int(hf.num_hidden_layers)
                types = getattr(hf, "layer_types", None)
                if types is not None and types[-1] != "full_attention":
                    _LLDCE.disable("last layer is %s, not full attention" % types[-1], log)
                if cfg.speculative_config is not None:
                    _LLDCE.disable("speculative decoding configured", log)
                if cfg.parallel_config.pipeline_parallel_size != 1:
                    _LLDCE.disable("pipeline parallel", log)
            except Exception as e:  # noqa: BLE001
                _LLDCE.disable("config check failed: %s: %s" % (type(e).__name__, e), log)
        # allocate the scratch while the model is built (before vLLM sizes the KV cache from the free memory)
        if "seg" not in shared and not shared["broken"] and getattr(self, "_is_per_token_head_quant", False):
            try:
                _setup(torch.device("cuda", torch.cuda.current_device()))
            except Exception as e:  # noqa: BLE001
                shared["broken"] = True
                log("pth_seg: DISABLED at setup: %s: %s" % (type(e).__name__, e))
    Impl.__init__ = impl_init

    orig_forward = Impl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output=None, output_scale=None,
                output_block_scale=None):
        md = attn_metadata
        if ("dec" in shared and not shared["broken"] and md is not None and md.max_query_len == 1
                and getattr(self, "_is_per_token_head_quant", False) and output_scale is None
                and output_block_scale is None and _dec_supported(self, md)):
            try:
                n = min(md.seq_lens.shape[0], query.shape[0])
                shared["dec"](query.view(-1, HQ, HEAD)[:n], *_caches(self, kv_cache), md.block_table, md.seq_lens,
                              output.view(-1, HQ, HEAD)[:n], self.scale, n)
                return output
            except Exception as e:  # noqa: BLE001
                shared.pop("dec", None)
                _STATS["errors"] += 1
                log("pth_seg: split-KV decode DISABLED, stock decode from now on: %s: %s" % (type(e).__name__, e))
        # Speculative decode rows carry 1 + k query tokens. Their host-side lengths are optimistic (vLLM: "assumes
        # every draft was accepted ... not safe for kernels that need exact per-row context lengths on decode
        # rows"), and a batch of them is a uniform-decode batch that replays a FULL CUDA graph, where the python
        # lengths of the split path would be the ones of the capture (EXP-075 run 4: every answer ended after 2-29
        # tokens). Such a step takes the stock kernel: device-side lengths, graph-safe.
        if (shared["broken"] or md is None or not getattr(self, "_is_per_token_head_quant", False)
                or getattr(md, "hermes_qsl", None) is None or md.max_query_len <= 1 + shared.get("spec_k", 0)
                or output_scale is not None or output_block_scale is not None or "seg" not in shared):
            return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale,
                                output_block_scale)
        dce = False
        if _LLDCE is not None and _LLDCE.STATE["enabled"] and not _LLDCE.PLP_REQS:
            last = getattr(layer, "_hermes_is_last", None)
            if last is None:
                m = _LLDCE._LAYER_RE.search(getattr(layer, "layer_name", "") or "")
                n = _LLDCE.STATE["n_layers"]
                last = layer._hermes_is_last = bool(m and n and int(m.group(1)) == n - 1)
            dce = last
        try:
            if dce:
                return _split_forward(self, layer, query, key, value, kv_cache, md, output, dce=True)
            if shared.get("checked", 0) < CHECK_CALLS and _long_prefill(md):
                # online agreement check against the stock kernel on the serving GPU (first calls only, host sync)
                ref = orig_forward(self, layer, query, key, value, kv_cache, attn_metadata,
                                   torch.empty_like(output), None, None)
                res = _split_forward(self, layer, query, key, value, kv_cache, md, output)
                n = md.num_actual_tokens
                a, b = res[:n].float(), ref[:n].float()
                rel = ((a - b).norm() / b.norm().clamp_min(1e-6)).item()
                shared["checked"] = shared.get("checked", 0) + 1
                shared["max_rel"] = max(shared.get("max_rel", 0.0), rel)
                log("pth_seg: check %d/%d rel_l2 %.2e (tokens %d)" % (shared["checked"], CHECK_CALLS, rel, n))
                if not rel < MAX_REL:
                    shared["broken"] = True
                    log("pth_seg: DISABLED: split output differs from the stock kernel (rel_l2 %.3g)" % rel)
                    output[:n].copy_(ref[:n])
                return output
            return _split_forward(self, layer, query, key, value, kv_cache, md, output)
        except Exception as e:  # noqa: BLE001
            shared["broken"] = True
            _STATS["errors"] += 1
            log("pth_seg: DISABLED after error, stock Triton path from now on: %s: %s" % (type(e).__name__, e))
            return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output, output_scale,
                                output_block_scale)
    Impl.forward = forward

    def _caches(self, kv_cache):
        key_cache, value_cache = self._pth_key_value_caches(kv_cache)       # [B, N, H, padded]
        return key_cache, value_cache, self._k_scale_cache, self._v_scale_cache

    def _dec_supported(self, md):
        return (self.num_heads == HQ and self.num_kv_heads == HKV and self.head_size == HEAD
                and self.sliding_window in (None, (-1, -1)) and not self.logits_soft_cap
                and self.alibi_slopes is None and self.sinks is None
                and getattr(md, "mm_prefix_range_tensor", None) is None and getattr(md, "rswa_window", None) is None
                and md.seq_lens.shape[0] <= DEC_MAX_SEQS)

    def _long_prefill(md):
        """Only real long-context prefill calls count as agreement checks (warmup dummies are 2-token rows)."""
        try:
            lens, qsl = md.hermes_seq_lens, md.hermes_qsl
            return lens is not None and int(lens.max()) >= 16384 and md.max_query_len >= 64
        except Exception:  # noqa: BLE001
            return False

    def _split_forward(self, layer, query, key, value, kv_cache, md, output, dce=False):
        nreq = int(md.hermes_num_reqs)
        qsl = md.hermes_qsl.tolist()[: nreq + 1]
        lens = md.hermes_seq_lens
        lens = (md.seq_lens.cpu() if lens is None else lens).tolist()[:nreq]
        qlen = [qsl[i + 1] - qsl[i] for i in range(nreq)]
        dq = 1 + shared.get("spec_k", 0)        # longest decode row: 1 token, 1 + k with a speculator
        nd = 0
        while nd < nreq and qlen[nd] <= dq:
            nd += 1
        if any(q <= dq for q in qlen[nd:]) or self.num_heads != HQ or self.num_kv_heads != HKV \
                or self.head_size != HEAD or self.sliding_window not in (None, (-1, -1)) or self.logits_soft_cap \
                or self.alibi_slopes is not None or self.sinks is not None or max(qlen) > MAX_CHUNK \
                or md.mm_prefix_range_tensor is not None or md.rswa_window is not None:
            _STATS["unsupported"] += 1
            return orig_forward(self, layer, query, key, value, kv_cache, md, output, None, None)
        key_cache, value_cache = self._pth_key_value_caches(kv_cache)       # [B, N, H, padded]
        ksc, vsc = self._k_scale_cache, self._v_scale_cache                   # [B, N, H] fp32
        kc = key_cache.permute(0, 2, 1, 3)[..., :HEAD]                         # [B, H, N, D]
        vc = value_cache.permute(0, 2, 1, 3)[..., :HEAD]
        nt = md.num_actual_tokens
        if nd and "dec" in shared and qsl[nd] == nd:       # every decode-like row is one token
            shared["dec"](query[:nd].view(nd, HQ, HEAD), key_cache, value_cache, ksc, vsc, md.block_table[:nd],
                          md.seq_lens[:nd], output[:nd].view(nd, HQ, HEAD), self.scale, nd)
            _STATS["decode_rows"] += nd
        elif nd:
            dt = qsl[nd]
            ta.unified_attention(
                q=query[:dt], k=key_cache, v=value_cache, out=output[:dt],
                cu_seqlens_q=md.query_start_loc[: nd + 1], max_seqlen_q=max(qlen[:nd]), seqused_k=md.seq_lens[:nd],
                max_seqlen_k=max(lens[:nd]), softmax_scale=self.scale, causal=md.causal,
                alibi_slopes=None, use_alibi_sqrt=self.use_alibi_sqrt, window_size=self.sliding_window,
                block_table=md.block_table[:nd], softcap=self.logits_soft_cap, q_descale=None, k_descale=None,
                v_descale=None, seq_threshold_3D=md.seq_threshold_3D,
                num_par_softmax_segments=md.num_par_softmax_segments,
                softmax_segm_output=md.softmax_segm_output, softmax_segm_max=md.softmax_segm_max,
                softmax_segm_expsum=md.softmax_segm_expsum, sinks=None, output_scale=None, mm_prefix_range=None,
                rswa_prefix_lens=None, rswa_window=None, kv_quant_mode=self._kv_quant_mode,
                k_scale_cache=ksc, v_scale_cache=vsc, chunk_lookback=self.chunk_lookback, use_td=self.use_td,
                mm_prefix_clamp_sliding_window=getattr(layer, "mm_prefix_clamp_sliding_window", False))
            _STATS["decode_rows"] += nd
        seg = shared["seg"]
        q3 = query[:nt].view(nt, HQ, HEAD)
        o3 = output[:nt].view(nt, HQ, HEAD)
        for i in range(nd, nreq):
            a, b = qsl[i], qsl[i + 1]
            C = b - a
            L = lens[i]
            kvc = _KVC if (_KVC is not None and C <= seg.QC and L - C > 0) else None
            # last layer: only the last rows are ever read (vLLM samples the last scheduled row); with K3 the last
            # WINDOW rows are computed so the final chunk's block scores cover all 8 attention layers
            r = max(LLDCE_ROWS, _KVC.WINDOW) if _KVC is not None else LLDCE_ROWS
            if dce and C > r:
                # same key segmentation and merge order as the full call (run_one keeps the sub-chunk boundaries)
                o3[a:b - r].zero_()
                seg.run_one(q3[b - r:b], kc, vc, md.block_table[i], L - C, C, self.scale, ksc, vsc, o3[b - r:b],
                            acc=shared["acc"][:r], lse_acc=shared["lse"][:, :r], seg_out=shared["seg_out"][:r])
                _STATS["dce_rows_skipped"] += C - r
                if kvc is not None:
                    kvc.score_final_chunk(i - nd, q3[b - r:b], kc, md.block_table[i], L, r, self.scale, ksc,
                                          shared["lse"][:, :r], gather_dequant, seg._k, seg.S)
            else:
                seg.run_one(q3[a:b], kc, vc, md.block_table[i], L - C, C, self.scale, ksc, vsc, o3[a:b],
                            acc=shared["acc"][:min(C, seg.QC)], lse_acc=shared["lse"][:, :min(C, seg.QC)],
                            seg_out=shared["seg_out"][:min(C, seg.QC)])
                if kvc is not None:
                    # K3: block scores of the request's final prompt chunk (the row LSE in shared["lse"] is final)
                    kvc.score_final_chunk(i - nd, q3[a:b], kc, md.block_table[i], L, C, self.scale, ksc,
                                          shared["lse"][:, :C], gather_dequant, seg._k, seg.S)
            _STATS["prefill_rows"] += 1
            _STATS["prefill_tokens"] += C
        if _STATS["calls"] % 2000 == 0:
            log("pth_seg: stats %s" % dict(_STATS))
        _STATS["calls"] += 1
        return output

    log("pth_seg: installed (Triton backend, per-token-head KV: decode rows stock kernel, prefill rows SEG-FA2)")

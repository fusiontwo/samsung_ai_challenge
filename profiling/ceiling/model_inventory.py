#!/usr/bin/env python3
"""Operator inventory of Qwen3.5-9B as vLLM 0.34 serves it, from `config.json` and the safetensors headers only.

No weights are read: a safetensors file starts with an 8-byte little-endian length and a JSON header that lists every
tensor (dtype, shape, byte range). The inventory lists every operator of the text decoder with its real shapes,
its weight bytes, its FLOPs as a function of the step (n tokens, context length) and the DRAM bytes it reads and
writes. The MTP head (`mtp.*`) and the vision tower are listed too (both are in the checkpoint; neither is loaded by
the production config) so that the operator weight bytes sum to the checkpoint bytes exactly.

Cost model of one operator in one engine step (all MODEL = arithmetic; nothing here is a measurement):

  FLOPs  = flops_per_token * tokens + flops_per_pair * pairs            (GEMM FLOPs = 2 * M * N * K)
  pairs  = causal query-key pairs of the step: a prefill chunk of n tokens behind a context of c tokens computes
           n * c + n * (n + 1) / 2 pairs per full-attention layer; a decode row behind c tokens computes c + 1
  bytes  = weight_bytes (ONCE per step, whatever the number of tokens)
         + (act_read + act_write) * tokens
         + (ctx_read + ctx_write) * context tokens of every sequence in the step (KV of the context)
         + state_bytes * 2 per sequence (recurrent / conv state read and written)

`scalar_ops_per_token` counts element-wise work (norms, activations, gates, RoPE): it does not run on tensor cores
and is bandwidth-bound; it is kept apart from the GEMM FLOPs. Activation byte counts describe the tensors that the
stock execution structure materialises between kernels (merged projections as vLLM builds them: gate_up, qkv, qkvz,
ba); a fused kernel can remove some of that traffic, which is a lever, not part of the inventory.

Usage: model_inventory.py [--model DIR] [--out operator_inventory.json]
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import common  # noqa: E402

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1, "U8": 1, "I16": 2, "I32": 4, "I64": 8, "BOOL": 1}
GDN_CHUNK = 64          # BT of the FLA chunk kernels (vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py)


# ---------------------------------------------------------------------------------------------------------------
# checkpoint headers
# ---------------------------------------------------------------------------------------------------------------
def read_headers(model: pathlib.Path) -> dict:
    """name -> {dtype, shape, nbytes, file} for every tensor of every *.safetensors shard (headers only)."""
    out = {}
    for f in sorted(model.glob("*.safetensors")):
        with open(f, "rb") as fh:
            (n,) = struct.unpack("<Q", fh.read(8))
            hdr = json.loads(fh.read(n))
        hdr.pop("__metadata__", None)
        for name, v in hdr.items():
            nbytes = v["data_offsets"][1] - v["data_offsets"][0]
            elems = 1
            for s in v["shape"]:
                elems *= s
            if elems * DTYPE_BYTES[v["dtype"]] != nbytes:
                raise ValueError(f"{name}: header bytes {nbytes} != shape x dtype")
            if name in out:
                raise ValueError(f"{name}: listed twice")
            out[name] = {"dtype": v["dtype"], "shape": list(v["shape"]), "nbytes": nbytes, "file": f.name}
    if not out:
        raise FileNotFoundError(f"no *.safetensors under {model}")
    return out


class _Builder:
    def __init__(self, tensors: dict, cfg: dict):
        self.t, self.cfg, self.used, self.ops = tensors, cfg, set(), []

    def take(self, *names) -> tuple[list, int]:
        nb = 0
        for n in names:
            if n not in self.t:
                raise KeyError(f"tensor {n} not in the checkpoint")
            if n in self.used:
                raise ValueError(f"tensor {n} used by two operators")
            self.used.add(n)
            nb += self.t[n]["nbytes"]
        return list(names), nb

    def shape(self, name):
        return self.t[name]["shape"]

    def add(self, op_id, *, block, kind, tensors=(), layer=None, layer_type=None, serving=None, shape=None,
            engine="memory", flops_per_token=0, flops_per_pair=0, scalar_ops_per_token=0, act_read=0, act_write=0,
            ctx_read=0, ctx_write=0, state_bytes=0, rows="all", lldce_all_rows_fraction=None, loaded=True,
            on_gpu=True, note=""):
        names, nb = self.take(*tensors)
        self.ops.append({
            "id": op_id, "layer": layer, "layer_type": layer_type, "block": block, "kind": kind,
            "serving_operator": serving or op_id.split(".", 1)[-1], "shape": shape or {},
            "checkpoint_tensors": names, "weight_bytes": nb,
            "weight_dtypes": sorted({self.t[n]["dtype"] for n in names}),
            "engine": engine,
            "flops": {"per_token": flops_per_token, "per_pair": flops_per_pair,
                      "scalar_ops_per_token": scalar_ops_per_token},
            "dram_bytes": {"weights_read_per_step": nb if kind != "weights_only" else 0,
                           "act_read_per_token": act_read, "act_write_per_token": act_write,
                           "ctx_read_per_context_token": ctx_read, "ctx_write_per_context_token": ctx_write,
                           "state_read_write_per_sequence": state_bytes},
            "rows": rows,
            "lldce_all_rows_fraction": lldce_all_rows_fraction,
            "loaded_in_production": loaded, "on_gpu_in_production": on_gpu and loaded, "note": note,
        })


def _gemm(n: int, k: int) -> int:
    return 2 * n * k


def build(model: pathlib.Path | None = None) -> dict:
    model = pathlib.Path(model) if model else common.model_dir()
    cfg_all = json.loads((model / "config.json").read_text())
    c = cfg_all["text_config"]
    t = read_headers(model)
    b = _Builder(t, c)
    H = c["hidden_size"]
    I = c["intermediate_size"]
    V = c["vocab_size"]
    L = c["num_hidden_layers"]
    types = c["layer_types"]
    hq, hkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
    gate = 2 if c.get("attn_output_gate") else 1
    lkh, lvh, lkd, lvd = (c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"],
                          c["linear_value_head_dim"])
    kconv = c["linear_conv_kernel_dim"]
    key_dim, val_dim = lkh * lkd, lvh * lvd
    conv_dim = 2 * key_dim + val_dim
    rot = int(hd * c["rope_parameters"]["partial_rotary_factor"])
    bf = 2                                                 # BF16 activations
    P = "model.language_model."

    # ---- shape checks against the config (the task statement is not trusted: every dimension is read here)
    def expect(name, shape):
        if t[name]["shape"] != list(shape):
            raise ValueError(f"{name}: shape {t[name]['shape']} != expected {list(shape)} from config.json")

    expect(P + "embed_tokens.weight", (V, H))
    expect("lm_head.weight", (V, H))
    assert len(types) == L

    # ---- embeddings (row gather; the production config keeps the table in pinned host memory: embed_on_cpu=copy)
    b.add("embed.embed_tokens", block="embed", kind="gather", tensors=[P + "embed_tokens.weight"],
          shape={"rows": V, "dim": H}, act_read=H * bf, act_write=H * bf, on_gpu=False,
          note="row lookup, no FLOPs. Production (embed_on_cpu=copy, EMB-SO): the table stays in pinned host RAM, "
               "each token costs one 8,192-byte host read and 8,192 bytes of PCIe H2D; weights_read_per_step does not "
               "apply (only the looked-up rows are read)")
    b.ops[-1]["dram_bytes"]["weights_read_per_step"] = 0
    b.ops[-1]["dram_bytes"]["pcie_h2d_per_token"] = H * bf

    def norm_op(op_id, tensor, **kw):
        # fused residual add + RMSNorm (FlashInfer FusedAddRMSNorm in the serving path): reads x and the residual,
        # writes the normed x and the updated residual
        b.add(op_id, kind="norm", tensors=[tensor], engine="memory", scalar_ops_per_token=5 * H,
              act_read=2 * H * bf, act_write=2 * H * bf, shape={"dim": H}, **kw)

    def mlp_ops(pre, i, lt, tprefix, last, **kw):
        expect(tprefix + "mlp.gate_proj.weight", (I, H))
        expect(tprefix + "mlp.up_proj.weight", (I, H))
        expect(tprefix + "mlp.down_proj.weight", (H, I))
        frac = 0.0 if last else None
        b.add(f"{pre}.mlp.gate_up_proj", block="mlp", kind="gemm", layer=i, layer_type=lt,
              tensors=[tprefix + "mlp.gate_proj.weight", tprefix + "mlp.up_proj.weight"],
              shape={"N": 2 * I, "K": H, "merged_from": ["gate_proj", "up_proj"]}, engine="bf16_tensor_core",
              flops_per_token=_gemm(2 * I, H), act_read=H * bf, act_write=2 * I * bf, lldce_all_rows_fraction=frac,
              serving="mlp.gate_up_proj", **kw)
        b.add(f"{pre}.mlp.act_mul", block="mlp", kind="elementwise", layer=i, layer_type=lt,
              shape={"dim": I}, scalar_ops_per_token=5 * I, act_read=2 * I * bf, act_write=I * bf,
              lldce_all_rows_fraction=frac, serving="mlp.act_mul",
              note="SiLU(gate) * up: reads the 2*I gate_up output, writes I values (vllm act_and_mul kernel)", **kw)
        b.add(f"{pre}.mlp.down_proj", block="mlp", kind="gemm", layer=i, layer_type=lt,
              tensors=[tprefix + "mlp.down_proj.weight"], shape={"N": H, "K": I}, engine="bf16_tensor_core",
              flops_per_token=_gemm(H, I), act_read=I * bf, act_write=H * bf, lldce_all_rows_fraction=frac,
              serving="mlp.down_proj", **kw)

    def attn_ops(pre, i, lt, tprefix, last, **kw):
        expect(tprefix + "self_attn.q_proj.weight", (hq * hd * gate, H))
        expect(tprefix + "self_attn.k_proj.weight", (hkv * hd, H))
        expect(tprefix + "self_attn.v_proj.weight", (hkv * hd, H))
        expect(tprefix + "self_attn.o_proj.weight", (H, hq * hd))
        expect(tprefix + "self_attn.q_norm.weight", (hd,))
        nq, nkv = hq * hd * gate, 2 * hkv * hd
        kv_int8 = 2 * hkv * hd + 2 * hkv * 4               # int8 K and V + one FP32 scale per token, head and K / V
        b.add(f"{pre}.attn.qkv_proj", block="attn", kind="gemm", layer=i, layer_type=lt,
              tensors=[tprefix + f"self_attn.{x}_proj.weight" for x in "qkv"],
              shape={"N": nq + nkv, "K": H, "merged_from": ["q_proj", "k_proj", "v_proj"], "q_rows": nq, "kv_rows": nkv},
              engine="bf16_tensor_core", flops_per_token=_gemm(nq + nkv, H), act_read=H * bf,
              act_write=(nq + nkv) * bf, lldce_all_rows_fraction=(nkv / (nq + nkv)) if last else None,
              serving="self_attn.qkv_proj",
              note="q rows = heads x head_dim x 2 (attention query + output gate); K and V must be computed for every "
                   "token (KV cache), the q part of the LAST layer only for sampled rows", **kw)
        b.add(f"{pre}.attn.qk_norm_rope_gate", block="attn", kind="elementwise", layer=i, layer_type=lt,
              tensors=[tprefix + "self_attn.q_norm.weight", tprefix + "self_attn.k_norm.weight"],
              shape={"q_heads": hq, "kv_heads": hkv, "head_dim": hd, "rotary_dims": rot},
              scalar_ops_per_token=5 * (hq + hkv) * hd + 3 * (hq + hkv) * rot,
              act_read=(nq + nkv) * bf, act_write=(nq + nkv) * bf,
              lldce_all_rows_fraction=(nkv / (nq + nkv)) if last else None, serving="self_attn.qk_norm_rope_gate",
              note=f"RMSNorm of q and k per head, RoPE on {rot} of {hd} dims (partial_rotary_factor "
                   f"{c['rope_parameters']['partial_rotary_factor']}), split of the output gate", **kw)
        b.add(f"{pre}.attn.kv_write", block="attn", kind="kv_write", layer=i, layer_type=lt,
              shape={"kv_heads": hkv, "head_dim": hd, "bytes_per_token_int8_per_token_head": kv_int8,
                     "bytes_per_token_bf16": nkv * bf},
              scalar_ops_per_token=4 * nkv, act_read=nkv * bf, act_write=kv_int8,
              lldce_all_rows_fraction=1.0 if last else None, serving="self_attn.kv_write",
              note="production kv_cache_dtype=int8_per_token_head: 1 byte per K / V element + FP32 scale per token "
                   "and head", **kw)
        b.add(f"{pre}.attn.attention", block="attn", kind="attention", layer=i, layer_type=lt,
              shape={"q_heads": hq, "kv_heads": hkv, "head_dim": hd, "gqa_group": hq // hkv},
              engine="bf16_tensor_core", flops_per_pair=4 * hd * hq, scalar_ops_per_token=0,
              act_read=hq * hd * bf, act_write=hq * hd * bf, ctx_read=kv_int8, ctx_write=0,
              lldce_all_rows_fraction=0.0 if last else None, serving="self_attn.attention",
              note=f"QK^T (2 x head_dim FLOPs per pair and query head) + PV (the same): 4 x {hd} x {hq} = "
                   f"{4 * hd * hq} FLOPs per causal query-key token pair; softmax / exp / mask are scalar work and "
                   f"not counted. GQA: {hq} query heads read {hkv} K / V heads. ctx_read = int8 KV of the context "
                   f"read ONCE per step and sequence (compulsory traffic). As executed (SEG-FA2) the int8 context "
                   f"is first dequantised to a BF16 scratch (+{nkv * bf} B written and read per context token and "
                   f"step) and every FA2 block streams its K / V head again (serving kernel Flash_fwd_kernel_traits<256, "
                   f"128, 64, 8>: query tile 128, key tile 64, results/a100pod/20261211-profile-audit/"
                   f"operator_breakdown.csv). Without L2 reuse that is 4 x 128 x {hd} FLOPs per {2 * hd * bf} "
                   f"B of K / V = 128 FLOP/B, below the A100 ridge (312 TF/s / 1.555 TB/s = 200 FLOP/B): the kernel "
                   f"is compute-bound only through L2 hits (GQA group of 4 and neighbouring query tiles share a K / V "
                   f"tile); the L2 hit rate is NOT MEASURED on an A100", **kw)
        b.ops[-1]["dram_bytes"]["as_executed_seg_fa2_scratch_per_context_token"] = {"write": nkv * bf, "read": nkv * bf}
        b.add(f"{pre}.attn.output_gate", block="attn", kind="elementwise", layer=i, layer_type=lt,
              shape={"dim": hq * hd}, scalar_ops_per_token=4 * hq * hd, act_read=2 * hq * hd * bf,
              act_write=hq * hd * bf, lldce_all_rows_fraction=0.0 if last else None,
              serving="self_attn.output_gate", note="attention output x sigmoid(gate)", **kw)
        b.add(f"{pre}.attn.o_proj", block="attn", kind="gemm", layer=i, layer_type=lt,
              tensors=[tprefix + "self_attn.o_proj.weight"], shape={"N": H, "K": hq * hd},
              engine="bf16_tensor_core", flops_per_token=_gemm(H, hq * hd), act_read=hq * hd * bf, act_write=H * bf,
              lldce_all_rows_fraction=0.0 if last else None, serving="self_attn.o_proj", **kw)

    # ---- decoder layers
    for i, lt in enumerate(types):
        pre, tp = f"L{i:02d}", f"{P}layers.{i}."
        last = i == L - 1
        norm_op(f"{pre}.input_layernorm", tp + "input_layernorm.weight", block="norm", layer=i, layer_type=lt,
                lldce_all_rows_fraction=1.0 if last else None, serving="input_layernorm")
        if lt == "linear_attention":
            expect(tp + "linear_attn.in_proj_qkv.weight", (conv_dim, H))
            expect(tp + "linear_attn.in_proj_z.weight", (val_dim, H))
            expect(tp + "linear_attn.in_proj_a.weight", (lvh, H))
            expect(tp + "linear_attn.conv1d.weight", (conv_dim, 1, kconv))
            expect(tp + "linear_attn.out_proj.weight", (H, val_dim))
            expect(tp + "linear_attn.norm.weight", (lvd,))
            conv_state = conv_dim * (kconv - 1) * bf
            rec_state = lvh * lkd * lvd * DTYPE_BYTES["F32" if c.get("mamba_ssm_dtype") == "float32" else "BF16"]
            b.add(f"{pre}.gdn.in_proj_qkvz", block="gdn", kind="gemm", layer=i, layer_type=lt,
                  tensors=[tp + "linear_attn.in_proj_qkv.weight", tp + "linear_attn.in_proj_z.weight"],
                  shape={"N": conv_dim + val_dim, "K": H, "merged_from": ["in_proj_qkv", "in_proj_z"]},
                  engine="bf16_tensor_core", flops_per_token=_gemm(conv_dim + val_dim, H), act_read=H * bf,
                  act_write=(conv_dim + val_dim) * bf, serving="linear_attn.in_proj_qkvz")
            b.add(f"{pre}.gdn.in_proj_ba", block="gdn", kind="gemm", layer=i, layer_type=lt,
                  tensors=[tp + "linear_attn.in_proj_b.weight", tp + "linear_attn.in_proj_a.weight"],
                  shape={"N": 2 * lvh, "K": H, "merged_from": ["in_proj_b", "in_proj_a"]},
                  engine="bf16_tensor_core", flops_per_token=_gemm(2 * lvh, H), act_read=H * bf,
                  act_write=2 * lvh * bf, serving="linear_attn.in_proj_ba")
            b.add(f"{pre}.gdn.conv1d", block="gdn", kind="conv", layer=i, layer_type=lt,
                  tensors=[tp + "linear_attn.conv1d.weight"],
                  shape={"channels": conv_dim, "kernel": kconv, "depthwise": True, "state_tokens": kconv - 1},
                  scalar_ops_per_token=2 * kconv * conv_dim + 4 * conv_dim, act_read=conv_dim * bf,
                  act_write=conv_dim * bf, state_bytes=conv_state, serving="linear_attn.conv1d",
                  note="causal depthwise conv over the q | k | v channels + SiLU; state = last kernel-1 inputs")
            b.add(f"{pre}.gdn.post_conv_prep", block="gdn", kind="elementwise", layer=i, layer_type=lt,
                  tensors=[tp + "linear_attn.A_log", tp + "linear_attn.dt_bias"],
                  shape={"key_heads": lkh, "value_heads": lvh, "key_head_dim": lkd, "value_head_dim": lvd},
                  scalar_ops_per_token=4 * 2 * key_dim + 8 * lvh, act_read=conv_dim * bf + 2 * lvh * bf,
                  act_write=conv_dim * bf + 2 * lvh * 4, serving="linear_attn.post_conv_prep",
                  note="split q / k / v, L2 norm of q and k per head, beta = sigmoid(b), "
                       "g = -exp(A_log) * softplus(a + dt_bias)")
            cch = GDN_CHUNK
            chunk_state = 2 * lvh * lkd * lvd * bf // cch      # BF16 per-chunk states, written then read
            rec_seq = 6 * lkd * lvd * lvh
            rec_chunk = (6 * lkd * lvd + 2 * cch * (3 * lkd + 2 * lvd) + (2 * cch * cch) // 3) * lvh
            b.add(f"{pre}.gdn.delta_rule", block="gdn", kind="recurrence", layer=i, layer_type=lt,
                  shape={"heads": lvh, "state": [lvh, lkd, lvd], "state_dtype": c.get("mamba_ssm_dtype", "bfloat16"),
                         "chunk": cch, "key_heads_shared_by_value_heads": lvh // lkh},
                  engine="bf16_tensor_core", flops_per_token=rec_chunk, act_read=conv_dim * bf, act_write=val_dim * bf,
                  state_bytes=rec_state, serving="linear_attn.gated_delta_rule",
                  note=f"gated delta rule. State S per head = key_head_dim x value_head_dim = {lkd} x {lvd} FP32, "
                       f"{lvh} heads = {rec_state} B per layer and sequence, read and written once per step. "
                       f"Chunkwise prefill (chunk {cch}): per chunk and head K K^T, forward substitution, W = T K, "
                       f"U = T V, U - W S, K^T U', Q S, (Q K^T) U' = 6 C dk dv + 2 C^2 (3 dk + 2 dv) + 2/3 C^3 FLOPs "
                       f"-> flops_per_token. Decode (one token): S k, q S and the rank-1 update = 6 dk dv per head = "
                       f"{rec_seq} per token (flops_per_token_decode). Engine: the vendored FLA kernels cast the FP32 "
                       f"state to the input dtype before tl.dot (vllm v0.34 third_party/flash_linear_attention/ops/"
                       f"chunk_delta_h.py:163) -> BF16 tensor cores. As executed, chunk_delta_h writes one state per "
                       f"{cch}-token chunk and head in the input dtype (h = k.new_empty(B, NT, H, V, K), :313) that "
                       f"chunk_o reads back: {chunk_state} B per token (write + read), counted only in the as-executed "
                       f"traffic")
            b.ops[-1]["flops"]["per_token_decode"] = rec_seq
            b.ops[-1]["dram_bytes"]["as_executed_chunk_states_per_token"] = chunk_state
            b.add(f"{pre}.gdn.gated_rmsnorm", block="gdn", kind="elementwise", layer=i, layer_type=lt,
                  tensors=[tp + "linear_attn.norm.weight"], shape={"dim": val_dim, "norm_dim": lvd},
                  scalar_ops_per_token=8 * val_dim, act_read=2 * val_dim * bf, act_write=val_dim * bf,
                  serving="linear_attn.gated_rmsnorm", note="RMSNorm per head x SiLU(z)")
            b.add(f"{pre}.gdn.out_proj", block="gdn", kind="gemm", layer=i, layer_type=lt,
                  tensors=[tp + "linear_attn.out_proj.weight"], shape={"N": H, "K": val_dim},
                  engine="bf16_tensor_core", flops_per_token=_gemm(H, val_dim), act_read=val_dim * bf,
                  act_write=H * bf, serving="linear_attn.out_proj")
        elif lt == "full_attention":
            attn_ops(pre, i, lt, tp, last)
        else:
            raise ValueError(f"layer {i}: unknown layer type {lt}")
        norm_op(f"{pre}.post_attention_layernorm", tp + "post_attention_layernorm.weight", block="norm", layer=i,
                layer_type=lt, lldce_all_rows_fraction=0.0 if last else None, serving="post_attention_layernorm")
        mlp_ops(pre, i, lt, tp, last)

    # ---- head
    b.add("head.final_norm", block="head", kind="norm", tensors=[P + "norm.weight"], shape={"dim": H},
          scalar_ops_per_token=5 * H, act_read=H * bf, act_write=H * bf, rows="sampled", serving="norm")
    b.add("head.lm_head", block="head", kind="gemm", tensors=["lm_head.weight"], shape={"N": V, "K": H},
          engine="bf16_tensor_core", flops_per_token=_gemm(V, H), act_read=H * bf, act_write=V * bf, rows="sampled",
          serving="lm_head", note="untied from the embedding (tie_word_embeddings false); one row per sampled position")
    b.add("head.sampling", block="head", kind="sampling", shape={"vocab": V}, scalar_ops_per_token=10 * V,
          act_read=V * bf, act_write=8, rows="sampled", serving="sampler",
          note="softmax / top-k / top-p or argmax over the logits (FlashInfer sampler in the image); scalar work")

    # ---- MTP head (in the checkpoint; NOT loaded by the production config)
    mt = "mtp."
    n_mtp_layers = c.get("mtp_num_hidden_layers", 0)
    if any(k.startswith(mt) for k in t):
        expect(mt + "fc.weight", (H, 2 * H))
        kw = dict(loaded=False, on_gpu=False)
        b.add("mtp.pre_fc_norm_embedding", block="mtp", kind="norm", tensors=[mt + "pre_fc_norm_embedding.weight"],
              shape={"dim": H}, scalar_ops_per_token=5 * H, act_read=H * bf, act_write=H * bf, **kw)
        b.add("mtp.pre_fc_norm_hidden", block="mtp", kind="norm", tensors=[mt + "pre_fc_norm_hidden.weight"],
              shape={"dim": H}, scalar_ops_per_token=5 * H, act_read=H * bf, act_write=H * bf, **kw)
        b.add("mtp.fc", block="mtp", kind="gemm", tensors=[mt + "fc.weight"], shape={"N": H, "K": 2 * H},
              engine="bf16_tensor_core", flops_per_token=_gemm(H, 2 * H), act_read=2 * H * bf, act_write=H * bf,
              note="input = concat(norm(embedding of the last sampled token), norm(hidden state of the trunk))", **kw)
        for j in range(n_mtp_layers):
            pre, tp = f"mtp.L{j}", f"{mt}layers.{j}."
            if tp + "self_attn.q_proj.weight" not in t:
                raise ValueError("MTP layer is not a full-attention layer: inventory code must be extended")
            norm_op(f"{pre}.input_layernorm", tp + "input_layernorm.weight", block="mtp", layer=j,
                    layer_type="full_attention", **kw)
            attn_ops(pre, j, "full_attention", tp, False, **kw)
            norm_op(f"{pre}.post_attention_layernorm", tp + "post_attention_layernorm.weight", block="mtp", layer=j,
                    layer_type="full_attention", **kw)
            mlp_ops(pre, j, "full_attention", tp, False, **kw)
            for o in b.ops:
                if o["id"].startswith(pre + "."):
                    o["block"] = "mtp"
        b.add("mtp.norm", block="mtp", kind="norm", tensors=[mt + "norm.weight"], shape={"dim": H},
              scalar_ops_per_token=5 * H, act_read=H * bf, act_write=H * bf, **kw)

    # ---- vision tower (in the checkpoint; not loaded: --language-model-only). Weights only, grouped.
    groups = {}
    for name in t:
        if name.startswith("model.visual."):
            groups.setdefault(".".join(name.split(".")[:3]), []).append(name)
    for g, names in sorted(groups.items()):
        b.add("vision." + g.split(".")[-1], block="vision", kind="weights_only", tensors=sorted(names), loaded=False,
              on_gpu=False, note="vision tower: never executed for text requests (language_model_only)")

    unused = sorted(set(t) - b.used)
    if unused:
        raise ValueError(f"{len(unused)} checkpoint tensors without an operator, e.g. {unused[:5]}")

    ops = b.ops
    total = sum(v["nbytes"] for v in t.values())

    def wsum(pred):
        return sum(o["weight_bytes"] for o in ops if pred(o))

    dec_layer = lambda o: o["layer"] is not None and o["block"] in ("norm", "gdn", "attn", "mlp")  # noqa: E731
    per_tok = _per_token_aggregates(ops, L)
    mtp_ops = [o for o in ops if o["block"] == "mtp"]
    inv = {
        "schema": 1,
        "tag": common.MODEL,
        "generated_by": "profiling/ceiling/model_inventory.py",
        "source": {"model_dir": str(model), "config": "config.json",
                   "revision": (model / "REVISION").read_text().strip() if (model / "REVISION").exists() else None,
                   "safetensors": sorted({v["file"] for v in t.values()}), "tensors": len(t),
                   "note": "shapes and byte counts are read from the checkpoint headers; FLOP and traffic "
                           "coefficients are arithmetic on those shapes"},
        "verified_facts": {
            "num_hidden_layers": L, "layers_linear_attention": types.count("linear_attention"),
            "layers_full_attention": types.count("full_attention"),
            "layer_pattern": "3 x linear_attention then 1 x full_attention, 8 times" if
            types == (["linear_attention"] * 3 + ["full_attention"]) * 8 else "see config",
            "hidden_size": H, "intermediate_size": I, "vocab_size": V,
            "full_attention": {"query_heads": hq, "kv_heads": hkv, "head_dim": hd, "output_gate": gate == 2,
                               "q_proj_rows": hq * hd * gate, "rotary_dims": rot},
            "gated_delta_net": {"key_heads": lkh, "value_heads": lvh, "key_head_dim": lkd, "value_head_dim": lvd,
                                "conv_kernel": kconv, "conv_channels": conv_dim,
                                "state_dtype": c.get("mamba_ssm_dtype"),
                                "recurrent_state_bytes_per_layer": lvh * lkd * lvd * 4,
                                "state_bytes_per_sequence_all_layers":
                                    types.count("linear_attention") * (lvh * lkd * lvd * 4 + conv_dim * (kconv - 1) * bf)},
            "tie_word_embeddings": cfg_all.get("tie_word_embeddings"),
            "max_position_embeddings": c["max_position_embeddings"],
            "mtp": {"present": bool(mtp_ops), "num_hidden_layers": n_mtp_layers,
                    "layer_type": "full_attention (q 16 heads x 256 x 2, k / v 4 heads x 256, o_proj, MLP 12288)",
                    "fc": [H, 2 * H], "own_lm_head": False,
                    "dedicated_embeddings": bool(c.get("mtp_use_dedicated_embeddings")),
                    "weight_bytes": sum(o["weight_bytes"] for o in mtp_ops),
                    "contents": "pre_fc_norm_embedding, pre_fc_norm_hidden, fc [4096, 8192], ONE full-attention "
                                "decoder layer (input norm, q / k / v / o projections, q / k norms, post norm, MLP "
                                "gate / up / down), final norm. No LM head and no embedding of its own: it uses "
                                "lm_head and embed_tokens of the trunk. A draft token therefore costs fc + one "
                                "attention layer over the context it is given + one LM-head row, and the layer "
                                "needs its own KV cache"},
        },
        "weight_bytes": {
            "checkpoint_total": total,
            "sum_over_operators": sum(o["weight_bytes"] for o in ops),
            "decoder_layers": wsum(dec_layer),
            "embed_tokens": wsum(lambda o: o["id"] == "embed.embed_tokens"),
            "lm_head": wsum(lambda o: o["id"] == "head.lm_head"),
            "final_norm": wsum(lambda o: o["id"] == "head.final_norm"),
            "mtp": wsum(lambda o: o["block"] == "mtp"),
            "vision": wsum(lambda o: o["block"] == "vision"),
            "gpu_resident_production": wsum(lambda o: o["on_gpu_in_production"]),
            "read_per_decode_step": wsum(lambda o: o["on_gpu_in_production"]),
            "read_per_prefill_step_without_head": wsum(lambda o: o["on_gpu_in_production"] and o["block"] != "head"),
            "note": "gpu_resident_production = decoder layers + final norm + LM head (embedding table on the host). "
                    "One decode step reads all of it once; a prefill step that samples nothing skips the LM head",
        },
        "per_token": per_tok,
        "pairs": {"prefill_chunk": "n * c + n * (n + 1) / 2 per full-attention layer (n new tokens, c context)",
                  "decode_row": "c + 1 per full-attention layer",
                  "flops_per_pair_per_layer": 4 * hd * hq,
                  "flops_per_pair_all_layers": 4 * hd * hq * types.count("full_attention"),
                  "flops_per_pair_without_last_layer": 4 * hd * hq * (types.count("full_attention") - 1)},
        "kv_cache": {"bytes_per_token_per_layer_int8_per_token_head": 2 * hkv * hd + 2 * hkv * 4,
                     "bytes_per_token_all_layers_int8_per_token_head":
                         (2 * hkv * hd + 2 * hkv * 4) * types.count("full_attention"),
                     "bytes_per_token_all_layers_bf16": 2 * hkv * hd * bf * types.count("full_attention")},
        "operators": ops,
    }
    return inv


def _per_token_aggregates(ops, n_layers: int) -> dict:
    """Sums over the production operators (decoder layers + head), per token of a step."""
    prod = [o for o in ops if o["loaded_in_production"] and o["block"] in ("norm", "gdn", "attn", "mlp")]
    last = [o for o in prod if o["layer"] == n_layers - 1]

    def s(sel, key, sub):
        return sum(o[key][sub] for o in sel)

    gemm = [o for o in prod if o["kind"] == "gemm"]
    rec = [o for o in prod if o["kind"] == "recurrence"]
    elem = [o for o in prod if o["kind"] not in ("gemm", "recurrence", "attention")]
    by_block = {}
    for o in gemm:
        by_block[o["block"]] = by_block.get(o["block"], 0) + o["flops"]["per_token"]
    lldce_saved = sum(o["flops"]["per_token"] * (1 - o["lldce_all_rows_fraction"]) for o in last if o["kind"] == "gemm")
    head = [o for o in ops if o["block"] == "head"]
    return {
        "gemm_flops_all_rows": s(gemm, "flops", "per_token"),
        "gemm_flops_by_block": by_block,
        "gemm_flops_last_layer_saved_for_unsampled_rows": int(lldce_saved),
        "gemm_flops_with_last_layer_elimination": int(s(gemm, "flops", "per_token") - lldce_saved),
        "gdn_recurrence_flops_prefill_chunked": s(rec, "flops", "per_token"),
        "gdn_recurrence_flops_decode": sum(o["flops"]["per_token_decode"] for o in rec),
        "lm_head_flops_per_sampled_row": sum(o["flops"]["per_token"] for o in head if o["kind"] == "gemm"),
        "elementwise_scalar_ops": s(elem, "flops", "scalar_ops_per_token"),
        "act_bytes_read_write_gemm": s(gemm, "dram_bytes", "act_read_per_token") + s(gemm, "dram_bytes", "act_write_per_token"),
        "act_bytes_read_write_elementwise": s(elem, "dram_bytes", "act_read_per_token")
        + s(elem, "dram_bytes", "act_write_per_token"),
        "act_bytes_read_write_recurrence": s(rec, "dram_bytes", "act_read_per_token") + s(rec, "dram_bytes", "act_write_per_token"),
        "act_bytes_read_write_attention": sum(o["dram_bytes"]["act_read_per_token"] + o["dram_bytes"]["act_write_per_token"]
                                              for o in prod if o["kind"] == "attention"),
        "state_bytes_per_sequence": sum(o["dram_bytes"]["state_read_write_per_sequence"] for o in prod),
    }


# ---------------------------------------------------------------------------------------------------------------
# evaluation of a step (used by ceilings.py)
# ---------------------------------------------------------------------------------------------------------------
def chunk_pairs(n: int, ctx: int) -> int:
    """Causal query-key pairs of one full-attention layer for n new tokens behind ctx tokens."""
    return n * ctx + n * (n + 1) // 2


def prefill_pairs(start: int, end: int) -> int:
    """Pairs of one layer for computing tokens [start, end) of a sequence (independent of the chunking)."""
    return (end * (end + 1) - start * (start + 1)) // 2


def step_cost(inv: dict, tokens: int, pairs: int, *, sampled_rows: int = 0, sampled_pairs: int = 0,
              sequences: int = 1, ctx_tokens: int = 0, lldce: bool = False, decode: bool = False,
              include_weights: bool = True, as_executed: bool = False) -> list[dict]:
    """Per production operator: FLOPs and DRAM bytes of ONE engine step.

    tokens         rows of the step (new prompt tokens of a prefill chunk, or decode rows)
    pairs          causal query-key pairs per full-attention layer for those rows
    sampled_rows   rows that go through the final norm, LM head and sampler (1 per request that emits a token)
    sampled_pairs  pairs of the sampled rows (last layer under LL-DCE)
    sequences      sequences in the step (recurrent / conv state is read and written once per sequence)
    ctx_tokens     sum over the sequences of their context length (int8 KV read once per sequence and layer)
    lldce          last-layer elimination: operators of the last layer run only on sampled rows, except K / V
                   projection, KV write and the input norm
    decode         use the sequential delta-rule FLOPs for the recurrence
    as_executed    add the traffic of the stock execution structure that is not compulsory: SEG-FA2 BF16 scratch of
                   the dequantised context (written + read once) and the GDN per-chunk states (prefill rows only)
    """
    out = []
    for o in inv["operators"]:
        if not o["loaded_in_production"] or o["block"] in ("embed", "vision", "mtp"):
            continue
        f, d = o["flops"], o["dram_bytes"]
        rows, prs = tokens, pairs
        if o["rows"] == "sampled":
            rows, prs = sampled_rows, 0
        elif lldce and o["lldce_all_rows_fraction"] is not None:
            fr = o["lldce_all_rows_fraction"]
            rows = fr * tokens + (1 - fr) * sampled_rows
            prs = fr * pairs + (1 - fr) * sampled_pairs
        per_tok = f.get("per_token_decode", f["per_token"]) if decode else f["per_token"]
        flops = per_tok * rows + f["per_pair"] * prs
        scalar = f["scalar_ops_per_token"] * rows
        ran = rows > 0 or prs > 0
        w = d["weights_read_per_step"] if (include_weights and ran) else 0
        act = (d["act_read_per_token"] + d["act_write_per_token"]) * rows
        ctxb = (d["ctx_read_per_context_token"] + d["ctx_write_per_context_token"]) * ctx_tokens if ran else 0
        if o["kind"] == "attention" and lldce and o["lldce_all_rows_fraction"] == 0.0 and sampled_rows == 0:
            ctxb = 0
        st = 2 * d["state_read_write_per_sequence"] * sequences if ran else 0
        extra = 0
        if as_executed and ran and not decode:
            scr = d.get("as_executed_seg_fa2_scratch_per_context_token")
            if scr:
                extra += (scr["write"] + scr["read"]) * ctx_tokens
            extra += d.get("as_executed_chunk_states_per_token", 0) * rows
        out.append({"id": o["id"], "kind": o["kind"], "block": o["block"], "engine": o["engine"],
                    "serving_operator": o["serving_operator"], "layer": o["layer"], "flops": flops,
                    "scalar_ops": scalar, "bytes": w + act + ctxb + st + extra, "weight_bytes": w})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(common.OUT / "operator_inventory.json"))
    a = ap.parse_args(argv)
    inv = build(a.model)
    common.write_json(pathlib.Path(a.out), inv)
    w, pt = inv["weight_bytes"], inv["per_token"]
    print(f"[MODEL] {len(inv['operators'])} operators -> {a.out}")
    print(f"  checkpoint {w['checkpoint_total']:,} B = sum over operators {w['sum_over_operators']:,} B")
    print(f"  decoder layers {w['decoder_layers'] / 2**30:.3f} GiB, LM head {w['lm_head'] / 2**30:.3f} GiB, embedding "
          f"{w['embed_tokens'] / 2**30:.3f} GiB (host), MTP {w['mtp'] / 2**30:.3f} GiB, vision {w['vision'] / 2**30:.3f} GiB")
    print(f"  one decode step reads {w['read_per_decode_step'] / 1e9:.3f} GB of weights")
    print(f"  GEMM FLOPs per prefill token {pt['gemm_flops_all_rows'] / 1e9:.4f} G "
          f"({pt['gemm_flops_with_last_layer_elimination'] / 1e9:.4f} G with last-layer elimination), "
          f"attention {inv['pairs']['flops_per_pair_all_layers']:,} FLOPs per token pair, "
          f"GDN recurrence {pt['gdn_recurrence_flops_prefill_chunked'] / 1e6:.1f} M per token")


if __name__ == "__main__":
    main()

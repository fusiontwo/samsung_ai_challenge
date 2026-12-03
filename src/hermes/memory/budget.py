"""Analytic memory model for Qwen3.5-9B under the 24GiB GPU cap.

Every number here is derived from the HuggingFace config (text_config) so it can be checked
against measured allocations. Units: bytes unless the name says otherwise.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict
from pathlib import Path

GiB = 1 << 30
MiB = 1 << 20
DTYPE_BYTES = {"bfloat16": 2, "float16": 2, "float32": 4, "fp8": 1, "fp8_e4m3": 1, "fp8_e5m2": 1, "int8": 1, "int4": 0.5}


@dataclass(frozen=True)
class Qwen35Text:
    hidden: int = 4096
    layers: int = 32
    layer_types: tuple = tuple(["linear_attention"] * 3 + ["full_attention"]) * 8
    intermediate: int = 12288
    vocab: int = 248320
    n_heads: int = 16
    n_kv_heads: int = 4
    head_dim: int = 256
    attn_output_gate: bool = True
    lin_k_heads: int = 16
    lin_v_heads: int = 32
    lin_k_dim: int = 128
    lin_v_dim: int = 128
    conv_kernel: int = 4
    ssm_dtype: str = "float32"
    weight_dtype: str = "bfloat16"
    tie_word_embeddings: bool = False

    @classmethod
    def from_hf(cls, path: str | Path) -> "Qwen35Text":
        cfg = json.loads((Path(path) / "config.json").read_text()) if Path(path).is_dir() else json.loads(Path(path).read_text())
        t = cfg.get("text_config", cfg)
        return cls(
            hidden=t["hidden_size"], layers=t["num_hidden_layers"], layer_types=tuple(t["layer_types"]),
            intermediate=t["intermediate_size"], vocab=t["vocab_size"], n_heads=t["num_attention_heads"],
            n_kv_heads=t["num_key_value_heads"], head_dim=t["head_dim"], attn_output_gate=t.get("attn_output_gate", False),
            lin_k_heads=t["linear_num_key_heads"], lin_v_heads=t["linear_num_value_heads"],
            lin_k_dim=t["linear_key_head_dim"], lin_v_dim=t["linear_value_head_dim"],
            conv_kernel=t["linear_conv_kernel_dim"], ssm_dtype=t.get("mamba_ssm_dtype", "float32"),
            weight_dtype=t.get("dtype", "bfloat16"), tie_word_embeddings=cfg.get("tie_word_embeddings", False),
        )

    # ---- layer counts
    @property
    def n_full(self) -> int:
        return sum(t == "full_attention" for t in self.layer_types)

    @property
    def n_linear(self) -> int:
        return sum(t == "linear_attention" for t in self.layer_types)

    # ---- parameters (counts, not bytes)
    def params(self) -> dict:
        h = self.hidden
        mlp = 3 * h * self.intermediate
        q_out = self.n_heads * self.head_dim * (2 if self.attn_output_gate else 1)
        full_attn = h * q_out + 2 * h * self.n_kv_heads * self.head_dim + self.n_heads * self.head_dim * h + 2 * self.head_dim
        key_dim = self.lin_k_heads * self.lin_k_dim
        val_dim = self.lin_v_heads * self.lin_v_dim
        conv_dim = 2 * key_dim + val_dim
        lin_attn = (h * (2 * key_dim + 2 * val_dim)          # in_proj_qkvz
                    + h * 2 * self.lin_v_heads                # in_proj_ba
                    + conv_dim * self.conv_kernel             # depthwise conv1d
                    + 2 * self.lin_v_heads                    # A_log, dt_bias
                    + self.lin_v_dim                          # gated rmsnorm
                    + val_dim * h)                            # out_proj
        norms = 2 * h
        layers = self.n_full * (full_attn + mlp + norms) + self.n_linear * (lin_attn + mlp + norms)
        embed = self.vocab * h
        lm_head = 0 if self.tie_word_embeddings else self.vocab * h
        return {"layers": layers, "embed": embed, "lm_head": lm_head, "final_norm": h,
                "total": layers + embed + lm_head + h, "per_full_layer": full_attn + mlp + norms,
                "per_linear_layer": lin_attn + mlp + norms}

    def weight_bytes(self, embed_on_cpu: bool = False) -> dict:
        b = DTYPE_BYTES[self.weight_dtype]
        p = self.params()
        gpu = p["total"] - (p["embed"] if embed_on_cpu else 0)
        return {"total": p["total"] * b, "gpu": gpu * b, "embed": p["embed"] * b, "lm_head": p["lm_head"] * b}

    # ---- caches
    def kv_bytes_per_token(self, kv_dtype: str = "bfloat16") -> float:
        """Full-attention K+V bytes per token across all full-attention layers (scales excluded)."""
        return self.n_full * 2 * self.n_kv_heads * self.head_dim * DTYPE_BYTES[kv_dtype]

    def gdn_state_bytes(self, conv_dtype: str = "bfloat16") -> dict:
        """Per-sequence Gated DeltaNet state across all linear layers."""
        rec = self.n_linear * self.lin_v_heads * self.lin_k_dim * self.lin_v_dim * DTYPE_BYTES[self.ssm_dtype]
        conv_dim = 2 * self.lin_k_heads * self.lin_k_dim + self.lin_v_heads * self.lin_v_dim
        conv = self.n_linear * conv_dim * (self.conv_kernel - 1) * DTYPE_BYTES[conv_dtype]
        return {"recurrent": rec, "conv": conv, "total": rec + conv}


def kv_capacity_tokens(cap_bytes: float, m: Qwen35Text, *, kv_dtype="bfloat16", embed_on_cpu=False,
                       runtime_overhead=1.6 * GiB, max_seqs=8) -> dict:
    """Tokens of full-attention KV that fit after weights, a fixed runtime overhead (CUDA context,
    activations, CUDA graphs, workspace — measured value should replace the default) and `max_seqs` GDN state slots."""
    w = m.weight_bytes(embed_on_cpu)["gpu"]
    gdn = m.gdn_state_bytes()["total"] * max_seqs
    left = cap_bytes - w - runtime_overhead - gdn
    return {"weights_GiB": w / GiB, "gdn_slots_GiB": gdn / GiB, "kv_pool_GiB": left / GiB,
            "kv_tokens": int(max(0, left) // m.kv_bytes_per_token(kv_dtype))}


def report(model_path: str | None = None) -> str:
    m = Qwen35Text.from_hf(model_path) if model_path else Qwen35Text()
    p = m.params()
    lines = [f"params total {p['total']/1e9:.3f}B (layers {p['layers']/1e9:.3f}B, embed {p['embed']/1e9:.3f}B, lm_head {p['lm_head']/1e9:.3f}B)",
             f"full-attn layers {m.n_full}, GDN layers {m.n_linear}",
             f"BF16 weights {m.weight_bytes()['total']/GiB:.2f} GiB; without embedding table {m.weight_bytes(True)['gpu']/GiB:.2f} GiB",
             f"KV/token: bf16 {m.kv_bytes_per_token('bfloat16')/1024:.0f} KiB, fp8 {m.kv_bytes_per_token('fp8')/1024:.0f} KiB",
             f"GDN state/seq: {m.gdn_state_bytes()['total']/MiB:.1f} MiB (recurrent {m.gdn_state_bytes()['recurrent']/MiB:.1f} MiB fp32)"]
    for ctx in (32768, 65536, 131072, 196608, 262144):
        lines.append(f"  ctx {ctx:>6}: KV bf16 {ctx*m.kv_bytes_per_token()/GiB:5.2f} GiB, fp8 {ctx*m.kv_bytes_per_token('fp8')/GiB:5.2f} GiB")
    for kv in ("bfloat16", "fp8"):
        for cpu_emb in (False, True):
            c = kv_capacity_tokens(24 * GiB, m, kv_dtype=kv, embed_on_cpu=cpu_emb)
            lines.append(f"24GiB cap, kv={kv:8s} embed_on_cpu={cpu_emb!s:5}: KV pool {c['kv_pool_GiB']:.2f} GiB -> {c['kv_tokens']:,} tokens")
    return "\n".join(lines)


if __name__ == "__main__":
    import sys
    print(report(sys.argv[1] if len(sys.argv) > 1 else None))

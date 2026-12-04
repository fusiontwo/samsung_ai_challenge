# Qwen3.5-9B under a 24GiB cap — model analysis

Labels: **[measured: host]** = measured on the named GPU; **[analytic]** = from `src/hermes/memory/budget.py`
(validated against safetensors headers); **[A100: open]** = needs an A100 run. No number here is an A100 measurement.

## 1. Structure (config.json @ c202236, re-checked)
| Item | Value | Source |
|---|---|---|
| Layers | 32 = 24 Gated DeltaNet (`linear_attention`) + 8 gated full attention, pattern 3×GDN → 1×attn | config `layer_types` |
| Hidden / FFN | 4096 / 12288 (SwiGLU) | config |
| Full attention | 16 Q heads, **4 KV heads, head_dim 256**, output gate, partial RoPE (25%, θ=1e7, interleaved mRoPE) | config |
| GDN | 16 QK heads × 128, 32 V heads × 128, conv kernel 4, SSM state dtype **fp32** (`mamba_ssm_dtype`) | config |
| Vocab | 248,320, **untied** embedding and LM head | config |
| Context | 262,144 native | config |
| Extras in checkpoint | vision tower (0.849 GiB), MTP layer (0.453 GiB) | safetensors headers |

## 2. Memory components
| Component | Size | Notes |
|---|---|---|
| Decoder layers (BF16) | 12.889 GiB **[measured: safetensors]** | analytic model agrees to <0.1% |
| Embedding table | 1.895 GiB | only used as a row lookup → movable to host (feature `embed_on_cpu`) |
| LM head | 1.895 GiB | used every step for every sequence (GEMM) → stays on GPU |
| Language model total | **16.68 GiB** | vision tower not loaded (`--language-model-only`), MTP not loaded |
| Full-attention KV | **32 KiB/token BF16, 16 KiB/token FP8** [analytic] | 8 layers × 2 × 4 heads × 256 |
| GDN state | 49.1 MiB/sequence (48 MiB fp32 recurrent + 1.1 MiB conv) [analytic]; vLLM page 2,146,304 B per layer | = ~1,570 tokens of BF16 KV |
| vLLM block (hybrid page unification) | 576 tokens (BF16 KV), 1088 tokens (FP8 KV) | vLLM 0.34 `_align_hybrid_block_size`; [measured: RTX 5080] "kv lcm block sizes 1088" |
| Activations, chunk 8192 | 0.75 GiB allocated at peak, **1.41 GiB reserved** by vLLM's extensible-KV sizing | [measured: RTX 5080], allocator slack ≈ 0.66 GiB |
| CUDA graphs (capture ≤16 tokens) | 0.12 GiB | [measured: RTX 5080] |

KV for one context: 32K → 1 GiB, 64K → 2, 128K → 4, 192K → 6, 256K → 8 GiB in BF16 (half in FP8).

## 3. The capacity wall
With all weights on GPU, the 24GiB cap leaves ≈5.3 GiB for KV after weights and ~1.6 GiB runtime overhead
→ **≈175K BF16 tokens**. The official sample has prompts up to **208,710 tokens** (book 14) and the model allows
262,144, so **BF16 KV with on-GPU weights cannot serve the longest sample request at all**
(vLLM refuses to start with `--max-model-len 262144`: reproduced on the dev GPU with the same arithmetic,
"4.15 GiB KV cache is needed … available 2.78 GiB").

| Configuration (24GiB, analytic) | KV pool | Tokens |
|---|---|---|
| BF16 KV, weights on GPU | 5.34 GiB | 174,930 |
| BF16 KV, embedding on host | 7.23 GiB | 237,010 |
| FP8 KV, weights on GPU | 5.34 GiB | 349,860 |
| FP8 KV, embedding on host | 7.23 GiB | 474,020 |

**[measured: RTX 5080]** moving the embedding to host changed "Model loading took" from 10.67 to 8.78 GiB
(−1.89 GiB) and the KV pool from 2.80 to 4.69 GiB, i.e. exactly the analytic delta.

## 4. Workload facts (official sample, `results/workload_analysis/official_sample.json`)
- 60 requests, 10 books × (1 summary@1200 + 5 short@128); prompts 71,051–208,710 tokens (median 111K), 7.19M input tokens.
- **83.2% of input tokens are a prefix already seen by an earlier request** (each book's 6 prompts share 71K–208K tokens).
- Poisson 0.1 req/s → a book's 6 requests span ~60 s; its first prefill takes (analytic, A100) ~15–40 s,
  so later requests of the same book routinely **arrive while the first is still prefilling**.
- Decode volume is small (18.4K max output tokens) — **prefill and cache reuse dominate cost**.

## 5. Questions from the brief — status
| # | Question | Answer so far | Status |
|---|---|---|---|
| 1 | Dominant cold-prefill kernel | analytic: linear layers ~13.8 GFLOP/token + full attention ~131K·p FLOP/token → attention overtakes GEMM beyond p≈105K | [A100: open] profile |
| 2 | Decode: weights vs KV loading | weights 14.8 GiB/step vs KV 3.2 GiB per 100K-token sequence (BF16) → weights dominate at batch 1, KV dominates once Σcontext > ~460K tokens | analytic; [A100: open] |
| 3 | Cost of extra GDN checkpoints | one checkpoint = 1 Mamba page per GDN layer = 2.05 MiB × 24 = 49 MiB ≈ 1.5K BF16 tokens | analytic |
| 4 | Granularity waste | page unification pads the GDN page by ~9.9% (BF16) / ~3.8% (FP8) and forces 576/1088-token blocks | from vLLM code |
| 5 | Recompute despite prefix hit | a hit is usable only at a cached GDN checkpoint. Measured (5080): with stock settings one cold prefill fills the 8192-token step, so later same-book requests wait and then hit (no recompute, EXP-002); as soon as prefill is shared (cap 2048) they start mid-prefill and recompute whole books: 3.4× prefill work, cached fraction 0.83→0.41 (EXP-003). S3 removes it completely | measured (dev GPU) |
| 6 | Concurrency bound by memory | FP8+host-embed pool ≈ 474K tokens ≈ 2 distinct 200K books, or 4 × 110K | analytic |
| 7 | When host offload pays | KV restore 0.64 ms/1K tokens at 51 GB/s [measured: RTX 5080 PCIe5]; A100 PCIe4 ≈ 25 GB/s → ~1.3 ms/1K tokens vs recompute ~2–4 s/1K tokens at 100K context → restore wins by >1000× for long prefixes | partly measured |
| 8 | Chunk size vs TPOT | dev GPU: decode steps that share a 2048-token prefill chunk raise TPOT 230→460–560 ms (EXP-003); the A100 sweep is open | partly measured (dev GPU); [A100: open] |

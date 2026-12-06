# QPS deep dive, round 2 (2026-12-06): what is left after HERMES v3 + K3

Brief: `BRIEF.md`. Four tracks, ~30 works read at code/paper level, all new relative to round 1
(`docs/research/qps_deepdive/`, `docs/research/sota_2025/`). Every [EST]/[model] number is an A100 estimate from
`benchmarks/sim/hard_sim.py`, not a measurement (no A100 access). Track reports:

| Track | Report | Works (code read = C, paper = P) | Their top recommendation | Our verdict after modelling / building |
|---|---|---|---|---|
| F CPU-assisted decode attention | `F_cpu_decode_attention.md` | NEO (C), MagicPIG (C), vLLM v0.34 CPU attention backend (C), FastDecode (P), APEX (P), Lamina / HGCA / ScoutAttention (P) | "K3-exact": attend K3's released blocks exactly on the CPU, merge by LSE; +6% vs K3 [their EST] | **Built** (`src/hermes/engine/kvx.py`, `src/hermes/csrc/kvx_cpu_attn.cpp`, tests pass). **Model: net negative at one socket** (-7..-21% vs K3 at 120 GB/s), parity with K3 at ~300 GB/s (both sockets). Root cause the report missed: S6 keeps decode TPOT <= kappa x single by running many short steps; each step pays the full CPU pass over every exact row (DRAM ~11x slower than HBM), so the windows that should hide it vanish. Kept OFF, gated by a startup bandwidth self-check |
| G Recallable sparse decode KV | `G_recallable_sparse_decode.md` | Quest, ArkVale, ShadowKV, OmniKV, RetroInfer, Twilight, RocketKV (all C) | Dynamic per-step page selection with host recall (ArkVale template); first an accuracy probe | Agreed as the accuracy fix for K3 (static selection is the documented failure: RocketKV Table 3). [model] +3.5..6% over K3 through deeper release. Not built yet (1-1.5 weeks; probe first) |
| H Prefill compute cuts | `H_prefill_compute_cuts.md` | llama.cpp qwen35 (C), ArcticInference SwiftKV (C), vLLM kv_sharing_fast_prefill (C), POP / RidgeFill (P), SageAttention 1/2/2++ (C), INT-FlashAttention (C), TurboAttention (P), mlx-serve #891 (C) | Last-layer dead-compute elimination (exact; no prior system does it) | **Built** as LL-DCE (attention part): exact, rows bit-identical, [model] **+4.2..5.9% QPS** at saturation, dev cold TTFT -5%. Full version (q/o/MLP of layer 31) adds ~1% [model]. INT8 attention: no hd256 SM80 kernel exists, Q quantization UNCLEAR -> not pursued |
| I Model-free speculation | `I_modelfree_speculation_decode.md` | vLLM ngram/ngram_gpu (C), SuffixDecoding (C), SAM-Decoding (C), REST (P), Lookahead (C), FlashInfer split-KV / LeanAttention / FlashDecoding++ (C/P) | Ask organizers; if allowed `ngram_gpu` K=3 | vLLM v0.34 supports hybrid GDN + ngram (state slots per draft). [model] +0..5%, within noise once K3 is on. Compliance UNCLEAR -> question drafted (report section 8), OFF |

## Ranked levers (model QPS at saturation, sample-burst unless noted)
| # | Lever | Exact? | Rules | [model] effect | Status |
|---|---|---|---|---|---|
| 1 | LL-DCE (layer 31 prefill attention only for sampled rows) | exact | ALLOWED | +4.2% (sample-burst), +5.9% (long10-burst) | implemented, in v4 candidate |
| 2 | Recallable dynamic selection (G) replacing K3 static keep | lossy, accuracy-gated | ALLOWED* | +3.5..6% over K3, fixes K3's worst-request tail | design + probe plan in G section 4 |
| 3 | LL-DCE full (q/o/MLP of layer 31 via kv_sharing_fast_prefill hooks) | exact | ALLOWED | +1.1% over 1 | H section 4 design (3-5 days) |
| 4 | Token-exact shared-prefix junction (S3 floors to 1088-token blocks: ~544 tail tokens recomputed per follower) | exact | ALLOWED | ~3% of sample FLOPs | H section 7, needs a GDN token-exact checkpoint |
| 5 | ngram speculation | exact (greedy) | UNCLEAR | +0..5% | needs organizer answer |
| 6 | KVX (K3-exact on CPU) | exact | ALLOWED | <= 0 at 1 socket, ~+1% at 2 sockets vs K3 | built, OFF (self-check gate) |
| 7 | INT8 QK^T in SEG-FA2 | lossy | UNCLEAR | ~+5% for 1.5-2 weeks | not pursued |

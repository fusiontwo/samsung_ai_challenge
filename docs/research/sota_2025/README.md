# SOTA survey for HERMES v2 (2025 and later), compiled 2026-12-04

Four focused surveys, each source opened (WebFetch) and marked verified / partially verified, with unconfirmed fields
marked UNVERIFIED. Combined with `../literature_matrix.md` (13 earlier entries). No result in these files was
reproduced by us.

| File | Topic | Entries | Top idea for us |
|---|---|---|---|
| `A_slo_scheduling.md` | SLO-aware prefill/decode scheduling on one GPU | 16 (15 from 2025+) | mean-TPOT credit controller for chunk size (→ S6) |
| `B_hybrid_models.md` | serving hybrid linear-attention/SSM + attention models | 16 | host-RAM tier for document prefixes (→ T1) |
| `C_kv_tiering_reuse.md` | KV tiering, offload, prefix reuse | 14 (13 from 2025+) | native CPU offload works with hybrid align mode (→ T1) |
| `D_prefill_kernels_kv_precision.md` | SM80 prefill kernels; KV precision vs long-context accuracy | 11 | stay at 8-bit KV; FP8 on SM80 is a software-converted BF16 path |

## What the surveys changed in the design
1. **The metric is a per-request mean TPOT** (bench.py), looser than the per-token deadlines most papers optimise
   (SLOWeave, SLOs-Serve, QoServe). Only TaiChi and semi-PD use a mean. Exploiting it exactly (credit banking at
   every stopping point) became S6. Closest prior work and our differences: `../../design/hermes_v2_design.md` §4.
2. **Avoid features that turn overload into HTTP errors** (`max_num_queued_tokens/reqs` → 503 = error = invalid).
3. **GDN is not the prefill bottleneck on A100** (estimated 4–8 % of a 150K prefill; GEMMs ~45–50 %, attention
   ~40–45 %). Kernel work on GDN is low value; the faster GDN kernels (FlashQLA, CuteDSL) need SM90+.
4. **Restoring a document prefix from host RAM is ~70–300× cheaper than recomputing it** (estimate: 0.1–0.4 s vs
   ~25 s for 150K tokens). vLLM v0.34's `OffloadingConnector` supports HMA + Mamba/GDN state in align mode (source-read;
   in-tree test only on a pure Mamba model) → T1, dev-gated. Do not use the LMCache backend (disables HMA).
5. **KV precision**: FP8/INT8 keep ~94 % on 256K multi-needle (vLLM study); 4-bit keys collapse on Qwen (KVTuner).
   Per-sample worst cases are much worse than averages (MLSys'25) → keep 8-bit, never 4-bit; the per-request 60 % floor
   is the risk to watch. SageAttention (quantized attention compute) is out: head_dim 256 unsupported, accuracy risk.
6. **FP8 KV does not speed up prefill on SM80** (in-kernel software conversion, BF16 tensor cores); it buys capacity
   (262K context, two concurrent documents under 24 GiB). Estimated 0–25 % slower attention than BF16+FA2 —
   an A100 A/B is the first open item, but BF16 KV cannot fit 262K + a second document under the cap.

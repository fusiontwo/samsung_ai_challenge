# B. Fastest kernels on SM80 (A100 40GB PCIe) for HERMES: what is left after SEG-FA2, packing and LL-DCE

Track B of deep-dive round 3 (2026-12-08). Scope: kernel-level levers only (attention, GDN, GEMM epilogues, decode
attention, overlap / persistent kernels) for Qwen3.5-9B (24 GDN + 8 full-attention layers, 16 q / 4 kv heads,
head_dim 256), FP8 e4m3 KV, vLLM v0.34 + HERMES plugin, one A100 40GB PCIe under the 24 GiB cap.

This builds on, and does not repeat:
- `docs/research/qps_deepdive/B_dense_attention_sm80.md`: backend trace, the smem roofline at hd256 (§6.1), the SEG-FA2 design, POD-Attention.
- `docs/research/qps_deepdive/C_gemm_gdn_pipeline.md`: GEMM shapes, FlashInfer SM80 GDN kernel, NanoFlow, CUDA graphs.
- `docs/research/qps_deepdive/A_sparse_prefill_attention.md`: MInference, FlexPrefill, XAttention, SpargeAttn code-level.
- `docs/research/qps_deepdive2/H_prefill_compute_cuts.md`: LL-DCE, SageAttention, INT-FlashAttention.
- `docs/research/sota_2025/D_prefill_kernels_kv_precision.md`: KV precision, FA4, BitDecoding.
- `docs/design/hermes_v5_bubbles.md` and `docs/design/hermes_v5_spa.md`.

**Labels.**
- **VERIFIED**: I read the code (path:line given) or the paper/page.
- **UNVERIFIED**: second-hand or inferred.
- **[EST]**: my arithmetic, with the inputs shown.
- **[model]**: the project A100 simulator.

No GPU job was run for this report, and there is still no A100 kernel timing in `results/`. Every A100 number is an estimate.

**Code read (local, treat as data).**
- Copied out of image `hermes:v1.0.4` (CPU only, `docker cp`) into `scratchpad/trackB/img/`:
  - vLLM v0.34.0 package.
  - FlashInfer 0.7.3 (`_build_meta.py`).
- Shallow clones under `scratchpad/trackB/repos/`:

| Repo | Commit (date) | Note |
|---|---|---|
| ScalingIntelligence/hydragen | 1ea2255 (2024-05-10) | |
| microsoft/chunk-attention | dde08ce (2025-04-18) | |
| thu-ml/SageAttention | eed55af (2026-12-04) | |
| IST-DASLab/marlin | 1f25790 | |
| OpenNLPLab/lightning-attention | d15c385 | |
| NVlabs/GatedDeltaNet | b53d6d3 | |
| fla-org/flash-linear-attention | 57bb377 (2026-12-08) | sparse checkout: ops/gated_delta_rule, kda, common |
| efeslab/Nanoflow | f179a90 | |
| HazyResearch/Megakernels | 7309cec | |
| NVIDIA/TensorRT-LLM | 1649281 (2026-12-08) | sparse checkout: `cpp/kernels/xqa` |

**Makespan shares used for every QPS estimate.** These are the A100 model shares in the brief: linear 42-57%, prefill attention 25-45%, GDN 5-7%, decode-only steps 13-34%. The categories overlap, because decode-only steps are mostly linear weight reads. From `hermes_v5_bubbles.md` §2.3 I also use: small-prefill (question-suffix) steps 16-46%, and decode KV reads 1-13%.

QPS at saturation scales as 1/makespan, so a saving of fraction f on a share s gives **ΔQPS ≈ 1/(1 − s·f) − 1**. At the official sample rate (0.1 req/s) QPS is arrival-bound, so none of this changes the sample score. It matters for the private, presumably heavier, scenarios.

---

## 0. One page

**What the new SM80 FP8 fact changes.** Triton has no e4m3 on SM80, and A100 has no FP8 convert instruction, so every FP8 KV read is converted in software. I traced every FP8 reader in our stack. The cost lands in very different places:

| FP8 reader on SM80 | How it converts | Bound by | Share of the step [EST] | Lever |
|---|---|---|---|---|
| SEG-FA2 gather (`seg_fa2.py:_gather_dequant_kernel` + `fp8util.e4m3_to_f32`) | about 15-17 int/fp ops per element in Triton (int32 unpack, 3 field extracts, normal + subnormal paths, select, scale, cvt) | HBM bytes (3 B/elem: 1 B read + 2 B write) | full 7616-row chunks: **≤1-2%** of attention. 256-row suffix on a 150K context: **≈19%** of that piece's attention (0.7 ms of gather vs 3.7 ms of FA2 per layer) | amortize across siblings (action 1); bit-trick decode (action 3) |
| FlashInfer FP8 decode (`BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True)`, fa2 on SM80) | in registers after `ldmatrix`: `frag_layout_swizzle_16b_to_8b` (2 `shfl` + 2 `prmt` per register) + `fast_dequant_f8f16x4` (≈2.5 instr/elem) ≈ **3.5-4 instr/elem** | HBM and ALU together: about 60% of A100 issue capacity at full HBM rate [EST] | decode KV reads 1-13% of the makespan | cascade (action 1) amortizes the bytes **and** the conversion across siblings |
| FlashInfer FP8 paged prefill (fallback when SEG-FA2 is off) | FP8 tile → BF16 smem staging (`use_kv_repack`, `prefill.cuh:168-172`) | smem | penalty 1.15-1.6× (round 1) | keep SEG-FA2 healthy; the v1.0.3/v1.0.4 failure was exactly this fallback |
| SPA selector / block-LSE (`spa.py`) | `fp8util` decode | HBM | small | none |

**Bottom line.**
1. On full chunks, FP8 dequant is not the bottleneck: SEG-FA2 already moved it out of the MMA loop.
2. It does matter in two places:
   - short suffix prefills over long cached books, where gather bytes per FLOP are high;
   - decode attention, where the conversion is in the inner loop and A100 has little ALU per byte (6.3 INT32 lane-ops/B vs about 29 on the RTX 5080). That is a reason the dev box under-predicts A100 decode-attention cost.
3. Both are fixed by the same exact idea: **attend the shared book prefix once for all siblings in the step** (Hydragen / cascade).

**Top 5 kernel actions for the A100 (detail in §4).**

| # | Action | Exact? | Rules | ΔQPS at saturation [EST] | Cost | Risk |
|---|---|---|---|---|---|---|
| 1 | **Sibling shared-prefix attention.** (a) Prefill: SEG-FA2 gathers the shared prefix once per step and runs one FA2 call over the stacked suffix rows of all siblings (Hydragen). (b) Decode: 2-level cascade for siblings decoding together (FlashInfer `MultiLevelCascadeAttentionWrapper` reads FP8 directly) | exact (LSE merge) | ALLOWED | **+4 to +7%** central (range +2 to +14%) on burst/saturated mixes; 0 at the sample rate | (a) 2-3 d, (b) 4-6 d | medium (b: CUDA-graph interplay) |
| 2 | **FlashInfer SM80 fused GDN prefill** (`chunk_gated_delta_rule_sm80`, CuTe DSL, tuned on CC 8.0, with checkpoints and a CP variant) instead of vLLM's 6-kernel FLA Triton chain | same algorithm, fp32 state | ALLOWED | **+2 to +4%** | 1-2 d | low-medium |
| 3 | **Attention autotune on the evaluator's A100, extended:** add cuDNN SDPA fprop (Ampere bf16 d ≤ 256), 32K segments, FlashInfer-ragged-BF16 on the scratch, plus a bit-trick e4m3 gather. The existing SEG-vs-FI trial picks the winner per shape | exact | ALLOWED | **0 to +8%**, central +2% | 2 d + 1 pod hour | low |
| 4 | **hd256 SM80 attention kernel with 2-D warp tiling** (QKᵀ split over keys, PV split over head_dim): lowers smem bytes per tile 640 → 480 KiB, so the smem ceiling rises from 80% to tensor-bound | exact | ALLOWED | **+3 to +9%** if it lands (P≈0.4) | 2-3 weeks (TileLang or CuTe) | high |
| 5 | **Linear-layer dead and fused work:** LL-DCE-full (layer-31 q/o/MLP rows) + CUTLASS SM80 dual-GEMM SwiGLU (example 45) for `gate_up` | exact | ALLOWED | **+2 to +2.5%** | 4-7 d | low-medium |

Not recommended (§3): SageAttention INT8-QK (hd ≤ 128, Q quantization UNCLEAR), FlashDecoding++ (no code), LeanAttention, POD, NanoFlow-style overlap, megakernels (no SM80, no PDL on SM80), a Marlin-style KV layout, XQA, ChunkAttention, Lightning, KDA, FlashQLA (SM90+).

**Gray zone, only if SPA is ever released:** Δ-Attention correction for SPA's sparse rows (§2.18). It adds dense anchor rows every 64 queries (+1.6% FLOPs) and targets SPA's rare catastrophic drift (EXP-047, ratio 0.26).

---

## 1. Table of works

| # | Work | Venue / year | Paper | Code (read) | Mechanism | SM80 applicability for us | Est. gain for us | Risk |
|---|---|---|---|---|---|---|---|---|
| 1 | FlashAttention-2 (vLLM fork) | ICLR 2024 | arXiv 2307.08691 | vllm-project/flash-attention; `vllm_flash_attn` in v0.34 | Tiled online softmax, warps split along M; hd256 non-paged = 128×64, 8 warps | **in use** (SEG-FA2). Varlen only in vLLM's build; `num_splits>1` → NotImplementedError for FA2 | baseline; segment/seg-size tuning ≈ +0.3-0.5% | – |
| 2 | FlashInfer prefill/decode, FP8 KV on SM80 | MLSys 2025 | arXiv 2501.01005 | FlashInfer 0.7.3 (`prefill.cuh`, `vec_dtypes.cuh`, `frag_layout_swizzle.cuh`) | FA2 template; FP8: smem repack (CTA_TILE_Q > 16) or in-register swizzle + software dequant (CTA_TILE_Q = 16, i.e. decode) | in use for decode and as fallback. Software dequant ≈ 3.5-4 instr/elem in decode | indirect (action 1) | – |
| 3 | Cascade inference / `MultiLevelCascadeAttentionWrapper` | FlashInfer blog 2024-02 | flashinfer.ai/2024/02/02/cascade-inference.html | `flashinfer/cascade.py:226` | Shared prefix via a multi-query kernel + unique suffix via decode, LSE merge | runs on SM80 (built on the fa2 prefill wrapper, FP8 kv_data_type accepted). **vLLM v0.34 removed cascade use** (`common_prefix_len` unused) | decode part of action 1: +0.6 to +11% | medium |
| 4 | Hydragen | arXiv 2402.05099 (2024) | arXiv | hydragen @ 1ea2255 (`hydragen/attention.py:177`) | Prefix/suffix decomposition + inter-sequence batching of queries over the shared prefix (one FA call), LSE combine | **same structure as SEG-FA2.** Sibling batching drops in | prefill part of action 1: +1.8 to +5% | low |
| 5 | RelayAttention | ACL 2024 | arXiv 2402.14808 | rayleizhu/vllm-ra (not cloned) | System-prompt KV read once per batch (relay fusion of two partial attentions) | idea only (vLLM 0.2 fork) | subsumed by 3/4 | – |
| 6 | ChunkAttention | ACL 2024 | arXiv 2402.15220 | chunk-attention @ dde08ce (`kernel_cuda.cu:720,886`) | Prefix-tree KV chunks; chunk-first kernel batches all sequences sharing a chunk | MHA only, fp16 KV, decode only, own KV layout → not portable | subsumed | – |
| 7 | POD-Attention | ASPLOS 2025 | arXiv 2410.18038 | in FlashInfer 0.7.3 (`pod.cuh`, `batch_pod.cuh`) | One kernel, CTAs bind to prefill or decode at runtime per SM | SM80 yes; gain needs P:D ≈ 12-18, ours is thousands | ≤ +1-3% | high |
| 8 | FlashDecoding (split-KV) | blog 2023 / FA2 | crfm.stanford.edu/2023/10/12/flashdecoding.html | FA2 `flash_fwd_splitkv_kernel`; FlashInfer `plan()` | Split keys across CTAs, LSE reduce | already used: FlashInfer decode split-KV is on (`flashinfer.py:890-896`); **SEG-FA2 KV packing is the prefill analogue** | done | – |
| 9 | FlashDecoding++ | MLSys 2024 | arXiv 2311.01282 | **no public code found** | Unified-max async softmax (recompute on overflow), flat-GEMM double buffering, heuristic dataflow | decode-side; A100 profiled in the paper; unified max needs a fallback | ≤ +1% | medium |
| 10 | LeanAttention | MLSys 2025 | arXiv 2405.10480 | no official repo found | Stream-K decomposition of decode attention (softmax rescale as associative reduction) | SM80 yes (A100 numbers in the paper) | decode attention is ≤13%; FlashInfer split-KV covers most of it: ≤ +1% | medium |
| 11 | SageAttention 1/2/2++/3 | ICLR/ICML/NeurIPS 2025 | arXiv 2411.10958 et al. | SageAttention @ eed55af (`core.py:150,276-277`) | INT8 QKᵀ (+FP8/FP16 PV); SM80 → `qk_int8_pv_fp16_cuda` | **hd > 128 raises**; quantizes Q (UNCLEAR rules). FP16-accumulate tricks give no gain on A100 (same tensor rate) | none (blocked) | high |
| 12 | TensorRT-LLM XQA | TRT-LLM (2023-26) | docs gpt-attention | trtllm @ 1649281 `cpp/kernels/xqa/mha.cu:92-99`, `utils.cuh:810-837` | GQA-group-packed decode, mma.sync on SM80, KV tile 64 | hardware cvt only ≥ SM89; **SM80 = per-element `static_cast` (generic software path)**. Not in vLLM on SM80 | none (reference only) | – |
| 13 | Marlin (fused dequant) | PPoPP 2025 | arXiv 2408.11743 | marlin @ 1f25790 (`marlin_cuda_kernel.cu:119-137`) | `lop3` + magic-number int4→fp16, offline layout pre-shuffle so loads land in MMA fragment order | applied to KV: an "MMA-native" FP8 page layout would remove the 2 shfl + 2 prmt per register in decode. Breaks every other reader | ≤ +0.5-1% | high |
| 14 | Gated DeltaNet + FLA chunked kernels | ICLR 2025 / FLA | arXiv 2412.06464 | GatedDeltaNet @ b53d6d3; FLA @ 57bb377; vLLM vendored `third_party/flash_linear_attention/ops/chunk.py` | WY/UT chunked delta rule: cumsum → KKᵀ → solve_tril → w,u → state recurrence h → output | in use on SM80 (Triton). State recurrence grid `(V/BV, N·H)` = 64-128 CTAs for one sequence (`chunk_delta_h.py:320`) | see 15 | – |
| 15 | FlashInfer SM80 fused GDN prefill (CuTe DSL) | FlashInfer 0.7.x (2026) | – | `gdn_kernels/delta_rule_dsl/delta_rule_sm80.py:112`, `delta_rule_cp_sm80.py:1943,3690`, `varlen_helper.py:213-250` | Fully fused chunk kernel (fp32 state, in-kernel checkpoints, `prefix_lens`); CP variant precomputes per-subsequence transforms | **built and tuned for CC 8.0** ("Measured on compute capability 8.0 only"); vLLM gates it off below SM90 (`qwen_gdn_linear_attn.py:321-349`) | **+2 to +4%** (action 2) | low-medium |
| 16 | FLA upstream: fused intra-chunk + intra-card CP | FLA 2026 | – | `gated_delta_rule/chunk_fwd_intra.py:443`, `common/intracard_cp.py`, `common/backends/intracard.py` (`FLA_INTRACARD_CP`, default off, ≤32 splits "to control precision loss") | Fewer launches; sequence parallelism for long single sequences | Triton, so SM80 OK; needs vendoring a newer FLA into the image | fallback for action 2 (+1-2%) | medium |
| 17 | Lightning Attention-2 | arXiv 2401.04658 (2024) | arXiv | lightning-attention @ d15c385 | Intra-block left product + inter-block right product (decay-only linear attention) | different recurrence (no delta rule) → not usable | 0 | – |
| 18 | Kimi Linear (KDA) / FlashQLA | arXiv 2510.26692 (2025) / Qwen 2026 | arXiv | FLA `ops/kda`; FLA `gated_delta_rule/backends/flash_qla.py` | KDA: channel-wise gate delta rule; FlashQLA: fused TileLang GDN + intra-card CP | KDA: other model. **FlashQLA: SM90/SM100/SM120 only** | 0 | – |
| 19 | MInference / FlexPrefill / XAttention / SpargeAttn | NeurIPS'24 / ICLR'25 / ICML'25 / ICML'25 | see round 1 A | round 1 A (commits there) | Block-score estimate → block-sparse prefill | all hd ≤ 128 or broken for chunk-vs-prefix causal (round 1 A); HERMES SPA re-implements the idea on SEG-FA2 | GRAY (SPA) | high |
| 20 | Δ-Attention | NeurIPS 2025 | arXiv 2505.11254 | no public repo found ("experimental code included") | Sparse output + (dense − sparse) of anchor row ⌊i/γ⌋γ, γ = 64 (≈1.5% of dense FLOPs) | kernel-agnostic: one row-subset SEG-FA2 call + a broadcast add | accuracy fix for SPA (GRAY) | medium |
| 21 | NanoFlow | OSDI 2025 | arXiv 2408.12757 | Nanoflow @ f179a90 | Nano-batches; co-schedules compute-, memory- and network-bound ops on partitioned SMs | evaluated on A100 80GB SXM. For us, FA2 hd256 uses 128 KiB smem/SM, so nothing co-resides with it | ≤ +1-3% | high |
| 22 | Megakernels ("No Bubbles") / persistent decode | Hazy blog 2025 | – | Megakernels @ 7309cec (README: `GPU={H100,B200}`) | One persistent kernel per decode step, instruction interpreter, overlapped weight loads | **H100/B200 only**; SM80 also lacks PDL | ≤ +2-4% on decode-only steps if rebuilt; not practical | high |
| 23 | cuDNN SDPA fprop | cuDNN frontend 1.19-1.27 docs | docs.nvidia.com/deeplearning/cudnn/…/Attention.html | (closed source; torch 2.14 backend) | Fused flash attention; Ampere prefill bf16 **d ≤ 256** (decode d ≤ 128) | an extra autotune candidate for SEG-FA2 segment calls; LSE via stats | 0 to +8% (action 3) | low |
| 24 | CUTLASS SM80 dual GEMM (example 45) | CUTLASS 2.x | – | NVIDIA/cutlass `examples/45_dual_gemm` (not cloned; UNVERIFIED path) | D2 = act(A·B0) ⊙ (A·B1) in one SM80 kernel | removes the 24576-wide `gate_up` round trip | +1.1-1.4% (action 5) | medium |

That is 24 rows. 20 of them are distinct systems or papers with code that I read or that is present in the image, and four have no public code (5, 9, 10, 20).

---

## 2. Per-work notes (only what is new relative to rounds 1-2)

### 2.1 FlashAttention-2 inside SEG-FA2 (VERIFIED: vLLM v0.34 `vllm_flash_attn/flash_attn_interface.py`)
- **Mechanism:** already covered in round 1 B §2 and §6.1. On A100 the hd256 non-paged kernel is 128×64 with 8 warps and 1 CTA/SM. It is smem-bound, with a roofline ceiling of about 80%.
- **New details.**
  1. vLLM's FA2 build exposes **only `flash_attn_varlen_func`** (`:176`). `num_splits>1` raises for FA2 (`:371-372`).
     - Varlen launches always run with `Is_even_MN = false`, i.e. predicated loads in every tile.
     - Hydragen's code makes the same observation: "the varlen kernel seems to perform poorly at low batch sizes, so … we use the non-varlen kernel" (`hydragen/attention.py`, comment above the `flash_attention` call).
     - Our segment calls are dense `[1, n, H, D]`, so they could use a non-varlen entry if one were built. The size of this effect on SM80 is unmeasured; I would guess ≤ 3% [EST].
  2. **Merge cost scales with the number of segments.** Each merge moves 10 B per (row, head, d): fp32 acc read + write and bf16 segment read. At C = 7616 that is 312 MB ≈ 0.24 ms, against ≈ 11.9 ms of FA2 per 16K segment [EST: 4·7616·16384·16·256 / 172 TF/s]. So merges cost ≈ 2%. 32K segments halve that (+0.3-0.5% QPS) but double the BF16 scratch (+64 MiB ≈ 4K FP8 tokens).
- **SM80:** in production.
- **Compliance:** ALLOWED (row 13a).
- **Implementation:** `HERMES_SEG_FA2_SEG` is already an env knob. Add it to the startup trial (action 3).
- **Risk:** none.

### 2.2 FlashInfer on SM80: how FP8 is really decoded (VERIFIED, FlashInfer 0.7.3)
- **Two FP8 code paths.**
  - **Prefill tiles** (`CTA_TILE_Q > 16`): repack into BF16 smem staging (`use_kv_repack`, `prefill.cuh:168-172`).
  - **Decode with tensor cores** (vLLM sets `use_tensor_cores=True`, `flashinfer.py:1512-1525`; `_use_fa2_native_decode()` is true below SM90, `:120-122`): CTA_TILE_Q = 16, so **no repack**. Per K/V fragment the decode path runs:
    1. `ldmatrix_m8n8x4_{left,right}_half` on the FP8 tile;
    2. `frag_layout_swizzle_16b_to_8b` (`frag_layout_swizzle.cuh`: 2 × `__shfl_xor_sync` + 2 × `__byte_perm` per 32-bit register);
    3. `vec_cast<bf16, e4m3>::cast<8>` → `fast_dequant_f8f16x4` (`vec_dtypes.cuh:219-259`: 1 `prmt` + 2×(and, shift, lop3) + 2 `hmul2.bf16` per 4 values). The hardware path is gated on `__CUDA_ARCH__ >= 900` (`vec_dtypes.cuh:33`).
- **SM80 consequence [EST].**
  - Cost is ≈ 3.5-4 issued instructions per FP8 element, each converted once per CTA (NUM_WARPS_Q = 1).
  - At the full 1.55 TB/s that is 1.55e12 elem/s × 3.75 ≈ 5.8e12 lane-ops/s.
  - A100 can issue 108 SM × 128 lanes × 1.41 GHz ≈ 19.5e12 lane-ops/s, of which 9.7e12 are INT32-pipe.
  - So decode attention with FP8 is **co-limited by ALU on A100** (≈60% of the INT pipe goes to conversion alone). The 5080, with ≈4.6× more ALU per byte and native cvt, hides this.
  - Expect A100 FP8 decode attention below the BF16 path's bandwidth efficiency. This is UNVERIFIED and is the first thing to measure (§5).
- **Fix:** read each KV element for more query rows → cascade (action 1).
- **Compliance:** ALLOWED.
- **Risk:** none (measurement).

### 2.3 Cascade inference (FlashInfer `cascade.py`) (VERIFIED code; blog numbers VERIFIED)
- **Mechanism:** split attention into the shared-prefix level (multi-query kernel: all siblings' query rows against one copy of the prefix KV) and the per-request suffix level, then merge `(v, lse)`.
- **Blog numbers:** up to 31× vs vLLM PagedAttention and 26× vs non-cascade FlashInfer, on H100, decode, 32K shared prefix, batch ≥ 128. A100 PCIe 80GB is evaluated but only shown as a chart.
- **Code:** `MultiLevelCascadeAttentionWrapper` (`cascade.py:226`) holds one `BatchPrefillWithPagedKVCacheWrapper` per level (`:344,368`). `plan(..., kv_data_type=...)` (`:401-516`), so FP8 pages work on SM80 through the same fa2 template.
- **vLLM v0.34 state:** the FlashInfer metadata builder takes `common_prefix_len` (`flashinfer.py:1582`) but **never uses it**. Cascade is gone from the v0.34 path (VERIFIED by grep).
- **Fit for us.**
  - Prefix caching gives siblings **identical physical block ids** for the book, so grouping is a block-table prefix comparison.
  - The 5 short siblings (next-sentence, fill-in) decode at full context. The summary is K3-compressed, so it has its own block list and stays out of the group.
- **Gain [EST].**
  - k siblings at a 150K context read k × 150K × 16 KiB = k × 2.46 GB of KV per decode step.
  - k = 5: ≈ 9.5 ms at 1.3 TB/s, next to 12.2 ms of weights. Cascade brings that to ≈ 1.9 ms, so the step goes from ≈ 22 to ≈ 14 ms.
  - Across a run, decode KV is 1-13% of makespan and a fraction (1 − 1/k) ≈ 0.6-0.8 of it is removable: **+0.6 to +11%**, central +3% on burst mixes.
  - On SM80 the conversion ALU is amortized as well (§2.2).
- **Compliance:** ALLOWED (exact).
- **Sketch:** see action 1b.
- **Risk:** medium.
  - Decode-only steps run in FULL CUDA graphs. Cascade metadata varies by group, so run grouped decode in PIECEWISE mode: attention is outside the graph pieces anyway, and fall back to the graphed path when no group has k ≥ 3.
  - Each extra FlashInfer wrapper needs workspace (≥ 394 MiB unless shared, `flashinfer.py:1282-1305`), so share one buffer.

### 2.4 Hydragen (VERIFIED code; abstract VERIFIED: "up to 32x" CodeLlama-13b end-to-end)
- **Mechanism:**
  - `hydragen_attention` (`attention.py:177`) rearranges q as `(num_shared_seq seq_per_shared nq)` so all sequences sharing a prefix become **one long query block** (`batched_q`).
  - It calls flash-attention once over the shared K/V, computes per-sequence suffix attention, and merges with `combine_lse` (Triton, `:47-150`).
- **Fit:** this is SEG-FA2's structure exactly (gather prefix → FA2 non-causal → LSE merge). What we lack is the **inter-request batching**. Today `SegFA2.run_one` is called per request (`seg_fa2.py:157`).
- **Gain [EST]** for a suffix step with k siblings of about 256 rows at 150K:
  - Per layer and request: FA2 3.7 ms, gather 0.7 ms (0.9 GB at 1.3 TB/s).
  - Batched: one gather, plus k·256 rows in one call (k = 5 → 1280 rows → 320 CTAs ≈ 2.96 waves, 99% wave efficiency, better than packing's ×1.14-1.25).
  - Step time ≈ −11% for k = 5 (12 ms weights + 7 layers × (5 × 3.7 + 5 × 0.7) → 12 + 7 × (18.5 + 0.7)).
  - Small-prefill steps are 16-46% of makespan, so **+1.8 to +5.3%**. That is when S3 releases followers together, which it does after the leader's prefix lands.
- **Compliance:** ALLOWED (exact; same keys, only summation order differs).
- **Risk:** low.

### 2.5 RelayAttention (ACL 2024; abstract VERIFIED: up to 2.2× sustainable rate, 2.0× throughput, Llama2-7B; A40 microbenchmark)
- **Mechanism:** the same decomposition for a single system prompt shared by the whole batch.
- **Code:** a vLLM-0.2 fork (`rayleizhu/vllm-ra`, not read).
- **Note:** "the larger the batch, the more efficient", i.e. no gain for batch 1. This supports gating cascade on k ≥ 3.
- **For us:** subsumed by 2.3/2.4.

### 2.6 ChunkAttention (VERIFIED code)
- **Mechanism:**
  - `attn_chunk_first_kernel<scalar_t, n_seqs, chunk_size, d_head>` (`kernel_cuda.cu:720`) batches the `n_seqs` queries that share a prefix-tree chunk against that chunk's K/V.
  - `attn_seq_first_kernel` (`:886`) handles the private tail.
- **Why it does not port:** MHA layout (`[n_heads, chunk_size, d_head]` per chunk), fp16/bf16 only, decode only, and its own KV storage.
- **What it adds:** the scheduling idea (chunk-first for shared, sequence-first for unique) is the same as 2.3.

### 2.7 POD-Attention (round 1 B §5)
- **Update for v5 shares:** decode-only steps (13-34%) are **weight-read-bound steps with no prefill**, which POD cannot help.
- In mixed steps, decode attention is ≈ 1.5% of an 8K-chunk step (6 decodes × 0.3 ms × 8 layers vs ≈ 1 s).
- **Verdict:** stays ≤ +1-3% and is not worth 4-7 days.

### 2.8 FlashDecoding / split-KV (VERIFIED in vLLM and FlashInfer)
- **Decode:** split-KV is enabled (`flashinfer.py:890-896`: `disable_split_kv=False` unless batch-invariant mode). FlashInfer's `plan()` sizes splits.
- **Prefill:** SEG-FA2 KV packing (`seg_fa2.py:_pack_factor`) is the prefill analogue.
- **Remaining step:** none beyond action 1.

### 2.9 FlashDecoding++ (MLSys 2024; VERIFIED abstract/HTML)
- **Mechanism:** a unified max value removes the synchronized rescale. The paper says that rescale accounts for 18.8% of Llama2-7B attention on A100 at 1K input. Also flat-GEMM double buffering (up to 52% on flat GEMMs), and 1.37× average over FlashDecoding.
- **Code:** none found.
- **For us:**
  - Decode attention is ≤ 13% and memory-bound.
  - The flat-GEMM part targets small-M GEMMs, i.e. our decode-only steps. cuBLAS at M ≤ 64 on A100 is already split-K/GEMV-like.
  - The gain is ≤ 1% for weeks of work.
- **Compliance:** exact only with its overflow recompute.

### 2.10 LeanAttention (MLSys 2025; VERIFIED abstract)
- **Mechanism:** stream-K decode attention. Reported 2.6× over FA2 on average and up to 8.33× at 512K (arXiv v1), or 1.73× over FlashDecoding (MLSys version, A100).
- **Code:** no official repo found.
- **For us:** the gain comes from load-balancing heterogeneous lengths across SMs. FlashInfer's planned split-KV already balances, and our decode attention share is small. **Not pursued.**

### 2.11 SageAttention (VERIFIED, eed55af)
- **SM80 dispatch:** `core.py:150`.
- **Unchanged blockers:**
  - `head_dim_og > 128` raises `ValueError` (`core.py:276-277`).
  - Q quantization is UNCLEAR under the rules (round 2 H).
- **New point for SM80:** Sage2++ and similar "FP16 accumulate = 2× MMA" tricks are consumer-GPU effects. On A100, FP16 with fp32 or fp16 accumulate both run at 312 TF/s (UNVERIFIED for Sage's exact kernels; architecture fact), so that part buys nothing.
- **Verdict:** no.

### 2.12 TensorRT-LLM XQA (VERIFIED code)
- **SM80 tiles:** `preferedKHeadPartBytes = 128`, `cacheVTileSeqLen = 64` for `__CUDA_ARCH__ == 800` (`mha.cu:95-97`).
- **FP8 conversion:** `convertKCacheWordToF16` uses `cvt.rn.f16x2.e4m3x2` only for `__CUDA_ARCH__ >= 890`. Otherwise it falls back to per-element `InputElem(src[i])` (`utils.cuh:810-837`). On SM80 that is cuda_fp8's generic software conversion, no better than FlashInfer's bit trick.
- **Takeaway:** nobody ships a "free" FP8 decode for SM80. NVIDIA's own decode kernel pays the same software cost.
- **vLLM v0.34:** uses XQA only on SM90/SM120 (`flashinfer.py:1226-1228`).
- **Verdict:** reference only.

### 2.13 Marlin applied to KV (VERIFIED code)
- **Marlin's trick:** offline-shuffled weight layout + `lop3` with magic `0x64006400` (`marlin_cuda_kernel.cu:119-137`), so each thread's 128-bit load lands in MMA fragment order with no shuffles.
- **KV analogue:** write FP8 K/V into pages in fragment order (custom `reshape_and_cache`). The decode kernel then skips `frag_layout_swizzle` (≈1 of 3.5-4 instr/elem).
- **Cost:** every reader must change (FlashInfer decode, SEG gather, SPA, K3 scoring, KVX host copies).
- **Gain:** ≤ 25% of decode-attention ALU → ≤ +0.5-1% QPS.
- **Weights:** not applicable (BF16 weights; no quantization allowed).
- **Verdict:** not worth it.

### 2.14 GDN in vLLM v0.34 on SM80: the FLA chain (VERIFIED)
- **Backend gate:** `_resolve_gdn_prefill_backend` enables FlashInfer only on SM90, SM100/110 (+CUDA 13) and SM120. SM80 always gets **Triton/FLA** (`qwen_gdn_linear_attn.py:316-349`).
- **Chain:** `chunk.py`: `chunk_local_cumsum` → `chunk_scaled_dot_kkt_fwd` → `solve_tril` → `recompute_w_u_fwd` → `chunk_gated_delta_rule_fwd_h` → `chunk_fwd_o`, plus the fused post-conv prep and the gated norm.
- **State-recurrence grid:** `(cdiv(V, BV), N·H)` (`chunk_delta_h.py:320-321`), autotuned BV ∈ {32, 64}.
  - Qwen3.5-9B has 32 V-heads × 128, so one long sequence gets **64 or 128 CTAs on 108 SMs**. Each CTA walks 7616/64 = 119 chunks serially, so the kernel is latency-bound.
  - [EST] h recurrence ≈ 25% of GDN time on single-sequence chunks.
- **Upstream FLA** (57bb377) has since:
  - fused KKᵀ + solve + WY into one kernel (`chunk_fwd_intra.py:443`);
  - added **intra-card CP** (`common/intracard_cp.py`; backend `FLA_INTRACARD_CP`, default off, ≤ 32 splits "to control precision loss").

### 2.15 FlashInfer SM80 fused GDN prefill (VERIFIED code in the image)
- **Kernel:** `_FullyFusedDeltaRuleSm80` (`delta_rule_sm80.py:112`) with `chunk_gated_delta_rule_sm80` (`gdn_prefill.py:2197-2226`).
- **Contract:** D = 128 only (ours), fp16/bf16 inputs, fp32 state.
- **Features we need are supported:**
  - `checkpoint_every_n_tokens` + `cu_checkpoints` + `output_checkpoints` + `prefix_lens` (absolute checkpoints, which align-mode prefix caching needs);
  - `state_indices` into the vLLM state pool.
- **CP variant** (`delta_rule_cp_sm80.py:1943,3690`): auto-selected only when `max_seq_len ≥ 8192` and parallel work ≤ 16 (`varlen_helper.py:213-230`, "Measured on compute capability 8.0 only").
  - Our chunk is 7616 tokens and parallel work is 32 V-heads, so **auto would not pick CP**. Force `use_cp` only after measuring.
- **The rest of `chunk_gated_delta_rule`:** a "V32" specialization exists for one measured shape only (8192 tokens, 1 seq, 4 q / 16 v heads; `varlen_helper.py:232-250`). Not ours.
- **Gain [EST]:**
  - Round 1 C estimated FLA ≈ 6.5 ms/1K tokens vs fused ≈ 3-4.
  - The fusion removes 5 intermediate HBM round trips (A, w, u, v_new, h) and 5 launches. The launch gaps alone were 14% of GDN at full chunks on the 5080 (bubbles §2.1).
  - −40 to −55% of GDN → **+2.1 to +4.0% QPS**.
- **Compliance:** ALLOWED (same algorithm and fp32 state; summation order differs).
- **Risks:**
  - CuTe-DSL JIT compile at startup (must happen before ready; `nvidia-cutlass-dsl 4.8.0` is in the image, round 1 C).
  - Accuracy gate needed (GDN error compounds over 200K tokens).
  - `gdn_attn` metadata may assume FLA chunk offsets (`FLASHINFER_GDN_CHECKPOINT_ALIGNMENT` is imported at `qwen_gdn_linear_attn.py:100`; the alignment constraint must be checked against our 1088-token blocks).

### 2.16 Lightning Attention-2 and Kimi Linear KDA (VERIFIED repo layout)
- **Lightning Attention-2:** Triton kernels for decay-only linear attention, no delta rule. KDA: a channel-wise-gated delta rule (FLA `ops/kda`).
- **For us:** both use the same intra/inter chunk decomposition as GDN. **Neither kernel computes Qwen3.5's GDN.**
- **The only portable item:** KDA's TileLang backend shows FLA moving hot paths to TileLang. That helps only once someone writes an SM80 TileLang GDN.
- **FlashQLA** (Qwen's fused TileLang GDN) is SM90+ (`flash_qla.py` docstring).
- **Verdict:** no action.

### 2.17 Sparse prefill kernels on SM80 (summary of round 1 A + v5)
- **External kernels:**
  - MInference CUDA: hd128 only.
  - FlexPrefill: q_len == k_len, hd ≤ 128.
  - XAttention / Block-Sparse-Attention: hd256 silently launches nothing.
  - SpargeAttn: hd {64, 128}, top-left causal, INT8 QK.
- None runs on our shapes. HERMES SPA (`spa.py`) re-implements selection + exact executor on SEG-FA2, which is the right SM80 design because the executor is the same FA2 hd256 kernel. Nothing new to port.

### 2.18 Δ-Attention (NeurIPS 2025; VERIFIED paper HTML)
- **Formula:** (ÂV)ᵢ = (A*V)ᵢ + [(ÃV)_{⌊i/γ⌋} − (A*V)_{⌊i/γ⌋γ}], i.e. sparse output plus the anchor row's (dense − sparse) difference.
  - γ = 64, ≈ 1.5% extra of quadratic FLOPs, plus a dense block of final queries (which SPA already has: tail 1024 rows).
  - Measured on RTX 4090 and H100.
- **Reported results:**
  - StreamingLLM + Δ RULER-131K 64.40 vs 27.45, full 73.16.
  - HiP + Δ 73.71.
  - 268 ms vs 462 ms prefill at 128K on a 4090 (HiP + Δ vs FA).
- **Fit for SPA:**
  - Anchors = every 64th sparse row; SPA already samples 64 strided rows per chunk for selection, but only QK.
  - Dense output for anchor rows = one SEG-FA2 row-subset call (the LL-DCE code path already handles row subsets bit-identically).
  - Then a broadcast add.
  - Cost ≈ 1.6% of dense attention for the chunk.
- **Why it matters:** SPA's failure mode is rare, catastrophic summary drift (EXP-047, ratio 0.26). Δ corrects the systematic shift of sparse rows, which is the mechanism the paper identifies.
- **Compliance:** GRAY (still approximate attention, row 13b).
- **Status:** not ranked. Develop only under the v5 SPA directive, in shadow mode first (`spa: shadow` already logs per-layer L2 error, so Δ's error reduction can be measured with no serving risk).

### 2.19 NanoFlow (OSDI 2025; VERIFIED README: A100 80GB SXM, 1.91×)
- **Mechanism:** intra-device overlap of compute-, memory- and network-bound operations on partitioned SMs.
- **Why it does not fit SM80 hd256:**
  - Overlap needs co-residency. SEG-FA2's hd256 FA2 CTA uses 128 KiB of the A100's 164 KiB smem/SM, and FlashInfer prefill 2 × 84 KiB.
  - GDN Triton kernels cannot co-reside with attention, and attention and GDN run in different layers anyway.
  - The overlappable memory-bound work in a prefill step is GDN 5-7% + elementwise ≈ 5% + gather/merge ≈ 2%.
- **Gain:** realistically ≤ +1-3% for a large restructuring. **No.**

### 2.20 Megakernels / persistent decode (VERIFIED README)
- **Hardware:** `export GPU=H100 # options are {H100, B200}`.
- **SM80 also lacks** programmatic dependent launch (PDL, SM90+), the cheap path to overlap kernel tails in CUDA graphs.
- **Upper bound:** decode-only steps are ≈ 16 ms in the model (12.2 ms weights + 4 ms overhead). A persistent kernel at ≈ 90% of HBM would save ≈ 1.5-2 ms → ≤ +2-4% at a 13-34% share.
- **Verdict:** weeks of work for a new SM80 interpreter. **No.**

### 2.21 cuDNN SDPA fprop on Ampere (VERIFIED docs table, frontend 1.19-1.27: Ampere/Ada prefill fp16/bf16 d ≤ 256; decode d ≤ 128)
- **Mechanism:** fused flash attention, closed source. Supports GQA natively in the frontend and returns softmax stats (LSE).
- **Fit:** a drop-in candidate for SEG-FA2's per-segment calls. Our segment shapes are dense and static: q `[C, 16, 256]`, k/v `[n, 4, 256]`, bottom-right causal for the chunk part.
- **Unknowns:**
  - A100 hd256 throughput, which could beat or trail FA2's 128×64 tile (UNVERIFIED).
  - Whether torch 2.14's `_scaled_dot_product_cudnn_attention` accepts GQA without expanding K/V (UNVERIFIED; expanding costs 4× scratch, so use cudnn-frontend Python directly if needed).
- **Gain:** 0 to +8% if it is 10-20% faster on attention (25-45% share).
- **Compliance:** ALLOWED.
- **Risk:** low, behind the startup trial.

### 2.22 CUTLASS SM80 dual GEMM for SwiGLU (example 45; not cloned, UNVERIFIED path)
- **Mechanism:** one kernel computes both `A·B_gate` and `A·B_up` on the same A tile and writes `silu(gate) ⊙ up`. No weight permutation is needed, so weights are byte-identical.
- **Gain [EST]:**
  - Saves the 7616 × 24576 bf16 write and read of `gate_up` output plus the separate SiLU·mul (≈ 0.75 GB/layer ≈ 0.58 ms).
  - Net of a ≈ 3% slower CUTLASS GEMM vs cuBLAS: ≈ −0.38 ms/layer ≈ 2.5% of linear time.
  - **+1.1 to +1.4% QPS.**
- **Compliance:** ALLOWED (weights unchanged; same math up to fp32 accumulation order).
- **Risk:** medium. CUTLASS SM80 BF16 efficiency vs cuBLAS on PCIe A100 must be measured; fall back per shape.

---

## 3. Explicit non-recommendations (with the reason in one line)

| Work | Why not |
|---|---|
| SageAttention INT8 QK | hd256 unsupported; quantizes Q (UNCLEAR); the A100 FP16-accumulate path gives no 2× |
| FlashDecoding++ | no code; decode attention ≤ 13% and already split-KV |
| LeanAttention | FlashInfer planned split-KV already balances; small share |
| POD-Attention | our mixed steps have P:D in the thousands; decode-only steps are weight-bound |
| NanoFlow overlap | no smem co-residency next to hd256 FA2 |
| Megakernels | H100/B200 only; no PDL on SM80 |
| Marlin-style KV layout | ≤ 1% for a change to every KV reader |
| XQA | TRT-LLM only; SM80 FP8 conversion is generic software |
| ChunkAttention / RelayAttention | subsumed by Hydragen + FlashInfer cascade |
| Lightning / KDA / FlashQLA | different recurrence or SM90+ only |

---

## 4. Top 5 kernel-level actions for the A100 (ranked by expected QPS × probability / cost)

### Action 1. Sibling shared-prefix attention ("SEG-Hydra" prefill + cascade decode). Exact, ALLOWED

**Why first.**
- It is the only lever that attacks the two places where SM80's software FP8 dequant really costs: suffix gathers and decode KV reads.
- It also fixes the remaining FA2 occupancy loss on short suffixes.
- It needs no new GEMM or attention kernel: it composes FA2, the existing Triton gather/merge, and FlashInfer's cascade wrapper.

**1a. Prefill (2-3 days).** In the SEG-FA2 wrapper (`src/hermes/engine/seg_fa2_patch.py` → `SegFA2.run_one`):
1. Per step and attention layer, group the prefill pieces whose block tables share the same leading block ids. Prefix caching makes them the same physical pages.
   - Group key: `(block_table[:n_shared_blocks])`.
   - n_shared = largest common block prefix, floored to the segment grid.
2. Shared part:
   - gather + dequant the shared prefix once per segment (existing `gather_dequant`);
   - concatenate the groups' query rows (`cu_seqlens_q` with one "sequence" per request, all against the same `cu_seqlens_k` = `[0, n]`, or simply stack rows since all are non-causal over the prefix);
   - one FA2 varlen call → `(out, lse)` per row.
3. Private part per request: the existing path for keys [n_shared, L) (remaining context + causal chunk).
4. Merge with the existing `merge_into` (fp32 acc).
5. Constraints:
   - LL-DCE row subsets keep their own merge order: exclude them from grouping, or keep the group's segment boundaries identical, so the bit-identity test still holds.
   - Packing: apply it to the grouped rows (p chosen on k·C rows).

**1b. Decode (4-6 days).** In the FlashInfer metadata build for decode rows:
1. Find groups of ≥ 3 decoding requests with a common block prefix ≥ 32K tokens. K3-compressed requests are excluded automatically, since their block lists differ.
2. For steps with a group, plan a `MultiLevelCascadeAttentionWrapper` with 2 levels (shared prefix pages, then the per-request remainder) using `kv_data_type=fp8`, and run attention outside the graph pieces (PIECEWISE).
3. Otherwise keep today's FULL-graph decode.
4. Share the float workspace with the existing wrappers.

**Expected [EST].**
- 1a: +1.8 to +5.3% (small-prefill steps 16-46% × ≈11% step saving at k = 5).
- 1b: +0.6 to +11% (decode KV share 1-13% × 0.6-0.8).
- **Central +4 to +7% on burst/saturated scenarios**, 0 at the sample rate.
- Larger on A100 than the dev box suggests, because A100 FP8 decode is ALU-co-bound (§2.2).

**Tests.**
- Grouped vs ungrouped outputs equal to bf16 ulp (exact merge).
- Bit-identity of LL-DCE rows.
- Random block-table groupings.
- A100 microbench: k = 1..6 siblings at 64K/150K.

**Risk.**
- Medium for 1b: a graph-mode switch per step, and the workspace.
- Low for 1a.

### Action 2. FlashInfer SM80 fused GDN prefill. Same algorithm, ALLOWED

**What.** Monkeypatch `vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn._resolve_gdn_prefill_backend` from the plugin to return `"flashinfer"` on CC 8.0 when `head_k_dim == 128`. Behind a flag, with a startup self-check against FLA on a 2-chunk input (rel. L2 ≤ 1e-3).

**Check.**
- Checkpoint alignment (`FLASHINFER_GDN_CHECKPOINT_ALIGNMENT`) is compatible with our 1088-token blocks.
- `state_indices` / `prefix_lens` are passed as vLLM's FlashInfer path does on SM90.

**Measure on the pod.** FLA vs FlashInfer (CP on/off) at 7616 tokens × 24 layers, 1 and 4 sequences.

**Expected:** +2.1 to +4.0% (GDN 5-7% × 40-55%).

**Fallback** if the CuTe-DSL kernel misbehaves: vendor upstream FLA's fused intra kernel + `FLA_INTRACARD_CP` (+1-2%).

**Risk.**
- Low-medium: JIT compile time before ready, and the accuracy gate on 200K books (GDN error accumulates).

### Action 3. Extend the startup attention trial on the evaluator's A100. Exact, ALLOWED

**What.** `seg_fa2_patch.py` already times SEG vs FlashInfer at startup (`AUTOTUNE`, `MIN_GAIN`, `MAX_REL_L2`). Add these candidates per shape class (full chunk at 32K/128K/200K; 256-row suffix at 128K):
- (i) cuDNN SDPA fprop for the segment calls (Ampere bf16 d ≤ 256, LSE via stats);
- (ii) segment 32K vs 16K (merge cost 2% → 1%);
- (iii) FlashInfer ragged BF16 on the dequantized scratch.

Also replace `fp8util.e4m3_to_f32` in the gather with a bit-trick decode, roughly 5 ops instead of about 15: `f32_bits = ((x & 0x80) << 24) | ((x & 0x7F) << 20)`; `value = bitcast(f32_bits) * (scale · 2^120)`.
- This is exact for all finite e4m3, **provided fp32 denormals are not flushed**. e4m3 subnormals map to fp32 subnormals before the multiply.
- `tests/correctness/test_fp8util.py` already checks all 256 patterns, so an FTZ compile would be caught.
- Use it only if A100 gather throughput is below 80% of HBM in the pod measurement.

**Expected:** 0 to +8%, central +2%. Each 10% attention speedup is worth +2.6 to +4.7% at a 25-45% share.

**Risk:** low. The trial picks per shape; error bounds are already enforced.

### Action 4. hd256 SM80 attention kernel with 2-D warp tiling. Exact, ALLOWED, research bet

**Why.** At hd256, every FA2-class kernel gives each warp 16 rows (128 fp32 O-registers). Every warp therefore re-reads the whole K and V tile from smem, which caps FA2 at ≈ 80% of the tensor peak on A100 (round 1 B §6.1).

**Design.** 8 warps per 128×64 tile:
- **4 row groups (32 rows) × 2 key halves for QKᵀ.** Each warp computes S[32×32]. Row max and sum are exchanged between the pair through smem.
- **4 row groups × 2 D halves for PV.** Each warp owns O[32×128] (still 128 registers). It gets the partner's P half via smem (2 KiB per warp).

**Smem per tile:**

| Kernel | cp.async K/V | Q | K | V | P exchange | Total |
|---|---|---|---|---|---|---|
| FA2 today | 64 KiB | 64 KiB | 256 KiB | 256 KiB | – | 640 KiB |
| 2-D tiling | 64 KiB | 128 KiB | 128 KiB | 128 KiB | 32 KiB | 480 KiB |

- 4.19M MAC per tile is 4096 tensor clocks; 480 KiB at 128 B/clk is ≈ 3840 clocks. That gives a tensor-bound ceiling (≈ 100%) instead of 80%.
- Registers: ≈ 128 (O) + 32 (S) + 32 (P fragments) + stats and addresses, i.e. at the 255 limit, like FA2-hd256 today.

**Implementation path.** TileLang (SM80 support, explicit warp partition policy for each GEMM) or CuTe/CUTLASS 2.x. Inputs are SEG-FA2's BF16 scratch; outputs are `(out, lse)`, so it plugs in as an action-3 candidate.

**Expected.**
- Kernel 1.1-1.2× (realized below the ceiling because of syncs and softmax) → **+2.3 to +8.1%** QPS (attention 25-45%).
- P(success) ≈ 0.4.
- Larger on the 200K+ hard scenarios, where attention dominates.

**Cost / risk.** 2-3 weeks; high. Register spills at hd256 are the usual failure mode. Prototype one tile in TileLang on the dev box (relative only), then the A100.

### Action 5. Linear layers: LL-DCE-full + dual-GEMM SwiGLU. Exact, ALLOWED

**What.**
- (a) Round 2 H's L31-KVO remainder: layer-31 q-projection, o_proj and MLP only for sampled rows (+1.1% [model]).
- (b) CUTLASS SM80 dual GEMM for `gate_up` + SiLU·mul across all 32 layers (+1.1 to +1.4% [EST]). Weights byte-identical; per-shape fallback to cuBLAS if slower.

**Expected:** +2 to +2.5%.

**Risk:** low-medium.

**Why only fifth.** Linear is the largest share (42-57%), but its FLOPs are fixed by the rules and cuBLAS is near the roofline at M = 7616. Only fused or dead bytes remain.

### Expected combined effect [EST]
- Actions 1 + 2 + 3 (about 1.5 weeks, all exact): **≈ +8 to +14%** at saturation (multiplicative, central).
- Adding 4 if it lands: +3 to +8% more. Adding 5: about +2%.
- This sits on top of v1.0.4 with SEG-FA2 healthy on SM80, which was fixed in a0c6928.

---

## 5. A100 pod measurement plan (one session, ≈ 1 hour, before building 1/2/4)

All are microbenchmarks with no model weights, except item 5. Record `nvidia-smi -q -d CLOCK,POWER` during each run: the A100 **PCIe is a 250 W part**, so sustained BF16 GEMM and attention may run below 1.41 GHz, and every TF/s estimate above assumes the nominal clock.

| # | What | Decides |
|---|---|---|
| 1 | SEG-FA2 segment FA2 TF/s at C = 7616, seg 16K/32K; 256-row suffix at 64K/150K (packing on); gather GB/s | action 3 (ii), bit-trick need; calibrate `f_attn` and `attn_sms` in the sim |
| 2 | cuDNN SDPA fprop hd256 GQA on the same shapes (LSE on) | action 3 (i) |
| 3 | FlashInfer FP8 vs BF16 decode attention GB/s at 150K, B = 1/4/8; cascade 2-level with k = 1..6 siblings | ALU-co-bound hypothesis (§2.2), action 1b size |
| 4 | FLA chain vs FlashInfer SM80 GDN (CP on/off), 7616 tokens, 1 and 4 seqs, with checkpoints | action 2 |
| 5 | cuBLAS TF/s for the 5 Qwen3.5 GEMM shapes at M = 7616 and M = 1..64, plus clocks under load | sim `f_gemm`, `bw`; action 5 |

---

## 6. Sources

Papers and pages:
- FlashAttention-2: https://arxiv.org/abs/2307.08691
- FlashInfer: https://arxiv.org/abs/2501.01005
- Cascade inference blog: https://flashinfer.ai/2024/02/02/cascade-inference.html
- Hydragen: https://arxiv.org/abs/2402.05099
- RelayAttention: https://arxiv.org/abs/2402.14808 (ACL 2024: https://aclanthology.org/2024.acl-long.270)
- ChunkAttention: https://arxiv.org/abs/2402.15220
- POD-Attention: https://arxiv.org/abs/2410.18038
- FlashDecoding++: https://arxiv.org/abs/2311.01282
- LeanAttention: https://arxiv.org/abs/2405.10480 (MLSys 2025 proceedings)
- SageAttention: https://arxiv.org/abs/2411.10958
- Marlin: https://arxiv.org/abs/2408.11743
- Gated DeltaNet: https://arxiv.org/abs/2412.06464
- Lightning Attention-2: https://arxiv.org/abs/2401.04658
- Kimi Linear: https://arxiv.org/abs/2510.26692
- Δ-Attention: https://arxiv.org/abs/2505.11254
- NanoFlow: https://arxiv.org/abs/2408.12757
- cuDNN attention docs: https://docs.nvidia.com/deeplearning/cudnn/latest/operations/Attention.html
- TensorRT-LLM attention docs: https://nvidia.github.io/TensorRT-LLM/latest/legacy/advanced/gpt-attention.html

Code (commits in the header):
- github.com/ScalingIntelligence/hydragen
- github.com/microsoft/chunk-attention
- github.com/thu-ml/SageAttention
- github.com/IST-DASLab/marlin
- github.com/OpenNLPLab/lightning-attention
- github.com/NVlabs/GatedDeltaNet
- github.com/fla-org/flash-linear-attention
- github.com/efeslab/Nanoflow
- github.com/HazyResearch/Megakernels
- github.com/NVIDIA/TensorRT-LLM (`cpp/kernels/xqa`)
- FlashInfer 0.7.3 and vLLM v0.34.0 as shipped in `hermes:v1.0.4`

Not read (named only):
- rayleizhu/vllm-ra
- NVIDIA/cutlass `examples/45_dual_gemm`
- LeanAttention and FlashDecoding++ code (none found)

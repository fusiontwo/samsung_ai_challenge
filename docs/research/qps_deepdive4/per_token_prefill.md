# Per-token prefill cost of Qwen3.5-9B on SM80: exact levers (deep-dive 4)

Written 2026-12-08. Scope: the linear term `a` of the cold-book fit `TTFT = a*L + b*L^2/2` (`benchmarks/evaluation/prefill_fit.py`).
It is measured at **a = 67-73 us/token**.

Labels: **VERIFIED** = read in code or a PR/paper; **[EST]** = my arithmetic with stated inputs; **NOT FOUND** = searched, no
evidence. Sources read: vLLM v0.34.0 (`~/src-cache/vllm-v0.34.0`), FlashInfer 0.7.3 from the image, fla-org/flash-linear-attention
@ `57bb377` (2026-12-08), GitHub PRs via `gh` (cited by number). Builds on `qps_deepdive/C_gemm_gdn_pipeline.md` (op-by-op code
walk, not repeated) and `qps_deepdive3/B_sm80_kernels.md`.

**Hardware caveat.** `a` was measured on an **A100-SXM4-80GB** (2.04 TB/s, 400 W; `results/a100pod/20261208/ref-single-cold/pod.json`).
The evaluator is an A100-40GB PCIe (1.56 TB/s, 250 W): memory-bound kernels run ~30% slower there, so traffic savings are worth more.

## 0. Bottom line

1. About **75-80% of `a` is dense GEMM** (13.84 GFLOP/token). It already runs on cuBLAS at M=7616, where cuBLAS is near its roofline.
   No exact technique found makes these GEMMs more than a few percent faster on SM80.
2. All exact non-GEMM levers combined are worth about **4-8 us/token (6-11% of `a`)**, and only if each one delivers.
3. The two things the team was counting on are **≈0 or negative**:
   - FlashInfer's SM80 fused GDN kernel. Its own PR measures it *slower* than FLA Triton on a single long sequence.
   - torch.compile. Upstream measured parity on prefill, and our `exp_compile` config would not compile the model at all.
4. The cheapest real win is a configuration bug. vLLM v0.34 autotunes every GDN Triton kernel **once, at T=64**, and then
   reuses those configs for 7616-token chunks.

## 1. Where the ~70 us/token goes (A100-SXM4-80GB) [EST unless marked]

| Component (per prefill token, all layers) | Bytes / FLOPs | Est. us/token | Basis |
|---|---|---|---|
| Dense GEMMs: qkvz/qkv, out/o, gate_up, down; LM head only on logits rows | 13.84 GFLOP | **51-56** | 250-270 TF/s cuBLAS BF16 at M=7616 (80-87% of 312) |
| GDN core: FLA cumsum, kkt, memset+solve_tril, recompute_w_u, fwd_h, chunk_o; ×24 layers | ≈144 KB/layer | **3.5-5** | Dev RTX 5080, same kernels, T=7616: 1.58 ms/layer = 5.0 us/token (`results/dev-rtx5080/bubble_bench/bubble_bench.json`; split fwd_h 0.46 / chunk_o 0.43 / w_u 0.33 / solve 0.20 / kkt 0.13 ms) |
| causal_conv1d + fused_post_conv_prep (24) | 64 KB/layer | 1.0-1.5 | Stock chain reaches only ~25% of HBM peak (#69135, GB300) |
| SiLU·mul, separate CUDA op (32) | 72 KB/layer | 1.4-1.7 | Dev bench: torch elementwise is 1.1 of 21.5 ms in `gemm-mlp c=7616` |
| 2× gemma fused add+RMSNorm (32) | 64 KB/layer | 1.2-1.4 | flashinfer, in place |
| GDN output copy + gated RMSNorm (24) | 40 KB/layer | 0.5-0.6 | Copy at `qwen_gdn_linear_attn.py:2115` (Triton path only) |
| Attention-layer elementwise: qk-norm-rope-gate, sigmoid gate, FP8 KV write (8) | ≈64 KB/layer | 0.3-0.4 | |
| in_proj_ba GEMM (N=64; re-reads x) | 8 KB/layer | ≈0.1 | |
| Per-step fixed: 2.03 GB LM-head read, metadata, sampler, host | 2-4 ms/step | 0.3-0.5 | Divided by 7616 |
| **Sum** | | **≈60-68** | Measured 67-73. The gap is most likely lower GEMM efficiency or idle time between kernels; see §6 |

**Action before any build.** Get the real per-kernel split from the `prof-prod` torch trace (`configs/experiments/a100/prof_prod.yaml`).
Every saving below is a fraction of one of these rows.

## 2. GDN chunked prefill on SM80

### 2.1 What runs, and how parallel it is (VERIFIED)

- On SM80 `_resolve_gdn_prefill_backend` returns `triton` (vendored FLA, `vllm/third_party/flash_linear_attention/ops/`, chunk 64).
- Per layer: `chunk_local_cumsum` → `chunk_scaled_dot_kkt` (A fp32) → memset + `merge_16x16_to_64x64_inverse` → `recompute_w_u` →
  `chunk_gated_delta_rule_fwd_h` (writes **bf16 `h` for every chunk**, 16 KB/token) → `chunk_fwd_o` (reads `h` back) → copy into
  `core_attn_out`. All but fwd_h are parallel over (chunk, head).

**fwd_h is the serial part.**
- Its grid is `(V/BV, N·H)` with H = 32 value heads (`chunk_delta_h.py:320`). The vendored autotune space is BV ∈ {32, 64} and
  num_warps ∈ {2, 4}.
- One 7616-token sequence therefore gets **64 or 128 CTAs on 108 SMs**. Each CTA walks 119 chunks serially.

**The autotune key has no T, and vLLM tunes at T=64.**
- Every autotune key is `["H","K","V","BT"]` (`chunk_delta_h.py:34-41`, `chunk_o.py:31-39`, `wy_fast.py:20-26`,
  `chunk_scaled_dot_kkt.py:37-45`).
- `_warmup_prefill_kernels` (`qwen_gdn_linear_attn.py:1517-1560`) runs the kernels once at **T = 64, a single chunk**, while
  profiling. The docstring says: "A single warmup pass with T = 64 is sufficient to populate the autotuner cache."
- So the BV, warps and stages used for every 7616-token chunk were picked by timing a launch-bound, single-chunk problem.
  For fwd_h, BV decides between 64 and 128 CTAs.

### 2.2 Levers

**(G1) Retune the GDN Triton kernels at the real T and pin the configs.** Exact.
- Evidence that this matters (both on AMD; no NVIDIA measurement exists):
  - vLLM #66223 (closed, ROCm-only) explains the same T=64 trap. Choosing BV per batch made fwd_h **327 → 239 us (+37%)** at H=32,
    N=1, 8192 tokens (MI355X). "BV only splits V: results do not change."
  - vLLM #62909 (open): retuning the 5 GDN kernels for gfx942 gave **1.52× geomean** on the GDN layer, including 1.64× at 1×8192.
    Outputs were bitwise identical.
- A100: **NOT FOUND** (nobody has published it).
- Upstream FLA now offers BV=16 (256 CTAs) and num_warps up to 16 on non-Hopper parts (`fla/ops/common/chunk_delta_h.py:26,52-61`).
- [EST] 15-35% of the GDN core → **0.5-1.5 us/token**.
- Code and effort: plugin patch that rewrites the `configs=` lists, or runs one warmup at T=7616 before the T=64 one. Alternatively,
  take the best config from an offline sweep on the pod and pin it. **1 day.**
- Exactness: the fwd_h BV choice is bit-identical. BK/BV tiling in `chunk_o` reorders an fp32 reduction (normal FP reordering).
  Production already picks configs by timing noise, so pinning one is no worse.

**(G2) Upstream FLA forward fusions.** Exact algebra; not bitwise vs. today.
- What is available:
  - Fused kkt + solve_tril: FLA #789, merged.
  - Two-kernel intra path, `chunk_gated_delta_rule_fwd_intra` (`fla/ops/gated_delta_rule/chunk_fwd_intra.py`). It removes the
    fp32 `A` round trip and 2 launches.
  - Open stack: #2032, single-CTA intra+WY; and **#2034, fused `fwd_h` + `chunk_o`**. #2034 drops the 16 KB/token `h` write and
    read and the `v_new` round trip. It adds an `IS_SINGLE_WAVE` autotune key for low-grid long sequences, which is exactly our
    64-128-CTA case.
- Reported numbers: B200 only. Forward 1.55× geomean over 16 shapes. The GVA shape H16/HV32 T=4096 shows fwd 1.13-1.21× per step.
  **No A100 numbers (NOT FOUND).**
- [EST] about 40 KB/token/layer less traffic plus better pipelining → **1-2 us/token**.
- Effort: 3-6 days. Vendor upstream `chunk_fwd.py`, `chunk_fwd_intra.py` and `common/chunk_delta_h.py`. Upstream now supports
  HV ≠ H, which the vendored copy forked to get (`chunk_delta_h.py:295`). Keep vLLM's checkpoint and `chunk_offsets` metadata.
- Exactness risk: low-medium.
  - The fused path feeds `o` from the fp32 state instead of a bf16 `h`, which is *more* accurate. It is not bit-identical to the
    current path.
  - `use_exp2` pre-scales g by 1/ln2. Triton's `exp` already lowers to `ex2.approx` on NVIDIA.
  - Needs the BF16 accuracy gate.
  - The #2032/#2034 PRs are open and tuned on B200.

**(G3) Write the output in place.**
- The Triton path copies `core_attn_out[:n] = o` (`qwen_gdn_linear_attn.py:2115`). The FlashInfer path already writes in place
  (`:2031-2049`). vLLM #61397 adds the same for Triton; vendored FLA already accepts the buffer.
- **≈0.25 us/token**, 0.5 day, bit-identical.

**(G4) FlashInfer SM80 fused GDN (`HERMES_GDN_FI_SM80`, already built). Expect ≈0 or a loss.**
- The kernel's own PR (flashinfer #5109) says the fused SM80 kernel "underutilizes the GPU on a single long sequence":
  - 1×8192 with 2 heads: **0.60×** of FLA Triton.
  - 1×8192 with 4 q / 16 v heads: **0.91-0.94×**. Even the new `v32` specialization only reaches parity, 0.98-1.02×.
- Our grid is 32 heads × 2 V-slices = 64 CTAs.
- The chunk-parallel SM80 path is auto-selected only when `num_seqs·max(Hq,Hv) ≤ 16` and the sequence is ≥ 8192 tokens
  (`varlen_helper.py:212-229`). It measured **0.57-0.58× at 32-way**. We have Hv=32 and 7616-token chunks, so it never applies.
- Plus side: the output is written in place, and the fp32 state never goes to HBM.
- Recommendation: measure `gdn T=7616` (H=16, HV=32) FI vs FLA in `benchmarks/kernels/bubble_bench.py` on the pod **before** any
  release. Do not count on +1.5%.

**(G5) Fuse conv1d and post-conv prep.**
- vLLM #69135 (merged 2026-11-25, **after v0.34**; `csrc/mamba/gdn_prefill_conv.cu`) fuses `causal_conv1d_fn` and
  `fused_post_conv_prep` into one CUDA kernel. The conv output never round-trips to HBM.
- Reported numbers (GB300):
  - kernel **3.0-3.2×** at 16-32K tokens; stock chain 1.65 TB/s vs fused 5.0-5.3 TB/s;
  - end to end **+2.0%** prefill throughput.
- Separately, vLLM #66946 (open) only reorders the Triton grids head-major, and is bitwise identical. It reports 3.5-10× / 1.2-5.9×
  on those two kernels on gfx1100, specifically for **Qwen3.5-9B's strided `mixed_qkvz` (row stride 12288)**, and +4.7% per step at
  8192. On A100 (40 MB L2): **NOT FOUND**.
- [EST] **0.7-1.2 us/token**.
- Effort:
  - #66946: 0.5-1 day (Triton, can be patched from the plugin).
  - #69135: 3-4 days (CUDA extension built into the image).
- Exactness caveat: #69135 uses `tanh.approx` SiLU and `__expf`, so it is "within ~2 bf16 ULP", **not exact**. Port it with
  precise `expf` and the stock formulas, then confirm bitwise equality against the Triton chain.

**(G6) Not applicable.**
- Chunk size 128: FLA accepts only 16/32/64 (`chunk_fwd_intra.py`), and FlashInfer SM80 is fixed at 64. **NOT FOUND.**
- FLA intra-card CP (`FLA_INTRACARD_CP`): it splits only sequences ≥ 2×128 chunks = 16384 tokens (`intracard_cp.py:155`). Its own
  comment says "limit merge-chain depth to control precision loss". Our chunks never qualify, and the precision note rules it out.
- FlashQLA: SM90+ only.
- SGLang and TRT-LLM vendor the same FLA Triton chain. I found no SM80-specific prefill kernels in either.

## 3. torch.compile / Inductor (VERIFIED: ≈0, and the planned experiment is invalid)

**Upstream evidence.**
- On CUDA, Qwen3.5 resolves to `vllm/models/qwen3_5/nvidia/model.py`, whose `Qwen3_5Model` (`:467`) has **no
  `@support_torch_compile`**.
- vLLM #51012 removed it on purpose and replaced Inductor's fusions with hand-written kernels.
- That PR measured the hand-fused eager model at **parity with torch.compile on Qwen3.5-9B prefill**: 4096-token forward 0.0553 →
  0.0537 s (−2.9%), ×8 −0.9%.

**Why `exp_compile.yaml` measures nothing.**
- It sets `VLLM_USE_BREAKABLE_CUDAGRAPH=0`. That switches compilation mode to `VLLM_COMPILE`, but no decorated module exists, so
  Inductor never runs.
- The only real way to test Inductor is to re-register the old `vllm.model_executor.models.qwen3_5` class, which carries the
  decorator. That loses the hand-fused GDN norm and qk-rope-gate, and our LL-DCE / SEG-FA2 patches target the nvidia class.

**On SM80 specifically.**
- The remaining Inductor passes (norm+quant, act+quant, attention+quant) are FP8-only.
- With 2-4K-element rows, Inductor's RMSNorm and SiLU kernels are not faster than the CUDA ops.

**Expected saving:** 0 ± 3%. **Drop it.**

## 4. GEMMs (SM80, BF16, M = 7616)

**Shape facts (VERIFIED).**
- vLLM uses `F.linear` → cuBLAS(Lt) heuristic top-1 (`layers/utils.py:622-637`).
- Shapes are already merged: qkvz N=12288, ba N=64 (separate), qkv N=10240, gate_up N=24576, down K=12288, out/o N=4096.
- Wave quantization at M=7616 is about 1% (2880 tiles of 256×128 over 108 SMs for gate_up).

**(M1) cuBLASLt algorithm search.**
- PyTorch TunableOp (torch 2.14 in the image) times up to 8 cuBLASLt candidates per shape, keeps the fastest and saves a CSV
  ([docs](https://docs.pytorch.org/docs/2.14/cuda.tunable.html)).
- It rejects candidates that fail its accuracy check. Split-K still reorders sums, which is normal FP reordering.
- A100 gains for these shapes: **NOT FOUND**. [EST] 0-3% of GEMM time → **0-1.5 us/token**.
- Effort: 1 day. Tune the 6 shapes on the pod and ship the CSV, which contains no weights.
- Cheap to measure first: `benchmarks/kernels/bubble_bench.py` already times `gemm-mlp c=7616`.

**(M2) SwiGLU in the gate_up epilogue.**
- cuBLASLt has no SwiGLU epilogue. cuDNN's GEMM+SwiGLU is SM100-only.
- The SM80 option is CUTLASS 2.x `examples/45_dual_gemm`: `D2 = left_silu_and_mul(X@B0, X@B1)`, `thread/left_silu_and_mul.h`,
  VERIFIED via the GitHub API. It shares the A operand and never writes the 2×12288-wide intermediate.
- Saving: the separate SiLU·mul kernel (≈1.5 us/token) plus the 48 KB/token/layer GEMM store, minus any mainloop loss vs cuBLAS.
  Published SM80 dual-GEMM vs cuBLAS numbers: **NOT FOUND**.
- [EST] net **+0.5 to +1.5 us/token**. It could also come out negative.
- Effort: 4-7 days. CUTLASS build in the image, per-shape fallback to cuBLAS.
- Exactness: round g and u to bf16 inside the epilogue *before* `silu(g)*u`, and the result is bit-identical to today's
  `SiluAndMul`. Weights stay byte-identical; only the B0/B1 pointers are split.

**(M3) Smaller GEMM items, each ≤ 0.5 us/token.**
- Merging `in_proj_ba` into qkvz: ≈0.1 us, and N=12352 breaks 128-tiling.
- Residual add as a cuBLASLt `beta=1` epilogue: ≈0.5 us, but single rounding changes `residual` → not bitwise; low value.
- FP8/INT8 GEMMs: forbidden (weights), and SM80 has no FP8 tensor cores.
- CUTLASS / Triton replacing cuBLAS for plain BF16 GEMMs: no evidence that it beats cuBLAS at M ≥ 4K on A100. NanoFlow's
  CUTLASS reached 280 TF at batch 2048 ([arXiv 2408.12757](https://arxiv.org/abs/2408.12757)), which is cuBLAS-class.

## 5. Step level: chunk size, CUDA graphs, overlap

**(S1) Larger prefill chunks**, e.g. 15232 = 14×1088 with `max_num_batched_tokens` 16384.
- Gains:
  - the per-step fixed cost (LM-head 2.03 GB read ≈ 1.1 ms on SXM / 1.4 ms on PCIe, metadata, sampler) is spread over 2× the
    tokens;
  - GEMMs gain about 0.5-1%.
- [EST] **0.4-0.9 us/token**.
- Costs:
  - activations grow by about 1.3 GB (gate_up output 15232×24576×2 B = 0.75 GB; FLA `h` 0.24 GB);
  - a longer step stretches the TPOT of co-scheduled decodes, which the S6 SLO controller must allow.
- Exact (row-independent, GDN state carried). Effort: config only, plus the memory plan.

**(S2) Prefill CUDA graphs at 7616.**
- vLLM #64825 (open) shows eager prefill steps can be CPU-bound for *MoE* models: H200, 3B-active model, 274 ms span vs 207 ms GPU.
- For a dense 27B model, extending graphs to 8192 made TTFT 13% *worse* (padding).
- Our step is about 0.5 s of GPU work vs about 50 ms of launches, and the GDN path has no host syncs (`gdn_attn.py:311-320`
  precomputes the chunk indices). [EST] ≈0.
- Check the `prof-prod` GPU idle fraction. Only if it is above 3% are host gaps, or syncs from our plugins, part of `a`.

**(S3) Multi-stream / NanoFlow overlap inside one prefill.**
- An exact schedule exists. Split the chunk into halves h1 and h2, and run h2 one layer behind h1 on a second stream. Causal
  attention and the GDN state only flow h1 → h2, so the result is identical up to GEMM algorithm choice at M/2.
- It could hide the under-filled fwd_h (64-128 CTAs) and the memory-bound elementwise ops behind GEMMs. But a cuBLAS GEMM with
  1920+ CTAs leaves no idle SMs unless SMs are partitioned (green contexts, `cublasSetSmCountTarget`).
- Evidence against: NanoFlow's own ablation has nano-batching alone at **−13.2%**, and its prefill-only gain came from overlapping
  network transfers (+7%), which we do not have ([arXiv 2408.12757](https://arxiv.org/abs/2408.12757) §6.4).
- [EST] −1 to +3 us/token. 2+ weeks. **Last.**

## 6. Ranking by expected saving / effort (A100, exact)

| # | Technique | us/token saved [EST] | Effort | Exactness | Evidence strength |
|---|---|---|---|---|---|
| 1 | **G1: retune / pin GDN Triton configs at T≈7616** (fwd_h BV=16/32, warps up to 8) | 0.5-1.5 | 1 d | bitwise for fwd_h BV; reorder elsewhere | Code VERIFIED (T=64 warmup); gains only on AMD (#66223, #62909) |
| 2 | **G3: GDN output in place** (no `core_attn_out` copy) | ≈0.25 | 0.5 d | bitwise | VERIFIED code; #61397 |
| 3 | **G5: conv1d + post-conv fusion / grid order** (#66946 first, then #69135 with precise expf) | 0.7-1.2 | 1-4 d | bitwise (#66946); ~ULP unless ported precisely (#69135) | GB300 +2.0% e2e; gfx1100 +4.7% on Qwen3.5-9B |
| 4 | **M1: cuBLASLt TunableOp for the 6 shapes** | 0-1.5 | 1 d | FP reorder | Mechanism VERIFIED; A100 gain NOT FOUND |
| 5 | **G2: upstream FLA fused forward** (intra fusion + fwd_h∘o) | 1-2 | 3-6 d | not bitwise (more accurate); accuracy gate | B200 1.13-1.55×; A100 NOT FOUND; PRs open |
| 6 | **S1: 15232-token prefill chunks** | 0.4-0.9 | 0.5-2 d | exact | Arithmetic; memory and TPOT trade-off |
| 7 | M2: CUTLASS dual-GEMM SwiGLU | 0.5-1.5 (could be < 0) | 4-7 d | bitwise if the epilogue rounds g, u first | No SM80 numbers |
| 8 | G4: FlashInfer SM80 fused GDN | ≈0 or negative | done | not bitwise | flashinfer #5109: 0.60-0.94× of FLA on 1 long seq |
| 9 | torch.compile | ≈0 | — | — | vLLM #51012: parity on 9B prefill |
| 10 | S3: two-stream / layer-wavefront overlap | −1 to +3 | 2+ wk | exact | NanoFlow ablation −13.2% |

**Realistic total of #1-#6: about 3-7 us/token, i.e. `a` ≈ 62-67 instead of 67-73 (−5 to −10%).**

Because the GEMMs are fixed by the rules and already near the roofline, `a` cannot fall much below about 55 us/token on this GPU by
any exact technique I found. The quadratic attention term `b` and scheduling remain the bigger levers.

**Measurements that should come before any build** (one pod session, no model weights needed except item 3):
1. `bubble_bench` on A100. Add rows for:
   - `gdn T=7616 H16/HV32`, with FLA as tuned at T=64, FLA re-tuned at T=7616, and FlashInfer SM80;
   - `gemm` for all 6 shapes, heuristic vs TunableOp;
   - `silu_and_mul`;
   - `conv + post_conv`.
2. Log `nvidia-smi` clocks and power during the runs. The evaluator's PCIe 250 W part may throttle GEMMs.
3. From the `prof-prod` trace: the per-category kernel time per 7616-token step, and the GPU idle fraction. This turns §1 from
   [EST] into a measurement.

## 7. Sources

- vLLM PRs: [#51012](https://github.com/vllm-project/vllm/pull/51012) (compile removal, prefill parity),
  [#64825](https://github.com/vllm-project/vllm/pull/64825) (prefill graphs), [#69135](https://github.com/vllm-project/vllm/pull/69135)
  (fused conv), [#66946](https://github.com/vllm-project/vllm/pull/66946) (grid order),
  [#66223](https://github.com/vllm-project/vllm/pull/66223) (T=64 autotune trap), [#62909](https://github.com/vllm-project/vllm/pull/62909)
  (CDNA3 tuning), [#61397](https://github.com/vllm-project/vllm/pull/61397) / [#57039](https://github.com/vllm-project/vllm/pull/57039) (in-place output).
- FlashInfer [#5109](https://github.com/flashinfer-ai/flashinfer/pull/5109) (SM8x GDN prefill, own measurements vs FLA).
- FLA [#789](https://github.com/fla-org/flash-linear-attention/pull/789), [#2032](https://github.com/fla-org/flash-linear-attention/pull/2032),
  [#2034](https://github.com/fla-org/flash-linear-attention/pull/2034), [#1455](https://github.com/fla-org/flash-linear-attention/pull/1455);
  code `fla/ops/common/{chunk_delta_h,intracard_cp}.py`, `fla/ops/gated_delta_rule/chunk_fwd*.py` @ `57bb377`.
- CUTLASS `examples/45_dual_gemm`; [FlashQLA](https://github.com/QwenLM/FlashQLA); [TunableOp](https://docs.pytorch.org/docs/2.14/cuda.tunable.html);
  NanoFlow [arXiv 2408.12757](https://arxiv.org/abs/2408.12757).
- Local: vLLM v0.34 `qwen_gdn_linear_attn.py:1517-1560,1995-2115`, `third_party/flash_linear_attention/ops/chunk_delta_h.py:21-41,295-330`,
  `models/qwen3_5/nvidia/model.py:399-466`, `config/vllm.py:136-158,810-833`; FlashInfer `delta_rule_dsl/{delta_rule_sm80,varlen_helper}.py`;
  `results/dev-rtx5080/bubble_bench/bubble_bench.json` (functional GPU, relative split only).

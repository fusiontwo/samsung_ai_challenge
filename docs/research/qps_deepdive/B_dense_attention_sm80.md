# B. Exact dense long-context prefill attention on SM80 (head_dim 256, GQA 4, chunked prefill, paged KV, BF16 vs FP8 KV)

Scope: the 8 full-attention layers of Qwen3.5-9B during chunked prefill against a paged KV cache, on the A100 40GB PCIe
(SM80), inside vLLM v0.34.0. Everything here is **exact** attention. Nothing approximates the attention math or the input.

Labels: **VERIFIED** means I read it in code or a paper (path:line is given). **UNVERIFIED** means I did not.
**[EST]** marks an estimate whose formula is shown. **[measured: RTX 5080]** marks a number from
`results/dev-rtx5080/attn_bench/attn_prefill_bench.json`. That file was produced by `benchmarks/kernels/attn_prefill_bench.py`
on the dev GPU (SM120). It is relative evidence only and never an A100 claim.

Sources read (local, exact versions):
- vLLM v0.34.0 installed source: `$S/src/vllm`, where `$S=/tmp/claude-1000/s/294420420801/scratchpad`. Paths below are relative to the `vllm/` package.
- FlashInfer 0.7.3 source: `$S/src/flashinfer`. CUDA headers are under `data/include/flashinfer/`.
- vllm-project/flash-attention, shallow clone of `main` @ `cb32b88131573a3d10784b851e583f3d8d47d406` (2026-12-03), at
  `$S/repos/vllm-flash-attention/src`. **Caveat:** v0.34.0 ships a prebuilt `_vllm_fa2_C.abi3.so`, and I could not
  confirm which fork commit it was built from (UNVERIFIED). The hdim-256 tile choices quoted below match upstream FA2 code
  that has been unchanged since 2023, so I expect them to hold. Checking the .so with `cuobjdump` would settle it.
- FA2 paper (arXiv 2307.08691), FlashInfer paper (arXiv 2501.01005, MLSys'25), POD-Attention paper (arXiv 2410.18038, ASPLOS'25).

---

## 0. Answers in one page

| Question | Answer |
|---|---|
| Backend for the full-attention layers, **BF16 KV**, SM80 | **FLASH_ATTN (FA2)**. It is the first entry in the non-MLA priority list (`platforms/cuda.py:170-178`) and it validates. VERIFIED |
| Backend, **FP8 e4m3 KV**, SM80 | **FLASHINFER**. FLASH_ATTN is rejected by `supports_combination` ("FP8 KV requires FA3 (SM90)…", `v1/attention/backends/flash_attn.py:494-505`, via `fa_utils.py:282-312`), so the next priority, FLASHINFER, is chosen. Q stays BF16 on SM80 (`flashinfer.py:1185-1194`). VERIFIED |
| Anything Qwen3.5/hybrid-specific in selection? | No. `Qwen3_5ForCausalLMConfig` only sets the mamba SSM dtype and strips M-RoPE (`model_executor/models/config.py:1293-1347`). `HybridAttentionMambaModelConfig` only enables FULL_AND_PIECEWISE graphs and align-mode prefix caching (`config.py:905-1119`). The GDN layers use their own `gdn_attn` backend. The hybrid code affects only the **block size**: 576 tokens for BF16, 1088 for FP8 (`platforms/interface.py:950ff`, measured "block_size=1088" on the 5080). FA2 accepts any multiple of 16 (`flash_attn.py:357-367`). FlashInfer on SM80 uses kernel pages of 16, 32 or 64 (`flashinfer.py:587-606`), and 1088 = 17×64. VERIFIED |
| Can we force FLASH_ATTN with FP8 KV on SM80? | **No.** `--attention-backend FLASH_ATTN` raises `ValueError` (`platforms/cuda.py:471-487`). Monkeypatching the validator does not help either: the FA2 C++ entry point rejects K/V whose dtype differs from Q (`flash-attention csrc/flash_attn/flash_api.cpp:602-603`), and FA3/FA4 are SM90+ only (`fa_utils.py:98-107`). The only exact routes are (a) dequantize FP8 to a BF16 scratch buffer and call FA2, or (b) write a new FP8-aware kernel. Option (a) is what §7 proposes. VERIFIED |
| Cost of chunked prefill (each chunk re-reads all earlier K/V) | The FLOPs are **unchanged** by chunking. Re-reading earlier K/V moves at least 0.3 TB in total at 8K chunks for BF16 (≈0.2 s); with realistic L2 reuse it is ≈1 TB (≈1 s). Either way it is ≤1-3% of attention time [EST]. On the 5080, going from 8K to 16K chunks raised kernel throughput by only +1.5% [measured: RTX 5080]. The same change costs **+1.25 to 1.9 GiB** of GPU memory (activations plus FlashInfer workspace), i.e. 82K to 125K FP8 tokens of KV. In the A100 sim that memory loss costs about **-5% QPS**. **Keep 8192.** |
| Attention time for the sample's unique prefill | 10.64 PFLOP of causal attention takes 34.1 s at 100% of 312 TF/s. FA2-paged BF16 ≈ 76 s (e≈0.45). FlashInfer FP8 ≈ 78 to 92 s (FP8 penalty 1.15 to 1.35). An FA2 non-paged kernel reading FP8 dequantized into a BF16 scratch buffer ≈ 60 s (e≈0.55 to 0.57). All [EST]. |
| Resulting QPS delta (A100 sim, saturation, v2 policy) | sample-burst: FI-FP8 central 0.238 → SEG-FA2 0.268 (**+12.5%**); long10-burst +18%; dist20-burst +14%. BF16 KV with FA2: 0.199 (−16%), and **infeasible** under our 23 GiB safety target. All [EST]. |
| Does BF16 KV fit 24 GiB for the 209K book (embedding on host)? | **Only with no margin.** The analytic pool at 24.0 GiB with 1.6 GiB runtime overhead is 237,010 tokens: one 208,710-token book plus 1,200 output tokens leaves ≈27K. Under our real budget (24 − 1.2 GiB margin = 22.8 GiB) the pool is **165K to 198K tokens**, depending on whether runtime overhead is 2.6 or 1.6 GiB, so book 14 **cannot be served**. Concurrency drops from "2 × 209K books or 4 × 111K" (FP8) to "1 × 209K or 2 × 111K" (BF16). |

Bottom line: **keep FP8 KV storage, but stop paying for the FP8 penalty in the attention compute.** On SM80 at head_dim 256, all FA2-class
kernels are capped by shared-memory bandwidth (§6.1). FlashInfer's FP8 path adds an in-smem FP8→BF16 repack and a software
conversion (A100 has no FP8 convert instruction), which add ≈17% smem traffic and ALU work equal to up to ≈60% of the tensor-core
time. The 5080 shows a 1.33-1.36× FP8 penalty even with hardware conversion. The proposed fix, **SEG-FA2**, dequantizes FP8 context
segments into a small BF16 scratch buffer and runs FA2's tuned **non-paged** hdim-256 kernel (128×64 tile, 8 warps; FA2's own
comment says "For A100, we want to run with 128 x 64"). It keeps the FP8 capacity. Expected effect: +8 to 18% QPS at saturation [EST].
The size of the gain hinges on one A100 measurement that we cannot take (§8).

---

## 1. Backend selection trace in vLLM v0.34.0 (SM80, non-MLA)

1. `v1/attention/selector.py:109` `get_attn_backend` → `:185-192` reads `attention_config.backend` (or `backend_per_kind`) →
   `:218` `current_platform.get_attn_backend_cls(...)`.
2. `platforms/cuda.py:461-487`: if a backend was forced, it is validated, and an invalid one **raises**. There is no silent fallback.
3. Otherwise `get_valid_backends` (`cuda.py:418-458`) walks `_get_backend_priorities` (`cuda.py:81-178`). For SM80 non-MLA the list
   is `[FLASH_ATTN, FLASHINFER, TRITON_ATTN, FLEX_ATTENTION, TURBOQUANT]` (`cuda.py:170-178`; the SM100 list differs). The first
   valid entry wins (`cuda.py:519-524`).
4. Validity is checked by `AttentionBackend.validate_configuration` (`v1/attention/backend.py:282-372`): head size, dtype, KV dtype,
   block size, compute capability, then `supports_combination`.
   - FLASH_ATTN: head 256 OK (`flash_attn.py:425-428`), SM ≥ 8.0 (`:458-459`). `fp8_e4m3` is in the list (`:290-296`), but
     `supports_kv_cache_dtype` → `flash_attn_supports_kv_cache_dtype` (`fa_utils.py:282-312`) returns True only for FA3 on SM90 or FA4
     on SM90/SM100. On SM80, `get_flash_attn_version` falls back to FA2 (`fa_utils.py:98-107`), so FP8 is invalid and the reason
     string comes from `flash_attn.py:505`.
   - FLASHINFER: head sizes `[64,128,256,512]` (`flashinfer.py:693-695`), SM 8.0-12.1 (`:698-706`), FP8 allowed (`:577-583`),
     no SM80 restriction in `supports_combination` (`:669-688`). → **selected for FP8**.
   - TRITON_ATTN would pass validation with FP8, but its `Impl.__init__` raises on < SM89 ("native FP8 (fp8e4nv) requires SM89+",
     `triton_attn.py:514-527`). It is never reached because FLASHINFER comes first.
   - FLEX_ATTENTION: KV dtypes are only `auto/float16/bfloat16` (`flex_attention.py:96-100`).
5. Our launcher (`configs/production/submission.yaml`) does not set `attention_backend`. v1.0.2 therefore runs **FlashInfer + FP8 KV**
   for prefill and decode. A BF16 config would run **FA2**. VERIFIED.

---

## 2. Work 1: FlashAttention-2 as shipped in vLLM (`vllm_flash_attn`, vllm-project/flash-attention fork)

**(1) Bibliography.** T. Dao, *FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning*, ICLR 2024,
arXiv:2307.08691. Code: https://github.com/vllm-project/flash-attention (fork read @ cb32b88). The vLLM Python side is
`vllm_flash_attn/flash_attn_interface.py`.

**(2) Mechanism.** Online-softmax tiled attention. Each CTA owns one (query block, head) pair, keeps its Q tile and fp32 O accumulator
on chip, and streams K/V tiles through shared memory. FA2 splits work across warps along M (queries), so there is no
cross-warp reduction. For varlen batches with a block table, K/V tiles are gathered page by page.

**(3) Implementation (VERIFIED in the fork):**
- Entry `mha_varlen_fwd` (`csrc/flash_attn/flash_api.cpp:584ff`). It requires `k/v dtype == q dtype` (`:602-603`), so **FP8 K/V is
  impossible** in FA2. Paged mode is `block_table` present (`:612`), with page size % 16 == 0 (`:638`).
- Paged mode with q_len > 1: `num_splits` must be ≤ 1 (`:763-766`), and the launch is `run_mha_fwd(params, stream, /*force_split_kernel=*/paged_KV)`
  (`:799`). `run_mha_fwd` (`:288-299`) therefore **always takes the split-KV kernel family for paged KV**, even with one split.
- Split-KV tiles (`src/flash_fwd_launch_template.h:173-192`): `kBlockM = 64`, `kBlockN = 64` for head_dim > 128, **4 warps**.
  `num_splits==1` uses the "align" variant with the same 64×64 tile (`:173-177`). vLLM passes `num_splits = 0` for prefill outside
  full CUDA graphs (`v1/attention/backends/flash_attn.py:864-877`), which gives the same kernel with `Split=false`.
- Shared memory per CTA (`src/kernel_traits.h:107-109`): Q 64×256×2 B = 32 KiB, plus K+V 2×64×256×2 B = 64 KiB, total **96 KiB**.
  The A100 has 164 KiB of shared memory per SM, which fits **one CTA per SM, i.e. 4 warps per SM**. That is very low occupancy.
- The **non-paged** hdim-256 path (`run_mha_fwd_hdim256`, `flash_fwd_launch_template.h:299-319`) is the one the authors tuned:
  "For A100, we want to run with 128 x 64 (128KB smem)". On a device where `max_smem_per_block ≥ 131072` and
  `max_smem_per_sm < 196608` (A100: 166912 / 167936) it launches `Flash_fwd_kernel_traits<256,128,64,8 warps>`. Non-paged varlen
  calls take it because `params = {}` zero-initialises `num_splits` (`flash_api.cpp:101, 292`). **vLLM never uses this path for
  chunked prefill**, because it always passes a block table.
- Grid for split-KV without splits: `(ceil(seqlen_q/64), batch, heads)` (`flash_fwd_launch_template.h:107`). With GQA 4 the K/V of one KV
  head is streamed by the 4 Q-head CTAs separately, and only L2 reuse saves HBM traffic.
- vLLM side: `FlashAttentionImpl.forward` (`flash_attn.py:1216ff`) → `_FA4_DENSE_ATTENTION_KERNEL(...)` (`:1437-1462`), whose
  `kernel` is `flash_attn_varlen_func` (`:114-116`) → FA2 branch (`flash_attn_interface.py:358-397`; `num_splits>1` →
  NotImplementedError at `:371-372`) → `torch.ops._vllm_fa2_C.varlen_fwd`. Prefill and decode tokens go through **one** varlen
  launch. Decode rows waste 63 of 64 tile rows but co-run with prefill CTAs (UNVERIFIED overlap effect).

**(4) Fit with our model in vLLM v0.34.** SM80 ✓, hd256 ✓ (max), GQA 4 ✓ (any divisor), BF16 KV ✓, **FP8 KV ✗**. It works with the hybrid
model, prefix caching (block 576) and chunked prefill (it is the default BF16 path).

**(5) Reported results.** FA2 paper Fig. 5, A100 80GB SXM4, forward, **head dim 64/128 only**: hdim128 causal ≈ 187/198/200/197 TF/s at
2k/4k/8k/16k (≈63-64% of 312). Non-causal ≈ 222-227 TF/s (71-73%). The abstract claims "up to 230 TFLOPs/s, 73%". VERIFIED (text extracted
from the PDF). **Head dim 256 is not reported** in the paper. Paged-KV prefill is not reported. Neither is SM80 at hd256 with GQA.
[measured: RTX 5080] With paged FA2 at hd256, GQA 4, 16-token pages and an 8K chunk, it ran at 84-87 TF/s, ≈8% slower than FlashInfer BF16 at
the same shape (table in §3). On SM120 both kernels use different tile configs than on A100 (smem 100 KiB/SM), so this is relative evidence only.

**(6) Accuracy.** Exact, BF16 inputs, fp32 accumulation. Nothing to check beyond the BF16 reference.

**(7) Compliance.** ALLOWED (an attention backend choice). It is part of the organizers' recommended stack.

**(8) Effect on QPS [EST].** With BF16 KV, T_attn = 10.64e15 / (312e12 · e). For the FA2-paged hd256 tile (64×64, 4 warps, 1 CTA/SM), e ≈ 0.45
(range 0.35-0.55: the smem roofline ceiling in §6.1 is 73% and occupancy is low), so T_attn ≈ 76 s. Using FA2 means BF16 KV, and BF16 KV
loses capacity (§6.4). The A100 sim gives **0.199 QPS** (sample-burst) versus 0.238 for today's FP8 path, and it is infeasible for longer
mixes.

**(9) Integration.** Zero cost (stock path), but only together with BF16 KV, which we reject (§6.4). The reusable part is FA2's
**non-paged** 128×64 hd256 kernel, which §7 uses.

---

## 3. Work 2: FlashInfer 0.7.3 prefill on SM80 (FA2 template)

**(1) Bibliography.** Z. Ye et al., *FlashInfer: Efficient and Customizable Attention Engine for LLM Inference Serving*, MLSys 2025,
arXiv:2501.01005. Code: https://github.com/flashinfer-ai/flashinfer. Read: the local 0.7.3 source.

**(2) Mechanism.** A JIT-templated FA2-style kernel ("fa2" backend on SM8x). It uses a block-sparse/paged KV view and a CPU-side `plan()`
that builds a tile schedule (it can split KV across CTAs and merge with LSE). **GQA head packing** stores the `group_size` query heads of
one KV head as consecutive "packed rows", so one CTA loads each K/V tile once for all 4 query heads. Mixed precision: Q/O are
BF16 and the KV cache is FP8 (paper App. F: "query and output remain in fp16" while KV is fp8). Dequantization uses a fast
bit-manipulation converter. VERIFIED (paper text, code below).

**(3) Implementation (VERIFIED, FlashInfer 0.7.3):**
- vLLM wiring: `BatchPrefillWithPagedKVCacheWrapper(..., backend="auto")` (`v1/attention/backends/flashinfer.py:1476-1482`). It is planned
  per step with `q_data_type = BF16` (SM80 keeps the model dtype, `:1185-1194`), `kv_data_type = float8_e4m3fn`, `page_size =
  kv_cache_spec.block_size` (≤ 64 on SM80, asserted at `:1005-1009`), `disable_split_kv=False` (`:1902-1921`). The **paged** wrapper
  is used for prefill. The ragged wrapper appears only inside the DCP wrapper (`:446`). Decode uses a separate
  `BatchDecodeWithPagedKVCacheWrapper(use_tensor_cores=True)` (`:1512-1525`), which runs as a **separate kernel** after the prefill kernel.
- Tile choice: `FA2DetermineCtaTileQ` (`data/include/flashinfer/utils.cuh:411-440`) returns 128 only if `head_dim < 256`, so for
  **hd256 prefill CTA_TILE_Q = 64** packed rows (= 16 tokens × 4 heads). This gives NUM_MMA_Q = 1, 4 warps along Q, 1 along KV
  (`attention/prefill.cuh:116-138`). The reason is register pressure: `o_frag[NUM_MMA_Q][NUM_MMA_D_VO][8]` fp32 (`prefill.cuh:2710`)
  is 1×16×8 = 128 registers per thread at hd256, and NUM_MMA_Q = 2 would need 256 registers.
- `BatchPrefillWithPagedKVCacheDispatched` (`prefill.cuh:5207-5400`) sizes the KV tile from shared memory. Applying its arithmetic to A100
  (167,936 B/SM, 166,912 B/block opt-in):
  - BF16 KV: fixed Q smem 64×256×2 = 32 KiB; per NUM_MMA_KV step 16 KiB (K+V, `kKVShared=false` at hd256) → 2 CTAs/SM →
    83,968 B per CTA → `(83968−32768)/16384 = 3` → `DISPATCH_NUM_MMA_KV` rounds down to **2** (`utils.cuh:94-111`) → **CTA_TILE_KV = 32,
    2 CTAs × 4 warps per SM**.
  - FP8 KV: `use_kv_repack` is true (1-byte KV, VO ≤ 256, CTA_TILE_Q > 16; `prefill.cuh:167-171`). Per step: K+V FP8 8 KiB + BF16
    repack staging 8 KiB = 16 KiB, the same as BF16 → **the same tile (64×32) and the same occupancy (2 CTAs/SM)** on A100.
    (On the 5080 the FP8 config drops to 1 CTA/SM. That is my derivation from the same code with 100 KiB/SM, so the 5080 FP8 penalty includes an
    occupancy effect that A100 does not have.)
- FP8 data path in the paged kernel (`BatchPrefillWithPagedKVCacheDevice`, `prefill.cuh:4385ff`): cp.async loads FP8 pages into
  smem. `kRepackActive = USE_KV_REPACK` (`:4504`) → `repack_kv_tile_to_16b` → `repack_fp8_tile_to_bf16` (`:1428-1462`):
  each thread reads 16 FP8 values (b128), runs `vec_cast<bf16, e4m3>::cast<16>` and writes two b128 of BF16 into the staging
  buffer. Then `block.sync()`, then the standard 16-bit `ldmatrix` + `mma m16n8k16` (`:4715-4728`, `compute_qk<..., REPACK_BF16=true>`
  at `:1630ff`). K and V **share one staging buffer** ("time-shared between K and V within a tile", `:186-191`), which adds a
  repack → sync → QK → repack V → sync → PV serialization.
- Conversion on SM80: `FLASHINFER_HARDWARE_FP8_CONVERSION_ENABLED` is defined only for `__CUDA_ARCH__ >= 900` (`vec_dtypes.cuh:32-34`).
  On A100, `vec_cast<nv_bfloat16,__nv_fp8_e4m3>` therefore uses `fast_dequant_f8f16x4` (`vec_dtypes.cuh:219-259, 262-280`): per 4 values one
  `__byte_perm`, mask/shift/or for two words, and two `__hmul2` bias multiplies. That is ≈10 integer/FP16 instructions per 4 elements,
  **≈2.5 instructions per K/V element** [EST from code].
- `plan()`/split-KV: `PrefillBinarySearchKVChunkSize` (`attention/scheduler.cuh:101-130`) splits KV only when the tile count is below
  the CTA budget. An 8K chunk has 8192×4/64 = 512 Q tiles × 4 KV heads = 2048 CTAs, so there is **no split**. With chunks of a few hundred
  tokens (our SLO controller can shrink chunks) it splits and pays a merge kernel. The planning cost is CPU work in
  microseconds to milliseconds plus pinned H2D copies (`flashinfer.py:1837-1867`). Against ~1 s A100 steps at 8K chunks that is <1% [EST]. At 8K the
  ragged-vs-paged choice and the `plan()` overhead **do not matter**.
- Workspace: `max(394 MiB, max_num_batched_tokens × num_qo_heads × head_dim × 16 B)` (`flashinfer.py:1282-1305, :106`) = **512 MiB at
  8192**, 1 GiB at 16384. That is GPU memory that would otherwise hold ≈32K FP8 KV tokens.

**(4) Fit with our model in vLLM v0.34.** SM80 ✓, hd256 ✓, GQA 4 ✓ (packed), BF16 KV ✓, **FP8 e4m3 KV ✓** (BF16 compute after repack).
It works with hybrid blocks (1088 = 17 × 64-token kernel pages), prefix caching and chunked prefill. It is the v1.0.2 production path.

**(5) Reported results.** FlashInfer paper: experiments on A100 40GB SXM and H100 80GB SXM. Kernel comparisons say "FlashInfer's kernel
significant outperforms FlashAttention kernels" without per-GPU or hd256 numbers (VERIFIED from the HTML). vLLM integration with FP8
KV (App. G.4, Table 8): median ITL 10.92 ms vs 12.56 ms for vLLM's default e4m3 path. That is decode, GPU unspecified in that table.
**Not reported:** hd256 prefill, SM80 FP8 prefill throughput.
[measured: RTX 5080] same harness, 16-token pages, causal chunk after a prefix (TF/s):

| chunk | prefix | FA2-paged BF16 | FI BF16 | FI FP8 | FP8 slowdown vs FI BF16 |
|---|---|---|---|---|---|
| 2048 | 131072 | 76.8 | 84.3 | 62.3 | 1.35× |
| 8192 | 0 | 83.7 | 91.7 | 68.7 | 1.33× |
| 8192 | 131072 | 86.8 | 94.1 | 69.5 | 1.35× |
| 8192 | 196608 | 86.3 | 94.0 | 69.4 | 1.35× |
| 16384 | 196608 | 88.0 | 95.9 | 72.1 | 1.33× |

The 5080 has hardware FP8 conversion but loses half its occupancy for FP8 (derivation above). The A100 keeps occupancy but converts in
software, so the 1.33-1.35× cannot be carried over to A100. §6.1 gives the A100 bound: **1.15× (smem only) to ≈1.6× (no ALU overlap),
central [EST] 1.3×**. The project sim currently assumes 1.0 (`benchmarks/sim/a100_sim.py:34`).

**(6) Accuracy.** Exact attention over FP8-quantized K/V. The FP8 storage error is the same in every FP8 path, and v1.0.2 already accepted it.

**(7) Compliance.** ALLOWED (attention backend; KV quantization is allowed if accuracy holds).

**(8) Effect [EST].** FI-BF16 e≈0.48 (smem ceiling 67%, 8 warps/SM). FI-FP8 e≈0.48/1.3 ≈ 0.37, so T_attn ≈ 92 s, versus 68 s assumed by the
sim's default constants. Sim (sample-burst, v2): penalty 1.0 → 0.265 QPS; 1.2 → 0.249; 1.35 → 0.238; 1.5 → 0.228. **Each 0.1 of FP8
penalty costs about 2.7% QPS**, so today's real A100 QPS is likely 5-14% below the 0.265 the sim predicts.

**(9) Integration.** It is the current path. A cheap knob is `VLLM_FLASHINFER_WORKSPACE_BUFFER_SIZE` / the workspace estimate. The formula targets an
SM120 failure (`flashinfer.py:1290-1293`), and on SM80 394 MiB may be enough, which would free ≈118 MiB ≈ 7.5K FP8 tokens. Verify that
FlashInfer does not hard-error at 8K/hd256 on SM80 before using it (UNVERIFIED).

---

## 4. Work 3: vLLM's Triton backends on SM80 at hd256 (`TRITON_ATTN` unified attention, `FLEX_ATTENTION`)

**(1) Bibliography.** vLLM's in-tree Triton "unified attention" kernel (`v1/attention/ops/triton_unified_attention.py`), and PyTorch
FlexAttention (Dong et al., *Flex Attention: A Programming Model for Generating Optimized Attention Kernels*, arXiv:2412.05496;
used through `torch.nn.attention.flex_attention`). I read vLLM code only, not the FlexAttention paper.

**(2) Mechanism.** Unified attention: one Triton kernel for prefill, decode and mixed batches. Each program handles
`BLOCK_Q` tokens × `num_queries_per_kv` heads (= BLOCK_M rows) against `TILE_SIZE` KV slots gathered through the block table. A 3D split-KV
variant is used for decode. FlexAttention: a Triton template with a BlockMask (paged, causal) built per batch.

**(3) Implementation (VERIFIED):**
- `BLOCK_M = 16` when `num_queries_per_kv ≤ 16` (`triton_unified_attention.py:1073-1076`). With GQA 4 that means **BLOCK_Q = 4 tokens**. Prefill
  `TILE_SIZE = 32` (`:924-940`). The tuned large-head config (BLOCK_M 32, 8 warps, 2 stages, "~2x faster on B200") applies **only to
  SM100** (`:1086-1096`). SM80 gets Triton's default warps and stages. Each K/V tile is therefore reused by only 16 query rows, 4× fewer
  than FA2/FlashInfer (64), so smem/L2 traffic per FLOP is about 4× higher at hd256.
- FP8 KV: `TritonAttentionImpl.__init__` raises on < SM89 (`triton_attn.py:514-527`). Prefill (non-encoder) uses `unified_attention`
  (`:700`). `context_attention_fwd` is for encoder-only (`:788`).
- FlexAttention: no FP8 KV (`flex_attention.py:96-100`). Kernel block sizes come from `get_kernel_options` (`:1398-1440`), preferred 64,
  limited by the per-block opt-in smem.

**(4) Fit.** TRITON_ATTN: SM80 ✓, hd256 ✓, GQA ✓, BF16 ✓, **FP8 ✗ on SM80**. FLEX: BF16 only. Both work with hybrid models and chunked prefill
in principle. I did not test either.

**(5) Results.** None reported for SM80 hd256 in the code or in sources I read. No measurement exists in `results/`.

**(6) Accuracy.** Exact (BF16).

**(7) Compliance.** ALLOWED.

**(8) Effect [EST].** Slower than FA2 for long prefill at hd256 on SM80. The 4×-smaller query reuse per K/V tile puts them in a lower
roofline class. I expect ≤0.5× FA2's throughput (UNVERIFIED; measure with `attn_prefill_bench.py` before discarding). They are **not candidates**
for HERMES v3. TRITON_ATTN is a correctness fallback for BF16 only.

**(9) Integration.** None needed (selectable with `--attention-backend`).

---

## 5. Work 4 (2025-26 SM80 kernel paper with code): POD-Attention

**Why this one.** Candidates for exact SM80 attention with code: *POD-Attention* (ASPLOS'25: fused prefill+decode, evaluated on A100,
upstreamed into FlashInfer, so present in our local 0.7.3 source); *Lean Attention* (stream-K decode: decode-only, and our decode is small);
FlexAttention, ThunderKittens and TileLang (programming systems, no published SM80 hd256 prefill gain); SageAttention (quantized
QK, i.e. **approximate**, out of scope). POD is the one that is exact, evaluated on A100, has code we can call from vLLM v0.34's dependency,
and targets the mixed prefill+decode batches our SLO controller creates. Its relevance at saturation is limited (see 8).

**(1) Bibliography.** A. K. Kamath, R. Prabhu, J. Mohan, S. Peter, R. Ramjee, A. Panwar, *POD-Attention: Unlocking Full Prefill-Decode
Overlap for Faster LLM Inference*, ASPLOS 2025, arXiv:2410.18038. Code: https://github.com/microsoft/vattention/tree/main/pod_attn
(not read). The upstreamed implementation **read**: FlashInfer 0.7.3 `pod.py` (`PODWithPagedKVCacheWrapper`, `BatchPODWithPagedKVCacheWrapper`)
and `data/include/flashinfer/attention/pod.cuh`.

**(2) Mechanism.** In a hybrid batch, prefill attention is compute-bound and decode attention is memory-bound. Run back to back,
each leaves the other resource idle. POD launches **one kernel** whose CTAs decide at runtime, per SM, whether to do prefill or
decode work ("runtime operation binding"), so both share each SM concurrently. VERIFIED (paper).

**(3) Implementation (VERIFIED in FlashInfer):** `PODWithKVCacheTensorKernel` (`pod.cuh:39ff`). Each CTA reads `%smid` (`:76`), uses
per-SM atomic counters `tbAssign` to pick `op = PREFILL/DECODE` in proportion to the remaining prefill/decode "slots" (`:62-112`), then
maps `linear_bid` to a prefill tile `(bx, kv_head[, chunk])` or a decode tile (`:135-160`). Both sides reuse the FA2-template `KernelTraits`
(`:298-331`). The smem budget for hd256 on A100 gives 2 CTAs/SM and NUM_MMA_KV = 2 (my arithmetic on `:258-297`). The FP8 repack policy in the
POD kernel is not fully clear to me: `prefill.cuh:155-165` says POD "reuse[s] KernelTraits but ha[s] no repack call site" for FP4, while "FP8 keeps
the policy it has always had" (UNVERIFIED for FP8 hd256 on SM80). `PODWithPagedKVCacheWrapper` takes a single prefill request
(`qo_len` scalar, `pod.cuh:53`). The batched variant exists (`pod.py:729`).

**(4) Fit in vLLM v0.34.** **Not wired.** There is no reference to `PODWithPagedKVCacheWrapper` anywhere in the vLLM source (grep). It would hook into
`FlashInferMetadataBuilder.build` (`flashinfer.py:1580ff`; prefill plan at `:1902`, decode at `:1924ff`) and `FlashInferImpl.forward`
(`:2217ff`). SM80 ✓ (paper's hardware), GQA ✓, hd256 and FP8 KV untested by the authors (paper mentions neither). Hybrid model and prefix caching
are unaffected (attention layers only). Chunked prefill is the design target (Sarathi-Serve).

**(5) Reported results.** A100 80GB (Yi-6B on one GPU; 4 KV heads, 32 Q heads), context 4K-20K: attention **up to 59% faster, mean 28%**
than separate optimized kernels. End-to-end **throughput up to 22%** over Sarathi-Serve and up to 27% over vLLM. P99 latency −42% vs vLLM.
VERIFIED (abstract and HTML). **What it does not show:** hd256; FP8 KV; contexts > 32K. The authors say prefill-dominated batches
(high P:D ratio) see "little benefit". Peak gains are at P:D ≈ 12-18. Our saturated steps are 8K prefill tokens + a handful of decodes
(P:D in the thousands).

**(6) Accuracy.** Exact (same math as separate kernels).

**(7) Compliance.** ALLOWED.

**(8) Effect [EST].** Upper bound = hide decode KV reads under prefill compute. Decode KV volume for the sample = Σ_books (out_tokens ×
L_book) × 16 KiB = **36 TB (24 s) at max_tokens**, or ≈13-15 s at realistic outputs (summary ~900, short ~22, the sim's defaults). For BF16 KV it
doubles. Sim with the decode KV cost halved (an optimistic POD): 0.238 → 0.246 (**+3%**, sample-burst). Low value for the saturated case.
It matters more under moderate load, where batches really are mixed.

**(9) Integration cost.** 4-7 days. It needs a new metadata path that plans prefill and decode jointly, CUDA-graph interplay
(FULL_AND_PIECEWISE: decode-only steps run in full graphs, so POD applies only to mixed eager steps), and validation of hd256 + FP8 + 1088 blocks.
Risk is high for the gain. **Not recommended for v3.**

---

## 6. Shared quantitative analysis

### 6.1 Why hd256 on SM80 is capped well below FA2's hdim-128 numbers (smem roofline, [EST] from tile configs above)
A100: 1024 BF16 MAC/clk/SM on tensor cores (312 TF/s ÷ 108 SMs ÷ 1.41 GHz ÷ 2), shared memory 128 B/clk/SM. At hd256 every
FA2-class kernel above is limited to **16 query rows per warp**, because the fp32 O fragment is (rows/warp) × 256 / 32 lanes = 128 registers at 16
rows, and 32 rows would need 256. For an m16n8k16 MMA whose B operand (K for QK^T, V for PV) comes from smem, that is 1/8 B per MAC, i.e.
**128 B/clk at peak tensor rate, which is all of the smem bandwidth.** The Q re-reads and the cp.async K/V writes come on top:

| kernel (A100, hd256) | tile (rows×kv), warps/SM | smem B per CTA-tile | MAC per CTA-tile | smem-bound ceiling |
|---|---|---|---|---|
| FA2 non-paged (`run_mha_fwd_hdim256`) | 128×64, 8 warps, 1 CTA | 64K w + 64K Q + 256K K + 256K V = 640 KiB | 4.19 M | **80%** |
| FA2 paged split-KV (vLLM chunked prefill) | 64×64, 4 warps, 1 CTA | 64K + 32K + 128K + 128K = 352 KiB | 2.10 M | **73%** (plus low occupancy) |
| FlashInfer BF16 paged | 64×32 packed, 2 CTAs × 4 warps | 32K + 32K + 64K + 64K = 192 KiB | 1.05 M | **67%** |
| FlashInfer FP8 paged (repack) | same | 16K cp.async + 16K FP8 read + 32K BF16 write + 160K = 224 KiB | 1.05 M | **57%** |

FP8 also adds ≈2.5 ALU instructions per K/V element in software. Per CTA-tile that is 16,384 elements, ≈1,280 warp-instructions ≈ 640
sub-partition pipe-cycles, against 1,024 tensor cycles. Overlap is limited by the `block.sync()` between repack and MMA. Hence the **1.15×-1.6×**
FP8 penalty range, central 1.3×. Achieved efficiency sits below these ceilings because of softmax, MUFU exp and syncs. FA2 at hdim128 reaches
≈64% causal on A100, VERIFIED, where its ceiling is higher. My central assumptions: **e = 0.55 (FA2 non-paged), 0.45 (FA2 paged), 0.48 (FI BF16),
0.37 (FI FP8)**. All UNVERIFIED on A100.

### 6.2 Attention time for the sample's unique prefill [EST]
Unique prefixes (shared prefix per book, `results/workload_analysis/official_sample.json`): 208,446 / 179,841 / 144,409 / 120,621 /
117,509 / 105,005 / 99,983 / 76,112 / 73,700 / 71,024, totalling 1,196,650 tokens. The question suffixes are ≤ 317 tokens and are ignored.
FLOP_attn = Σ 131072 · L²/2 = **10.64 PFLOP** (linear layers 16.51 PFLOP). Attention is 25% (71K book) to 50% (208K book) of each book's FLOPs.
T_attn = 34.1 s / e:

| path | e | T_attn |
|---|---|---|
| FA2 paged, BF16 KV | 0.45 | 75.8 s |
| FlashInfer, BF16 KV | 0.50 | 68.2 s |
| FlashInfer, FP8 KV (penalty 1.15 / 1.35) | 0.43 / 0.37 | 78.4 / 92.0 s |
| **SEG-FA2: FP8 store, dequant to BF16 scratch, FA2 non-paged** | 0.55-0.57 (incl. ~2% dequant) | **≈60 s** |

QPS model: QPS = N / (T_total − ΔT_attn), with ΔT_attn = 34.1 s × (1/e_old − 1/e_new). FI-FP8 (central) → SEG-FA2: ΔT ≈ 30 s. The project's
discrete-step sim (`benchmarks/sim/hard_sim.py`, v2 policy, unchanged except the cost constants; my driver is in the scratchpad, not in the repo):

| scenario | A: FI-FP8 (e .48, pen 1.3) | B: SEG-FA2 (e .55, −20K tokens scratch) | C: SEG + FI ragged BF16 (e .48) | D: BF16 KV + FA2 paged (e .45, 237K pool) |
|---|---|---|---|---|
| sample-burst | 0.238 | **0.268 (+12.5%)** | 0.257 (+8%) | 0.199 (−16%) |
| dist20-burst | 0.196 | **0.224 (+14%)** | 0.214 (+9%) | infeasible (pool) |
| long10-burst | 0.115 | **0.135 (+18%)** | 0.128 (+11%) | infeasible (pool) |

The sim's own fixed constants (gemm 0.70, GDN 10 µs/token, bandwidth 1.3 TB/s) are themselves estimates. Only the **relative** column-to-column change is meaningful.

### 6.3 Chunk size: 8K vs 16K vs 32K
- FLOPs: identical. Chunking changes only re-reads. The minimum re-read (each chunk reads all earlier K/V once) is Σ_chunks prior tokens
  × 32 KiB (BF16) = 9.8 M tokens × 32 KiB = 0.3 TB at C=8K (0.2 s); 2K: 1.3 TB; 16K: 0.16 TB. Without L2 reuse every Q-tile CTA would
  stream K/V itself, 16 MiB × Σctx ≈ 160 TB at 8K, which would be fatal. Grid order (m-block fastest) keeps all co-resident CTAs on the same
  head and K/V position, so L2 serves them and HBM traffic is about one read per wave (≈19 waves/layer/chunk), ≈1-1.5 TB in total and independent
  of C [EST]. Chunk size is **not** an attention-bandwidth lever at ≥2K.
- Kernel efficiency [measured: RTX 5080]: FI-BF16 at 2K → 8K → 16K is 84.3 → 94.1 → 95.5 TF/s (prefix 131K). FA2-paged 76.8 → 86.8 → 88.2.
  8K → 16K gains ≈1.5%.
- Memory: activations at 8K are 0.75 GiB allocated / 1.41 GiB reserved [measured: RTX 5080, docs/model_analysis.md]. Roughly linear in C, so
  16K adds ≈0.75-1.4 GiB, and the FlashInfer workspace grows from 512 MiB to 1 GiB. Total **+1.25-1.9 GiB = −82K to −125K FP8 tokens** of KV pool;
  32K costs twice that. Sim (pool −82K, no speed credit): 0.238 → 0.226 (**−5%**). The speed credit at 16K is ≈+1.5% of attention time
  ≈ +0.5% QPS. **Net negative. Keep max_num_batched_tokens = 8192.**
- Small chunks hurt. When S6 shrinks prefill chunks, 2K costs ≈10% attention efficiency on the 5080. FA2-paged at C=512 launches 8 × 16 = 128 CTAs on
  108 SMs at 1 CTA/SM, i.e. 2 waves at 59% wave efficiency [EST]. FlashInfer would split-KV instead. Worth knowing for the SLO controller's cost model.

### 6.4 BF16 KV under the 24 GiB cap (embedding on host)
- Analytic pool (`src/hermes/memory/budget.py`, 8 GDN slots): at 24.0 GiB, 237,010 tokens (runtime overhead 1.6 GiB), 220,626 (2.1), 204,242 (2.6).
  At our real budget of 22.8 GiB (margin 1.2): **197,688 / 181,304 / 164,920**. FP8: 474K / 395K at the same points.
- Book 14 needs 208,710 + 1,200 (max_tokens) = 209,910 tokens, plus align-mode GDN checkpoints of ≈1.5K BF16 tokens each.
  **BF16 fits only at zero safety margin and optimistic overhead.** FA2 would save the 0.5 GiB FlashInfer workspace (+16K BF16 tokens), which is
  still not enough under the margin.
- Concurrency: with BF16, a resident 209K book blocks every other book (pool − 210K ≈ 27K). Its summary decode (~900-1200 tokens,
  memory-bound) cannot overlap another book's prefill. Decode KV reads also double (13-15 s → 26-30 s realistic; 24 → 48 s at max_tokens).
  The sim gives 0.199 vs 0.238. **BF16 KV is rejected.** The FA2 kernel quality can be had without BF16 storage (§7).

---

## 7. Proposed build: SEG-FA2 (FP8 storage, BF16 compute with FA2's tuned non-paged hd256 kernel)

Design. Exact; all hooks are in the vLLM v0.34 source. A custom backend is registered from our plugin with
`@register_backend(AttentionBackendEnum.CUSTOM)` (`v1/attention/backends/registry.py:355-390`), subclassing `FlashInferBackend`
so the KV layout, FP8 write path and decode wrappers stay unchanged.
1. Decode tokens: unchanged FlashInfer decode wrapper (full CUDA graphs keep working).
2. Prefill request with context P and chunk C, per layer:
   - **In-chunk part:** FA2 non-paged varlen, causal, on the chunk's own K/V (contiguous). The `run_mha_fwd_hdim256` 128×64/8-warp kernel is chosen
     automatically on A100 (`flash_fwd_launch_template.h:313-316`). These tokens can be read either from the FP8 cache, which is bit-identical to today,
     or as the pre-quantization BF16 projections, which are closer to the BF16 reference.
   - **Context part:** loop over segments of S = 16K-32K cached tokens. A Triton kernel gathers the pages through the block table and
     dequantizes FP8 to a contiguous BF16 scratch buffer `[S, 4, 256]` for K and for V (S=32K: 128 MiB). Then FA2 non-paged varlen, **non-causal**,
     returns `(out, lse)`.
   - Merge partial results exactly with LSE rescaling in fp32. vLLM already has `merge_attn_states` (`v1/attention/ops/merge_attn_states.py:71`),
     and the FA backend's DCP path uses the same context/query split pattern (`_forward_with_dcp`, `flash_attn.py:1501ff`).
3. Extra GPU memory ≈ scratch (128 MiB) + fp32 accumulator (8192×16×256×4 = 128 MiB) + one partial output (64 MiB) ≈ 0.3 GiB ≈ 20K FP8 tokens.
   The FlashInfer prefill workspace could shrink in exchange.
4. Dequant traffic: Σ over chunks of ctx × 2048 elements × ~5 B × 8 layers ≈ 0.8 TB for the sample, ≈0.5 s ≈ 1% of T_attn [EST].

Expected effect [EST]: +12.5% (sample-burst), +14 to 18% (heavier mixes) if FA2 non-paged reaches e≈0.55 on A100. If it only matches FlashInfer
BF16 (e≈0.48), then variant **C** applies (same dequant, FlashInfer *ragged* BF16 kernel): +8 to 11%. If the A100 FP8 penalty is really only
≈1.1, the gain shrinks to ≈+3 to 6%. Compliance: **ALLOWED**: a custom attention kernel path with the same FP8 KV storage, exact math, and no change
to inputs or outputs.

---

## 8. Top recommendations for HERMES v3 (ranked)

1. **SEG-FA2 / SEG-FI: decouple FP8 KV storage from BF16 attention compute** (§7).
   - Gain [EST]: +8 to 18% QPS at saturation (sim); the gain grows with context length (long10-burst +18%).
   - Risk: medium. The kernel speed on A100 is unmeasured, and there is new code in the attention path. Mitigate with recommendation 2.
   - Cost: 3-5 days (Triton gather-dequant kernel, custom backend, LSE merge, tests).
   - Without an A100:
     - (a) Correctness on the 5080: max-abs error vs the FlashInfer FP8 path per layer, then ROUGE on 6 official requests against the BF16 reference with `gates.py`.
     - (b) The dequant+merge overhead fraction on the 5080, which is architecture-agnostic in byte terms.
     - (c) Optional proxy for the A100 software-conversion cost: JIT FlashInfer as compute_80 PTX on the 5080, so `__CUDA_ARCH__=800` selects
       `fast_dequant_f8f16x4`, and compare with the native build. Feasibility UNVERIFIED.
   - Compliance: ALLOWED.
2. **Self-tuning at server start (backend autotune on the evaluator's GPU).** During warmup, before the readiness probe passes, time 3 shapes
   (C=8192 at P = 32K/128K/200K) for {FlashInfer-FP8 paged, SEG-FA2, SEG-FI-ragged} and pick the fastest. This turns the "no A100 access"
   problem into a decision the A100 makes itself.
   - Gain: makes sure recommendation 1 never regresses.
   - Cost: ~1 day. It is ≈2-3 s of warmup and adds no score-time cost if done before ready.
   - Compliance: ALLOWED (backend choice; no prompt or output change).
   - Risk: low. Startup-time rules should be checked against `docs/competition_rules.md` (UNVERIFIED here).
3. **Keep FP8 KV and 8192-token chunks; do not switch to BF16 KV or larger chunks** (§6.3-6.4).
   - Gain: avoids −5% (16K chunks) and −16% to infeasible (BF16 KV).
   - Cost: 0.
   - Also update the sim/controller cost model: set `fp8_attn_penalty` ≈ 1.3 (A100 central [EST]) and model small-chunk attention efficiency loss
     (≈−10% at 2K [measured: RTX 5080]) so S6 does not over-shrink chunks at saturation.
   - Measure: sim only.
4. (Small) **Trim the FlashInfer prefill workspace on SM80** from 512 MiB to 394 MiB, or less with SEG-FA2 since FlashInfer prefill is bypassed.
   - Gain: ≈7.5K-32K FP8 tokens of pool, ≈+0.5-2% in memory-bound mixes [EST].
   - Cost: hours, plus a check that FlashInfer does not hard-error on SM80 (UNVERIFIED).
5. (Not now) **POD-Attention** for mixed batches.
   - Gain: +3% at saturation [EST]; more at moderate load.
   - Cost: 4-7 days, high risk (no vLLM wiring, hd256/FP8 untested).
   - Revisit only if the private scenarios turn out to be decode-heavy.

## 9. Could not verify
- Which flash-attention fork commit `_vllm_fa2_C.abi3.so` in v0.34.0 was built from. The tile configs were read at fork `main` cb32b88.
- Achieved TF/s of any hd256 attention kernel on A100. The FA2 paper reports hdim 64/128 only, and FlashInfer reports no hd256 SM80 prefill numbers.
  All A100 efficiencies here (0.37-0.57) are [EST] from smem-roofline ceilings, not measurements.
- The actual A100 FP8 penalty of FlashInfer's repack path (bracketed 1.15-1.6× by analysis; 1.33-1.36× measured on SM120 under different tiling).
- That 394 MiB of FlashInfer workspace suffices on SM80 at 8K/hd256.
- POD's FP8 repack behaviour at hd256, and whether its smem budget (marked "TODO fix" in `pod.cuh:258-297`) is valid for FP8 at hd256 on SM80.
- Triton unified attention and FlexAttention speed at hd256 on SM80 (no measurement exists).
- Whether competition startup/warmup time is excluded from scoring (needed for recommendation 2).

Sources: [FA2 paper](https://arxiv.org/abs/2307.08691) · [FlashInfer paper](https://arxiv.org/abs/2501.01005) ·
[POD-Attention paper](https://arxiv.org/abs/2410.18038) · [POD code](https://github.com/microsoft/vattention/tree/main/pod_attn) ·
[vllm-project/flash-attention](https://github.com/vllm-project/flash-attention) · [FlashInfer](https://github.com/flashinfer-ai/flashinfer)

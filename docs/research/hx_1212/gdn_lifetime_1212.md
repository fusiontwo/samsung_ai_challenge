# Allocation lifetime of one 8192-token prefill step: Qwen3.5-9B in `hermes:v1.3.6-rc11-ws` (vLLM 0.34, SM80)

Every byte count below is a **MODEL**: static analysis of the image's source, read CPU-only with `docker run --rm --entrypoint /bin/sh`. No GPU was touched and nothing was modified. Where measured A100 log lines are cited, they come from `results/a100pod/**` server logs. MiB = 2^20 B. T = 8192 rows. A bf16 [T, w] tensor = w/64 MiB.
The model script is `/tmp/claude-1000/s/949097041739/scratchpad/model/lifetime.py`, and its combination table is `/tmp/claude-1000/s/949097041739/scratchpad/model/combos.txt`.
Paths without a prefix are under `/usr/local/lib/python3.12/dist-packages/` in the image.

## 0. Execution context (what the measured number actually measures)

- **Eager PyTorch, no inductor.** `vllm/models/qwen3_5/__init__.py` routes CUDA to `vllm/models/qwen3_5/nvidia/model.py`. In that file, `Qwen3_5Model` has no `@support_torch_compile` decorator ("eager + breakable CUDA-graph"). CUDA graphs cover only capture sizes ≤ 64 tokens, so an 8192-token prefill runs eagerly through the caching allocator. Python object lifetime therefore equals buffer lifetime. Neither inductor buffers nor graph pools are involved.
- **GDN prefill backend on SM80 = Triton/FLA.** `_resolve_gdn_prefill_backend` (`vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py:187`) selects FlashInfer only on SM90, SM10x or SM12x with CUDA ≥ 13. The plugin's `HERMES_GDN_FI_SM80` defaults to 0 and is not set in `configs/production/submission.yaml`. A100 logs show 276× "Using Triton/FLA GDN prefill kernel". The **dev RTX 5080 uses FlashInfer**: the image ships torch 2.14.0+cu130, and the dev log `results/dev/20261212-ws-mem/a.server.log` says "Using FlashInfer GDN prefill kernel".
- **The residual stream is not transient.** `enable_prompt_embeds: true` creates a persistent `inputs_embeds` buffer [max_num_tokens, 4096] (`vllm/v1/worker/gpu/model_states/default.py:47`). EMB-SO's staging copy (64 MiB) is copied into that buffer and freed before the forward starts (`default.py:121-123`). Layer 0 then uses the buffer as `residual`, and `gemma_fused_add_rmsnorm` mutates it in place in every later layer (`model.py:207-211, 238-239`).
- **What the KV sizing measures.** The measurement is `allocated.peak - allocated.current` over the sizing step (`vllm/v1/worker/gpu/warmup.py:453` `_measure_sizing_step`, `vllm/v1/worker/extensible_kv_cache.py:268`). The KV pool keeps `max(peak, reserve growth)` free (`extensible_kv_cache.py:592-617`). The sizing step is built by `run_mixed_prefill_decode_warmup` (`warmup.py:168`):
  - It contains **one decode request carrying 1 draft (ngram k=1) plus one prefill of about 8,188 tokens**, with no prompt logprobs (`max_logprobs: 0`).
  - In the GDN metadata, any decode row counts as a spec row (`vllm/v1/attention/backends/gdn_attn.py:359`: `num_decode_draft_tokens >= 0`). So the sizing step, and **every serving step where a prefill runs beside at least one live decode**, takes the spec path. That path makes an extra `index_select` copy of the qkv rows. Below, this case is "S"; a step with prefill rows only is "P".
- **Plugin patches that do not touch this path.** GDN-BV8 is decode only. `final_layer_rows` turns itself off when `speculative_config` is set. LL-DCE (pth) changes only last-layer attention FLOPs. tune-T and FI-SM80 are both off.

## 1. Live tensors of one GDN layer (24 of 32 layers), T = 8192, one prefill sequence (NT = 128 chunks of 64)

`G` = `vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py`. `F/` = `vllm/third_party/flash_linear_attention/ops/`.

| tensor | shape, dtype | MiB | allocated at | dead after (last use) | actually freed |
|---|---|---|---|---|---|
| x = normed layer input | [T,4096] bf16 | 64 | previous layer's MLP output, normed in place (`model.py:239`); layer 0: `gemma_rmsnorm` (`:207`) | `in_proj_ba` (`G:1316`) | at layer return: held by the model loop (`model.py:586`), `nn.Module.__call__` kwargs, the decoder frame and `forward_cuda` |
| mixed_qkvz | [T,12288] bf16 | 192 | `in_proj_qkvz` (`G:1315`) | qkv part: conv (P) or `index_select` (S). z part (strided view): gated norm (`G:1400`) | end of `forward_cuda` |
| ba | [T,64] bf16 | 1 | `G:1316` | `fused_post_conv_prep` | end of `forward_cuda` |
| core_attn_out | [T,32,128] bf16 | 64 | `G:1377` (empty, written only at the end, `G:2108-2115`) | `out_proj` | end of `forward_cuda` |
| E: `mixed_qkv_non_spec` = `index_select` (S only) | [T,8192] bf16 | 128 | `G:1849` | `causal_conv1d_fn` | end of `_forward_core` (held by `conv_input_non_spec` `G:1874`, used only by FlashInfer, and by `mixed_qkv_non_spec_T` `G:1877`) |
| F: conv output | [T,8192] bf16 (out = `empty_like(x)`, `vllm/model_executor/layers/mamba/ops/causal_conv1d.py:575`) | 128 | `G:1880` | `fused_post_conv_prep` (`G:1943`) | end of `_forward_core` (`mixed_qkv_non_spec`, `conv_output_prefill`) |
| a/b non-spec copies (S) | 2×[T,32] bf16 | 1 | `G:1922` | post-conv prep | end of `_forward_core` |
| q, k | [T,16,128] bf16 each | 32+32 | `F/fused_gdn_prefill_post_conv.py:211-212` | `chunk_fwd_o` | end of `_forward_core` |
| v | [T,32,128] bf16 | 64 | `:213` | `recompute_w_u` | end of `_forward_core` |
| g, beta | [T,32] fp32 each | 1+1 | `:214-215` | cumsum / w,u | end of `_forward_core` |
| initial_state | [N,32,128,128] fp32 | 2/seq | `vllm/model_executor/layers/mamba/ops/gather_initial_states.py:63` (`G:2052`) | fwd_h | end of `_forward_core` |
| **FLA internals** (`F/chunk.py:23-86`, backend `forward_native`) | | | | | |
| g_cumsum | [1,T,32] fp32 | 1 | `F/cumsum.py:153` (`chunk.py:37`) | fwd_o | FLA return |
| A = β·KKᵀ | [1,T,32,64] **fp32** | 64 | `F/chunk_scaled_dot_kkt.py:156` (`chunk.py:41`) | solve_tril | rebinding at `chunk.py:49` |
| Ai = (I+A)⁻¹ | [1,T,32,64] bf16 | 32 | `F/solve_tril.py:495` | `recompute_w_u` | FLA return (returned in a tuple, then ignored) |
| w | [1,T,32,128] bf16 | 64 | `F/wy_fast.py:119` | fwd_h | FLA return |
| u | [1,T,32,128] bf16 | 64 | `F/wy_fast.py:118` | fwd_h | FLA return |
| h (per-chunk states) | [1,NT,32,128,128] bf16 | 128 | `F/chunk_delta_h.py:313` | fwd_o | FLA return |
| final_state | [N,32,128,128] fp32 | 2/seq | `F/chunk_delta_h.py:315` | `scatter_states` | end of `_forward_core` |
| v_new | [1,T,32,128] bf16 | 64 | `F/chunk_delta_h.py:318` | fwd_o | FLA return |
| o (FLA output) | [1,T,32,128] bf16 | 64 | `F/chunk_o.py:165` (`_forward_core` passes no `core_attn_out`) | copy into core_attn_out (`G:2108-2115`) | end of `_forward_core` |
| out_proj output | [T,4096] bf16 | 64 | `G:1412` | next norm (in place) | becomes the next layer's x |

Chunk size is `FLA_CHUNK_SIZE = 64` (`F/utils.py:32`). Autotune keys contain no T (`H, K, V, BT`), so autotuning happens during warm-up and nothing autotunes inside the sizing step. `input_guard` makes no copies because every input is already contiguous.

**Phase sums, GDN layer (MODEL):**

| phase | S: prefill + decode rows (the sizing step) | P: prefill only |
|---|---|---|
| in_proj_qkvz / ba | 256 / 257 | 256 / 257 |
| + core_attn_out | 321 | 321 |
| + index_select E | 449 | n/a |
| causal_conv1d_fn (+F) | 577 | 449 |
| fused_post_conv_prep (+q,k,v,g,β) | 708 | 579 |
| FLA kkt (A fp32) / solve_tril (+Ai) | 775 / 807 | 646 / 678 |
| FLA recompute_w_u (A fp32 gone, +w,u) | 871 | 742 |
| FLA fwd_h (+h, v_new, final_state) | 1065 | 936 |
| **FLA chunk_fwd_o (+o)** | **1129** | **1000** |
| out_proj | 385 | 385 |

## 2. MLP and full-attention layers (MODEL)

- **MLP** (`vllm/model_executor/models/qwen2_moe.py:116-124`). Live tensors: x 64 (still held by the model loop) + MLP input 64 + gate_up [T,24576] 384 (`gate_up` stays bound while `down_proj` runs) + SiLU·mul [T,12288] 192 (`vllm/model_executor/layers/activation.py:149`) + down output 64. That is **768 MiB at down_proj**, and 704 at silu_and_mul.
- **Full attention** (`qwen3_next.py:475-493`, 8 layers). Live tensors: x 64 + qkv [T,10240] 160 + q 64 + k 16 + gate 64 (`fused_qk_rmsnorm_rope_gate`) + attention output 64 + the rc11 per-call SEG-FA2 scratch (≈0.29 GiB, your figure). That is **≈729 MiB**, then 496 and 560. This is the least certain number: I did not audit the pth_seg internals beyond the scratch. It agrees with your finding that the per-call scratch did not raise the peak.
- After the forward: final hidden 64 MiB plus logits for about 4 rows [4, 248320] fp32 (≈4 MiB). This is far below the GDN peak.

## 3. The peak, and how it compares with the measurements

**The step peak is inside every GDN layer at FLA `chunk_fwd_o` (`F/chunk.py:72` → `F/chunk_o.py:165`): 1129 MiB in the S case and 1000 MiB in the P case.** At that moment, 544 MiB of the live bytes are already dead: x 64, E 128, F 128, v 64, Ai 32, w 64, u 64.

The model reproduces every A100 sizing line found in `results/a100pod`. The counts below are logs grouped by peak value and config:

| measured (log) | config | model |
|---|---|---|
| **1.1 GiB** (36 ngram and 4 MTP logs, 8192) | spec decoding: the S path | 1129 MiB = 1.10 GiB |
| **0.98 GiB** (132 logs, 8192, no spec) | the decode row is a plain decode (`split_non_spec`): no E | 1000 MiB = 0.98 GiB |
| **0.49 GiB** (2 logs, max_num_batched_tokens 4096) | everything scales with T | 500 MiB = 0.49 GiB |
| **0.75 GiB** (4 logs, `HERMES_GDN_FI_SM80=1`, FlashInfer GDN on the A100) | the FLA intermediates are gone, so the MLP binds | MLP 768 MiB = 0.75 GiB |
| dev RTX 5080 **0.76 GiB** (FlashInfer, cu130, 8192, ngram) | S path without FLA internals: 710 + FlashInfer o 64 ≈ 774 MiB, with the MLP at 768 | 0.75-0.76 GiB |

So the 1.10 vs 0.76 GiB gap is not caused by inductor, the logits, the sampler, LL-DCE or residual copies. It is (a) FLA's materialised WY and chunk-state tensors (A, Ai, w, u, h, v_new, o: up to 419 MiB, which FlashInfer does not materialise) and (b) the S-path `index_select` copy (128 MiB). The 1.08 GiB of reserve growth on the A100 tracks the allocated peak (expandable segments, little fragmentation).

The sizing step has a blind spot: it measures **one** prefill sequence. Each extra prefill sequence in a real step adds about 5 MiB at the GDN peak (initial and final fp32 state, 2+2 MiB, plus one h chunk). That is up to about +75 MiB at 16 sequences (MODEL), which the sizing step does not see. This is presumably inside the 1.7 GiB HERMES margin, but unverified.

## 4. Exact candidates (same kernels, same shapes, same values; only lifetimes change)

Bytes are those saved **at the step peak** in the S case (the case that sizes the KV pool), after the next-highest phase takes over. Block conversion: 17.25 MiB per block (dev log: 2.83 GiB / 168 blocks; A100: 4.6 GiB / 273). Values come from `lifetime.py`.

| id | change (all via source-rewrite patches in the plugin, like `gdn_bv8.py`) | GDN S-peak alone | risk |
|---|---|---|---|
| C1 | `_forward_core`, after `causal_conv1d_fn` (`G:1880`): `del mixed_qkv_non_spec_T`; `conv_input_non_spec = None` unless backend == flashinfer. Frees E. | −128 (S only) | low: Python lifetime only |
| C2 | after `fused_post_conv_prep` (`G:1943`): `conv_output_prefill = mixed_qkv_non_spec = None` when not `split_non_spec`. Frees F. | −128 (S and P) | low |
| C4 | `F/chunk.py chunk_gated_delta_rule_fwd`: `del A` after `recompute_w_u`; `del w, u` after `fwd_h`; return `None` for A (`forward` ignores it; `SUPPRESS_LEVEL` = 0). The peak moves to fwd_h. | −96 | low |
| C3 | free x after the in-projections. Patch the `Qwen3_5Model.forward` loop (`model.py:586`), `Qwen3_5DecoderLayer.forward` (`:399`), `forward_cuda` and the attention forward to pass x in a one-element box and drop it after `in_proj_ba` / `qkv_proj`, on the eager path only (not during capture). | −64 (GDN, MLP and attention alike) | medium: four overrides, still exact |
| C7 | allocate `core_attn_out` after the FLA call, not before (`G:1377`). Needs a direct `self._forward_core` call that returns the output on the eager prefill path, bypassing the `torch.ops` custom op (its arguments are preallocated and mutated). | −64 | medium |
| C6 | `z_c = z.contiguous()` (64 MiB copy), then release `mixed_qkvz` once the qkv part is consumed (S: after E; P: after the conv). Needs the same direct call as C7, because the dispatcher holds its arguments. The gated-norm kernel takes the z stride at runtime (12288 → 4096, both multiples of 16). | −128 (+1 copy per layer, about 2 ms per 8K step) | medium |
| M2 | `qwen2_moe.py:118`: `del gate_up` before `down_proj`. MLP 768 → 704. | 0 now (counts only once GDN < 768) | trivial |
| M3 | free the MLP input after the gate_up GEMM (box, like C3). MLP → 640 / 576. | 0 (attention binds) | medium |
| C5 | in-place FLA chain v→u→v_new→o (`wy_fast.py:79/82`, `chunk_delta_h.py:177/182`, `chunk_o.py:130/135`: each program loads its own tile before it stores into the same tile). Requires a guard: use it only when the Triton autotune cache already holds the key, because benchmarking on aliased buffers corrupts the output. | −128 at fwd_h | medium; **not at the peak** in any package below |

**Packages (step peak = max of GDN-S, MLP and attention):**

| package | GDN-S / MLP / attention | step peak | saved | KV blocks (≈ tokens) |
|---|---|---|---|---|
| current | 1129 / 768 / 729 | 1129 (GDN fwd_o) | 0 | 0 |
| **A = C1+C2+C4** (three small rewrites inside vLLM functions) | 777 / 768 / 729 | 777 (GDN fwd_h; MLP 9 MiB behind) | **352 MiB** | **≈20 (≈22K tokens; about +7.5% on the A100's 273 blocks)** |
| A + C7 (or C6) | 713 / 768 / 729 | 768 (MLP) | 361 | ≈21 |
| A + C7 + M2 | 713 / 704 / 729 | 729 (attention) | 400 | ≈23 |
| **A + C3 + C7 + M2** | 649 / 640 / 665 | 665 (attention scratch) | **464 MiB** | **≈27 (≈29K tokens)** |
| + C6 / C5 / M3 | ≤585 / 576 / 665 | 665 | 464 | no change |

Package A's 0.34 GiB is the same as the +0.34 GiB point of your memory-partitioning replay.

**Savings that do NOT count (not at the peak):**
- M2 or M3 alone, or anything in the MLP while GDN ≥ 768.
- C5 in every package listed, because the MLP or attention binds first.
- C6 on top of C7, and M3 on top of package A+C3+C7+M2, once attention binds.
- Passing `core_attn_out` into FLA (saves 64 at fwd_o only; after C4 the GDN peak is at fwd_h).
- EMB-SO staging (freed before the forward).
- Logits and the sampler (after the forward).
- The residual (a persistent buffer).
- Any attention-layer change before the GDN and MLP fixes.

Beyond about 665 MiB, the attention-layer transient (the per-call scratch) sets the floor.

**Excluded (not exact, or not allowed by your rule):**
- Token-chunking the MLP gate_up and down: GEMM M changes. **Not allowed.**
- Splitting `in_proj_qkvz` into qkv and z GEMMs: GEMM N changes. **Not allowed.**
- In-place causal conv: each token reads 3 earlier tokens across tiles, so this is unsafe.
- SiLU·mul written into gate_up's first half plus `down_proj` with lda 24576: changes the cuBLAS operand layout and heuristics, so bit equality is not guaranteed.
- FlashInfer SM80 GDN (`HERMES_GDN_FI_SM80`): measured 0.75 GiB on the A100, but the summation order differs.
- FLA time-slicing at 64-token boundaries with fp32 state carry: exact on paper, but it changes launch grids and per-call T, and C4 already covers most of the gain.

## 5. How to verify (when the dev GPU is free; not done here)

1. Run the bit-identity check in the style of the repo tests: an 8192-token prefill step with and without C1+C2+C4, then `torch.equal` on the logits and on the final GDN conv and SSM states.
2. Read the sizing line "allocated at peak". The MODEL predicts 0.76 GiB for package A, against 1.10 now, on the A100 Triton/FLA path.
3. On the dev GPU (FlashInfer path), the MODEL predicts no change in the measured peak from C1+C2 (FlashInfer S 774 → about 518, but the MLP at 768 then binds). That means **the dev GPU cannot demonstrate the A100 gain**. Test the FLA path there by forcing `gdn_prefill_backend=triton` through `additional_config`.

## 6. First measurement (dev RTX 5080, FUNCTIONAL, 2026-12-12 ~21:00 KST)
`tests/correctness/test_gdn_lifetime.py` in `hermes:v1.3.6-rc11-ws` (PYTHONPATH = this branch): rewrites apply and
compile; C4 alone on the FLA call (HV 32, K = V = 128): outputs and final states bit-identical, allocator peak of the
call 421.0 -> 325.0 MiB (one 8192-token sequence) and 431.0 -> 335.0 MiB (varlen 7000 + 1100 + 92): -96 MiB, as the
MODEL says. C1 / C2 and the step-level "allocated at peak" on the A100 Triton/FLA path: NOT MEASURED. Not in any
candidate (research branch `research/hx-gdn-lifetime-1212`, flag `HERMES_GDN_LIFETIME`, default off).

## 7. Server A/B on the dev GPU with the A100 path forced (RTX 5080, FUNCTIONAL, 2026-12-12 21:06 KST)
`scripts/dev/gl_mem_compare.sh hermes:v1.3.6-rc11-ws` with this branch's plugin source (PYTHONPATH), configs
`dev_gl_{a,b}` (11 GiB cap, 131K context, `additional_config.gdn_prefill_backend: triton`), another project's
process (2.7 GB) on the card. Results in `results/dev/20261212-gl-mem/`.

| arm | transient kept (allocated at peak / reserve growth) | KV blocks | tokens | outputs |
|---|---|---:|---:|---|
| a: rc11-workspace | 1.1 GiB (1.1 / 1.1) | 172 | 173,418 | reference |
| b: + GDN-LIFETIME (C1 C2 C4) | 0.83 GiB (**0.76** / 0.83) | **189** | 190,558 | long x2 and short identical |

Arm a reproduces the A100 sizing line exactly (1.1 GiB at peak), so the forced FLA path is the A100's; arm b lands on
the MODEL's 0.76 GiB. Serving NVML peak 10,478 -> 10,606 MiB (+128 MiB; the pool grew by 17 blocks): under the cap.
A100: q81 (pod 5m3kblw5crw7p1, created 21:06:58 KST).

## 8. Package B, first step: C7 + M2 (dev, FLA forced, FUNCTIONAL, 21:13 KST)
`HERMES_GDN_LIFETIME_B=1` (C7: eager prefill steps pass a 0-row placeholder through the packed GDN op; `_forward_core`
allocates core_attn_out (zeros, as before) at the merge, after FLA) + `HERMES_GDN_LIFETIME_M2=1`; arm `dev_gl_c`,
results `results/dev/20261212-gl-mem-c/`.

| arm | allocated at peak | torch reservation growth | kept | KV blocks | outputs vs package A |
|---|---:|---:|---:|---:|---|
| a: rc11 | 1.10 GiB | 1.10 | 1.10 | 172 | - |
| b: package A | 0.76 | 0.83 | 0.83 | 189 | identical to a |
| c: A + C7 + M2 | **0.70** | **0.83** | 0.83 | **189** | identical |

**Finding:** after package A the KV pool is no longer bounded by live bytes. vLLM keeps
`max(allocated peak, reserved growth)` free, and the reserved growth of the sizing step (`_measure_sizing_step`: peak
reserved from an emptied cache, fragmentation included) stays at 0.83 GiB. C7 + M2 cut 60 MiB of live peak (MODEL
said 48-64) and convert none of it into pages. Further live-byte cuts (C3, C6, M3) will not either, until the
allocator high-water mark comes down: a lifetime-planned transient arena (fixed offsets per op, one reservation) or an
allocation order that lets the 384 MiB gate_up reuse the GDN holes. C7 / M2 stay off (correct, no gain); rc12 carries
package A only.

## 9. Where the 0.83 GiB reserved growth comes from (dev, package A, MEASURED allocator trace, 21:35 KST)
`HERMES_SIZING_SNAPSHOT` on `dev_gl_snap` (= package A, FLA forced); `benchmarks/analysis/sizing_snapshot.py`,
raw `results/dev/20261212-sizing-snap/snap.1.pickle`. The sizing step empties the cache (802 MiB unmapped), then maps
846 MiB (= the logged 0.83 GiB): 806 MiB during the first GDN layer (maps follow the allocations: EMB-SO input 64,
mixed_qkvz 192, conv 128, FLA h 128 + v_new 64 ...; allocated peak 778 MiB = the logged 0.76 GiB), and a last 40 MiB
when the MLP's 384 MiB gate_up output (`cuda_unquantized_gemm`) found no contiguous free range while only 128 MiB was
live. Reserved growth - allocated peak = 68 MiB of fragmentation, all at gate_up. The MLP phase itself holds
gate_up 384 + SiLU output 192 + input 128 = 704 MiB at the SiLU; so live-byte cuts below ~0.70 GiB (C7, M2, C3) do not
lower the reservation unless the 384 + 192 MiB MLP pair is placed in one planned range (arena / allocation order).
Next: a planned transient arena for the step (offsets from the lifetime table, one reservation), MODEL floor
~0.70 GiB -> ~+8 blocks over package A.

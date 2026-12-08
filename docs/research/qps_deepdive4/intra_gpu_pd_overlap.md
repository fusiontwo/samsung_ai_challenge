# Intra-GPU prefill/decode overlap (idea I-05): survey, SM80 feasibility, vLLM v0.34 engineering (deep-dive 4)

Written 2026-12-08. Question: can decode steps run beside the long-document prefill chunk on one A100 instead of between
chunks? Our step traces show decode-only steps take 24-39% of wall time.

Labels: **VERIFIED** = read in code, a PR, or the paper/docs. **[EST]** = my arithmetic from stated inputs.
**NOT FOUND** = searched, no evidence. **UNVERIFIED** = recalled, not re-checked this session.

Sources: vLLM v0.34.0 (`~/src-cache/vllm-v0.34.0`), SGLang PRs and source via `gh` (including the tree before #43898),
vLLM draft PR #71544, NVIDIA CUDA 13.4 docs, and the papers in §7.

## 0. Bottom line

1. **Plain streams will not overlap.** Stream priority only reorders CTAs not yet started; no CTA preemption. A decode GEMV
   grid spans every SM, so with priority it takes each SM as a prefill CTA retires: decode *time-slices* the prefill at
   kernel granularity. Expected gain ≈0 [EST, §3.3]; a `time_saved_frac` near 0 from `overlap_bench.py` (plain streams)
   shows this effect, not that overlap is impossible.
2. **Real overlap needs SM partitioning, and that works on A100.** Green contexts run on SM80 (Drift: A100-SXM4-80GB,
   driver 570 / CUDA 12.8; SGLang PD-mux: A100-SXM4-40GB; VERIFIED). torch 2.14 in the image ships
   `torch.cuda.green_contexts.GreenContext(num_sms=...).Stream()` (beta, VERIFIED). Bandwidth and L2 are **not** partitioned.
3. **Nobody ships this in vLLM or SGLang today.** SGLang merged PD-multiplexing (green contexts + layer-wise split
   prefill) in 2025 and **removed it on 2026-10-30 (#43898)**: few users, no CI. vLLM has only a **draft** "prefill lane"
   (RFC #71553, PR #71544, 2026-12-03): a second V2 model runner on a side thread/stream; hybrid GDN support is a TODO.
4. **The cheapest exact win is temporal, not spatial.** Today's decode-only share (24-39%) is 2-3× the floor the TPOT
   limit forces (≈11-17%, §1); the excess comes from 0.6-1.4 s chunks being ≥ 5-10 TPOT limits long. Slicing the chunk by
   **layer group** with a full decode CUDA graph between slices recovers most of it, with identical numerics and
   deterministic timing. Concurrency can hide part of the floor on top, at interference and power risk.

## 1. Our numbers, restated as the quantities that matter [EST]

**Decode step.** 11.5 + 0.6·B + 8·(ctx in M tokens) ms; with B≈2.2 at ~0.15 M context each, ≈15 ms.
**Decode floor.**
- The client metric is (t_last − t_first)/(n−1) ≤ limit. The cheapest way to satisfy it is one decode step per
  `limit` = 90-140 ms (10× a 9-14 ms single run). Banking only reorders those steps; it does not reduce how many are needed.
- Floor = 15 ms / 90-140 ms = **11-17% of wall time**; measured decode-only share is 24-39%. The 7-28 points of excess
  are the target of every design below.
- Short answers drive the excess. A 4-30-token answer has a total TPOT budget of only 0.3-4 s, cannot straddle a
  0.6-1.4 s chunk, and so runs its whole decode in decode-only steps.

**Prefill-kernel CTA lengths** (how long a decode kernel waits for SMs without partitioning): cuBLAS GEMM tile at
M=7616 ~0.1 ms; SEG-FA2 CTA (64 queries × 16K-key segment × d=256, ≈1.07 GFLOP) ~0.4-0.6 ms; GDN `fwd_h` CTA (walks
119 chunks serially, 64-128 CTAs, per `per_token_prefill.md`) ≈ the kernel length, 0.3-0.5 ms.

**Per-layer prefill cost** (7616 chunk, A100-80GB): linear part ≈13 ms/layer (32 layers); each of the 8 full-attention
layers at L≈200K ≈100-110 ms. One attention layer alone ≈ 1 TPOT limit, which sets the finest useful layer slice.

## 2. Q1: published single-GPU P/D overlap systems

| System | Mechanism | GPU in eval | Reported gain | Code | Fit for us |
|---|---|---|---|---|---|
| **Drift / PD-Multiplexing** ([2504.14489](https://arxiv.org/abs/2504.14489), [LMSYS blog](https://lmsys.org/blog/2025-09-28-pdmux)) | Green contexts in **one process**. 4 pre-created (prefill, decode) SM splits on A100: (108,0), (84,24), (72,36), (0,108). Prefill sliced into layer blocks; decode launched as graphs; event-query sync | **8×A100-SXM4-80GB** (Llama-8B/70B); H200 in blog | avg 5.1× (max 17.5×) SLO throughput vs chunked prefill etc.; up to 3.06× goodput vs chunked prefill (blog). Contention: prefill slowdown <7% p90, max 17%, when prefill holds ≥½ SMs. Graphs + green ctx cost **743 MB** | SGLang PRs #7634/#7649/#12275/#11595, merged 2025 and **removed by #43898** (2026-10-30). Paper code: NOT FOUND | Closest match to I-05. `forward_split_prefill` existed only for llama/qwen2/qwen3/gemma (no hybrid). Mamba-state reservation for PD-mux (#42412) closed unmerged |
| **Nexus** ([2507.06608](https://arxiv.org/abs/2507.06608)) | Green contexts (~150-line PyTorch extension). Prefill and decode as coroutines on own streams; layouts pre-created; cost-model greedy re-split with hysteresis | 2× **L20** 48GB only | Single GPU: 1.5-1.8× throughput vs vLLM, 1.18-1.27× vs SGLang; TTFT 2-20× lower; **TBT 1.24-1.48× worse** than vLLM. Decode gains ~10% from 30→40% SMs, <3% per 10% above 50% | NOT FOUND (vLLM v1 0.8.1 fork, ~6K LOC) | Useful SM-scaling data; no A100 numbers |
| **Bullet** ([2504.19516](https://arxiv.org/abs/2504.19516), ASPLOS'26) | Two SGLang processes on **MPS + libsmctrl** stream SM masks. Re-mask in 4.1 µs mean. Weights/KV shared via CUDA IPC. Decode = CUDA graph; prefill launches N layers then CPU-syncs. Avoids green ctx (cites >700 MB overhead) | **A100-80GB**, H100, H20 | 1.26× avg (up to 1.55×) throughput; single GPU 1.09× vs SGLang-1024 with 0.94× TPOT. A big up-gate GEMM loses <8% when it holds >60% of SMs | [zejia-lin/Bullet](https://github.com/zejia-lin/Bullet) | Proves SM masking on A100. MPS needs a daemon in the container (§3.1) |
| **semi-PD** ([2504.19867](https://arxiv.org/abs/2504.19867)) | Two processes under **MPS** SM % (x,y); resident process holds weights + KV via IPC; atomic block allocation; async worker restart to re-split | A100-80/40GB SXM4, H200, A800 | 1.27-2.58× lower e2e latency (DeepSeek); 1.55-1.72× more requests in SLO (Llama) | NOT FOUND in paper | Process-level; heavy for us |
| **MuxServe** ([2404.02015](https://arxiv.org/abs/2404.02015)) | Multi-LLM spatial-temporal multiplexing; prefill/decode jobs colocated (MPS-based: UNVERIFIED) | UNVERIFIED (A100 recalled) | up to 1.8× throughput, 2.9× SLO attainment | [hao-ai-lab/MuxServe](https://github.com/hao-ai-lab/MuxServe) | Multi-model focus; no |
| **POD-Attention** ([2410.18038](https://arxiv.org/abs/2410.18038), ASPLOS'25) | **Kernel fusion**: one attention kernel; each CTA reads its SM id and picks prefill or decode work (SM-aware CTA scheduling). Linear layers stay a Sarathi hybrid batch | **A100-80GB** | attention ≤59% (mean 28%) faster; ≤22% offline throughput; P99 TTFT ≤4.3× better vs Sarathi-Serve | [microsoft/vattention/pod_attn](https://github.com/microsoft/vattention/tree/main/pod_attn) | Low value: our decode attention is ~3 ms/step and only 8/32 layers are attention; FA2-2.6 base, not FP8 KV |
| **NanoFlow** ([2408.12757](https://arxiv.org/abs/2408.12757), OSDI'25) | Nano-batches within one step; compute/memory/network ops overlapped via event ordering and capped CTA counts (GEMV 8-128 blocks) | **8×A100-80GB** | 1.91× throughput vs TRT-LLM. A100 interference table: GEMV reaches 0.2/0.3/0.85/0.95 of peak at resource share 0.1/0.2/0.8/0.9; GEMM gives up 20% so GEMV reaches 0.3 | [efeslab/Nanoflow](https://github.com/efeslab/Nanoflow) (UNVERIFIED) | Needs large batches; our decode B≈2. Its data shows co-running is not free |
| **RAPID-Serve** ([2601.11822](https://arxiv.org/abs/2601.11822)) | Concurrent P/D; AMD CU masking | AMD Instinct | 1.7× avg (4.1× max) throughput; 4.9× avg under SLO | NOT FOUND | AMD-only mechanism |
| **LithOS** ([2504.15465](https://arxiv.org/abs/2504.15465), SOSP'25) | TPC-level spatial scheduler + kernel atomization (~500 µs atoms) via CUDA API interposition | NVIDIA, details UNVERIFIED | tail latency 13× better vs MPS | NOT FOUND | Research OS; not shippable here |
| **vLLM "prefill lane"** ([RFC #71553](https://github.com/vllm-project/vllm/issues/71553), [PR #71544](https://github.com/vllm-project/vllm/pull/71544)) | Second V2 `GPUModelRunner` (shares model + KV cache, own input buffers, metadata builders and per-thread workspace; **eager, no graphs**) runs long prefills on a side thread/stream. Scheduler sees an async KV load (`WAITING_FOR_REMOTE_KVS`) | 4× RX 7900 XTX (ROCm CU mask, 36 CUs) | Streaming gaps 865 → ~65 ms; long-prompt TTFT 15.7 → 18.4 s (+17%) | Draft, +792 LOC, open | **Best engineering template** for v0.34; hybrid TODO |

"DRIFT"/"Drift" = arXiv 2504.14489 (v3 title: MuxWise / PD-Multiplexing). Also related: libsmctrl (§3.1), Orion
(EuroSys'24, interference-aware operator scheduling on A100-40GB, [eth-easl/orion](https://github.com/eth-easl/orion)).

## 3. Q2: SM80 mechanisms and interference evidence

### 3.1 Partitioning options on A100

**Green contexts: work on SM80.** Driver API since CUDA 12.4, `cuGreenCtxStreamCreate` since 12.5 (SGLang's
`greenctx_stream.cu` probes for it), runtime API since 13.1. SM80 counts are multiples of 2 (driver docs: "7.x, 8.x");
read the minimum from `minSmPartitionSize`. Our stack qualifies (torch 2.14+cu130, pod driver 595.71); any evaluator
driver that runs a cu130 image is new enough [EST]. Caveats (VERIFIED in the docs): concurrency across disjoint green
contexts is "not guaranteed" and priorities "do not preempt already-running work"; **only SMs and work queues are
partitioned**, not bandwidth or L2; **graph nodes run in the context of the stream they were captured on, not the launch
stream**, so each partition layout needs its own decode graph set (Drift's 743 MB; far less with only B≤8 graphs [EST]).

**libsmctrl** ([RTAS'23](https://www.cs.unc.edu/~jbakita/rtas23.pdf)) sets the hidden per-stream SM-disable mask in the
kernel's task descriptor (no root, no MPS); Bullet used it on A100/H100/H20 with 4 µs re-masks. It relies on undocumented
driver internals and CUDA 13 / driver 595 support is NOT FOUND: too fragile for a one-shot evaluator image [EST].
**MPS** (`CUDA_MPS_ACTIVE_THREAD_PERCENTAGE`) needs a control daemon plus two processes in the container (possible under
cap-drop ALL, but one more moving part), and re-splitting restarts a worker (semi-PD); not recommended.
**Stream priorities alone** are not partitioning; see §3.3.

### 3.2 What co-running costs on A100 (published)

NanoFlow (A100): a GEMV reaches 0.85 of peak only at 0.8 of the "resource" (defined by GEMM performance, not SMs), and
decode attention at 0.4 of it cuts GEMM by 40%. Drift (A100): with ≥½ of the SMs prefill's contention slowdown is <7% p90
(max 17%); only decode attention is bandwidth-heavy (memory/compute 19.2 vs <1 for QKV/up-gate). Bullet: illustrative
A100 bandwidth knee at ~30 SMs, prefill near-linear in SMs, 95% of 7,360 co-run states within ±6.8% of the model.
Nexus (L20): decode +10% from 30→40% of SMs, so near saturation at ~35-45% of SMs.
My reading [EST]: on A100, decode on **~32-40 of 108 SMs runs at ~80-90% of solo speed**, leaving 68-76 SMs that give
prefill ~70-80% of solo speed.

### 3.3 Why `overlap_bench.py` (plain streams + priority) will likely show ~no gain [EST]

- Decode GEMVs launch ≥108 CTAs. With priority, every SM a prefill CTA frees goes to decode until the GEMV ends.
- Between dependent decode kernels the queue holds no decode CTAs for a few µs, so pending prefill CTAs refill the SMs.
- Each big GEMV therefore (a) waits for SM drain, a tail of 0.1 ms (GEMM) to 0.5 ms (SEG-FA2, `fwd_h`), then (b) uses
  nearly the whole GPU. Net: the decode step stretches 15 → ~25-40 ms and prefill loses about the same GPU-time, so
  `time_saved_frac` ≈ 0 ± a few %.
- The bench's prefill is GEMM-only with 0.1 ms tiles, so it *understates* the drain waits SEG-FA2 and GDN `fwd_h` cause.

**Extend it before deciding:** (1) variant `gc`, decode graph captured on `GreenContext(num_sms=k).Stream()` for
k ∈ {24, 32, 40}, prefill on the complementary green context; (2) one SEG-FA2 call at 200K and one GDN `fwd_h` in the
prefill loop; (3) NVML SM clock and power logs. The evaluator's A100-40GB **PCIe is capped at 250 W**, so it throttles
concurrent HBM + GEMM work more than the 400 W SXM pod: pod gains are an upper bound.

## 4. Q3: engineering in vLLM v0.34 (V2 runner, `vllm/v1/worker/gpu/`) and SGLang

**What exists.**
- vLLM: nothing merged. Draft PR #71544 (prefill lane, above); PR #27093 (MPS, two processes) was closed as not planned
  (per #71544).
- v0.34's DBO (`vllm/v1/worker/ubatching.py`, `gpu/ubatch_utils.py`) does not apply. It overlaps **communication** with
  compute, both micro-batches share one compute stream, and `maybe_build_ubatch_runner` returns None unless DP>1
  (VERIFIED). Its thread-per-ubatch forward-context machinery is still a useful reference.
- SGLang: PD-mux was in tree 2025-07 to 2026-10, removed by #43898 (VERIFIED).

**What breaks** (VERIFIED in v0.34 code or a PR unless marked):
1. **Persistent input buffers.** `GPUModelRunner.input_buffers` (`model_runner.py:338`) and the block tables are single
   instances that each decode step overwrites. A prefill in flight, or a layer slice spanning steps, needs its own set.
   #71544 instantiates a second `GPUModelRunner` that reuses `main.model` and `main.kv_caches`.
2. **Attention metadata and workspaces.** Each FlashInfer metadata builder owns a ≥394 MiB workspace
   (`flashinfer.py:1282`, sized from max_num_batched_tokens × heads × dim). A second runner duplicates it, costing KV
   capacity under the 24 GiB cap, unless shared via `set_workspace_buffer`. Sharing is safe only if the two runners never
   run at once; SGLang needed #11540 for this under PD-mux. Our **SEG-FA2 scratch** is one fixed buffer per process
   (`seg_fa2_patch.py`), so two concurrent prefill-attention calls would race on it.
3. **Global singletons.** `forward_context._forward_context` (`forward_context.py:201`) and `workspace._manager`
   (`workspace.py:37`) are module globals. #71544 makes both thread-local, with a per-thread workspace manager that grows
   without `empty_cache()` (which would sync the device under the other stream).
4. **Shared-workspace kernels can deadlock.** In SGLang #37905, two green-context streams ran one layer's Marlin kernel
   on a shared lock workspace and spun forever, reproduced on **A100-SXM4-40GB**. We use no Marlin, but any kernel with
   cross-CTA counters on a shared buffer (split-K semaphores, custom Triton reductions) must be audited (UNVERIFIED for
   FLA/FlashInfer).
5. **CUDA graphs.** Decode graphs use the global pool (`cudagraph_utils.py:204`); captured on the main stream, they run
   with full-GPU resources. Green contexts need a second capture on the decode green-context stream (§3.1); SGLang keyed
   graphs by `stream_idx` (#11595, removed in #43898). The prefill side runs eager, which loses nothing: Qwen3.5 has no
   `support_torch_compile`.
6. **Hybrid state.** GDN conv/SSM states live in per-request slots, so decode and prefill touch disjoint slots. The hard
   part is prefix caching: "align" mode checkpoints GDN state into blocks, which must not be hashed or shared before
   every layer finishes. #71544 lists hybrid as TODO (its fork used helpers removed by #66234/#61452).
7. **Scheduler and KV blocks.** The scheduler allocates blocks for both phases. The lane's trick (async KV load in
   `WAITING_FOR_REMOTE_KVS`) reserves them and defers prefix-cache commit without touching the state machine. Our S6
   controller must (a) treat a background prefill as non-blocking and (b) model decode latency including interference.
8. **Output path.** `sample_tokens` → `AsyncOutput(main_stream, output_copy_stream)` (`model_runner.py:2311`) is
   single-stream. The lane calls `sample_tokens(None)` and lets the normal path sample the last token; copy that.
9. **Allocator.** PyTorch's caching allocator keeps per-stream free pools, so eager prefill activations on a side stream
   cannot be reused by the main stream. Peak memory rises and must enter `launch.py`'s 24 GiB plan [EST].

## 5. Q4: alternatives without concurrency [EST unless cited]

**Sarathi stall-free, uniform mixing.** Every step = decodes + a prefill chunk sized to keep the step ≤ budget. We already
have this: `HERMES_SLO_UNIFORM` (commit b9daeed); A100 runs pending.
- At L≈200K attention alone is ~14 µs/token/layer ×8 ≈ 110 µs/token, so a 100 ms step allows only ~550-700 prefill tokens.
- Attention FLOPs do not shrink with chunk size. What is lost is GEMM efficiency at M≈600 (≈70-75% vs 85% of peak) plus
  2-4 ms fixed cost per step: a ~10-20% higher per-token prefill cost late in long documents.
- Upside: decode-only steps disappear. Net: roughly neutral to +15%, depending on the document-length mix.

**Layered prefill** ([2510.08055](https://arxiv.org/abs/2510.08055), MLSys'26). Splits *layers*, not tokens: each step
runs decode through all layers plus prefill through one layer group. Reported TTFT up to −70%, E2E −41% (MoE; their main
lever, avoiding expert reloads, does not apply to us). SGLang's split prefill (#7634) was the same machinery under PD-mux.
- The 7616-token chunk keeps its full GEMM efficiency.
- Finest useful slice: one attention layer (≈100-120 ms at 200K) or 3 GDN layers (≈40 ms). With a ~15 ms decode graph
  between slices, a step is ≈55-135 ms, within the 90-140 ms limit, and short answers ride along.
- Simplest variant: no fusion of decode rows into the slice. Run a normal decode graph step, then the eager layer slice on
  the same stream. This loses only the ~1/16 of weight reads that fusion would amortize.
- Decode cost then approaches the floor (11-17%) plus ~1-2% slice overhead.

**POD-style fused batches.** Attention-only fusion; our decode attention is ~2-3 ms of a 15 ms step, so < 2% headroom.

**Expected prefill throughput** (saturated regime; decode-only share goes from d = 0.24-0.39 to d′):

| Design | d′ | Prefill throughput | Risk |
|---|---|---|---|
| Layered temporal slicing | ≈0.13-0.19 | **+7% to +38%** | medium |
| Green-context concurrency on top, decode on 32-40 SMs | ≈0.05-0.08 (decode active ~15-22% of wall; prefill at ~75-80% speed then; <7% bandwidth interference) | **+15% to +50%**, i.e. a further ~+8-12% over layered | high; 250 W PCIe throttling may erase it |
| Streams only (current bench) | ≈ d | ≈0 | — |

## 6. Ranked recommendation (top 3)

**1. Layer-sliced prefill interleaved with full decode graph steps on one stream** ("temporal prefill lane"). Keep the
7616-token chunk and run it as G slices: each attention layer alone, GDN triples merged when slack allows. Each engine
step = a decode CUDA-graph replay + one slice, and the S6 controller picks the slice size from the TPOT bank as it now
picks prefill tokens.
- Expected: decode-only share falls from 24-39% toward the 11-17% floor: **+7-38% prefill throughput** (saturated), and
  short answers no longer block chunks. Bit-identical numerics (same kernels, same per-layer order), no partitioning or
  interference, and deterministic step predictions, which metric-exact SLO control needs.
- Build: reuse #71544's skeleton for its second runner (own `InputBuffers`, metadata and GDN metadata persisting across
  slices) and its connector trick (`WAITING_FOR_REMOTE_KVS`, deferred prefix-cache commit), but not its thread. Share the
  FlashInfer workspace and SEG-FA2 scratch, which is safe on one stream. Add a
  `Qwen3_5Model.forward(layer_range, hidden, residual)` hook in `vllm_plugin.py`.
- Risk: **medium**. ~600-900 LOC plus hybrid prefix-cache state handling; ~0.15 GB of persistent hidden/residual.

**2. Concurrent prefill lane on green contexts (true I-05), built on #1.** Run the eager slices on a green-context stream
with 68-76 SMs and capture a second decode graph set on a 32-40-SM green context. Switch prefill to a full-GPU stream at
slice boundaries when no decode is active.
- Expected: hides most of the remaining decode floor, a further **+8-12%** [EST]. Published A100 evidence (Drift <7% p90
  contention; Bullet's 30-SM knee) supports it.
- Risks: unpartitioned bandwidth; the 250 W PCIe evaluator throttles concurrent GEMM + HBM traffic more than our 400 W
  pod; a second graph set; cross-stream workspace races/deadlocks (SGLang #37905); a non-deterministic step model for
  S6; and SGLang dropped exactly this feature for maintenance cost.
- Gate: the extended `overlap_bench` `gc` variant (§3.3) must show ≥15% saved on the pod, repeated under a 250 W power cap
  if the pod allows `nvidia-smi -pl`. Otherwise stop at #1. Risk: **high**.

**3. Context-adaptive stall-free mixing (`HERMES_SLO_UNIFORM`), tuned.** Size each step's prefill tokens so the step ≈
`tau_min` (~550-700 tokens at 200K, ~7616 at short context), using the actual attention-cost model (`model.max_prefill`
with the L-dependent term). Never schedule decode-only steps while prefill is waiting.
- Expected: neutral to **+15%** (gains early in a document, ~10-20% per-token loss late: GEMM at M≈600, fixed step
  overheads). Risk: **low**; already implemented, A100 runs queued. It is the baseline #1 must beat: if it already removes
  most decode-only time on W03 and the official sample, #1's margin is only the late-document GEMM-efficiency recovery.

## 7. Sources

- Papers: linked in the §2 table, plus layered prefill https://arxiv.org/abs/2510.08055 and libsmctrl
  https://www.cs.unc.edu/~jbakita/rtas23.pdf.
- NVIDIA/PyTorch docs: green contexts, CUDA 13.4 driver API
  https://docs.nvidia.com/cuda/archive/13.4.1/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html and programming guide
  https://docs.nvidia.com/cuda/archive/13.4.1/cuda-programming-guide/04-special-topics/green-contexts.html ; PyTorch
  `GreenContext` https://docs.pytorch.org/docs/2.14/generated/torch.cuda.green_contexts.GreenContext.html ; stream-priority
  semantics https://forums.developer.nvidia.com/t/how-high-priority-stream-preemption/78183 · https://arxiv.org/abs/2110.00459
- GitHub: SGLang #7634, #7649, #11540, #11595, #12275, #10813, #42412, #37905, #43898 ; vLLM #71553, #71544.

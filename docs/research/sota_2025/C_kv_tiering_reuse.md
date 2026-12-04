# C. KV-cache tiering, offload and prefix reuse on a single node (2025 or later)

Survey date: 2026-12-04. Scope: CPU/host KV tiers, compute-vs-load, layer-wise prefetch, eviction/admission,
delayed hits, KV compression for transfer, evaluations on PCIe-4 / A100-class systems.
Strata (OSDI'26), SGLang HiCache / Unified Radix Cache, Marconi and FlashOffloading are already in
`docs/research/sources_notes.md`. They appear below only where they add something new.

Status legend:
- **verified**: the field was read on the arXiv, venue or repo page.
- **partially verified**: abstract/HTML read; some fields from a search snippet or secondary page.
- **UNVERIFIED**: not confirmed on any page opened.

All numbers are as the papers report them, on their own hardware. Our own arithmetic is labelled **(estimate)**.

---

## 1. Works

### 1.1 LMCache: An Efficient KV Cache Layer for Enterprise-Scale LLM Inference (verified)
- **Venue/date:** arXiv 2510.09665, v1 2025-10-08, v2 2025-12-05. No venue on the page. Tensormesh / UChicago.
- **URL:** https://arxiv.org/abs/2510.09665 · **Code:** https://github.com/LMCache/LMCache
- **Problem:** Prefix reuse across queries and engines needs the KV cache outside the GPU, and existing offload paths are slow.
- **Mechanism:**
  - Default 256-token chunks.
  - Pages are batched into chunks through a streaming GPU buffer, with a custom gather kernel plus DMA of whole chunks.
  - Layer-wise pipelining uses separate compute/IO CUDA streams, and the GPU buffer holds one layer's KV.
  - Ref-counted zero-copy sharing.
- **Results (8×H100 from GMI Cloud; B200 for the context sweep; PCIe gen not stated):**
  - TTFT 1.9–8.1× lower at QPS=1.
  - 2.3–14× throughput at the same TTFT vs vLLM and commercial baselines.
  - Load-from-CPU bandwidth: **400 Gbps for LMCache vs 88 Gbps for vLLM v0.11.0 native CPU offload** (Table 5).
  - Hybrid/Mamba models are not mentioned.
- **Fits our rules:** Yes. Explicit host copies, KV built at runtime.
- **SM80:** Kernels are generic CUDA. No A100 result. **UNVERIFIED**.
- **In vLLM v0.34:**
  - `--kv-offloading-backend lmcache` maps to `LMCacheMPConnector` (`vllm/config/vllm.py::_post_init_kv_transfer_config`).
  - The in-tree fallback `LMCacheMPConnectorUpstream` is not `SupportsHMA`. It raises *"LMCacheMPConnector only works without hybrid kv cache manager"* (`vllm/distributed/kv_transfer/kv_connector/v1/lmcache_mp_connector.py:79`).
  - `LMCacheConnectorV1` is not `SupportsHMA` either.
  - Result: HMA is auto-disabled, and per the warning in `vllm/config/vllm.py`, hybrid SSM models "will fail at startup without it". The external lmcache package's own connector is **UNVERIFIED**.
- **Take:**
  - The 88 vs 400 Gbps gap shows that copy granularity (batched, chunk-contiguous DMA) matters more than the tier itself.
  - Do **not** use the lmcache backend for Qwen3.5. Use native.

### 1.2 Cake: Compute Or Load KV Cache? Why Not Both? (verified, but v1 predates 2025)
- **Venue/date:** arXiv 2410.03065, v1 2024-10-04, v2 2025-02-20. Venue **UNVERIFIED** (none on the page).
- **URL:** https://arxiv.org/abs/2410.03065 · **Code:** none linked. Built on LMCache v0.1.4 and vLLM v0.6.2.
- **Problem:** Loading a stored prefix is I/O-bound and recomputing it is compute-bound. Using only one leaves the other idle.
- **Mechanism:** Bidirectional scheduling. Compute walks forward from token 0 in 512-token chunks, I/O loads backward from the end in 128-token chunks, and they meet in the middle. An adaptive scheduler handles fluctuating bandwidth.
- **Results:**
  - Hardware: 2×A100-80GB NVLink + EPYC 7763 with 2 TB RAM, and 1×H100. Bandwidth was simulated at 7–100 Gbps.
  - TTFT about 2.6× lower on average than compute-only or I/O-only.
  - Example: LongAlpaca-13B, 16K tokens, 32 Gbps on 2×A100: 2.63× over I/O-only and 1.59× over compute-only.
- **Fits our rules:** Yes. **SM80:** yes (evaluated on A100).
- **In vLLM v0.34 / SGLang:** Not present as such. The native connector is load-or-recompute per request (`offloading/scheduler.py::_lookup_complete_chunks`).
- **Take:**
  - The bidirectional split only pays when load time ≈ compute time (≤100 Gbps links).
  - From host RAM over PCIe4, loading is about 100× faster than recomputing (§3). The split is not worth implementing for us.
  - It also cannot apply to GDN state, which must be loaded at a single boundary.

### 1.3 HCache: Fast State Restoration in LLM Serving with HCache (verified)
- **Venue/date:** EuroSys'25 (DOI 10.1145/3689031.3696072), arXiv 2410.05004. Tsinghua.
- **URL:** https://arxiv.org/abs/2410.05004 · **Code:** none linked. Built on DeepSpeed-MII v0.2.0.
- **Problem:** Restoring a context by recomputing it is compute-heavy, and offloading the KV is I/O-heavy.
- **Mechanism:**
  - Store per-layer *hidden states*, which are half the size of KV, and rebuild K/V with only the KV projection (≥6× less compute).
  - A bubble-free scheduler splits layers between hidden-state restore and KV-offload or recompute.
  - 64-token chunks, striped round-robin over SSDs.
- **Results:**
  - Hardware: 4×A100-40G SXM4, 2×EPYC 7642, 256 GB DDR4, 4× PM9A3 SSD. Also tested on A30, 4090, L20 and H800.
  - TTFT up to 1.93× vs KV offload and up to 5.73× vs recompute on L-Eval.
  - Storage 1.92–2.40× smaller.
- **Fits our rules:** Yes. **SM80:** yes (A100-40G is its main testbed).
- **In vLLM v0.34 / SGLang:** No.
- **Take:**
  - For a hybrid model the trick only applies to the 8 full-attention layers: store hidden state h (4096-d, assumed) instead of K/V.
  - With FP8 KV (2 KiB/token/layer), a BF16 hidden state (8 KiB/token/layer, assumed d=4096) is *larger*, so there is no gain for us. Recorded as a negative result **(estimate)**.

### 1.4 KVPR: Efficient LLM Inference with I/O-Aware KV Cache Partial Recomputation (verified)
- **Venue/date:** Findings of ACL 2025, pp. 19474–19488. arXiv 2411.17089.
- **URL:** https://aclanthology.org/2025.findings-acl.997 · **Code:** https://github.com/chaoyij/KVPR
- **Problem:** Decode with CPU-resident KV is PCIe-bound.
- **Mechanism:**
  - Send activations for the first *l* tokens and recompute their KV on the GPU while the rest of the KV streams over PCIe.
  - *l* is chosen per layer by an LP from profiled bandwidth and compute.
- **Results:**
  - Hardware: **A100-40GB, PCIe 4.0 x16 (32 GB/s nominal)**, EPYC 64-core.
  - Decode latency up to 35.8% lower than HF Accelerate.
  - Throughput up to 46.2% higher than FlexGen (OPT-13B).
  - GPU utilization rose from about 85% to 99%.
  - Decode only. It does not affect prefill.
- **Fits our rules:** Yes. **SM80:** yes.
- **In vLLM v0.34 / SGLang:** No.
- **Take:**
  - This is the closest hardware match to ours, but it targets FlexGen-style decode with KV streamed every step.
  - We keep the active KV on the GPU and only restore once per request, so the idea matters only if we ever stream KV during decode.

### 1.5 CacheFlow: Efficient LLM Serving via Automated 3D-Parallel KV Cache Restoration (partially verified)
- **Venue/date:** arXiv 2604.25080, v1 2026-04-28, v2 2026-09-26. No venue.
- **URL:** https://arxiv.org/abs/2604.25080 · **Code:** "will release upon acceptance". None yet.
- **Problem:** Per-request compute-or-load is too coarse. Hybrid models have heterogeneous state costs.
- **Mechanism:**
  - A staircase partition of the token×layer space into recompute vs load regions.
  - Boundary activations at shard edges.
  - A batch-aware DP planner shares the I/O budget across requests.
  - Explicitly notes that partial recompute cannot rebuild a block's final recurrent state. It must be **loaded** unless the whole prefix is recomputed.
- **Results:**
  - Models: **Qwen3.5-9B**, Qwen3.5-35B-A3B and Qwen3.5-122B-A10B, plus Llama-3.1-8B.
  - Hardware: A100 and H100, with network I/O of 80/40/10 Gbps (default 10 Gbps). PCIe and host details are not given.
  - Restore latency 2.24–3.00× lower and end-to-end latency 1.64× lower. A single GPU is still 51% better than vLLM.
  - Built on vLLM v0.29.0 + LMCache v0.5.5rc5.
- **Fits our rules:** Yes. **SM80:** evaluated on A100 (GPU memory size **UNVERIFIED**).
- **In vLLM v0.34 / SGLang:** No.
- **Take:**
  - It confirms, for our exact model, that the GDN state must be loaded at a checkpoint and cannot be recomputed partially.
  - Its gains come at 10 Gbps. At our approximately 200 Gbps PCIe, pure load dominates (§3).

### 1.6 KVCache Cache in the Wild (Alibaba Bailian traces) (verified)
- **Venue/date:** USENIX ATC'25, pp. 465–482. arXiv 2506.02634 (v4 2025-07-23).
- **URL:** https://arxiv.org/abs/2506.02634 · **Trace:** https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon · **Code:** none.
- **Problem:** Which eviction policy fits real KV$ reuse?
- **Mechanism:**
  - Workload-aware eviction. Priority = (ReuseProb_w(t, life), −prefix offset).
  - The per-category reuse probability is an exponential fit, refitted in the background.
  - Frequency is deliberately ignored.
  - O(W) queues, one per workload.
- **Results:**
  - Hardware: 8×A800-80GB, host on **PCIe Gen4 (32 GB/s)**. Implemented on vLLM with a CPU–GPU KV$.
  - Hit ratio 1.5–3.9% above the best baseline (LRU, FIFO, LFU, S3-FIFO).
  - QTTFT 28.3–41.9% lower. Overhead 79 µs per eviction.
  - A KV$ of about 2× HBM approaches the ideal hit rate (to-B trace). P99 lifespan is 97 s.
- **Fits our rules:** Yes. **SM80:** policy only, hardware-independent.
- **In vLLM v0.34 / SGLang:**
  - Not in-tree. vLLM v0.34 ships `lru` and `arc` (`vllm/v1/kv_offload/cpu/policies/{lru,arc}.py`).
  - It also accepts an out-of-tree policy via `kv_connector_extra_config.cache_policy_module_path` (`vllm/v1/kv_offload/cpu/spec.py:142`, `policies/factory.py`).
- **Take:**
  - Reuse is category-predictable. Ours is "document with N≈6 pending requests".
  - Rank by expected remaining reuse and prefix offset, not by frequency.
  - Can be plugged in without a fork.

### 1.7 KVFlow: Efficient Prefix Caching for Accelerating LLM-Based Multi-Agent Workflows (verified)
- **Venue/date:** NeurIPS 2025. arXiv 2507.07400 (2025-07-10). UCSD / AWS.
- **URL:** https://arxiv.org/abs/2507.07400 · **Code:** not on the page (**UNVERIFIED**).
- **Problem:** LRU evicts KV just before a known future reuse.
- **Mechanism:**
  - Steps-to-execution eviction priority per radix node.
  - Background CPU→GPU **prefetch** of the KV for agents in the next step.
  - **Status-aware scheduling:** requests whose KV is still loading are skipped and other ready ones run. This handles delayed hits.
- **Results:**
  - Hardware: A10G (PCIe "2 GB/s Gen1", as stated) and H100 (PCIe Gen5).
  - Up to 1.83× over SGLang v0.4.4 HiCache for a single workflow and 2.19× at high concurrency. Only 1.08× on realistic PEER workflows.
- **Fits our rules:** Yes. **SM80:** no A100 result. Mechanism is hardware-independent.
- **In vLLM v0.34 / SGLang:**
  - vLLM's native connector loads asynchronously and parks the request (returns `(None, False)` while transfers are in flight, `offloading/scheduler.py:1393-1401`; `RequestStatus.WAITING_FOR_REMOTE_KVS`, `vllm/v1/core/sched/scheduler.py:1585`). That is status-aware in spirit.
  - There is no future-aware prefetch.
- **Take:**
  - For interleaved documents, prefetch document D's KV while the requests of document D−1 decode.
  - Evict documents whose request quota is exhausted first.

### 1.8 IMPRESS: Importance-Informed Multi-Tier Prefix KV Storage (verified, abstract level)
- **Venue/date:** USENIX FAST'25, pp. 187–201. Zhejiang U. + Huawei Cloud.
- **URL:** https://www.usenix.org/conference/fast25/presentation/chen-weijian-impress · **Code:** none on the page.
- **Problem:** Disk-tier prefix KV loading cancels the TTFT benefit.
- **Mechanism:**
  - Load only important tokens' KV. Important-token sets are similar across heads, so a few heads identify them cheaply.
  - Reorder KV so important tokens share chunks.
  - Importance-aware eviction across GPU, CPU and disk.
- **Results:** TTFT up to 2.8× lower than SOTA, with comparable accuracy. Hardware **UNVERIFIED** (not on the abstract page).
- **Fits our rules:** Mostly yes, but it is **lossy**, which risks the ROUGE ≥95% gate.
- **SM80:** **UNVERIFIED**.
- **In vLLM v0.34 / SGLang:** No.
- **Take:** Not needed. Our tier is DRAM, not disk. The lossy partial load adds accuracy risk for a 0.1 s saving.

### 1.9 KVTC: KV Cache Transform Coding for Compact Storage in LLM Inference (verified, abstract level)
- **Venue/date:** ICLR 2026. arXiv 2511.01815 (v1 2025-11-03). NVIDIA / U. Warsaw.
- **URL:** https://arxiv.org/abs/2511.01815 · **Code:** no official code. There is an unofficial reimplementation at github.com/OnlyTerp/kvtc (not checked).
- **Problem:** Compact off-GPU and on-GPU KV storage.
- **Mechanism:** PCA decorrelation, adaptive quantization and entropy coding, after a short calibration.
- **Results:**
  - Up to 20× compression with accuracy maintained, and 40× or more in specific cases.
  - Models: Llama 3, Mistral NeMo, R1-Qwen2.5.
  - Transfer latency and hardware **UNVERIFIED**.
- **Fits our rules:** Calibration is done offline on the model, not precomputed KV, so it is probably allowed (**UNVERIFIED**). It is lossy.
- **In vLLM v0.34 / SGLang:** No.
- **Take:** Transfer is not our bottleneck (§3). Compression would only help to fit more documents in the *GPU* pool, which is a different topic.

### 1.10 DCKV: Learned Transform Coding of the Prompt KV Cache in Hybrid Language Models (verified, abstract level)
- **Venue/date:** arXiv 2610.36950, 2026-10-27. No venue.
- **URL:** https://arxiv.org/abs/2610.36950 · **Code:** none.
- **Problem:** The full-attention KV of hybrid models still grows with the prompt and must be stored or moved.
- **Mechanism:** End-to-end learned codec (transform, quantizer and context-conditioned entropy model) trained against a frozen LM. It compresses only the attention KV.
- **Results:**
  - **Qwen3.5-2B:** more than 55× fewer bytes per token than BF16 at ≤1.8 points loss, and more than 100× at ≤3.6 points.
  - Hardware **UNVERIFIED**.
- **Fits our rules:** It requires training a codec. Lossy.
- **In vLLM v0.34 / SGLang:** No.
- **Take:** It shows the 8 attention layers compress very well in Qwen3.5, but the gain is not worth it for a DRAM tier.

### 1.11 Tail-Optimized Caching for LLM Inference (T-LRU) (verified, abstract level)
- **Venue/date:** arXiv 2510.15152, 2025-10-16. No venue.
- **URL:** https://arxiv.org/abs/2510.15152 · **Code:** none.
- **Mechanism:** A "two-line" LRU change that gives capacity to high-latency (long) conversations and evicts entries unlikely to matter.
- **Results:** On WildChat, P90 TTFT up to 27.5% lower and SLO violations up to 38.9% lower. Hardware not stated.
- **Fits our rules:** Yes.
- **Take:** Our score depends on TTFT ≤10× the single-run TTFT. Favouring long documents in eviction protects the worst-case TTFT.

### 1.12 Marconi: Prefix Caching for the Era of Hybrid LLMs (verified; already in notes)
- **Venue/date:** MLSys 2025 (v3 2025-04-10).
- **URL:** https://arxiv.org/abs/2411.19379 · **Code:** https://github.com/ruipeterpan/marconi
- **Results:**
  - Hardware: p4d.24xlarge, **8×A100-40GB** and 1152 GB RAM.
  - Admission: checkpoint SSM state only at radix branch points (via speculative insertion) and at the last decoded token.
  - Eviction: S = recency + α·FLOPs-saved-per-byte.
  - Up to 34.4× token hit rate vs vLLM+, and P95 TTFT up to 617 ms lower.
- **Take:**
  - Its FLOP-efficiency term is the right eviction score for a mixed tier holding 2.3 GiB of KV plus about 49 MiB GDN checkpoints.
  - GDN checkpoints save the whole prefix's FLOPs at tiny size, so they should be the last thing evicted.

### 1.13 Bounded-State Restoration (BSR) (verified, abstract level)
- **Venue/date:** arXiv 2608.17826, 2026-08-18. No venue.
- **URL:** https://arxiv.org/abs/2608.17826 · **Code:** none.
- **Mechanism:**
  - Separate prefix lookup from install. Install through a window of ≤W chunks, with a request-level commit and fallback to recompute.
  - Baseline is pinned upstream LMCache. Run on DeepSeek-V4-Flash, 2× DGX Spark.
- **Take:**
  - The staging memory needed to restore a large prefix can be O(W) instead of O(prefix).
  - This matters because our GPU KV pool (5–7 GiB) holds only 2–3 documents.

### 1.14 SGLang hybrid cache checkpoints + HiCache (partially verified; mintlify mirror of the SGLang docs)
- **URL:** https://lmsysorg.mintlify.app/docs/advanced_features/hybrid_cache_checkpoints.md
- **Mechanism:**
  - `--hybrid-cache-checkpoints-level 2` (default) checkpoints linear-attention state at prompt divergence points and request ends.
  - Level 3 adds a checkpoint per prefill chunk.
  - Checkpoints are offloaded to HiCache host memory.
- **Reported (B300):** Qwen3.8-27B multi-turn. Level 2 wrote 87 states / 33.4 GB to host vs 304 / 66.7 GB for level 3, with an equal 0.993 continuation hit.
- **Take:** Checkpointing at divergence points instead of every chunk halves host write traffic with no hit loss. vLLM align mode checkpoints every step boundary (§2).

---

## 2. Does vLLM v0.34's native CPU offloading work with a hybrid GDN model in align mode?

**Answer from source: yes, by design, through `OffloadingConnector` (the default for `--kv-offloading-backend native`).**
Not yet run on Qwen3.5-9B by us. The only in-tree e2e test uses a pure-Mamba model.

Evidence (paths relative to `/home/yereum/src-cache/vllm-v0.34.0`):

1. **Connector selection.**
   - `vllm/config/vllm.py::_post_init_kv_transfer_config` (around l.1078). `--kv-offloading-size X` with backend `native` sets `kv_connector="OffloadingConnector"`, `kv_role="kv_both"` and `extra_config.cpu_bytes_to_use = X·2^30`.
   - If `VLLM_USE_SIMPLE_KV_OFFLOAD=1`, it sets `SimpleCPUOffloadConnector` instead.
2. **HMA is kept.**
   - `OffloadingConnector(KVConnectorBase_V1, SupportsHMA)` (`kv_connector/v1/offloading_connector.py:56`). So does `SimpleCPUOffloadConnector` (`simple_cpu_offload_connector.py:82`).
   - The HMA auto-disable in `vllm/config/vllm.py` (around l.2175, `KVConnectorFactory.supports_hma_config`) therefore does not trigger.
   - The lmcache backend does trigger it: `LMCacheMPConnectorUpstream` is not `SupportsHMA`, and the warning text says hybrid SSM models then fail at startup.
3. **Mamba/GDN groups are offloaded.**
   - `MambaSpec.prefix_cacheable` returns True (`vllm/v1/kv_cache_interface.py`), so GDN groups are in `prefix_cacheable_group_ids` and are selected by `get_offloading_group_ids` (`offloading/config.py`).
   - A Mamba group is treated as window = 1 chunk ("Mamba depends on a single state", `offloading/config.py::get_sliding_window_size_in_chunks`).
   - The worker registers `MambaSpec` layers (`offloading/worker.py:129`).
4. **Align-mode handling.**
   - `resolve_mamba_align_size` (`offloading/scheduler.py:138`) rounds the hit window down to a multiple of the chunk size for `MambaSpec` with `mamba_cache_mode == "align"`.
   - Align-mode Mamba groups are marked `requires_cow_source`.
   - GDN states are stored at aligned boundary handoffs (`_build_aligned_boundary_store_jobs`, l.1707). A store is skipped unless `boundary % tokens_per_chunk == 0`.
   - A partial-tail path (`supports_partial_tail`) needs `blocks_per_chunk == 1`, uniform group block sizes and DCP = 1.
   - The test `tests/v1/kv_connector/unit/test_offloading_connector.py::test_mamba_cpu_offload_boundary` checks cold vs CPU-restored output equality with `mamba-1.4b`, `enable_prefix_caching=True` and `disable_hybrid_kv_cache_manager=False`. A Qwen3.6-35B-A3B case (block 1056, TP2) is commented out.
5. **Preconditions.**
   - `--enable-prefix-caching` must be on. It sets `mamba_cache_mode="align"` and `mamba_block_size = block_size` (`vllm/model_executor/models/config.py::MambaModelConfig`, around l.1093).
   - Without it, `build_offloading_config` asserts *"Hybrid models (e.g. Mamba+Attention) need --enable-prefix-caching to align block sizes"* (`offloading/config.py`).
   - Chunked prefill is required (assert in the same function). It is on by default.
   - Do not pass `--disable-hybrid-kv-cache-manager`.
   - For hybrid models the attention block size is raised so one attention page is at least one GDN page (`vllm/platforms/interface.py::update_block_size_for_backend`, around l.1110). Expect hundreds of tokens per block (FP8 KV gives about twice the BF16 value). Our estimate is about 528 tokens for BF16; read the "Setting attention block size to N" log line.
   - If you set `extra_config.block_size`, it must be a multiple of that.
6. **Transfer path.**
   - `vllm/v1/kv_offload/cpu/gpu_worker.py` uses `ops.swap_blocks_batch` (copy engine) for D2H and for large pages.
   - A Triton kernel that reads *pinned* host memory is used only for small pages (`THRESHOLD_BYTES`). Our pages are MiB-sized, so it uses the DMA path.
   - Host memory is pinned via `cudaHostRegister` (`cpu/host_register.py`). It falls back to pageable if registration fails.
   - This is explicit copies from pinned memory, not managed memory/UVM.
7. **Caveats to test.**
   - GDN state is checkpointed only where a scheduler step ended on a block boundary. The reusable prefix for a follow-up request rounds down to the last checkpoint ≤ the shared prefix end. The tail of up to one step (≤ `max_num_batched_tokens`) is recomputed.
   - The prefix-junction checkpoint from our S3 design is offloaded only if it lies on a chunk boundary.
   - `enable_mamba_shared_prefix_checkpoint` exists but applies only with EAGLE (`vllm/config/cache.py`).
   - Each document stores about ⌈150K/8192⌉ ≈ 19 GDN checkpoints × 49 MiB ≈ 0.9 GiB of host memory, on top of 2.3 GiB of FP8 KV **(estimate)**.

**Flags (native, recommended):**
```bash
vllm serve Qwen/Qwen3.5-9B \
  --enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --kv-offloading-backend native \
  --kv-offloading-size 400            # GiB of host RAM (total across TP ranks)
# do NOT add --disable-hybrid-kv-cache-manager; do NOT use --kv-offloading-backend lmcache
```

**Equivalent explicit form, exposing the tunables:**
```bash
--kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both",
  "kv_connector_extra_config":{"cpu_bytes_to_use":429496729600,
    "eviction_policy":"lru",            # or "arc"; or out-of-tree via "cache_policy_module_path"
    "store_threshold":0,                # 0 = store everything (>=2 = store only after N sightings)
    "offload_prompt_only":true,         # default True
    "sync_load_budget_bytes":0}}'       # >0 = load hits inside the step instead of async
```
- Keys found in source: `cpu_bytes_to_use`, `eviction_policy`, `cache_policy_module_path`, `store_threshold`, `max_tracker_size`, `offload_prompt_only`, `block_size`/`blocks_per_chunk`, `sync_load_budget_bytes`, `secondary_tiers`, `backpressure`. Sources: `vllm/v1/kv_offload/{base.py,cpu/spec.py}` and `offloading/scheduler.py`.
- `--mamba-cache-mode` is deprecated. It is derived from `--enable-prefix-caching` (`vllm/engine/arg_utils.py:2337`).
- Alternative: `VLLM_USE_SIMPLE_KV_OFFLOAD=1` gives `SimpleCPUOffloadConnector`, which is also `SupportsHMA` and has `MambaSpec` handling in `vllm/v1/simple_kv_offload/manager.py`. It is less featureful and its align-mode behaviour is **UNVERIFIED**.

---

## 3. Back-of-envelope: restore 150K tokens vs recompute (all **estimates**)

**Restore over PCIe4 x16**

| Item | Bytes | @25 GB/s (good, batched DMA) | @11 GB/s (≈ vLLM v0.11 native 88 Gbps, LMCache Table 5, H100 box) | @7 GB/s (22% of PCIe4, Strata's naive-copy utilization) |
|---|---|---|---|---|
| FP8 full-attn KV, 150K × 16 KiB | 2.46 GB (2.29 GiB) | 0.098 s | 0.22 s | 0.35 s |
| GDN checkpoint | 0.051 GB (49 MiB) | 0.002 s | 0.005 s | 0.007 s |
| **Total** | **≈2.51 GB** | **≈0.10 s** | **≈0.23 s** | **≈0.36 s** |

BF16 KV would double these figures (about 0.2–0.7 s).

**Recompute on one A100-40GB (BF16, 312 TFLOPS dense peak)**

Assumptions: about 9e9 parameters. The 8 attention layers have 16 query heads × head_dim 256 (assumed; consistent with 4 KiB/token/layer BF16 KV). GDN layer cost is folded into the linear term.

- Linear/MLP: 2 · 9e9 · 1.5e5 ≈ 2.7e15 FLOP.
- Causal attention: 8 layers × 2 · 4096 · (1.5e5)² ≈ 1.5e15 FLOP.
- Total ≈ 4.2e15 FLOP. That is ≥13.5 s at 100% of peak and **≈25–30 s at 45–55% MFU**.
- Replace this with the measured EXP-002 cold-prefill time once one is logged for a 150K document.

**Ratio:** restore is about **70–300× cheaper** than recompute.
- The 0.1–0.4 s restore is also ≪ the per-step budget, so it can be hidden by async loading.
- Compute-vs-load mixing (Cake, HCache, KVPR, CacheFlow) gives at most a fraction of 0.1–0.4 s here, so it is not worth building.
- The real risk is a **miss**: the document not in any tier, or the GDN checkpoint missing at the needed boundary, which forces about 25 s of recompute.

**Host capacity:** about 3.2 GiB per 150K-token document (KV plus about 19 GDN checkpoints). 400 GiB holds about 120 documents of that size.

---

## 4. Top 3 actionable ideas for our setting (ranked)

1. **Turn on native `OffloadingConnector` with FP8 KV and a large pinned host tier (flags in §2), then validate GDN-boundary correctness.**
   - **Expected effect:** every re-prefill caused by GPU eviction when documents interleave becomes a load of about 0.1–0.4 s instead of about 25 s **(estimate)**. This is the single biggest QPS lever once more than 2–3 documents are live.
   - **Cost:** low. Flags only, plus tests:
     - a ROUGE equality check, cold vs CPU-restored (mirroring `test_mamba_cpu_offload_boundary`);
     - startup time for pinning 400 GiB;
     - a check that follow-up requests hit up to the last step-boundary checkpoint (connector metrics).
   - **Risks:** align-mode tail recompute (≤1 step per request); unknown pinning time; zero-error requirement.
2. **Document-aware admission and eviction for both tiers, plus delayed-hit handling.**
   - **Eviction score:** remaining expected requests of the document (≈6 minus served) × prefill FLOPs saved / bytes. This combines ATC'25 category reuse probability, Marconi FLOP-efficiency and KVFlow steps-to-execution, and prefers long documents for tail TTFT (T-LRU).
   - **Order:** GDN checkpoints are evicted last. Documents whose quota is done are evicted first.
   - **Plug-in point:** `cache_policy_module_path` (no fork). The CPU tier is so large it rarely matters, so the main use is the **GPU** prefix pool.
   - **Delayed hits:** keep followers parked while the leader prefills (our S3, plus the connector's `HIT_PENDING` defer) so a document is never prefilled twice. EXP-003 measured 3.4× prefill work without this.
   - **Expected effect:** removes the remaining duplicate or cold prefills. The likely gain is tens of percent of QPS under interleaving **(estimate)**.
   - **Cost:** medium. A policy class plus a scheduler hook.
3. **Prefetch the next document's KV and GDN checkpoint into the GPU pool while the current document decodes (KVFlow-style), with status-aware scheduling.**
   - Also make sure the shared-prefix-end GDN checkpoint is offloaded. Align the junction to `tokens_per_chunk`, or add a junction store job. SGLang's level-2 checkpointing (divergence plus request end) shows this keeps the hit rate while halving host writes.
   - **Expected effect:** hides the 0.1–0.4 s restore and the ≤1-step tail recompute per document, which lowers TTFT tails. QPS gain is small but positive **(estimate)**.
   - **Cost:** medium–high. Changes to the connector scheduler (`offloading/scheduler.py`) and the GDN checkpoint placement.

Not recommended:
- KV compression for transfer (KVTC, DCKV, IMPRESS) and compute/load splitting (Cake, HCache, KVPR, CacheFlow). On a DRAM tier over PCIe4 they save at most about 0.1–0.3 s, and most add accuracy risk.
- HCache's hidden-state storage is larger than FP8 KV for us.

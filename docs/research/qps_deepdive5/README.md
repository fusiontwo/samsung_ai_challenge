# Deep-dive 5 (2026-12-09): sources mapped to the profiled root causes RCR-1..8

Loop step "study >= 40 SOTA papers/code" for the profiling round of 2026-12-09
(`profiling/reports/bottleneck_root_causes.md`). Two research passes, each told to skip everything already covered
in `literature_matrix.md`, `qps_deepdive{,2,3,4}` and `sota_2025`, and to use generic search queries only:

| file | scope | sources | rows |
|---|---|---:|---:|
| `A_kv_prefix_slo.md` | exact KV capacity (RCR-1), hybrid prefix checkpoints (RCR-8 / RCR-2), SLO scheduling (RCR-6) | 26 | 22 |
| `B_kernels_frontend.md` | decode fixed part (RCR-5), decode KV slope, prefill attention, frontend (RCR-8) | 27 | 22 |

53 sources in total (each page, paper or code file opened by the research agent; gaps marked UNVERIFIED there). Exact
techniques only for anything that can reach a submission; approximate ones are listed as excluded.

## Ranked by the bottleneck they address (estimates are MODEL / EST, nothing below is measured on the A100)

| RCR | idea (source rows) | exact? | estimate | verified in code today | next step |
|---|---|---|---|---|---|
| RCR-8 tail, RCR-2 recompute | **JCK**: 64-token junction checkpoints so later siblings resume at the shared-prefix junction instead of the last 1088-token page (A 15-17) | yes (FP order of a prefix hit) | official sample, last request en_sum_blank/147/1: recompute 1,050 -> 154 tokens, about -0.13..-0.20 s; over the sample's 50 siblings avg recompute 828 -> 253 tokens (token counts from the real prompts, `junction_recompute.py` below); W03 about +1..2 % | v0.34 has the pieces (`prefix_match_unit`, partial hash hits, CoW partial blocks, `enable_mamba_shared_prefix_checkpoint`) but the junction checkpoint is gated on an EAGLE group (`kv_cache_manager.py` ~L188) and the junction is only defined when the attention hit runs past the Mamba hit (`shared_prefix_boundary`, ~L345). In our workload the siblings diverge inside the leader's last, partial page, so it also needs the leader's partial attention page keyed at 64 tokens. | CPU unit test of the KV manager with our hybrid layout, then a dev exactness test (sibling outputs with and without junction hits), then A100 |
| RCR-8 tail | **FE-TOK** (implemented, flag): exact split tokenization + renderer workers (B 19 for the faster-BPE alternative) | yes (0 mismatches: unit tests, 206 InfiniteBench texts, 8,081 fuzz texts) | last request about -0.15..-0.25 s | done | A100 campaign 19 step 7b |
| RCR-5 decode fixed part | **EMB-SO**: stream-ordered CPU embedding gather: async D2H of ids -> C host function gather (`cudaLaunchHostFunc`) -> async H2D, so the CPU never blocks before the graph replay (B 9, 10, 13) | yes (same rows, DMA copies only, no UVA) | decode step -0.15..-0.5 ms exposed launch + sync (agent: up to -1.9 ms, not supported by the prof-prod trace, see below); big prefill chunks: the single-thread gather of 7,616 rows (62 MB) shows as ~1-8 ms GPU gaps | `vllm_plugin.py:765` `input_ids.to("cpu", non_blocking=False)` runs right before `run_fullgraph` (`model_runner.py` ~L2051-2085, `model_states/default.py` ~L121); profiler gap attribution: `aten::index_select` 300 ms in 38 gaps (prof-prod), 148 ms in 136 gaps and `cudaGraphLaunch` 93 ms in 215 gaps (prof-v122) | implemented 2026-12-09 (flag `HERMES_EMB_SO`, `src/hermes/engine/emb_so.py`, `src/hermes/csrc/emb_gather.cpp`; tests 20/20 on the dev GPU); A100: campaign 19 step 7c |
| RCR-5 | GDN decode SM80 tile backport (B 14, vLLM #68576) | bitwise | -0.06..-0.16 ms per step | not checked | A100 microbench |
| RCR-5 | decode-attention memory pipeline (QServe-style `cp.async` stages for int8 K/V and scales) (B 15, 16) | yes (order of reduction) | slope 1.61 -> ~1.1 ms per 100K | dec2 reached 1.13 but +0.6 ms fixed | per-bucket launch config |
| RCR-5 | GEMV prologue/epilogue fusion, MegaOps-style tile signalling, MPK megakernel (B 1, 2, 4, 5) | FP order | -0.4..-2.4 ms per step | — | high effort; after EMB-SO |
| RCR-1 KV capacity | layer-wise host streaming of a lone summary's KV (OrbitFlow, ConServe, CacheOPT; A 1, 3, 7, 9) | yes | W03 +7..15 % if 25-50 % of the blocked time becomes prefill progress | — | sim first (blocked-phase model) |
| RCR-1 | activation reserve -> KV (Elastic KV, eLLM; A 4, 5) | yes | W03 +4..7 % per GiB lent | static variant = the pool sweep already in the sim (+60 pages +3.2 %) | sim the chunk 7616 -> 3264 trade |
| RCR-6 sibling stall | start-up page reserve for queued siblings, prefix pinning, EDF by TTFT deadline (A 10-14) | yes | removes the 9.99x TTFT stall; QPS indirect | — | sim |

Excluded as not exact: Tail-Replay / SuffixReplay, PrefixChain, HybridCache (A 19-20), BlockBPE (B 20). Rejected as
harmful: bounded detokenizer priming of vLLM v0.35 / the v0.34 Rust frontend (B 21): it stops 4-5-token answers from
leaving in one chunk, so short answers would stream at decode pace and their TPOT ratio would exceed 10x.

## Checks of the agents' claims (2026-12-09)

* **EMB-SO size.** Decode-only steps of the prof-prod trace (profiler on, 13 consecutive pairs): GPU idle within the
  step period median 784 us (p90 940 us) of 14.7 ms, as a chain of 50-230 us gaps before the embedding H2D, the DtoD
  into the graph input buffer, the rope-position kernel and the first graph kernels, i.e. operations launched after the
  sync. The agent attributed the ~1.9 ms decode fixed part not explained by kernels to the embedding sync.
  The prof-prod trace (FP8 config, profiler on) has a decode GPU span of 11.93 ms that equals the kernel sum (11.83 ms),
  and only 41 gaps of 1-10 ms in a 35 s window (mostly prefill `index_select`), so the sync is not a ~2 ms per-step
  gap there. The exposed part after the sync is index_select + H2D + `cudaGraphLaunch` (profiler-inflated 0.43 ms
  per gap in prof-v122). Unprofiled size: NOT MEASURED (nsys).
* **JCK does not trigger in our workload with stock v0.34 machinery (code read + real prompts, 2026-12-09).**
  `shared_prefix_boundary` is set only when the attention hit runs past the Mamba hit. The attention group registers
  fine-grained (64-token) entries only at each request's *final* prompt boundary (`FullAttentionManager.
  _cache_partial_tail_block`: "intermediate hash boundaries inside the same cache block are intentionally skipped").
  In the official sample every sibling diverges *before* the earlier requests' tails: the last request shares 120,621
  tokens with en_sum/147/0 (tail 120,640) and 120,662 with en_sum_blank/147/0 (tail 120,704). So with
  `prefix_match_unit: 64` alone the last request still recomputes 1,050 tokens, and the whole sample saves only 19K
  of 1.24M recomputed tokens (1.5 %). A working JCK needs three changes: (1) register every 64-token boundary of the
  attention group's partial tail block, (2) lift the EAGLE gate so the second sibling stops its chunk at the junction
  and checkpoints the GDN state there, (3) `prefix_match_unit: 64`. Then the third and later siblings resume at the
  junction (the 1,050 -> 154 figure above). This is a change inside vLLM's hybrid prefix cache: deferred until it can
  be tested end to end (accuracy risk), not started.
  Design notes from the code read: (a) the junction itself is cheap to find in our plugin: with `prefix_match_unit:
  64` every request carries 64-token block hashes, and S3 (`prefix_defer.shared_hash_blocks`) already compares them
  with the in-flight siblings, so J = shared units x 64 without touching tokens; (b) vLLM then stops the second
  sibling's chunk at J and checkpoints the GDN state there once `request.shared_prefix_boundary = J` and the
  EAGLE gate is lifted; (c) the hard part is the attention side: the block pool keeps one hash per block, and the
  second sibling's block containing J is filled by its own suffix in the same prefill, at which point its full-block
  hash replaces any partial entry at J. A durable junction entry needs a copy of that block made at J (a CoW at
  registration time) or a pool that keeps several hashes per block. vLLM's own tests for this path:
  `tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py`, `test_mamba_eagle_resume_checkpoint.py`.
* **JCK gate.** Confirmed in `vllm/v1/core/kv_cache_manager.py`: `mamba_shared_prefix_checkpoint = enable and
  bool(eagle_group_ids) and enable_partial_hash_hits and num_reprefillable_tokens == 0`. Upstream PR #62278 states
  "No behavior change without EAGLE"; the reason for the gate is not documented. Lifting it is a code change with an
  accuracy risk (hybrid prefix bugs have collapsed accuracy before, e.g. upstream #61282), so it needs the tests above.
  **Update (2026-12-09 evening):** upstream #66234 (merged 2026-11-20, in v0.35.0 of 2026-12-08, not in v0.34) drops
  `bool(eagle_group_ids)` and `num_reprefillable_tokens == 0` from this predicate as part of the lookahead-hash refactor
  (~8K diff lines), i.e. change (2) exists upstream. Change (1) does not: the attention group still registers only each
  request's final 64-token tail, so in the official sample the second sibling's attention hit stops at the 1088 page
  (119,680), never past the Mamba hit, and no junction is defined. JCK on v0.34 would mean backporting the gate part of
  #66234 plus our own change (1).
* **Hardware note carried from deep-dive 4.** Our pod is an A100-SXM4-80GB (2.04 TB/s, 400 W); the evaluator is an
  A100-40GB PCIe (1.56 TB/s, 250 W). Memory-bound savings are worth more there.

Junction token counts: `benchmarks/analysis/junction_recompute.py PROMPTS.jsonl` (tokenizes the 60 sample prompts,
replicates the official arrival order; MODEL: assumes every cached prefix is still resident).

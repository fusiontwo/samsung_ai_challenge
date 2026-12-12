# SOTA triage for the 12-12 submission (directive "SOTA-driven acceleration & top-8 recovery", ~18:45 KST)

All numbers below come from existing traces and source; labels: MEASURED (A100 run on file), MODEL, SOURCE (code read).
Reference workloads: T8 = no-reuse overload (the run that tracks the official score), T2 = public-sample burst
(shared book prefixes). Golden T8 critical path (MEASURED, 12-12): 438.4 s = GEMM 169 + attention 131 + decode-only
74.8 (45.8 while an admitted prefill waits for KV pages) + other prefill 36.3 + other 27.3.

| Candidate | Existing support (golden) | Removable cost | Impl. time | Validation time | Risk | Decision |
|---|---|---:|---|---|---|---|
| P0-A Marconi-style hybrid prefix checkpoints | vLLM 0.34 align-mode Mamba cache (1088-token blocks; interior GDN states nulled, 2-3 state blocks per request; prefill checkpoint at the last prompt boundary) + HERMES junction pin / sibling reserve | T2: 33,524 prompt tokens = only the block-alignment loss (MEASURED: uncached 1,238,318 = exact-LCP minimum 1,204,793 cut to 1088-token blocks: 1,238,317; 0 eviction or state misses); MODEL <= ~3.9 s of T2 (~1.6 %). **T8: 0 (no reuse)** | >= 1 day (finer GDN checkpoints change the hybrid page layout) | A100 T2 + regression | medium | **not today** |
| P0-A' demand-driven offload | host KV tier writes every computed block to pinned host memory (vLLM offloading connector) | T8: 46.8 GB D2H, 5.60 s of transfer time on its own stream (MEASURED), 0 restores; T2/public: 21 GB, 0 host hits in every run on file. Critical-path share NOT MEASURED (async copy) | 1-2 h | A100 A/B (effect < run-to-run noise of ~1 %) | revisit workloads lose their host hits | **not today** (research arm: golden with host tier off on T8) |
| P0-B Hydragen / cascade shared-prefix decode attention | none for int8 paged KV (vLLM cascade = FlashAttention backend only; golden uses TRITON_ATTN + own split-KV int8 decode kernel) | T2: MODEL ~1-2 s (sibling short answers, ~190 shared decode steps); **T8: 0** | new int8 cascade kernel path | A100 kernel + E2E | high | **not today** |
| P0-C same-request lookup (adaptive k) | golden: n-gram k=1, n=2..4, GPU proposer, split-KV kernel takes the 2-row verify | CPU replay of golden T8 outputs (`results/recovery_1212/lookup-*.json`): n=1..6 k=1: summary forwards -4.4 % (6354 -> 6074); k=8 vote: -10.7 % but 9-row verification; MODEL T8 +0.7 % for n=1..6 k=1 | done | in q79 | low | **in rc10** |
| P1-A Mirage-style fusion | inductor fusion in the compiled graph; LL-DCE | prefill memory-bound ops ~11 s total (bubble table, 326e2a5); one or two fusions MODEL 2-3 s | 0.5-1 day incl. kernels | A100 micro + E2E | medium | **not today** |
| P1-B Stream-K / shape dispatch | cuBLAS (default) | q67 sweep (MEASURED, A100): cuBLAS/cuBLASLt best or tied on every prefill shape (M 7616: 212-221 TF/s); only M=1088 o_proj / out_proj TunableOp -12 % (~0.03 ms x 32 calls per tail chunk = ~0.02 s per T8) | - | - | - | **excluded** |
| OPEN-CHUNK (Q&A 12-12) | none | 0 QPS by design; removes the short-output TPOT coalescing lottery (validity) | done | in q79 | low | **in rc10** |

## Why T8 has no large exact lever left today
The official-like run has no prefix reuse, so cache-reuse ideas (Marconi, Hydragen) cannot remove work there. Its
45.8 s of KV-paced decode come from the attention KV of one decoding document plus one partially prefilled document
filling the 5.51 GiB pool (286,261 tokens); the blocked prefill misses ~100 pages while the decode growth reserve is
2-4 pages (golden trace, `results/recovery_1212/kv-pressure-steps.csv`). Exact ways to break it (decode attention over
host-resident KV, a second KV precision tier) are multi-day projects; K3 eviction is approximate (excluded today).

## Record per new feature (rc10)
| Feature | Source | Implementation | Rules evidence | Numerical semantics | License | Validation |
|---|---|---|---|---|---|---|
| OPEN-CHUNK | organizer Q&A 20336450 (team question 20303414) | `src/hermes/engine/initial_chunk.py` (wraps vLLM `RequestState.make_request_output`, API process) | allowed (Q&A 12-12 17:54 KST) | tokens unchanged; only SSE chunk boundaries of the first 7-8 tokens | own code over vLLM (Apache-2.0) | CPU 38 tests on the image's vLLM; dev GPU probe PASS x2 (stream = non-stream text); A100 q79 |
| lookup n=1..6 | prompt lookup decoding (Saxena 2023) as in vLLM n-gram proposer | config only (`prompt_lookup_min/max`) | compliance row 4b (Q&A 20127248 item 9) | greedy verification by the target; tokens equal up to batch numerics | vLLM (Apache-2.0) | CPU replay; A100 q79 |

## Addendum 19:00 KST: "safe KV management" lever, CPU replay of the golden T8 pressure trace
`results/recovery_1212/kv-pressure-steps.csv` (golden T8, A100 80GB PCIe): 5 episodes > 0.5 s in which a partially
prefilled request waits for pages while one summary decodes (38.1 s of the 45.8 s attributed; outstanding 51-162 pages
of ~1,049 tokens). If the pool had P more pages, the blocked prefill could run P pages further during each episode,
turning decode-only steps into mixed steps. MODEL upper bound (prefill 8.6 K tok/s, no second-order effects):

| extra pages | GiB | decode-only converted | share of 438.4 s |
|---:|---:|---:|---:|
| 5 | 0.08 | 3.0 s | 0.7 % |
| 10 | 0.17 | 6.1 s | 1.4 % |
| 20 | 0.34 | 11.6 s | 2.6 % |
| 30 | 0.51 | 16.4 s | 3.7 % |

Where pages could come from: (1) GDN state pages in the shared hybrid pool (align mode, 3 GDN groups, about one running
state + one speculative block per group per running request: ~12 pages with two running requests) are required by
the running requests and by n-gram rollback: not removable. (2) The memory margin: the highest own peak on file is
23.117 GiB (rc6 public sample); internal gate 23.5 GiB own peak, RunPod host blip +0.414 GiB; so at most ~0.38 GiB
(~22 pages, MODEL <= 2.8 %) without breaking the internal gate on the worst workload on file, and it would need a new
A100 memory validation of every workload (the earlier directive forbids taking reservations down without that).
Decision: **not today** (MODEL upper bound within run-to-run noise of ~1-4 % between pods; an over-cap start or OOM
fails the day's slot). Cache-release-aware speculation (k up to 8 only in decode-only steps): replay -6.6 % summary
forwards beyond k=1 -> ~5 s of the ~76 s decode-only (1.1 %), and rows of 1+k query tokens take a kernel path that
broke under MTP on 12-10: **not today**.

## Addendum 19:10 KST: K8V4 (INT8 K / INT4 V) go / no-go, and what KV capacity buys the over-7x TTFTs
**Page math** (vLLM 0.34 `interface.py` page unification; Qwen3.5-9B: 4 KV heads x 256, GDN 32 V heads x 128 x 128
fp32 + conv 3 x 8192 bf16; server log "block size 1088", "mamba page padded 4.64 %"). Per attention layer and token:
K8V8 2,048 B payload + 16 B scales; K8V4 1,536 B + 16 B. GDN state page 2,146,304 B (fixed) -> block 1,088 -> 1,408 tokens
(64-aligned), page 2,245,632 -> 2,185,216 B, 273 -> 280 blocks in the same 4.61 GiB, attention capacity ~297 K -> ~394 K
tokens (+33 %, ~+89 old pages). MODEL; nothing measured.
**No-go today:** vLLM 0.34 has no asymmetric per-token-head dtype (the int8 cache shape is symmetric in K and V); needs a
dtype handler + backend shape, a new write kernel, SEG-FA2 gather and PthDecode (plain, spec, ragged, LL-DCE) changes,
warm-up shapes, CUDA graphs, host offload layout; block 1,408 forces the prefill chunk 7,616 -> 7,040 (8,448 > 8,192 batched
tokens), so every controller calibration and the activation plan need re-measurement; 4-bit V accuracy on 200 K-token
summaries unknown (FP8 KV already flipped one MC answer, I-11); sota_matrix E-2 estimated 4-6 days. `turboquant_k8v4` (no
HERMES kernels, dequantizes the full prefix on continuation) and `int4_per_token_head` (4-bit K) are not substitutes.
**TTFT of the six over-7x requests** (golden traced T8, dec-ab pod, `critical_path_ab/steps.csv` classes): API +
tokenization 0.11-0.14 s; queue behind others' prefill/mixed steps 87-203 s; KV-paced decode-only ahead 7.8-35.6 s;
policy decode-only ahead 9-20 s; own prefill 13-31 s; own KV wait 0-15.5 s.
**MODEL (upper bound) with extra pool pages**, episode-capped as above: +30 pages: makespan <= 22.3 s (5.1 %), the six
TTFTs -15.2..-22.3 s; +60: 29.6 s (6.8 %), -20.0..-29.6 s; +89 (K8V4): 30.1 s (6.9 %), -20.5..-30.1 s; needed for 7x on rc10:
3.9-23.2 s. KV capacity is the one lever that moves both; saturates near +60 pages (38.6 s of KV-paced time in total).

## Addendum 19:25 KST: GPU-resident KV assumption (KVX, SEG-HOST) go / no-go
**KVX (12-06, `src/hermes/engine/kvx.py`, compliance row 5b):** decode-only; FP8 KV on the FlashInfer backend (hooks
`FlashInferImpl.forward`), CPU kernel `csrc/kvx_cpu_attn.cpp` reads FP8; needs K3 (`HERMES_KVC`) to pick and free blocks;
FULL CUDA graphs off while a KVX row is live. Production today is int8_per_token_head on TRITON_ATTN + PthDecode: KVX's
hooks, format and kernel do not apply. Measured (dev): 9.3 GB/s of FP8 KV per Zen5 core; A100-host model: one Zen3 socket
~120 GB/s -> 13.7 / 28.5 ms of CPU attention per token at 100 K / 209 K context (GPU decode step 14.5 ms) -> OFF ("net
negative at 1 socket"). Evaluator CPU core count unknown (Q&A: 512 GiB RAM). Track B: no-go (no compatible engine, TPOT).
**SEG-HOST (Track A, I-09 OPEN, sota_matrix E-1 8-12 d):** not implemented. The host mirror already exists (the offload
connector writes every computed block: 46.8 GB on T8, 0 restores), but vLLM's KV manager has no non-resident blocks for a
running request; releasing a prefill's early pages, SEG-FA2 reading those segments from pinned host memory, and restoring
before decode are the deep block-manager change. Transfer replay of the golden T8 episodes (`critical_path_ab`, median
full-chunk step 0.88 s, 2,064 B per token and layer x 8 layers, PCIe 20 GB/s, 90 % of each chunk's re-read hidden behind its
attention [EST]): host part 0.66-2.91 GB per episode, 0.03-0.15 s H2D per chunk, 45 GB H2D in total, restore 0.03-0.15 s;
MODEL net upper bound 32.4 s (7.5 %), not counting the decode of the streamed request that still waits for GPU pages.
**Decision: no-go today** (no reusable engine for int8 KV, multi-day block-manager work, no A100 budget, no time to validate
accuracy / SLO / memory). Long-term: "Stage-aware heterogeneous KV residency" next to dynamic memory partitioning.

## Addendum 19:35 KST: proposer ranking and confidence-gated multi-token lookup (CPU replay, three document sets)
Tool `benchmarks/analysis/lookup_oracle.py` (val/rc10-1212); outputs `results/analysis/20261212-lookup-oracle/`.
vLLM 0.34 GPU n-gram scan (`v1/worker/gpu/spec_decode/ngram/speculator.py`): longest n first, then the RIGHTMOST
occurrence (one max over packed (n, pos)); no match -> the last token repeated. So "longest + most recent" IS rc10.
Replay on recorded outputs (proposals from the committed prefix only; the output scores them), summaries (max_tokens
1200, the decode critical path):

| set | positions | class A / B_longest / B_shorter / C | oracle k=1 (longest / any) | rc10 fwd | freq | backoff | online | conf k<=4 (rows/fwd) |
|---|---:|---|---|---:|---:|---:|---:|---:|
| T8 (rc10 run) | 6,690 | 17.8 / 20.2 / 16.3 / 45.8 % | 37.9 / 54.2 % | 5,775 (1.158 tok/fwd) | -2.2 % | -2.5 % | -2.0 % | -3.5 % (2.16) |
| public (rc10 run) | 8,642 | 19.0 / 20.5 / 18.6 / 41.9 % | 39.5 / 58.1 % | 7,386 (1.170) | -2.3 % | -2.5 % | -2.2 % | -3.4 % (2.19) |
| holdout (rc9 run, disjoint books) | 7,813 | 15.5 / 20.5 / 17.4 / 46.6 % | 36.0 / 53.4 % | 6,878 (1.136) | -2.7 % | -2.7 % | -2.6 % | -3.2 % (2.13) |

rc10 replay 5,775 vs the measured online ~5,788 summary forwards (T8): the replay mirrors the engine. Short answers: rc10
already accepts 94-98 %; conf k<=4 cuts their forwards 41-45 % but they are not on the decode-only critical path.
Best observable k=1 ranker: 1.168-1.200 tokens per forward (target 1.3+ not reachable); the k=1 oracle (~1.36-1.40) needs
the future token. **E2E MODEL:** -2.5 % of the ~75 s decode-only time = ~1.9 s (backoff, k=1); -3.5 % = ~2.6 s (conf k<=4).
Costs not yet subtracted: a CPU proposer in the engine loop instead of the GPU scan (host sync + H2D per step), and for
k > 1: GDN speculative state blocks = k per GDN group per request (`mamba/abstract.py`: num_speculative_blocks =
num_speculative_tokens; 3 groups) -> k = 3 holds 6 more pages per running request (page model: -3..-6 s under KV pressure),
and rows of mixed lengths leave the multi-query PthDecode route (uniform 1 + k only) for the stock kernel. ReplaySSM
(frees those blocks) is Mamba2-only in vLLM 0.34, not GDN. **Decision: no-go** (below the 5 s threshold before costs;
k > 1 likely net negative under KV pressure).

## Addendum 20:25 KST: remaining system bubbles (directive "REMOVE THE REMAINING SYSTEM-LEVEL BUBBLES")
Evidence: golden traced T8 (`results/a100pod/20261212-dec-ab/golden-t8`, HERMES_STEP_TRACE=2: free blocks, partial-prefill
outstanding blocks, waiting set from the per-request lines; need = ceil(prompt / 1088) + 6 GDN pages).

| Bottleneck | Existing cost (MEASURED) | Actually removable | Required change | Validation |
|---|---:|---|---|---|
| P0 memory-fit joint selection in KV-paced decode-only | 38.6 s | **0 s**: at no KV-paced step does any waiting request fit whole in the free blocks (free median 5, max 146; smallest waiting prompt 72+ pages); still 0 s with +16 / +22 / +30 pages, 1.1 s with +60. A chunk of another request fits in 8.5 s, but starting it makes a second stalled partial prefill (the first still needs 29-49+ pages) | none | rejected by trace |
| P1 multi-step planner (policy decode-only, I-19 banking) | 21.1 s | cause is the TPOT allowance, not memory (a request would fit whole in 12.1 s of it). Removing it needs shorter or re-planned chunks, which add a weight pass per step and move TPOT; I-19 replaced partial chunks after measurement (12-10). MODEL <= ~5 s, SLO-sensitive | new planner in slo_controller | >= 2 A100 sessions with SLO margins: not today |
| P0-B checkpoint-backed parking of a stalled partial prefill | 38.6 s (upper bound) | unknown: needs preemption with exact restore of attention pages AND the GDN state at the park boundary (I-18 removed self-preemption after 171K recomputed tokens); parked requests are the ones already at 7.1-7.6x TTFT | vLLM preemption + host restore for hybrid align mode | >= 1 day + A100 |
| P1-B selective GDN (BV8 for draft-less rows) | GDN decode share NOT MEASURED in release runs | MODEL <= 2-3 s | split of the spec GDN path in mamba_hybrid | A100 micro + E2E |
| P2 LM head per decode step | 1.89 GiB weight read = ~1.05 ms / step (required) | ~0.1 s (fp32 logits are 2 rows x 248,320 = 2 MB per step) | none | rejected by arithmetic |
| Workspace reclamation (rc11) | KV pages | dev: 168 -> 190 pages (+13 %), transient reserve unchanged; A100 in q80 | done (`HERMES_SEG_TRANSIENT`) | q80 running |

Decision: no new scheduler candidate today; rc11-workspace is the only integration candidate.

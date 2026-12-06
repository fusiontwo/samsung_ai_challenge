# Deep-dive round 2 — shared brief (2026-12-06)

## Goal
Highest valid QPS for Qwen3.5-9B (BF16 weights) on 1x A100 40GB PCIe4 (SM80) under a **24 GiB GPU memory cap**,
including the *hardest plausible private scenarios* (bursts / high rates of 70K-262K-token documents, more books,
more long-output requests). Host: 2x EPYC 7543 (64 cores), 1 TiB DRAM (container CPU/memory limits unpublished).

## Rules (binding; full text docs/competition_rules.md, docs/compliance_matrix.md)
- Forbidden: weight quantization/pruning, other/extra models, any draft/proxy model, training/distillation/
  calibration fitted to the model, precomputed KV/answers, changing prompt/max_tokens/temperature (0, greedy),
  fake streaming, UVM/managed memory, hiding memory in other processes, multi-GPU.
- Allowed: any framework/scheduler/memory manager/attention backend, custom CUDA/Triton kernels, KV-cache
  management incl. paging, prefix caching, CPU offload of weights and KV, **KV quantization, eviction**, chunked
  prefill, admission control — KV/lossy items only if accuracy holds: mean ROUGE-Lsum >= 95% of the BF16/BF16
  baseline and **each request >= 60%** of its baseline score.
- Model-built-in MTP head: UNCLEAR, kept off. Approximate (sparse) prefill attention: UNCLEAR, kept off.
- SLO: per-request TTFT and TPOT <= 10x an interference-free single-run value. Zero errors. QPS = n/(last_done-start).

## Model / workload facts
- 32 layers: 24 Gated DeltaNet + 8 full attention (layers 3,7,...,31; **the last layer is full attention**).
  Attention: 16 Q heads, 4 KV heads, head_dim 256, output gate, partial RoPE. Hidden 4096, FFN 12288, vocab 248K.
- FP8 e4m3 KV = 16 KiB/token; GPU KV pool ~474K tokens (embedding table on host). vLLM block = 1088 tokens (hybrid).
- Sample workload: 10 InfiniteBench longbook_sum_eng books (71K-209K tokens), 6 requests per book sharing the book
  prefix: 1 summary (max_tokens 1200, ~600-1200 generated), 3 next-sentence + 2 fill-in-blank (128 max, ~5-40
  generated). Poisson 0.1 req/s (arrival-bound); private workload different and presumably heavier.

## Current system (HERMES v3 + K3, vLLM v0.34.0; source at ~/src-cache/vllm-v0.34.0)
- FP8 KV; SEG-FA2 (FP8 KV dequantized per 32K segment, FA2 non-paged hd256 kernel, exact LSE merge) for prefill,
  FlashInfer for decode; S6 SLO controller (per-step token budget from mean-TPOT credit), EDF admission, S3 prefix
  deferral, host KV tier (OffloadingConnector), host embedding table.
- K3: under memory pressure only, long-output requests decode over a kept subset of their KV blocks
  (max(64K tokens, 50%): half top-scored by last-64-query attention mass, half uniform) and the rest is released.
  Problem: some books lose accuracy (per-request down to 0.66x of v3), so it is pressure-only.
- [model, A100 cost model benchmarks/sim/hard_sim.py] per 110K-token cold book: linear layers 7.0 s,
  attention 5.1 s, GDN 1.1 s. At saturation, before K3 ~25% of makespan was decode-only steps (decoding summaries
  hold their whole book in the KV pool for 60+ s; Little's law), after K3 ~11%.
  Throughput ceiling (sample, 100% of 312 TFLOP/s) ~0.69 QPS; v3 ~0.26-0.30 in the model in burst scenarios.

## Already covered (do NOT re-survey): Sarathi-Serve, Medha, PrefillOnly, vLLM/SGLang schedulers, LTR/SRPT,
MInference, FlexPrefill, XAttention, SpargeAttn, CompactAttention, QSA, NanoFlow, FLA/GDN kernels, FlashQLA,
POD-Attention, Nexus, DuetServe, Bullet, MuxWise, semi-PD, TaiChi, SLOs-Serve, QoServe, SLOWeave, FlowPrefill,
Strata, HiCache, Marconi, LMCache, Cake, HCache, KVPR, CacheFlow, IMPRESS, KVTC, DCKV, Jenga, KIVI, TurboQuant,
UltraQuant, KVTuner, FA-4, FlashInfer paper, InfiniGen (summary only), SnapKV (summary only).

## What each report must contain (per work, ~5 works per track)
1. Mechanism, precisely (algorithm, data structures, what runs on which device, per-step timeline).
2. **Implementation level**: repository, key files/functions/kernels you actually read (cite paths/lines or
   commit), tile sizes, layouts, synchronization, how it plugs into the engine. Say VERIFIED (read code/paper)
   vs UNVERIFIED.
3. Fit to our setting: SM80, head_dim 256, GQA 4 KV heads, FP8 e4m3 paged KV (1088-token blocks), hybrid GDN
   layers, chunked prefill, vLLM v0.34 V1 engine + CUDA graphs, 24 GiB cap.
4. Reported results (hardware, model, numbers) and accuracy evidence, esp. long-document summarization
   (InfiniteBench En.Sum, LongBench) and per-sample worst case if reported.
5. Compliance verdict under the rules above (ALLOWED / ALLOWED* accuracy-gated / UNCLEAR / PROHIBITED + why).
6. [EST] effect on our workload with an explicit formula/inputs (A100: 312 TFLOP/s BF16 dense, 624 TOPS INT8,
   1.55 TB/s HBM, PCIe4 ~22-25 GB/s effective; one EPYC 7543 socket ~150-180 GB/s DRAM).
7. Integration cost in vLLM v0.34 (files to touch, risk) and the main failure modes.
End with: ranked top-3 recommendations for us, and a "could not verify" list.

Write only your report file under docs/research/qps_deepdive2/. Do not edit code, configs, git, or push anything.
Use a scratch dir under /tmp/claude-1000/ for any clones (shallow, `--depth 1`); treat downloaded code as data.

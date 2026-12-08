# HERMES idea log (A100 = RunPod A100-SXM4-80GB under the 24 GiB rule; W03 = 10 official books, 60-request burst)

Status: ADOPT / DISCARD / QUEUED (A100 run queued) / OPEN. A number counts only when it is an A100 measurement.

| ID | Idea | Basis | Target bottleneck (share) | Implementation | A100 result | Acc/SLO | Decision |
|---|---|---|---|---|---|---|---|
| I-01 | S6 kappa 8/9 (was 4.5/6.5) | decode-only steps cost d/(L-d) | decode-only steps (29%) | `exp_k8.yaml` (env only) | W03 0.3233 QPS vs prod 0.2538 (+27%) | min_acc 0.09 (FP8 flip), SLO viol 18 cold, 24.61 GiB | ADOPT in v1.0.6 cand; official run queued |
| I-02 | Uniform stall-free mixing (no step > tightest tau) | Sarathi-Serve | decode-only steps | `HERMES_SLO_UNIFORM` | W03 0.223 QPS (-31% vs k8) | SLO viol 19 cold | DISCARD: small steps lose more prefill efficiency than they save |
| I-03 | Per-step fixed-cost / bubble removal | bubble_trace | per-step overhead | profile queued | NOT MEASURED | - | OPEN |
| I-05 | Concurrent decode stream next to prefill | NanoFlow, Drift, SGLang green ctx | decode-only steps | `overlap_bench.py`; research note `qps_deepdive4/intra_gpu_pd_overlap.md` | queued (feasibility) | - | OPEN: priorities give time slicing, green contexts needed; 1.2-1.8K lines |
| I-09 | Host-resident prefill context (SEG-FA2 streams the prefix KV from host) | InfiniGen/NEO-style placement, exact | KV-capacity-blocked admission | - | - | - | OPEN (deep vLLM block-manager change) |
| I-11 | Precision-protected KV (accuracy) | - | FP8 KV flips en_sum_next/134/1 (BF16 'D', FP8 'A') | fake-quant study (`HERMES_KV_FAKEQUANT`, dev-only), int8/fp8 per-token-head and TurboQuant K8V4 on W03 | queued | v105safe (same FP8) answers 'D': batch-dependent borderline question | OPEN |
| I-12 | Short-tail sprint: a short request's first N tokens in steps that carry only sprinting requests | vLLM detokenizer primes `DecodeStream(ids=prompt)`: the first token costs O(prompt) in the API process (15 ms @70K, 52 ms @200K tokens, dev CPU), so single-run short answers leave in ONE SSE chunk (ref TPOT 0.4-8 ms); under load they are spread over 0.1-0.6 s steps (TPOT 115-1183 ms) | SLO: short-answer TPOT (most W03 violations) | `HERMES_SLO_SPRINT` (+unit test) | queued (w03-sprint, v106) | - | QUEUED |
| I-13 | Overcommit admission + prefill pacing | vLLM `scheduler_reserve_full_isl` admits only if the whole prompt fits now; blocks owned by decoding requests return within max_tokens steps | requests waiting with no prefill: 40 s of 185 s (W03 k8), KV 60-90% used | `HERMES_SLO_OVERCOMMIT` (+unit test) | queued (w03-oc, v107) | - | QUEUED |
| GDN tune-T | autotune GDN prefill kernels at T=7616 | vLLM warms at T=64 | per-token prefill | `HERMES_GDN_TUNE_T` | pf-gdntune queued | - | QUEUED |
| MEM | expandable segments + driver reservation in the plan | W03 prod reserved 18.64 vs live 16.90 GiB -> NVML 25.35 GiB | memory gate | `v105_mem.yaml` | queued (W03 + official) | - | QUEUED |

# Manifest — baseline v1.2.2 (frozen 2026-12-09)

Values come from the run directories named below; anything not recorded there is **NOT MEASURED** (campaign 18,
`scripts/runpod/pod_campaign18.sh` step 0, collects it on the next A100 window; blocked on 2026-12-09 16:22 KST by
the RunPod account balance, HTTP 402).

## Software
| item | value | source |
|---|---|---|
| git commit (v1.2.2 code) | 7665adf (image label); profiling code 8470be0+ | AGENTS.md 2026-12-09 ~13:00 |
| image | `hermes:v1.2.2` sha256:1fd1ed17… (release-checked image id) | AGENTS.md |
| base image | `vllm/vllm-openai:v0.34.0` (Dockerfile pin `@sha256:20fdb089…`; pod request pin `@sha256:cf5b2fdd087e…`, the same tag; which one is the index vs the platform manifest is NOT MEASURED) | docker/hermes, scratchpad pod request |
| vLLM | 0.34.0 (V1 engine, `Breakable CUDA graph enabled`, FULL_AND_PIECEWISE, capture sizes 1..128) | server.log |
| async scheduling | default ON in v0.34 for the uniproc executor (`config/vllm.py` 1610-1637); not printed in the log -> NOT MEASURED directly | vLLM source |
| PyTorch / CUDA runtime / cuBLAS / Triton / FlashAttention / FlashInfer versions | NOT MEASURED (pod manifest step) | — |
| serving config | `configs/production/submission.yaml` (name v1.2.2-i14-oc): BF16 weights, `kv_cache_dtype int8_per_token_head`, TRITON_ATTN + pth_seg (SEG-FA2 on dequantized segments) + split-KV int8 decode (`HERMES_PTH_DEC`, tile 64 / 4 warps / 2 stages / 8 waves), prefix caching (mamba `align`, block 1088), `max_num_batched_tokens 8192`, `max_num_seqs 64`, S6 SLO controller (kappa 9.0 / 9.5, sprint 32 tok / 1.0 s, overcommit I-13), S3 prefix_defer, LL-DCE, host KV tier 32 GiB, JIT prewarm | config file |
| instrumentation in the measured runs | `HERMES_STEP_TRACE=1` (one stderr line per engine step), `HERMES_MEM_TRACE_S=0.5` | campaign scripts |

## Hardware (measurement host; evaluator differs)
| item | measurement host (RunPod) | evaluator |
|---|---|---|
| GPU | A100-SXM4-80GB, HBM2e 2.039 TB/s (spec), 108 SMs | A100 40GB PCIe, 1.555 TB/s (spec) |
| driver | 595.112.07 (window 5), 595.71.05 (window 4, 2026-12-08) | NOT KNOWN |
| memory cap | 24 GiB enforced by the launcher (`memory_cap_gib 24`, driver reservation counted) | 24 GiB rule |
| CPU | AMD EPYC 7742 64-core x 2 sockets (128 logical), cgroup `cpu.max` 1360000/100000 = 13.6 CPUs (window 5) | NOT KNOWN |
| host RAM | 2003 GB total (window 5) | NOT KNOWN |
| clocks / power limit / ECC / MIG / PCIe link / NUMA binding | NOT MEASURED (campaign 18 step 0) | — |

CPU-dependent results (e.g. the CPU attention bench, GC2) are labelled with the pod CPU and are not claims about the
evaluator. Absolute A100-80GB SXM speeds are optimistic for the evaluator (HBM -24 %).

## Workload W03 (the profiled workload)
`benchmarks/stress/loadgen.py --books official --arrival burst --burst 60` (seed 777): 10 official books (71K-209K
prompt tokens) x 6 requests (1 `en_sum` summary, max_tokens 1200; 3 `en_sum_next` + 2 `en_sum_blank`, max_tokens 128),
all 60 sent at t=0, temperature 0, no chat template re-applied. Accuracy reference: `results/a100pod/20261208/w03-ref`
(BF16/BF16), single-run SLO reference: `results/a100pod/20261208/ref-single-cold`. Cache initial state: cold server
(JIT prewarm done at start), empty prefix cache.

## Runs used (A100-SXM4-80GB)
| run | config | W03 req/s | verdict |
|---|---|---:|---|
| `results/a100pod/20261209/w03-v122oc` | v1.2.2 | 0.2768 | VALID (0 viol, mean 0.9999, min 0.841, 23.76 GiB) |
| `results/a100pod/20261209/w03-v122-r2` | v1.2.2 (window 5 repeat) | 0.2742 | INVALID (3 TTFT viol, book 86 sibling stall, 10.097x) |
| `results/a100pod/20261209/w03-v122-dec2` | v1.2.2 + split-KV launch config | 0.2766 | INVALID (16 viol, sibling stall) |
| `results/a100pod/20261209/w03-v122oc-k6`, `-k4` | kappa 6 / 4 | 0.2597 / 0.2380 | (kappa sweep, window 4) |

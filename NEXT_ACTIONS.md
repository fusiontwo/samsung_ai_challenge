# NEXT_ACTIONS (ordered)

## Needs the user (cannot be done by an agent)
1. **A100 access** (or any ≥24GB GPU) for all performance numbers. The dev host's GPU is an RTX 5080 16GB; the `gpu` ssh
   host (seralab-server) did not resolve on 2026-12-04 (Tailscale/WOL?). With access: `scripts/a100_campaign.sh`.
2. **Ask the organizers (Q&A page)**: (a) is the model's built-in MTP head allowed (self-speculative, no separate model)?
   (b) does zero-copy UVA access to pinned host weights count as allowed CPU offload? (c) how is the 24GiB cap measured
   (NVML device used / per-process / cgroup)? (d) container host-memory limit? (e) is the per-request 60% floor part
   of ranking eligibility?
3. **Approve a submission tag** only after `make release-check` passes on A100 results (1 submission/day; v1.0.0
   already used 2026-12-04). Candidate when ready: `v1.0.1` = `configs/production/submission.yaml`.
4. Optional: fix the throttled wired NIC (eno1 ~1 MB/s) or keep using the Wi-Fi proxy (`scripts/dev/netproxy.py`).

## Agent work, next
1. DONE: S3 (EXP-002/003), S5 (EXP-007: TTFT −30%, TPOT cost). Next: S6 TPOT guard (bounded prefill per mixed step).
   **A100 first check:** TPOT of short requests decoding next to cold prefill with max_num_batched_tokens 8192 (v1.0.1)
   vs an aligned smaller budget (e.g. 4352 = 4×1088 FP8 blocks); this decides v1.0.2.
2. DONE (EXP-004). Next: repeat the summary request ≥3× per config to measure ROUGE variance.
3. DONE (EXP-005). On A100: tune SGLang mamba state pool for a fair B2.
4. Measure non-torch growth / allocator slack; try `--kv-cache-memory-bytes` and smaller `max_num_batched_tokens`.
5. Checkpoint retention policy (`--prefix-cache-retention-interval`) experiment for prefix-divergence workloads.
6. Host prefix tier: vLLM `--kv-offloading-size` + native connector (hybrid-capable) under memory pressure (2+ books).
7. Figures 2–8 once A100 data exists (scripts read `results/`).
